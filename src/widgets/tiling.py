# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helpers for visualizing tiling layouts on the QGIS map canvas.

Two modes share one overlay, both keyed by tile ID and drawn from a ``TileManifest``
(each ``TileSpec.geometry`` transformed into the canvas CRS):

- **preview**: the tiles a job would submit with the current settings
  (``show_preview`` with ``InferenceJobMixin.preview_manifest``), so the outlines
  equal the submitted manifest's;
- **job**: the tiles of a submitted job, colored by tile state (``show_job``). The state lives in a ``TileStateBoard`` (``tile_state.py``), not in
  the canvas items, so hiding, rebuilding or recreating the overlay repaints the current
  states. State updates mark tiles dirty; one coalesced repaint applies the latest state
  of every dirty tile, so bursts never drop a terminal state.

All methods must be called on the main thread (``qt_compat.is_main_thread``); after
``deactivate``/``deleteLater`` they do nothing. ``TileStatusLegend`` draws the same
palette with labels and counts; ``TileStatusPresenter`` connects an
``InferenceController``'s job signals to both.
"""

from __future__ import annotations

import contextlib
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from qgis.PyQt.QtCore import QEvent, QObject, QRectF, Qt, QTimer
from qgis.PyQt.QtGui import QColor, QFontMetrics, QPainter, QPen, QPixmap
from qgis.PyQt.QtWidgets import QGridLayout, QLabel, QWidget
from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsGeometry,
    QgsPointXY,
    QgsProject,
    QgsRectangle,
)
from qgis.gui import QgsMapCanvas, QgsRubberBand

from ..contracts import TILE_STATES, TileManifest, pixel_to_map
from ..qgis_logging import get_qgis_logger
from ..qt_compat import is_deleted, is_main_thread, mouse_event_point
from .tile_state import TILE_PALETTE, TileStateBoard, TileStyle

logger = get_qgis_logger("nxmndr.tiling")


def outline_color(state: str) -> QColor:
    """Outline color of a tile state (palette color with the overlay alpha)."""

    return QColor(*TILE_PALETTE[state].rgba)


def outline_pen_style(state: str):
    return Qt.PenStyle.DashLine if TILE_PALETTE[state].dashed else Qt.PenStyle.SolidLine


class TilingOverlay(QObject):
    """Draws chip grids and capture bounds on a QGIS map canvas."""

    MAX_CHIPS = 5000
    # Researcher dial: repaint bursts of tile-state updates at most every 40 ms (25 per
    # second). A human reads status changes on the order of 100 ms, and one flush applies
    # the latest state of every tile marked since the previous one, so no terminal state
    # is lost; only intermediate colors shorter than 40 ms are never drawn.
    REPAINT_COALESCE_MS = 40

    def __init__(self, canvas: QgsMapCanvas, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._canvas = canvas
        self._viewport = canvas.viewport()
        self._prev_mouse_tracking = self._viewport.hasMouseTracking()
        self._viewport.setMouseTracking(True)
        self._viewport.installEventFilter(self)
        self._disposed = False

        # Job mode: the displayed board, one band and one canvas-CRS polygon per tile.
        self._board: Optional[TileStateBoard] = None
        self._job_bands: Dict[str, QgsRubberBand] = {}
        self._job_polygons: Dict[str, QgsGeometry] = {}
        self._painted: Dict[str, str] = {}
        self._dirty: set = set()
        self._hovered_tile_id: Optional[str] = None
        self.flush_count = 0
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(self.REPAINT_COALESCE_MS)
        self._flush_timer.timeout.connect(self.flush)
        canvas.destinationCrsChanged.connect(self._on_canvas_crs_changed)

        chip_line_width = 1
        self._chip_line_width = chip_line_width

        self._tile_bands: List[QgsRubberBand] = []

        self._capture_band = QgsRubberBand(canvas, Qgis.GeometryType.Line)
        self._capture_band.setColor(QColor(255, 255, 255, 180))
        self._capture_band.setWidth(5)
        self._capture_band.hide()

        self._highlight_band = QgsRubberBand(canvas, Qgis.GeometryType.Line)
        self._highlight_band.setColor(QColor(255, 255, 255, 255))
        self._highlight_band.setWidth(chip_line_width * 2)
        self._highlight_band.hide()

        self._capture_extent: Optional[QgsRectangle] = None
        self._chip_rects: List[QgsRectangle] = []
        self._chip_centers: List[QgsPointXY] = []
        self._chip_ids: List[str] = []
        self._last_highlight_index: int = -1
        self._active = True
        self._tiles_visible = True

    def deactivate(self) -> None:
        """Hide overlay and stop listening for mouse events."""
        if not self._active:
            return
        self._active = False
        self._flush_timer.stop()
        if is_deleted(self._canvas):
            # Unload can destroy the canvas first; its items went with it.
            self._board = None
            self._job_bands.clear()
            self._job_polygons.clear()
            self._painted.clear()
            self._dirty.clear()
            self._tile_bands.clear()
            return
        self.clear()
        self._remove_job_bands()
        self._board = None
        self._highlight_band.hide()
        self._capture_band.hide()
        for band in self._tile_bands:
            band.hide()
        if not is_deleted(self._viewport):
            self._viewport.removeEventFilter(self)
            self._viewport.setMouseTracking(self._prev_mouse_tracking)
        if not is_deleted(self._canvas):
            try:
                self._canvas.destinationCrsChanged.disconnect(self._on_canvas_crs_changed)
            except (TypeError, RuntimeError):
                pass

    def deleteLater(self) -> None:  # noqa: D401 - Qt override
        self.deactivate()
        self._disposed = True
        if is_deleted(self._canvas):
            super().deleteLater()
            return
        for band in (self._highlight_band, self._capture_band, *self._tile_bands):
            try:
                band.reset(Qgis.GeometryType.Line)
                band.hide()
                band.deleteLater()
            except Exception:
                pass
        super().deleteLater()

    # ------------------------------------------------------------------ job mode

    @property
    def job_board(self) -> Optional[TileStateBoard]:
        return self._board

    @property
    def tiles_visible(self) -> bool:
        return self._tiles_visible

    @property
    def hovered_tile_id(self) -> Optional[str]:
        return self._hovered_tile_id

    def show_job(self, board: TileStateBoard) -> None:
        """Replace whatever is drawn with ``board``'s tiles in their current states.

        The input grid's outline (the capture bound) is drawn as the preview draws it, and
        stays while the job runs and after it ends. A job's tiles are always shown when the
        display starts, whatever the preview grid's visibility was: the Tiling options
        toggle governs the preview only. ``set_tiles_visible`` (and ``suspended``) still
        apply afterwards.
        """

        if not self._usable("show_job"):
            return
        self._flush_timer.stop()
        self.clear()
        self._remove_job_bands()
        self._board = board
        self._tiles_visible = True
        transform = self._transform_from(board.crs)
        for tile_id in board.tile_ids:
            ring = [QgsPointXY(x, y) for x, y in board.geometry(tile_id)]
            outline = QgsGeometry.fromPolylineXY(ring + ring[:1])
            polygon = QgsGeometry.fromPolygonXY([ring + ring[:1]])
            if transform is not None:
                outline.transform(transform)
                polygon.transform(transform)
            band = QgsRubberBand(self._canvas, Qgis.GeometryType.Line)
            band.setWidth(self._chip_line_width)
            band.addGeometry(outline, None)
            self._job_bands[tile_id] = band
            self._job_polygons[tile_id] = polygon
            self._apply_style(tile_id)
            band.setVisible(self._tiles_visible)
        if board.manifest is not None:
            self._draw_capture_bound(board.manifest, transform)
        self._dirty.clear()

    def clear_job(self) -> None:
        """Forget the displayed job (reset); the next preview update draws the grid again."""

        if not self._usable("clear_job"):
            return
        self._flush_timer.stop()
        self._remove_job_bands()
        self._board = None

    def rebuild(self) -> None:
        """Recreate the job outlines (e.g. after a canvas CRS change) with the current states."""

        if self._board is not None and self._usable("rebuild"):
            self.show_job(self._board)

    def mark_dirty(self, tile_id: str) -> None:
        """Schedule a coalesced repaint of ``tile_id`` from the board's current state."""

        if not self._usable("mark_dirty") or tile_id not in self._job_bands:
            return
        self._dirty.add(tile_id)
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def flush(self) -> None:
        """Apply the board's current state to every dirty tile now."""

        if not self._usable("flush"):
            return
        self._flush_timer.stop()
        if not self._dirty or self._board is None:
            return
        dirty, self._dirty = self._dirty, set()
        for tile_id in dirty:
            self._apply_style(tile_id)
        self.flush_count += 1

    def painted_state(self, tile_id: str) -> str:
        """The state whose style the tile's outline currently shows (lags the board until a flush)."""

        return self._painted[tile_id]

    def band_style(self, tile_id: str) -> Tuple[QColor, object, bool]:
        """(stroke color, pen style, visible) of a tile's outline, for inspection and tests."""

        band = self._job_bands[tile_id]
        return QColor(band.strokeColor()), outline_pen_style(self._painted[tile_id]), band.isVisible()

    @contextlib.contextmanager
    def suspended(self):
        """Hide the tile outlines (e.g. during a canvas capture), then restore the previous visibility."""

        previous = self._tiles_visible
        self.set_tiles_visible(False)
        try:
            yield
        finally:
            self.set_tiles_visible(previous)

    def _apply_style(self, tile_id: str) -> None:
        # Color and line style only: visibility follows set_tiles_visible, never show().
        state = self._board.state(tile_id)
        band = self._job_bands[tile_id]
        band.setColor(outline_color(state))
        band.setLineStyle(outline_pen_style(state))
        self._painted[tile_id] = state

    def _remove_job_bands(self) -> None:
        for band in self._job_bands.values():
            try:
                band.reset(Qgis.GeometryType.Line)
                band.hide()
                band.deleteLater()
            except Exception:
                pass
        self._job_bands.clear()
        self._job_polygons.clear()
        self._painted.clear()
        self._dirty.clear()
        if self._hovered_tile_id is not None:
            self._hovered_tile_id = None
            self._highlight_band.reset(Qgis.GeometryType.Line)
            self._highlight_band.hide()

    def _transform_from(self, crs_text: str) -> Optional[QgsCoordinateTransform]:
        destination = self._canvas.mapSettings().destinationCrs()
        if not crs_text:
            return None
        source = QgsCoordinateReferenceSystem(crs_text)
        if not source.isValid():
            logger.warning("Tile manifest CRS %r is not valid; drawing tiles untransformed", crs_text)
            return None
        if source == destination:
            return None
        return QgsCoordinateTransform(source, destination, QgsProject.instance())

    def _on_canvas_crs_changed(self) -> None:
        self.rebuild()

    def _usable(self, name: str) -> bool:
        if self._disposed or not self._active or is_deleted(self._canvas):
            return False
        if not is_main_thread():
            raise RuntimeError(f"TilingOverlay.{name} must run on the main thread")
        return True

    def eventFilter(self, obj, event):  # noqa: N802 - Qt override
        if not self._disposed and self._active and obj is self._viewport:
            kind = event.type()
            if kind == QEvent.Type.MouseMove:
                self._handle_mouse_move(event)
            elif kind == QEvent.Type.Leave:
                self._clear_highlight()
        return False

    def clear(self) -> None:
        """Remove previously drawn chip geometries (preview mode; a job display uses clear_job)."""
        self._reset_tile_bands()
        self._capture_band.reset(Qgis.GeometryType.Line)
        self._capture_band.hide()
        self._highlight_band.reset(Qgis.GeometryType.Line)
        self._highlight_band.hide()
        self._chip_rects.clear()
        self._chip_centers.clear()
        self._chip_ids.clear()
        self._capture_extent = None
        self._last_highlight_index = -1

    def show_preview(self, manifest: Optional[TileManifest]) -> None:
        """Preview mode: outline the tiles ``manifest`` would submit, keyed by tile ID.

        Draws each ``TileSpec.geometry`` (map-space corners of the tile's written window
        in ``manifest.crs``) transformed into the canvas CRS, and the input grid's outline
        as the capture bound, so the preview equals the job's outlines. Does nothing while
        a job is displayed: its outlines stay until ``clear_job`` (reset) or ``show_job``
        (a new job). ``None``, or more than ``MAX_CHIPS`` tiles, clears the preview.
        """

        if not self._usable("show_preview") or self._board is not None:
            return
        self.clear()
        if manifest is None or not manifest.tiles or len(manifest.tiles) > self.MAX_CHIPS:
            return
        transform = self._transform_from(manifest.crs)
        extent = QgsRectangle()
        extent.setMinimal()
        for tile in manifest.tiles:
            outline = self._outline(tile.geometry, transform)
            band = self._create_tile_band()
            band.addGeometry(outline, None)
            band.setVisible(self._tiles_visible)
            bbox = outline.boundingBox()
            self._chip_rects.append(bbox)
            self._chip_centers.append(bbox.center())
            self._chip_ids.append(tile.tile_id)
            extent.combineExtentWith(bbox)
        self._draw_capture_bound(manifest, transform)
        self._capture_extent = extent

    def _draw_capture_bound(self, manifest: TileManifest, transform: Optional[QgsCoordinateTransform]) -> None:
        """Draw the outline of ``manifest``'s input grid (the capture bound) in the canvas CRS."""

        gt, width, height = manifest.geotransform, manifest.width, manifest.height
        grid = [pixel_to_map(gt, col, row) for col, row in ((0, 0), (width, 0), (width, height), (0, height))]
        self._capture_band.reset(Qgis.GeometryType.Line)
        self._capture_band.addGeometry(self._outline(grid, transform), None)
        self._capture_band.show()

    @staticmethod
    def _outline(corners, transform: Optional[QgsCoordinateTransform]) -> QgsGeometry:
        ring = [QgsPointXY(x, y) for x, y in corners]
        outline = QgsGeometry.fromPolylineXY(ring + ring[:1])
        if transform is not None:
            outline.transform(transform)
        return outline

    @property
    def preview_tile_ids(self) -> List[str]:
        """Tile IDs of the drawn preview, in manifest (row-major) order."""

        return list(self._chip_ids)

    def _handle_mouse_move(self, event) -> None:
        if not self._tiles_visible:
            self._clear_highlight()
            return

        if self._board is not None:
            self._hover_job_tile(event)
            return

        if not self._capture_extent or not self._chip_centers:
            self._clear_highlight()
            return

        try:
            pos = mouse_event_point(event)
            map_point = self._canvas.getCoordinateTransform().toMapCoordinates(
                pos.x(), pos.y()
            )
        except Exception:
            self._clear_highlight()
            return

        if not self._capture_extent.contains(map_point):
            self._clear_highlight()
            return

        nearest_index = self._nearest_chip_index(map_point)
        if nearest_index < 0:
            self._clear_highlight()
            return

        if nearest_index == self._last_highlight_index:
            return

        self._last_highlight_index = nearest_index
        rect = self._chip_rects[nearest_index]
        geometry = self._rect_to_polyline(rect)
        self._highlight_band.reset(Qgis.GeometryType.Line)
        self._highlight_band.addGeometry(geometry, None)
        self._highlight_band.show()

    def _hover_job_tile(self, event) -> None:
        """Highlight the job tile under the cursor in a separate band; tile outlines and states are untouched."""

        try:
            pos = mouse_event_point(event)
            map_point = self._canvas.getCoordinateTransform().toMapCoordinates(pos.x(), pos.y())
        except Exception:
            self._clear_highlight()
            return
        probe = QgsGeometry.fromPointXY(map_point)
        hit = next((tid for tid, poly in self._job_polygons.items() if poly.contains(probe)), None)
        if hit is None:
            self._clear_highlight()
            return
        if hit == self._hovered_tile_id:
            return
        self._hovered_tile_id = hit
        self._highlight_band.reset(Qgis.GeometryType.Line)
        self._highlight_band.addGeometry(QgsGeometry(self._job_bands[hit].asGeometry()), None)
        self._highlight_band.show()

    def _clear_highlight(self) -> None:
        if self._last_highlight_index == -1 and self._hovered_tile_id is None:
            return
        self._last_highlight_index = -1
        self._hovered_tile_id = None
        self._highlight_band.reset(Qgis.GeometryType.Line)
        self._highlight_band.hide()

    def _nearest_chip_index(self, point: QgsPointXY) -> int:
        best_index = -1
        best_distance = float("inf")
        for idx, center in enumerate(self._chip_centers):
            distance = (point.x() - center.x()) ** 2 + (point.y() - center.y()) ** 2
            if distance < best_distance:
                best_distance = distance
                best_index = idx
        return best_index

    def set_tiles_visible(self, visible: bool) -> None:
        """Show or hide the tile outlines (preview grid or job tiles); states are unaffected."""

        if not self._usable("set_tiles_visible"):
            return
        self._tiles_visible = bool(visible)
        if not self._tiles_visible:
            for band in (*self._tile_bands, *self._job_bands.values()):
                band.hide()
            self._clear_highlight()
        else:
            if self._chip_rects:
                for band in self._tile_bands:
                    band.show()
            for band in self._job_bands.values():
                band.show()

    @staticmethod
    def _rect_to_polyline(rect: QgsRectangle) -> QgsGeometry:
        points = [
            QgsPointXY(rect.xMinimum(), rect.yMinimum()),
            QgsPointXY(rect.xMaximum(), rect.yMinimum()),
            QgsPointXY(rect.xMaximum(), rect.yMaximum()),
            QgsPointXY(rect.xMinimum(), rect.yMaximum()),
            QgsPointXY(rect.xMinimum(), rect.yMinimum()),
        ]
        return QgsGeometry.fromPolylineXY(points)

    def _reset_tile_bands(self) -> None:
        for band in self._tile_bands:
            try:
                band.reset(Qgis.GeometryType.Line)
                band.hide()
                band.deleteLater()
            except Exception:
                pass
        self._tile_bands.clear()

    def _create_tile_band(self) -> QgsRubberBand:
        band = QgsRubberBand(self._canvas, Qgis.GeometryType.Line)
        band.setColor(outline_color("pending"))
        band.setWidth(self._chip_line_width)
        self._tile_bands.append(band)
        return band

    def __del__(self):
        try:
            self.deactivate()
        except Exception:
            pass


class TileStatusLegend(QWidget):
    """Labeled legend with one row per tile state: colour chip, label and count.

    Status is readable without colour: every row has a text label and a count, and the
    cancelled chip has a dashed border like its map outline. Each chip is a small square
    filled with the state's colour (the map draws its outlines in that colour) inside a
    thin neutral border, so the white "pending" chip reads on a light panel without a
    dark backdrop. Counts are right-aligned in a fixed-width column.
    """

    SWATCH_WIDTH = 14
    SWATCH_HEIGHT = 14
    SWATCH_RADIUS = 2.5
    # Neutral border around every chip (dashed for cancelled, like the map outline).
    SWATCH_BORDER = "#6B7280"
    # The chip label is exactly the pixmap's size, so any padding, margin or border an
    # application-wide stylesheet gives QLabel (QGIS UI themes do) would shift and clip
    # the chip: a stray left edge and a cut-off square. A widget's own stylesheet wins
    # over the application's, so the label resets those properties.
    SWATCH_LABEL_STYLE = "QLabel { padding: 0; margin: 0; border: none; background: transparent; }"

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("tileStatusLegend")
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(3)
        self._counts: Dict[str, QLabel] = {}
        self._swatches: Dict[str, QLabel] = {}
        count_width = QFontMetrics(self.font()).horizontalAdvance("0000")
        for row, style in enumerate(TILE_PALETTE.values()):
            swatch = QLabel()
            swatch.setPixmap(self.swatch_pixmap(style))
            swatch.setFixedSize(self.SWATCH_WIDTH, self.SWATCH_HEIGHT)
            swatch.setStyleSheet(self.SWATCH_LABEL_STYLE)
            swatch.setToolTip(style.meaning)
            label = QLabel(style.label)
            label.setToolTip(style.meaning)
            count = QLabel("0")
            count.setObjectName(f"tileCount_{style.state}")
            count.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            count.setMinimumWidth(count_width)
            layout.addWidget(swatch, row, 0, Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(label, row, 1)
            layout.addWidget(count, row, 2)
            self._swatches[style.state] = swatch
            self._counts[style.state] = count
        layout.setColumnStretch(1, 1)

    @classmethod
    def swatch_pixmap(cls, style: TileStyle) -> QPixmap:
        """A chip filled with the state colour, bordered like the state's map outline."""

        pixmap = QPixmap(cls.SWATCH_WIDTH, cls.SWATCH_HEIGHT)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            r, g, b, _alpha = style.rgba
            pen = QPen(QColor(cls.SWATCH_BORDER))
            pen.setWidth(1)
            pen.setStyle(outline_pen_style(style.state))
            painter.setPen(pen)
            painter.setBrush(QColor(r, g, b))
            painter.drawRoundedRect(
                QRectF(0.5, 0.5, cls.SWATCH_WIDTH - 1, cls.SWATCH_HEIGHT - 1), cls.SWATCH_RADIUS, cls.SWATCH_RADIUS
            )
        finally:
            painter.end()
        return pixmap

    def set_counts(self, counts: Mapping[str, int]) -> None:
        for state in TILE_STATES:
            self._counts[state].setText(str(int(counts.get(state, 0))))

    def counts(self) -> Dict[str, int]:
        return {state: int(label.text()) for state, label in self._counts.items()}

    def swatch(self, state: str) -> QPixmap:
        return self._swatches[state].pixmap()


class TileStatusPresenter(QObject):
    """Shows an InferenceController's current job on the overlay and in the legend.

    Keeps the job's ``TileStateBoard`` (from ``job_started``) independently of the
    overlay, so an overlay created later (``attach_overlay``) starts from the current
    states. Updates for a job other than the current board's are ignored; the controller
    has already filtered them through ``JobEventGuard``. Runs on the main thread (the
    controller delivers its signals there).
    """

    def __init__(
        self,
        overlay_provider: Callable[[], Optional[TilingOverlay]],
        legend: Optional[TileStatusLegend] = None,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self._overlay_provider = overlay_provider
        self._legend = legend
        self._board: Optional[TileStateBoard] = None

    @property
    def board(self) -> Optional[TileStateBoard]:
        return self._board

    def bind(self, controller) -> None:
        controller.job_started.connect(self.on_job_started)
        controller.tile_state_changed.connect(self.on_tile_state_changed)

    def on_job_started(self, board: TileStateBoard) -> None:
        self._board = board
        overlay = self._overlay_provider()
        if overlay is not None:
            overlay.show_job(board)
        self._update_legend()

    def on_tile_state_changed(self, job_id: str, tile_id: str, state: str) -> None:
        board = self._board
        if board is None or job_id != board.job_id:
            return
        overlay = self._overlay_provider()
        if overlay is not None and overlay.job_board is board:
            overlay.mark_dirty(tile_id)
        self._update_legend()

    def attach_overlay(self, overlay: TilingOverlay) -> None:
        """A new overlay (after hide/show or recreation) starts from the current states."""

        if self._board is not None and overlay is not None and overlay.job_board is not self._board:
            overlay.show_job(self._board)

    def reset(self) -> None:
        """Drop the displayed job (a new preview replaces it)."""

        self._board = None
        overlay = self._overlay_provider()
        if overlay is not None:
            overlay.clear_job()
        self._update_legend()

    def _update_legend(self) -> None:
        if self._legend is None or is_deleted(self._legend):
            return
        if self._board is None:
            self._legend.set_counts({})
            self._legend.setVisible(False)
        else:
            self._legend.set_counts(self._board.counts())
            self._legend.setVisible(True)
