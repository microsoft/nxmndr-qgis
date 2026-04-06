# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helpers for visualizing tiling layouts on the QGIS map canvas."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

from PyQt5.QtCore import QObject
from PyQt5.QtGui import QColor
from qgis.core import QgsGeometry, QgsPointXY, QgsRectangle, QgsWkbTypes
from qgis.gui import QgsMapCanvas, QgsRubberBand


class TilingOverlay(QObject):
    """Draws chip grids and capture bounds on a QGIS map canvas."""

    MAX_CHIPS = 5000

    def __init__(self, canvas: QgsMapCanvas, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._canvas = canvas
        self._viewport = canvas.viewport()
        self._prev_mouse_tracking = self._viewport.hasMouseTracking()
        self._viewport.setMouseTracking(True)
        self._viewport.installEventFilter(self)

        chip_line_width = 1
        self._chip_line_width = chip_line_width

        self._tile_bands: List[QgsRubberBand] = []

        self._capture_band = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
        self._capture_band.setColor(QColor(255, 255, 255, 180))
        self._capture_band.setWidth(5)
        self._capture_band.hide()

        self._highlight_band = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
        self._highlight_band.setColor(QColor(255, 255, 255, 255))
        self._highlight_band.setWidth(chip_line_width * 2)
        self._highlight_band.hide()

        self._capture_extent: Optional[QgsRectangle] = None
        self._chip_rects: List[QgsRectangle] = []
        self._chip_centers: List[QgsPointXY] = []
        self._last_highlight_index: int = -1
        self._active = True
        self._tiles_visible = True

    def deactivate(self) -> None:
        """Hide overlay and stop listening for mouse events."""
        if not self._active:
            return
        self._active = False
        self.clear()
        self._highlight_band.hide()
        self._capture_band.hide()
        for band in self._tile_bands:
            band.hide()
        if self._viewport:
            self._viewport.removeEventFilter(self)
            self._viewport.setMouseTracking(self._prev_mouse_tracking)

    def deleteLater(self) -> None:  # noqa: D401 - Qt override
        self.deactivate()
        for band in (self._highlight_band, self._capture_band, *self._tile_bands):
            try:
                band.reset(QgsWkbTypes.LineGeometry)
                band.hide()
                band.deleteLater()
            except Exception:
                pass
        super().deleteLater()

    def clear(self) -> None:
        """Remove previously drawn chip geometries."""
        self._reset_tile_bands()
        self._capture_band.reset(QgsWkbTypes.LineGeometry)
        self._capture_band.hide()
        self._highlight_band.reset(QgsWkbTypes.LineGeometry)
        self._highlight_band.hide()
        self._chip_rects.clear()
        self._chip_centers.clear()
        self._capture_extent = None
        self._last_highlight_index = -1

    def update_geometry(
        self,
        capture_extent: Optional[QgsRectangle],
        converter: Callable[[int, int], Tuple[float, float]],
        chip_px: Sequence[int],
        stride_px: Sequence[int],
    ) -> None:
        """Recalculate chip layout from pixel-based inputs."""

        if not self._active:
            return

        if converter is None or capture_extent is None or capture_extent.isEmpty():
            self.clear()
            return

        chip_px_h, chip_px_w = self._sanitize_pair(chip_px, fallback=512)
        stride_px_h, stride_px_w = self._sanitize_pair(
            stride_px, fallback=None, allow_zero=True
        )
        if stride_px_h <= 0:
            stride_px_h = chip_px_h
        if stride_px_w <= 0:
            stride_px_w = chip_px_w

        chip_units_h, chip_units_w = converter(chip_px_h, chip_px_w)
        stride_units_h, stride_units_w = converter(stride_px_h, stride_px_w)

        capture_height = capture_extent.height()
        capture_width = capture_extent.width()

        if capture_height <= chip_units_h + 1e-9:
            chip_units_h = capture_height
            stride_units_h = capture_height

        if capture_width <= chip_units_w + 1e-9:
            chip_units_w = capture_width
            stride_units_w = capture_width

        if chip_units_h <= 0 or chip_units_w <= 0:
            self.clear()
            return

        if stride_units_h <= 0 or stride_units_w <= 0:
            self.clear()
            return

        self._reset_tile_bands()
        self._capture_band.reset(QgsWkbTypes.LineGeometry)
        self._highlight_band.reset(QgsWkbTypes.LineGeometry)
        self._chip_rects.clear()
        self._chip_centers.clear()
        self._last_highlight_index = -1

        capture_poly = self._rect_to_polyline(capture_extent)
        self._capture_band.addGeometry(capture_poly, None)
        self._capture_band.show()
        self._capture_extent = QgsRectangle(capture_extent)

        total_height = capture_extent.height()
        total_width = capture_extent.width()
        rows = max(1, int(math.ceil((total_height or 0) / stride_units_h)))
        cols = max(1, int(math.ceil((total_width or 0) / stride_units_w)))
        if rows * cols > self.MAX_CHIPS:
            self._reset_tile_bands()
            return

        total_height = capture_extent.height()
        total_width = capture_extent.width()
        if total_height <= 0 or total_width <= 0:
            self._reset_tile_bands()
            return

        rows = max(1, int(math.ceil(total_height / stride_units_h)))
        cols = max(1, int(math.ceil(total_width / stride_units_w)))
        if rows * cols > self.MAX_CHIPS:
            self._reset_tile_bands()
            return

        min_y = capture_extent.yMinimum()
        max_y = capture_extent.yMaximum()
        min_x = capture_extent.xMinimum()
        max_x = capture_extent.xMaximum()
        epsilon = max(chip_units_h, chip_units_w, total_height, total_width) * 1e-6

        # Tiles are appended row-major (top->bottom, left->right) to align with
        # run_tiled_inference tile_idx ordering for overlay color updates.
        y_top = max_y
        row_index = 0
        while y_top - min_y > epsilon and row_index < rows:
            bottom = y_top - chip_units_h
            if bottom < min_y:
                bottom = min_y
            if y_top - bottom <= epsilon:
                break

            x_left = min_x
            col_index = 0
            while max_x - x_left > epsilon and col_index < cols:
                right = x_left + chip_units_w
                if right > max_x:
                    right = max_x
                if right - x_left <= epsilon:
                    break
                rect = QgsRectangle(x_left, bottom, right, y_top)
                geometry = self._rect_to_polyline(rect)
                band = self._create_tile_band()
                band.addGeometry(geometry, None)
                band.show()
                center = QgsPointXY((x_left + right) / 2.0, (bottom + y_top) / 2.0)
                self._chip_rects.append(rect)
                self._chip_centers.append(center)
                x_left += stride_units_w
                col_index += 1

            y_top -= stride_units_h
            row_index += 1

    def _handle_mouse_move(self, event) -> None:
        if not self._tiles_visible:
            self._clear_highlight()
            return

        if not self._capture_extent or not self._chip_centers:
            self._clear_highlight()
            return

        try:
            map_point = self._canvas.getCoordinateTransform().toMapCoordinates(
                event.pos().x(), event.pos().y()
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
        self._highlight_band.reset(QgsWkbTypes.LineGeometry)
        self._highlight_band.addGeometry(geometry, None)
        self._highlight_band.show()

    def _clear_highlight(self) -> None:
        if self._last_highlight_index == -1:
            return
        self._last_highlight_index = -1
        self._highlight_band.reset(QgsWkbTypes.LineGeometry)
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
        self._tiles_visible = bool(visible)
        if not self._tiles_visible:
            for band in self._tile_bands:
                band.hide()
            self._clear_highlight()
        elif self._chip_rects:
            for band in self._tile_bands:
                band.show()

    def set_tile_status(self, tile_index: int, status: str) -> None:
        """Update the outline color for a specific tile index."""

        if tile_index < 0 or tile_index >= len(self._tile_bands):
            return
        color_map = {
            "pending": QColor(255, 255, 255, 220),  # white
            "in_flight": QColor(255, 215, 0, 220),  # yellow
            "ok": QColor(0, 200, 83, 220),  # green
            "error": QColor(220, 20, 60, 220),  # red
        }
        band = self._tile_bands[tile_index]
        band.setColor(color_map.get(status, QColor(255, 255, 255, 220)))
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

    @staticmethod
    def _sanitize_pair(
        values: Sequence[int],
        fallback: Optional[int],
        allow_zero: bool = False,
    ) -> Tuple[int, int]:
        first = TilingOverlay._sanitize_value(values, fallback, allow_zero)
        second = TilingOverlay._sanitize_value(values, fallback, allow_zero, index=1)
        return first, second

    @staticmethod
    def _sanitize_value(
        values: Sequence[int],
        fallback: Optional[int],
        allow_zero: bool,
        index: int = 0,
    ) -> int:
        try:
            raw = values[index]
        except (IndexError, TypeError):
            raw = None
        try:
            number = int(raw)
        except (TypeError, ValueError):
            number = fallback if fallback is not None else 0
        if number == 0 and allow_zero:
            return 0
        return max(1, number)

    def _reset_tile_bands(self) -> None:
        for band in self._tile_bands:
            try:
                band.reset(QgsWkbTypes.LineGeometry)
                band.hide()
                band.deleteLater()
            except Exception:
                pass
        self._tile_bands.clear()

    def _create_tile_band(self) -> QgsRubberBand:
        band = QgsRubberBand(self._canvas, QgsWkbTypes.LineGeometry)
        band.setColor(QColor(255, 255, 255, 220))
        band.setWidth(self._chip_line_width)
        self._tile_bands.append(band)
        return band

    def __del__(self):
        try:
            self.deactivate()
        except Exception:
            pass
