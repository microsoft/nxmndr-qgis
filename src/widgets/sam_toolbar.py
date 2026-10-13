# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""SAM Toolbar with canvas tools for interactive prompts - based on Geo-SAM implementation."""

from typing import List, Optional, Tuple
import numpy as np
from qgis.core import Qgis, QgsPointXY
from qgis.gui import QgsMapToolEmitPoint, QgsRubberBand, QgsVertexMarker
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QAction, QColor
from qgis.PyQt.QtWidgets import QLabel, QLineEdit, QSlider, QToolBar, QWidget


class SAMToolbar(QToolBar):
    """Geo-SAM style top-level toolbar for interactive SAM prompts."""

    def __init__(self, iface, parent=None):
        super().__init__("SAM Prompts", parent)
        self.iface = iface
        self.canvas = None
        self.setObjectName("mSAMToolbar")
        self.setToolTip("SAM Prompts Toolbar")

        # Keep toolbar height standard - don't force icon size or height
        # Let QGIS use its default sizing

        # Storage for prompts
        self.point_storage = None
        self.bbox_storage = None

        # Map tools
        self.positive_tool = None
        self.negative_tool = None
        self.rect_tool = None

        # Actions
        self.label_points_label = None
        self.positive_action = None
        self.negative_action = None
        self.bbox_action = None
        self.text_input = None
        self.conf_threshold_slider = None
        self.conf_threshold_label = None
        self.mask_threshold_slider = None
        self.mask_threshold_label = None
        self.clear_action = None
        self.undo_action = None
        self._prompts_hidden = False

        self._init_ui()

    def _init_ui(self):
        """Initialize the toolbar UI with actions."""
        # Add minimal spacing at start
        spacer_start = QWidget()
        spacer_start.setFixedWidth(8)
        self.addWidget(spacer_start)

        # === GROUP 1: Label Points ===
        # Section label
        label1 = QLabel("<b>Label points:</b>")
        label1.setStyleSheet("padding: 0 6px; color: #333;")
        self.addWidget(label1)

        # Positive point action with icon
        self.positive_action = QAction("✓ Positive", self)
        self.positive_action.setCheckable(True)
        self.positive_action.setToolTip("Add positive (foreground) points")
        self.positive_action.setStatusTip("Click on map to add positive points")
        self.positive_action.triggered.connect(self._activate_positive_tool)
        self.addAction(self.positive_action)

        # Negative point action with icon
        self.negative_action = QAction("✗ Negative", self)
        self.negative_action.setCheckable(True)
        self.negative_action.setToolTip("Add negative (background) points")
        self.negative_action.setStatusTip("Click on map to add negative points")
        self.negative_action.triggered.connect(self._activate_negative_tool)
        self.addAction(self.negative_action)

        # Wide separator for visual grouping
        self.addSeparator()
        spacer1 = QWidget()
        spacer1.setFixedWidth(20)
        spacer1.setStyleSheet("background: transparent;")
        self.addWidget(spacer1)

        # === GROUP 2: Bounding Box ===
        label2 = QLabel("<b>Bounding box:</b>")
        label2.setStyleSheet("padding: 0 6px; color: #333;")
        self.addWidget(label2)

        self.bbox_action = QAction("▭ Draw box", self)
        self.bbox_action.setCheckable(True)
        self.bbox_action.setToolTip("Draw bounding box")
        self.bbox_action.setStatusTip("Click and drag on map to draw bounding box")
        self.bbox_action.triggered.connect(self._activate_bbox_tool)
        self.addAction(self.bbox_action)

        # Wide separator
        self.addSeparator()
        spacer2 = QWidget()
        spacer2.setFixedWidth(20)
        spacer2.setStyleSheet("background: transparent;")
        self.addWidget(spacer2)

        # === GROUP 3: Text Prompt ===
        label3 = QLabel("<b>Text prompt:</b>")
        label3.setStyleSheet("padding: 0 6px; color: #333;")
        self.addWidget(label3)

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Enter text prompt...")
        self.text_input.setMinimumWidth(180)
        self.text_input.setMaximumWidth(220)
        self.text_input.setStyleSheet(
            "padding: 3px 8px; border: 1px solid #ccc; border-radius: 3px;"
        )
        self.addWidget(self.text_input)

        # Wide separator
        self.addSeparator()
        spacer3 = QWidget()
        spacer3.setFixedWidth(20)
        spacer3.setStyleSheet("background: transparent;")
        self.addWidget(spacer3)

        # === GROUP 4: Thresholds ===
        label4 = QLabel("<b>Confidence threshold:</b>")
        label4.setStyleSheet("padding: 0 6px; color: #333;")
        self.addWidget(label4)

        self.conf_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_threshold_slider.setMinimum(0)
        self.conf_threshold_slider.setMaximum(1000)  # 0-1000 for 3 decimal precision
        self.conf_threshold_slider.setValue(500)  # Default 0.5
        self.conf_threshold_slider.setFixedWidth(80)
        self.conf_threshold_slider.setToolTip("Confidence threshold (0.0 - 1.0)")
        self.conf_threshold_slider.valueChanged.connect(self._update_conf_label)
        self.addWidget(self.conf_threshold_slider)

        self.conf_threshold_label = QLabel("0.500")
        self.conf_threshold_label.setStyleSheet(
            "padding: 0 4px; color: #555; min-width: 35px;"
        )
        self.addWidget(self.conf_threshold_label)

        # Spacing
        spacer_conf = QWidget()
        spacer_conf.setFixedWidth(10)
        self.addWidget(spacer_conf)

        label5 = QLabel("<b>Mask threshold:</b>")
        label5.setStyleSheet("padding: 0 6px; color: #333;")
        self.addWidget(label5)

        self.mask_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.mask_threshold_slider.setMinimum(0)
        self.mask_threshold_slider.setMaximum(1000)  # 0-1000 for 3 decimal precision
        self.mask_threshold_slider.setValue(500)  # Default 0.5
        self.mask_threshold_slider.setFixedWidth(80)
        self.mask_threshold_slider.setToolTip("Mask threshold (0.0 - 1.0)")
        self.mask_threshold_slider.valueChanged.connect(self._update_mask_label)
        self.addWidget(self.mask_threshold_slider)

        self.mask_threshold_label = QLabel("0.500")
        self.mask_threshold_label.setStyleSheet(
            "padding: 0 4px; color: #555; min-width: 35px;"
        )
        self.addWidget(self.mask_threshold_label)

        # Wide separator
        self.addSeparator()
        spacer4 = QWidget()
        spacer4.setFixedWidth(20)
        spacer4.setStyleSheet("background: transparent;")
        self.addWidget(spacer4)

        # === GROUP 5: Actions ===
        self.clear_action = QAction("⌫ Clear", self)
        self.clear_action.setToolTip("Clear all prompts")
        self.clear_action.setStatusTip("Clear all points, boxes, and text")
        self.clear_action.triggered.connect(self.clear)
        self.addAction(self.clear_action)

        self.undo_action = QAction("↶ Undo", self)
        self.undo_action.setToolTip("Undo last prompt")
        self.undo_action.setStatusTip("Remove the last added prompt")
        self.undo_action.triggered.connect(self.undo)
        self.addAction(self.undo_action)

        # Initially hide
        self.setVisible(False)

    def _update_conf_label(self, value):
        """Update confidence threshold label."""
        self.conf_threshold_label.setText(f"{value / 1000.0:.3f}")

    def _update_mask_label(self, value):
        """Update mask threshold label."""
        self.mask_threshold_label.setText(f"{value / 1000.0:.3f}")

    def initialize_tools(self):
        """Initialize canvas tools and storage."""
        if not self.iface or not hasattr(self.iface, "mapCanvas"):
            return

        try:
            self.canvas = self.iface.mapCanvas()
            if self.canvas is None:
                return

            # Initialize storage
            if self.point_storage is None:
                self.point_storage = SAMPointStorage()
            if self.bbox_storage is None:
                self.bbox_storage = SAMBBoxStorage(self.canvas)

            # Initialize tools
            if self.positive_tool is None:
                self.positive_tool = SAMPointTool(
                    self.canvas, self.point_storage, is_positive=True
                )
            if self.negative_tool is None:
                self.negative_tool = SAMPointTool(
                    self.canvas, self.point_storage, is_positive=False
                )
            if self.rect_tool is None:
                self.rect_tool = SAMRectTool(self.canvas, self.bbox_storage)
        except Exception:
            pass

    def _activate_positive_tool(self):
        """Activate positive point tool."""
        if not self.canvas or self.positive_tool is None:
            return

        self.canvas.setMapTool(self.positive_tool)

        # Uncheck other actions
        if self.negative_action.isChecked():
            self.negative_action.setChecked(False)
        if self.bbox_action.isChecked():
            self.bbox_action.setChecked(False)

    def _activate_negative_tool(self):
        """Activate negative point tool."""
        if not self.canvas or self.negative_tool is None:
            return

        self.canvas.setMapTool(self.negative_tool)

        # Uncheck other actions
        if self.positive_action.isChecked():
            self.positive_action.setChecked(False)
        if self.bbox_action.isChecked():
            self.bbox_action.setChecked(False)

    def _activate_bbox_tool(self):
        """Activate bounding box tool."""
        if not self.canvas or self.rect_tool is None:
            return

        self.canvas.setMapTool(self.rect_tool)

        # Uncheck other actions
        if self.positive_action.isChecked():
            self.positive_action.setChecked(False)
        if self.negative_action.isChecked():
            self.negative_action.setChecked(False)

    def clear(self):
        """Clear all SAM prompts."""
        if not self.canvas:
            return

        if self.point_storage:
            self.point_storage.clear(self.canvas)
        if self.bbox_storage:
            self.bbox_storage.clear()
        if self.text_input:
            self.text_input.clear()
        self.canvas.refresh()

    def undo(self):
        """Undo the last SAM prompt."""
        if not self.canvas:
            return

        # For now, just remove last point
        if self.point_storage and len(self.point_storage.points) > 0:
            self.point_storage.pop_point(self.canvas)
            self.canvas.refresh()

    def cleanup(self):
        """Clean up tools and clear prompts."""
        if not self.canvas:
            return

        if self.point_storage:
            self.point_storage.clear(self.canvas)
        if self.bbox_storage:
            self.bbox_storage.clear()
        self.canvas.refresh()

        # Uncheck all actions
        self.positive_action.setChecked(False)
        self.negative_action.setChecked(False)
        self.bbox_action.setChecked(False)

        # Ensure prompts are visible again after cleanup
        self._prompts_hidden = False

    def get_prompts(self):
        """Get all collected prompts as a dictionary."""
        prompts = {}

        # Text prompt
        if self.text_input:
            text = self.text_input.text().strip()
            if text:
                prompts["sam_text_prompt"] = text

        # Point prompts
        if self.point_storage:
            points, labels = self.point_storage.get_points_and_labels()
            if points is not None and labels is not None:
                # Format points for SAM3Tracker: [image level, object level, point level, coordinates]
                # Convert [[x1, y1], [x2, y2]] -> [[[[x1, y1]]], [[[x2, y2]]]]
                formatted_points = [[[[int(p[0]), int(p[1])]]] for p in points]
                prompts["sam_input_points"] = formatted_points
                prompts["sam_input_labels"] = labels.tolist()

        # Bounding box prompt
        if self.bbox_storage:
            bbox = self.bbox_storage.get_bbox()
            if bbox:
                prompts["sam_input_bbox"] = bbox

        # Thresholds
        if self.conf_threshold_slider:
            prompts["sam_conf_threshold"] = self.conf_threshold_slider.value() / 1000.0
        if self.mask_threshold_slider:
            prompts["sam_mask_threshold"] = self.mask_threshold_slider.value() / 1000.0

        return prompts

    def hide_canvas_prompts(self) -> bool:
        """Temporarily hide prompt markers/geometry from the canvas (e.g., for screenshots)."""
        if self._prompts_hidden:
            return False

        if self.point_storage:
            self.point_storage.set_visibility(False)
        if self.bbox_storage:
            self.bbox_storage.set_visible(False)

        self._prompts_hidden = True
        return True

    def show_canvas_prompts(self):
        """Restore visibility of prompt markers/geometry after a hide."""
        if not self._prompts_hidden:
            return

        if self.point_storage:
            self.point_storage.set_visibility(True)
        if self.bbox_storage:
            self.bbox_storage.set_visible(True)

        self._prompts_hidden = False


class SAMPointStorage:
    """Storage for SAM point prompts with labels."""

    def __init__(self):
        self.points: List[QgsPointXY] = []
        self.labels: List[int] = []  # 1 for positive, 0 for negative
        self.markers: List[QgsVertexMarker] = []

    def add_point(
        self, point: QgsPointXY, is_positive: bool, canvas, show: bool = True
    ):
        """Add a point with its label."""
        marker = QgsVertexMarker(canvas)
        marker.setCenter(point)

        if show:
            if is_positive:
                marker.setColor(QColor(0, 255, 0))  # Green for positive
                marker.setFillColor(QColor(0, 255, 0))
            else:
                marker.setColor(QColor(255, 0, 0))  # Red for negative
                marker.setFillColor(QColor(255, 0, 0))
            marker.setIconSize(12)
            marker.setIconType(QgsVertexMarker.IconType.ICON_CIRCLE)

        self.markers.append(marker)
        self.points.append(point)
        self.labels.append(1 if is_positive else 0)

    def pop_point(self, canvas):
        """Remove the last point."""
        if len(self.markers) > 0:
            marker = self.markers.pop()
            canvas.scene().removeItem(marker)
            self.points.pop()
            self.labels.pop()

    def set_visibility(self, show: bool = True):
        """Show or hide all point markers without altering stored prompts."""
        for marker in self.markers:
            try:
                marker.setVisible(show)
            except Exception:
                pass

    def clear(self, canvas):
        """Remove all points."""
        for marker in self.markers:
            canvas.scene().removeItem(marker)
        canvas.refresh()
        self.markers.clear()
        self.points.clear()
        self.labels.clear()

    def get_points_and_labels(
        self,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get points and labels as numpy arrays."""
        if len(self.points) == 0:
            return None, None

        points_array = np.array([[p.x(), p.y()] for p in self.points])
        labels_array = np.array(self.labels, dtype=np.uint8)
        return points_array, labels_array


class SAMBBoxStorage:
    """Storage for SAM bounding box prompt."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.start_point: Optional[QgsPointXY] = None
        self.end_point: Optional[QgsPointXY] = None
        self.rubber_band = QgsRubberBand(canvas, Qgis.GeometryType.Polygon)

        # Style the rubber band
        self.rubber_band.setColor(QColor(0, 0, 255))
        self.rubber_band.setFillColor(QColor(0, 0, 255, 10))
        self.rubber_band.setWidth(1)

    def set_rect(self, start: QgsPointXY, end: QgsPointXY):
        """Set the bounding box coordinates."""
        self.start_point = start
        self.end_point = end
        self._show_rect()

    def _show_rect(self):
        """Display the rectangle on canvas."""
        self.rubber_band.reset(Qgis.GeometryType.Polygon)

        if self.start_point is None or self.end_point is None:
            return

        if (
            self.start_point.x() == self.end_point.x()
            or self.start_point.y() == self.end_point.y()
        ):
            return

        point1 = QgsPointXY(self.start_point.x(), self.start_point.y())
        point2 = QgsPointXY(self.start_point.x(), self.end_point.y())
        point3 = QgsPointXY(self.end_point.x(), self.end_point.y())
        point4 = QgsPointXY(self.end_point.x(), self.start_point.y())

        self.rubber_band.addPoint(point1, False)
        self.rubber_band.addPoint(point2, False)
        self.rubber_band.addPoint(point3, False)
        self.rubber_band.addPoint(point4, True)
        self.rubber_band.show()

    def clear(self):
        """Clear the bounding box."""
        self.rubber_band.reset(Qgis.GeometryType.Polygon)
        self.start_point = None
        self.end_point = None
        self.canvas.refresh()

    def set_visible(self, show: bool = True):
        """Show or hide the bbox rubber band without clearing geometry."""
        try:
            self.rubber_band.setVisible(show)
        except Exception:
            pass

    def get_bbox(self) -> Optional[List[float]]:
        """Get bbox as [x_min, y_min, x_max, y_max]."""
        if self.start_point is None or self.end_point is None:
            return None

        return [
            min(self.start_point.x(), self.end_point.x()),
            min(self.start_point.y(), self.end_point.y()),
            max(self.start_point.x(), self.end_point.x()),
            max(self.start_point.y(), self.end_point.y()),
        ]


class SAMPointTool(QgsMapToolEmitPoint):
    """Map tool for adding SAM point prompts."""

    def __init__(self, canvas, point_storage: SAMPointStorage, is_positive: bool):
        super().__init__(canvas)
        self.canvas = canvas
        self.point_storage = point_storage
        self.is_positive = is_positive

        # Set cursor
        if is_positive:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def canvasPressEvent(self, event):
        """Handle canvas click to add point."""
        point = event.originalMapPoint()
        self.point_storage.add_point(point, self.is_positive, self.canvas)
        self.canvas.refresh()

    def activate(self):
        super().activate()

    def deactivate(self):
        super().deactivate()


class SAMRectTool(QgsMapToolEmitPoint):
    """Map tool for drawing SAM bounding box."""

    def __init__(self, canvas, bbox_storage: SAMBBoxStorage):
        super().__init__(canvas)
        self.canvas = canvas
        self.bbox_storage = bbox_storage
        self.start_point: Optional[QgsPointXY] = None
        self.end_point: Optional[QgsPointXY] = None
        self.is_drawing = False

        self.setCursor(Qt.CursorShape.CrossCursor)

    def canvasPressEvent(self, event):
        """Start drawing rectangle."""
        self.start_point = event.originalMapPoint()
        self.end_point = self.start_point
        self.is_drawing = True
        self.bbox_storage._show_rect()

    def canvasMoveEvent(self, event):
        """Update rectangle as mouse moves."""
        if not self.is_drawing:
            return

        self.end_point = event.originalMapPoint()
        if self.start_point and self.end_point:
            self.bbox_storage.start_point = self.start_point
            self.bbox_storage.end_point = self.end_point
            self.bbox_storage._show_rect()

    def canvasReleaseEvent(self, event):
        """Finish drawing rectangle."""
        if not self.is_drawing:
            return

        self.is_drawing = False
        self.end_point = event.originalMapPoint()

        if self.start_point and self.end_point:
            if (
                self.start_point.x() != self.end_point.x()
                and self.start_point.y() != self.end_point.y()
            ):
                self.bbox_storage.set_rect(self.start_point, self.end_point)

        self.start_point = None
        self.end_point = None

    def activate(self):
        super().activate()

    def deactivate(self):
        self.is_drawing = False
        super().deactivate()
