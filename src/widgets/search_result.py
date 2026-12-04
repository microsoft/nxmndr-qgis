# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from typing import Callable, Optional

from qgis.PyQt.QtCore import QEvent, Qt, QUrl, pyqtSignal
from qgis.PyQt.QtGui import QColor, QCursor, QDesktopServices, QPainter, QPen
from qgis.PyQt.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import style
from ..qgis_logging import get_qgis_logger

search_widget_logger = get_qgis_logger("nxmndr.SearchResultWidget")


class SearchResultWidget(QWidget):
    """Widget to display a single HuggingFace model search result."""

    model_selected = pyqtSignal(dict)
    remove_requested = pyqtSignal(dict)
    clicked = pyqtSignal(object)  # Emits self reference when clicked

    def __init__(
        self,
        model_info,
        parent=None,
        *,
        allow_remove: bool = False,
        remove_label: str = "Remove",
        on_remove: Optional[Callable[[dict], None]] = None,
    ):
        super().__init__(parent)
        style.apply_plugin_styles(self)
        self.model_info = model_info
        self.is_expanded = False
        self.is_hovered = False
        self.is_selected = False
        self.model_url = model_info.get("url")
        self._allow_remove = bool(allow_remove)
        self._remove_label = remove_label
        self._on_remove_callback = on_remove

        # Define colors for different states
        self.COLOR_NORMAL = QColor("#ffffff")
        self.COLOR_HOVER = QColor("#f3f6ff")
        self.COLOR_EXPANDED = QColor("#2f3645")
        self.BORDER_NORMAL = QColor("#d0d0d0")
        self.BORDER_HOVER = QColor("#8aa2d5")
        self.BORDER_EXPANDED = QColor("#4f5d75")

        # Set up layout
        self.setObjectName("hfSearchResult")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAutoFillBackground(False)

        self.main_layout = QVBoxLayout()
        self.main_layout.setContentsMargins(20, 14, 20, 16)
        self.main_layout.setSpacing(10)
        self.setLayout(self.main_layout)

        # Make the widget interactive
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        # Model name (always visible)
        self.name_label = QLabel(f"<b>{model_info['name']}</b>")
        self.main_layout.addWidget(self.name_label)

        # Metadata row (downloads / likes)
        stats_layout = QHBoxLayout()
        stats_layout.setContentsMargins(0, 4, 0, 0)
        stats_layout.setSpacing(6)
        stats_text = self._format_stats()
        self.stats_label = QLabel(stats_text)
        self.stats_label.setStyleSheet(
            style.compose_styles(
                style.color_rule("#56607a"),
                style.font_rule(style.SMALL_FONT_PX),
            )
        )
        stats_layout.addWidget(self.stats_label)
        stats_layout.addStretch(1)
        self.main_layout.addLayout(stats_layout)
        self.stats_label.setVisible(bool(stats_text))

        # Details container (shown/hidden on click)
        self.details_container = QWidget()
        details_layout = QVBoxLayout()
        details_layout.setContentsMargins(0, 8, 0, 6)
        details_layout.setSpacing(10)
        self.details_container.setLayout(details_layout)

        # Pipeline info line
        self.pipeline_label = QLabel(f"Pipeline: {model_info['pipeline']}")
        self.pipeline_label.setStyleSheet(
            style.compose_styles(
                style.color_rule("#4d566f"),
                style.font_rule(style.SMALL_FONT_PX),
            )
        )
        details_layout.addWidget(self.pipeline_label)

        # Action buttons row (select + open)
        buttons_layout = QHBoxLayout()
        buttons_layout.setContentsMargins(0, 10, 0, 4)
        buttons_layout.setSpacing(12)
        buttons_layout.addStretch(1)
        details_layout.addLayout(buttons_layout)

        self.select_button = QPushButton("Select Model")
        self.select_button.clicked.connect(self._on_select)
        self.select_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.select_button.setMinimumWidth(170)
        buttons_layout.addWidget(self.select_button)

        self.open_button = QPushButton("Open in Browser")
        self.open_button.clicked.connect(self._open_model_url)
        self.open_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.open_button.setMinimumWidth(170)
        buttons_layout.addWidget(self.open_button)

        self.remove_button = None
        if self._allow_remove:
            self.remove_button = QPushButton(self._remove_label)
            self.remove_button.clicked.connect(self._on_remove)
            self.remove_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.remove_button.setMinimumWidth(140)
            buttons_layout.addWidget(self.remove_button)

        buttons_layout.addStretch(1)

        self.main_layout.addWidget(self.details_container)
        self.details_container.hide()

        font_base = style.BASE_FONT_PX
        font_button = style.BUTTON_FONT_PX
        padding_rule = " padding: 8px 26px;"
        radius_rule = " border-radius: 7px;"
        self._button_base_style = (
            f"QPushButton {{color: #1d2333; background-color: #eef2ff;{radius_rule}"
            f"{padding_rule} font-size: {font_button}px;}}"
            "QPushButton:hover {background-color: #dce4ff;}"
        )
        self._select_expanded_style = (
            f"QPushButton {{color: #1d2333; background-color: #ffffff;{radius_rule}"
            f"{padding_rule} font-size: {font_button}px;}}"
            "QPushButton:hover {background-color: #f1f1f1;}"
        )
        self._open_expanded_style = (
            f"QPushButton {{color: #1d2333; background-color: #dce4ff;{radius_rule}"
            f"{padding_rule} font-size: {font_button}px;}}"
            "QPushButton:hover {background-color: #c6d4ff;}"
        )
        self._name_default_style = (
            f"color: #1d2333; font-size: {font_base}px; font-weight: 600;"
        )
        self.name_label.setStyleSheet(self._name_default_style)

        self._update_button_states()
        self.update_style()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self)
        super().mousePressEvent(event)

    def expand(self):
        """Expand this widget to show extra details."""
        if not self.is_expanded:
            self.is_expanded = True
            self.details_container.show()
            self._update_button_states()
            self.update_style()

    def collapse(self):
        """Collapse this widget to hide extra details."""
        if self.is_expanded:
            self.is_expanded = False
            self.details_container.hide()
            self._update_button_states()
            self.update_style()

    def toggle_expansion(self):
        """Toggle between expanded and collapsed states"""
        if self.is_expanded:
            self.collapse()
        else:
            self.expand()

    def _on_select(self):
        self.is_selected = True
        self._update_button_states()
        self.model_selected.emit(self.model_info)
        self.update_style()

    def event(self, event):  # noqa: D401 - using Qt event dispatch
        if event.type() == QEvent.Type.HoverEnter:
            if not self.is_hovered:
                self.is_hovered = True
                self.update_style()
        elif event.type() == QEvent.Type.HoverMove:
            if not self.is_hovered:
                self.is_hovered = True
                self.update_style()
        elif event.type() == QEvent.Type.HoverLeave:
            cursor_pos = self.mapFromGlobal(QCursor.pos())
            if not self.rect().contains(cursor_pos):
                if self.is_hovered:
                    self.is_hovered = False
                    self.update_style()
            else:
                return True
        return super().event(event)

    def update_style(self):
        """Update the widget style based on expanded and hover states"""
        if self.is_expanded or self.is_selected:
            self.pipeline_label.setStyleSheet(
                style.compose_styles(
                    style.color_rule("#e1e6f3"),
                    style.font_rule(style.SMALL_FONT_PX),
                )
            )
            self.name_label.setStyleSheet(
                style.compose_styles(
                    style.color_rule("white"),
                    style.font_rule(style.BASE_FONT_PX),
                    style.weight_rule("600"),
                )
            )
            self.stats_label.setStyleSheet(
                style.compose_styles(
                    style.color_rule("#b7c2d8"),
                    style.font_rule(style.SMALL_FONT_PX),
                )
            )
            self.select_button.setStyleSheet(self._select_expanded_style)
            self.open_button.setStyleSheet(self._open_expanded_style)
            if self.remove_button is not None:
                self.remove_button.setStyleSheet(self._button_base_style)
        elif self.is_hovered:
            self.pipeline_label.setStyleSheet(
                style.compose_styles(
                    style.color_rule("#3a425a"),
                    style.font_rule(style.SMALL_FONT_PX),
                )
            )
            self.name_label.setStyleSheet(self._name_default_style)
            self.stats_label.setStyleSheet(
                style.compose_styles(
                    style.color_rule("#4f5a75"),
                    style.font_rule(style.SMALL_FONT_PX),
                )
            )
            self.select_button.setStyleSheet(self._button_base_style)
            self.open_button.setStyleSheet(self._button_base_style)
            if self.remove_button is not None:
                self.remove_button.setStyleSheet(self._button_base_style)
        else:
            self.pipeline_label.setStyleSheet(
                style.compose_styles(
                    style.color_rule("#4d566f"),
                    style.font_rule(style.SMALL_FONT_PX),
                )
            )
            self.name_label.setStyleSheet(self._name_default_style)
            self.stats_label.setStyleSheet(
                style.compose_styles(
                    style.color_rule("#56607a"),
                    style.font_rule(style.SMALL_FONT_PX),
                )
            )
            self.select_button.setStyleSheet(self._button_base_style)
            self.open_button.setStyleSheet(self._button_base_style)
            if self.remove_button is not None:
                self.remove_button.setStyleSheet(self._button_base_style)

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.is_expanded or self.is_selected:
            fill_color = self.COLOR_EXPANDED
            border_color = self.BORDER_EXPANDED
        elif self.is_hovered:
            fill_color = self.COLOR_HOVER
            border_color = self.BORDER_HOVER
        else:
            fill_color = self.COLOR_NORMAL
            border_color = self.BORDER_NORMAL

        painter.setPen(QPen(border_color, 1))
        painter.setBrush(fill_color)
        rect = self.rect().adjusted(0, 0, -1, -1)
        painter.drawRoundedRect(rect, 8, 8)

        super().paintEvent(event)

    def _format_stats(self) -> str:
        override_text = self.model_info.get("stats_text")
        if isinstance(override_text, str) and override_text.strip():
            return override_text.strip()

        downloads = self.model_info.get("downloads")
        likes = self.model_info.get("likes")
        parts = []
        if downloads not in (None, ""):
            try:
                parts.append(f"Downloads: {int(downloads):,}")
            except (ValueError, TypeError):
                parts.append(f"Downloads: {downloads}")
        if likes not in (None, ""):
            try:
                parts.append(f"Likes: {int(likes):,}")
            except (ValueError, TypeError):
                parts.append(f"Likes: {likes}")
        return " | ".join(parts) if parts else ""

    def _update_button_states(self) -> None:
        has_url = bool(self.model_url)
        should_show = bool(has_url and self.is_expanded and not self.is_selected)
        self.open_button.setVisible(should_show)
        self.open_button.setEnabled(has_url)
        if self.remove_button is not None:
            self.remove_button.setVisible(self.is_expanded)
            self.remove_button.setEnabled(True)

    def _open_model_url(self) -> None:
        if self.model_url:
            QDesktopServices.openUrl(QUrl(self.model_url))

    def _on_remove(self) -> None:
        self.remove_requested.emit(self.model_info)
        if callable(self._on_remove_callback):
            try:
                self._on_remove_callback(self.model_info)
            except Exception:
                pass
