# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from qgis.PyQt.QtCore import QObject
from qgis.PyQt.QtWidgets import QVBoxLayout

from .qgis_logging import get_qgis_logger
from .widgets import HuggingFaceWidget, LocalFileWidget, ModelSourceSelector

logger = get_qgis_logger(__name__)


class NxmndrController(QObject):
    def __init__(self, main_window, debug_mode=False):
        super().__init__()
        self.main_window = main_window
        self.debug_mode = debug_mode
        self._source_selector = None
        self._content_widget = None  # The widget that holds the current view
        self._current_view = None  # The currently active view widget
        logger.debug(f"[Controller] Initialized (debug_mode={debug_mode})")

    def set_content_widget(self, widget):
        """Set the widget that will contain the different views."""
        logger.info("Setting content widget")
        self._content_widget = widget
        if self._source_selector:
            logger.info("Content widget set; showing local view")
            self._show_view("local")

    def get_source_selector(self, parent=None):
        """Get or create the source selector widget."""
        if self._source_selector is None:
            logger.info("Creating new source selector")
            self._source_selector = ModelSourceSelector(
                parent, debug_mode=self.debug_mode
            )
            logger.info("Source selector created")
            self._show_view("local")

    def _on_local_toggled(self, checked):
        logger.info(f"Local radio toggled: {checked}")
        if checked:
            self._show_view("local")
        return self._source_selector

    def _on_hf_toggled(self, checked):
        logger.info(f"HF radio toggled: {checked}")
        if checked:
            self._show_view("hf")

    def _show_view(self, view_type):
        """Switch to the specified view type."""
        logger.debug(f"[Controller] Switching to view: {view_type}")

        if not self._content_widget:
            logger.error("[Controller] Cannot switch view - no content widget set")
            return

        # Clear any existing view
        layout = self._content_widget.layout()
        if not layout:
            logger.debug("[Controller] Creating new layout for content widget")
            layout = QVBoxLayout()
            layout.setContentsMargins(0, 0, 0, 0)
            self._content_widget.setLayout(layout)

        # Remove current view if it exists
        if self._current_view:
            old_view_type = self._current_view.__class__.__name__
            logger.debug(f"[Controller] Removing old view: {old_view_type}")
            # If it's a HuggingFaceWidget, ensure the search thread is cleaned up
            if isinstance(self._current_view, HuggingFaceWidget):
                logger.debug("[Controller] Cleaning up HF search thread")
                self._current_view._cleanup_search_thread()
            layout.removeWidget(self._current_view)
            self._current_view.hide()  # Hide before removing to prevent visual glitches
            self._current_view.setParent(None)
            self._current_view.deleteLater()
            self._current_view = None

        # Create and show new view
        logger.debug(f"[Controller] Creating new view: {view_type}")
        if view_type == "hf":
            self._current_view = HuggingFaceWidget(self._content_widget)
            # Clear any existing items in content layout
            while layout.count():
                item = layout.takeAt(0)
                if item.widget():
                    item.widget().hide()
                    item.widget().deleteLater()
            # Add new view directly to content layout
            layout.addWidget(self._current_view)
        elif view_type == "local":
            self._current_view = LocalFileWidget(self._content_widget)
            layout.addWidget(self._current_view)

        if self._current_view:
            logger.debug(
                f"[Controller] Added and showing view: {self._current_view.__class__.__name__}"
            )
            self._current_view.show()
            self._content_widget.update()  # Force a visual update
            logger.debug(f"[Controller] View size: {self._current_view.size()}")
