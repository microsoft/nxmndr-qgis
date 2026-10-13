# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ... import style
from ...plugin_settings import PluginSettings
from ...qgis_logging import get_qgis_logger
from .huggingface import ModelResultList, SearchManager, SearchResultWidget

hf_widget_logger = get_qgis_logger("nxmndr.HuggingFaceWidget")


class HuggingFaceWidget(QWidget):
    """Widget for searching and selecting models from HuggingFace."""

    model_selected = pyqtSignal(dict)

    def __init__(self, parent=None, settings: PluginSettings | None = None):
        hf_widget_logger.debug("Initializing HuggingFaceWidget")
        super().__init__(parent)
        self.settings = settings or PluginSettings()
        self.auth_token = self.settings.huggingface_token()  # Load saved token
        self.search_manager = SearchManager(
            settings=self.settings, auth_token=self.auth_token
        )
        self._has_more_results = False
        self.setup_ui()
        self.setup_connections()

    def setup_ui(self):
        style.apply_plugin_styles(self)
        layout = QVBoxLayout(self)

        # Search bar with input and button
        self.search_bar = QWidget()
        search_layout = QHBoxLayout(self.search_bar)

        search_group = QWidget()
        search_input_layout = QHBoxLayout(search_group)
        self.search_input = QLineEdit()
        self.search_input.setText("torchgeo")
        self.search_input.setPlaceholderText("Search for models...")
        self.search_button = QPushButton("Search")
        self.search_button.setStyleSheet(style.button_style())
        search_input_layout.addWidget(self.search_input)
        search_input_layout.addWidget(self.search_button)

        search_layout.addWidget(search_group)

        # Results summary
        self.results_summary = QLabel()
        self.results_summary.setStyleSheet(style.control_label_style())
        layout.addWidget(self.results_summary)

        # Results area
        self.result_list = ModelResultList()

        # Pagination with loading state
        self.pagination = QWidget()
        pagination_layout = QHBoxLayout(self.pagination)

        # Left side: Navigation
        nav_group = QWidget()
        nav_layout = QHBoxLayout(nav_group)
        self.prev_button = QPushButton("Previous")
        self.prev_button.setStyleSheet(style.button_style())
        self.page_label = QLabel("Page 1")
        self.page_label.setStyleSheet(style.control_label_style())
        self.next_button = QPushButton("Next")
        self.next_button.setStyleSheet(style.button_style())
        nav_layout.addWidget(self.prev_button)
        nav_layout.addWidget(self.page_label)
        nav_layout.addWidget(self.next_button)

        # Right side: Loading indicator
        loading_group = QWidget()
        loading_layout = QHBoxLayout(loading_group)
        self.loading_spinner = QProgressBar()
        loading_layout.addWidget(self.loading_spinner)
        self.loading_spinner.hide()

        pagination_layout.addWidget(nav_group)
        pagination_layout.addStretch()
        pagination_layout.addWidget(loading_group)

        # Add all widgets to main layout
        layout.addWidget(self.search_bar)
        layout.addWidget(self.result_list)
        layout.addWidget(self.pagination)

        # Initial state
        self.prev_button.setEnabled(False)
        self.pagination.hide()

    def setup_connections(self):
        # Search triggers
        self.search_button.clicked.connect(self.perform_search)
        self.search_input.returnPressed.connect(self.perform_search)

        # Search manager signals
        self.search_manager.results_ready.connect(self.handle_results)
        self.search_manager.error_occurred.connect(self.show_error)
        self.search_manager.search_started.connect(self.show_loading)
        self.search_manager.search_finished.connect(self.hide_loading)

        # Pagination
        self.prev_button.clicked.connect(self.previous_page)
        self.next_button.clicked.connect(self.next_page)

        # Result selection
        self.result_list.model_selected.connect(self.model_selected)

    def handle_results(self, results, total_count, has_more):
        """Handle new search results."""
        # Update the display
        self.result_list.clear()  # Clear explicitly first
        for model in results:
            result_widget = SearchResultWidget(model)
            result_widget.clicked.connect(
                lambda w=result_widget: self.result_list._handle_click(w)
            )
            result_widget.model_selected.connect(self.model_selected)
            self.result_list.add_result_widget(result_widget)
        self.result_list.results = results  # Store for pagination checks

        # Determine if more results are available from backend flag
        self._has_more_results = has_more

        # Update summary and pagination
        if total_count > 0:
            plural = "s" if total_count != 1 else ""
            summary_text = f"Found {total_count} model{plural}"
        else:
            shown = (
                (self.search_manager.page - 1) * self.search_manager.per_page
            ) + len(results)
            suffix = "+" if self._has_more_results else ""
            summary_text = f"Showing {shown}{suffix} models"
        self.results_summary.setText(summary_text)
        self.update_pagination()

    def perform_search(self):
        query = self.search_input.text().strip()
        if not query:
            return
        self.search_manager.page = 1
        self._has_more_results = False
        self.search_manager.search(query)

    def show_loading(self):
        self.loading_spinner.setRange(0, 0)  # Indeterminate mode
        self.loading_spinner.show()
        self.search_button.setEnabled(False)
        self.prev_button.setEnabled(False)
        self.next_button.setEnabled(False)

    def hide_loading(self):
        self.loading_spinner.hide()
        self.search_button.setEnabled(True)
        self.pagination.show()
        self.update_pagination()

    def show_error(self, error_msg):
        # Create and show error message
        error_label = QLabel(f"Error: {error_msg}")
        error_label.setStyleSheet("color: red")
        self.result_list.clear()
        self.result_list.content_layout.addWidget(error_label)
        self._has_more_results = False
        self.pagination.hide()

    def previous_page(self):
        """Go to the previous page of results."""
        if self.search_manager.page > 1:
            self.search_manager.search(
                self.search_input.text().strip(), page=self.search_manager.page - 1
            )

    def next_page(self):
        """Go to the next page of results."""
        if not self._has_more_results:
            return

        current_page = self.search_manager.page
        self.search_manager.search(
            self.search_input.text().strip(), page=current_page + 1
        )

    def refresh_from_settings(self):
        """Re-read the saved Hugging Face token after a settings change."""
        self.auth_token = self.settings.huggingface_token()
        self.search_manager.set_auth_token(self.auth_token)

    def cleanup(self):
        """Stop a running search thread. Safe to call repeatedly."""
        self.search_manager.cleanup_current_search()

    # Name that controller.py and the previous selector call.
    _cleanup_search_thread = cleanup

    def update_pagination(self):
        """Update pagination controls state."""
        current_page = self.search_manager.page
        total_pages = self.search_manager.get_total_pages()
        total_count = self.search_manager.total_count

        if total_count > 0:
            self.page_label.setText(f"Page {current_page} of {total_pages}")
        else:
            self.page_label.setText(f"Page {current_page}")

        self.prev_button.setEnabled(current_page > 1)

        self.next_button.setEnabled(self._has_more_results)
