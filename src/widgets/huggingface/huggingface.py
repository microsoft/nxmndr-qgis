# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from PyQt5.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QLabel,
    QScrollArea,
    QSpacerItem,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ... import style
from ...qgis_logging import get_qgis_logger
from ...plugin_settings import PluginSettings
from ..search_result import SearchResultWidget
from .search import (
    HuggingFaceSearchResponse,
    parse_hf_search_results,
    search_huggingface_models,
)

worker_logger = get_qgis_logger("nxmndr.HuggingFaceSearchWorker")
hf_widget_logger = get_qgis_logger("nxmndr.HuggingFaceWidget")


def _supports_hosted_inference(raw_model: dict) -> bool:
    if not isinstance(raw_model, dict):
        return False

    inference_obj = raw_model.get("inference")
    if isinstance(inference_obj, dict) and any(inference_obj.values()):
        return True

    for key in ("inference_endpoints", "inferenceEndpoints", "inferenceEndpoint"):
        value = raw_model.get(key)
        if value:
            return True

    widgets = raw_model.get("widgets") or raw_model.get("widgetData")
    if isinstance(widgets, (list, dict)) and widgets:
        return True

    card_data = raw_model.get("cardData")
    if isinstance(card_data, dict):
        inference_section = card_data.get("inference")
        if isinstance(inference_section, (list, dict)) and inference_section:
            return True

    return False


def build_hf_card_info(info: dict) -> dict | None:
    """Construct a model card payload for Hugging Face search results."""
    repo_id = str(info.get("repo_id") or info.get("model_id") or "").strip()
    if not repo_id:
        return None

    name = str(info.get("name") or repo_id).strip() or repo_id
    pipeline = (
        str(info.get("pipeline") or info.get("pipeline_tag") or "").strip()
        or "Unknown task"
    )
    url = info.get("url") or f"https://huggingface.co/{repo_id}"
    downloads = info.get("downloads")
    likes = info.get("likes")

    description = (
        info.get("description") or info.get("model_card_summary") or info.get("summary")
    )
    if isinstance(description, (list, tuple)):
        description = " ".join(str(part) for part in description)

    card = {
        "name": name,
        "pipeline": pipeline,
        "downloads": downloads,
        "likes": likes,
        "url": url,
        "source_label": "Hugging Face",
    }
    if description:
        card["description"] = str(description)

    return card


class SearchManager(QObject):
    """Handles search operations and state"""

    results_ready = pyqtSignal(list, int, bool)  # Emits results, total count, has_more
    error_occurred = pyqtSignal(str)
    search_started = pyqtSignal()
    search_finished = pyqtSignal()

    def __init__(
        self, settings: PluginSettings | None = None, auth_token: str | None = None
    ):
        super().__init__()
        self._settings = settings or PluginSettings()
        self._auth_token = auth_token
        self._current_worker = None
        self._current_thread = None
        self.page = 1
        self.per_page = 15  # Fixed page size
        self.total_count = 0
        self.search_in_progress = False

    def set_auth_token(self, token: str | None):
        """Update the authentication token."""
        self._auth_token = token

    def search(self, query, page=None):
        self.cleanup_current_search()
        if page:
            self.page = page

        thread = QThread()

        # Use instance token if available, otherwise try to get from settings
        auth_token = self._auth_token
        if not auth_token and self._settings:
            token_getter = getattr(self._settings, "huggingface_token", None)
            if callable(token_getter):
                auth_token = token_getter() or ""

        worker = HuggingFaceSearchWorker(
            query,
            self.page,
            self.per_page,
            auth_token=auth_token or "",
        )

        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._handle_results)
        worker.error.connect(self._handle_error)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._cleanup)

        self._current_thread = thread
        self._current_worker = worker

        self.search_in_progress = True
        self.search_started.emit()
        thread.start()

    def _handle_results(self, results, total_count, has_more):
        self.total_count = total_count
        self.search_in_progress = False
        self.results_ready.emit(results, total_count, has_more)
        self.search_finished.emit()

    def _handle_error(self, error):
        self.search_in_progress = False
        self.error_occurred.emit(error)
        self.search_finished.emit()

    def get_total_pages(self):
        """Get total number of pages based on total results."""
        if self.total_count == 0:
            return 1
        return (self.total_count + self.per_page - 1) // self.per_page

    def set_per_page(self, per_page):
        """Update results per page setting."""
        if per_page != self.per_page:
            self.per_page = per_page
            self.page = 1  # Reset to first page when changing page size

    def _cleanup(self):
        if self._current_thread:
            self._current_thread.deleteLater()
            self._current_thread = None
        if self._current_worker:
            self._current_worker.deleteLater()
            self._current_worker = None

    def cleanup_current_search(self):
        if self._current_thread and self._current_thread.isRunning():
            self._current_thread.quit()
            self._current_thread.wait()
        self._cleanup()


class HuggingFaceSearchWorker(QObject):
    """Worker thread for HuggingFace API searches."""

    finished = pyqtSignal(list, int, bool)  # Emits (results, total_count, has_more)
    error = pyqtSignal(str)  # Emits error message string

    def __init__(self, query, page=1, per_page=10, auth_token=""):
        worker_logger.debug(
            f"Initializing search worker with query='{query}', page={page}"
        )
        super().__init__()
        self.query = query
        self.page = page
        self.per_page = per_page
        self.auth_token = auth_token
        self._is_running = False

    def run(self):
        if self._is_running:
            worker_logger.warning("Worker is already running")
            return

        self._is_running = True
        worker_logger.debug("Starting worker run() method")

        try:
            # Fetch enough items to cover all pages up to the requested one. Some HuggingFace API
            # configurations ignore the offset parameter with search queries, so we request the
            # combined window and slice locally. We still request one extra item to detect whether
            # additional pages are available.
            target_limit = self.per_page * self.page
            offset = 0
            response: HuggingFaceSearchResponse = search_huggingface_models(
                query=self.query,
                limit=target_limit,
                offset=offset,
                timeout=10,
                auth_token=self.auth_token or None,
            )

            if response.error:
                worker_logger.error("HuggingFace search error: %s", response.error)
                self.error.emit(response.error)
                return

            parsed_results = parse_hf_search_results(response.models)
            start_index = (self.page - 1) * self.per_page
            end_index = start_index + self.per_page
            page_slice = parsed_results[start_index:end_index]

            results = []
            for model in page_slice:
                likes = 0
                if isinstance(model.raw, dict):
                    likes = model.raw.get("likes", 0) or 0

                model_url = f"https://huggingface.co/{model.repo_id}"
                spec = None
                try:
                    spec = model.to_spec(require_weights=False)
                except Exception:
                    spec = None
                weight_file = spec.filename if spec else None
                has_hosted_inference = _supports_hosted_inference(model.raw)

                results.append(
                    {
                        "source": "hf",
                        "name": model.repo_id,
                        "model_id": model.repo_id,
                        "repo_id": model.repo_id,
                        "pipeline": model.pipeline_tag or "",
                        "downloads": model.downloads or 0,
                        "likes": likes,
                        "url": model_url,
                        "weight_filename": weight_file,
                        "model_spec": spec,
                        "hf_has_inference": has_hosted_inference,
                    }
                )

            worker_logger.debug(
                "Emitting %d results (total: %d)", len(results), response.total
            )
            self.finished.emit(results, response.total, response.has_more)
        except Exception as exc:  # pragma: no cover - defensive fallback
            worker_logger.error("Search failed: %s", exc)
            self.error.emit(str(exc))
        finally:
            worker_logger.debug("Worker run complete")
            self._is_running = False


class ModelResultList(QWidget):
    """Dedicated widget for managing model search results"""

    model_selected = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.current_expanded = None
        self.results = []
        self.setup_ui()

    def setup_ui(self):
        # Single scroll area with proper sizing
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.header_label = QLabel("Search Results")
        self.header_label.setObjectName("hfSearchResultsHeader")
        self.header_label.setStyleSheet(
            style.compose_styles(
                style.weight_rule("600"),
                style.color_rule("#2c3245"),
                style.font_rule(style.HEADING_FONT_PX),
                "padding: 4px 4px 0 12px;",
            )
        )
        layout.addWidget(self.header_label, alignment=Qt.AlignLeft)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setSpacing(10)
        self.content_layout.setContentsMargins(12, 12, 12, 12)
        self.tail_spacer = QSpacerItem(0, 0, QSizePolicy.Minimum, QSizePolicy.Expanding)
        self.content_layout.addItem(self.tail_spacer)

        self.scroll.setWidget(self.content)
        layout.addWidget(self.scroll)

    def _handle_click(self, widget):
        """Handle a click on a search result."""
        if not isinstance(widget, SearchResultWidget):
            return

        # Toggle clicked widget
        widget.toggle_expansion()

        # Collapse previous expanded widget if different
        if self.current_expanded and self.current_expanded != widget:
            self.current_expanded.collapse()

        # Update current expanded widget
        self.current_expanded = widget if widget.is_expanded else None

    def clear(self):
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.content_layout.addItem(self.tail_spacer)
        self.results = []
        self.current_expanded = None

    def add_result_widget(self, widget):
        if not isinstance(widget, SearchResultWidget):
            return

        insert_index = max(self.content_layout.count() - 1, 0)
        self.content_layout.insertWidget(insert_index, widget)
