# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""UI widget presenting previously used models grouped by provider."""

from __future__ import annotations

import datetime
from typing import Dict, List

from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

from .. import style
from ..contracts import ContractError
from ..model_registry import ModelRegistry
from ..model_selection import normalize_selection, shown_task_label, unserved_reason
from ..qgis_logging import get_qgis_logger
from .search_result import SearchResultWidget

registry_logger = get_qgis_logger("nxmndr.PreviousModelsWidget")


class RegistryResultList(QWidget):
    """Container mirroring search results styling for registry entries."""

    model_selected = pyqtSignal(dict)  # Emits registry entry payload
    remove_requested = pyqtSignal(dict)  # Emits registry entry payload

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.header_label = QLabel("Saved Models")
        self.header_label.setObjectName("registryResultsHeader")
        self.header_label.setStyleSheet(
            style.compose_styles(
                style.weight_rule("600"),
                style.color_rule("#2c3245"),
                style.font_rule(style.HEADING_FONT_PX),
                "padding: 4px 4px 0 12px;",
            )
        )
        layout.addWidget(self.header_label, alignment=Qt.AlignmentFlag.AlignLeft)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)  # Remove frame for cleaner look

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setSpacing(10)
        self.content_layout.setContentsMargins(12, 12, 12, 12)
        self.tail_spacer = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.content_layout.addItem(self.tail_spacer)

        self.scroll.setWidget(self.content)
        layout.addWidget(self.scroll)

        self._current_expanded = None

    def clear(self) -> None:
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.content_layout.addItem(self.tail_spacer)
        self._current_expanded = None

    def populate(self, entries: List[Dict[str, object]]) -> None:
        self.clear()
        for entry in entries:
            display_info = entry.get("display")
            if not isinstance(display_info, dict):
                continue
            widget = SearchResultWidget(
                display_info,
                allow_remove=True,
                remove_label="Remove",
            )
            widget.clicked.connect(lambda w=widget: self._handle_click(w))
            widget.model_selected.connect(
                lambda _info, payload=entry: self.model_selected.emit(payload)
            )
            widget.remove_requested.connect(
                lambda _info, payload=entry: self.remove_requested.emit(payload)
            )
            insert_index = max(self.content_layout.count() - 1, 0)
            self.content_layout.insertWidget(insert_index, widget)

    def _handle_click(self, widget: QWidget) -> None:
        if not isinstance(widget, SearchResultWidget):
            return
        widget.toggle_expansion()
        if self._current_expanded and self._current_expanded != widget:
            self._current_expanded.collapse()
        self._current_expanded = widget if widget.is_expanded else None


class PreviousModelsWidget(QWidget):
    """Tab for browsing previously used models across providers."""

    model_selected = pyqtSignal(dict)
    registry_updated = pyqtSignal()

    def __init__(self, registry: ModelRegistry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        style.apply_plugin_styles(self)
        self._registry = registry
        self._providers: List[Dict[str, object]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 16, 0, 0)
        layout.setSpacing(12)

        selector_row = QHBoxLayout()
        selector_row.setContentsMargins(4, 6, 4, 0)
        selector_row.setSpacing(8)

        selector_label = QLabel("Provider:")
        selector_label.setStyleSheet(style.control_label_style())
        selector_row.addWidget(selector_label)

        self.provider_combo = QComboBox()
        self.provider_combo.setEditable(False)
        self.provider_combo.setStyleSheet(style.combo_box_style())
        self.provider_combo.setMinimumContentsLength(18)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        selector_row.addWidget(self.provider_combo, stretch=1)

        layout.addLayout(selector_row)

        self.empty_label = QLabel("No models have been saved yet.")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet(
            style.compose_styles(
                style.color_rule("#4d566f"),
                style.font_rule(style.BASE_FONT_PX),
                style.italic_rule(),
            )
        )
        layout.addWidget(self.empty_label)

        self.result_list = RegistryResultList()
        self.result_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.result_list.model_selected.connect(self._on_entry_selected)
        self.result_list.remove_requested.connect(self._on_entry_remove)
        layout.addWidget(self.result_list)

        self.refresh_entries()

    def refresh_entries(self) -> None:
        previous_provider = self.provider_combo.currentData()
        try:
            self._providers = self._registry.providers()
        except Exception as exc:
            registry_logger.warning("Failed to load model registry: %s", exc)
            self._providers = []

        merged: Dict[str, Dict[str, object]] = {}
        for provider in self._providers:
            provider_id = str(provider.get("id") or "").strip()
            if not provider_id:
                continue
            merged[provider_id] = dict(provider)

        try:
            for descriptor in self._registry.configured_remote_providers():
                provider_id = str(descriptor.get("id") or "").strip()
                if not provider_id or provider_id in merged:
                    continue
                record = dict(descriptor)
                record["id"] = provider_id
                record["label"] = record.get("label") or provider_id
                record["entries"] = None
                merged[provider_id] = record
        except Exception as exc:
            registry_logger.debug(
                "Unable to merge configured remote providers: %s", exc
            )

        self._providers = sorted(
            merged.values(), key=lambda item: str(item.get("label", "")).lower()
        )

        # Always expose the local provider even when no entries have been saved yet.
        local_present = any(
            provider.get("id") == "local" for provider in self._providers
        )
        if not local_present:
            self._providers.insert(
                0,
                {
                    "id": "local",
                    "label": "Local (this machine)",
                    "entries": None,
                    "is_remote": False,
                },
            )

        self.provider_combo.blockSignals(True)
        self.provider_combo.clear()
        for provider in self._providers:
            self.provider_combo.addItem(provider["label"], provider["id"])
        self.provider_combo.blockSignals(False)

        if not self._providers:
            self.provider_combo.setEnabled(False)
            self.result_list.hide()
            self.empty_label.show()
            return

        self.provider_combo.setEnabled(True)
        target_index = 0
        if previous_provider:
            for idx, provider in enumerate(self._providers):
                if provider["id"] == previous_provider:
                    target_index = idx
                    break
        self.provider_combo.setCurrentIndex(target_index)
        self._load_provider(self._providers[target_index])

    def _on_provider_changed(self, index: int) -> None:
        if index < 0 or index >= len(self._providers):
            self.result_list.clear()
            self.result_list.hide()
            self.empty_label.show()
            return
        self._load_provider(self._providers[index])

    def _load_provider(self, descriptor: Dict[str, object]) -> None:
        provider_id = descriptor.get("id")
        registry_logger.debug(f"Loading provider: {provider_id}")
        if provider_id is None:
            self.result_list.clear()
            self.result_list.hide()
            self.empty_label.show()
            return

        entries_obj = descriptor.get("entries")
        if entries_obj is None:
            entries = self._registry.list_models(str(provider_id))
            descriptor["entries"] = entries
        else:
            entries = entries_obj
        prepared: List[Dict[str, object]] = []
        for entry in entries:
            if not self._is_served(entry):
                continue
            display = self._build_display_info(entry)
            if not display:
                continue
            prepared.append({"display": display, **entry})

        if not prepared:
            registry_logger.debug(f"No prepared entries for provider {provider_id}")
            self.result_list.clear()
            self.result_list.hide()
            self.empty_label.setText("No saved models for this provider yet.")
            self.empty_label.show()
            return

        registry_logger.info(
            f"Populating {len(prepared)} entries for provider {provider_id}"
        )
        self.empty_label.hide()
        self.result_list.show()
        self.result_list.populate(prepared)
        registry_logger.debug("Result list populated and shown")

    @staticmethod
    def _is_served(entry: Dict[str, object]) -> bool:
        """Whether the entry's selection runs on the rebuilt pipeline (model_selection.unserved_reason).

        Entries saved by earlier plugin versions can name paths the server refuses (a
        torchvision class, a whole pickled model); they stay in the registry but are not listed.
        """
        model = entry.get("model")
        if not isinstance(model, dict):
            return False
        try:
            selection = normalize_selection(model)
        except ContractError:
            return False
        reason = unserved_reason(selection)
        if reason:
            registry_logger.info("Saved model %s not listed: %s", selection.locator, reason)
        return not reason

    def _build_display_info(self, entry: Dict[str, object]) -> Dict[str, object] | None:
        model = entry.get("model")
        if not isinstance(model, dict):
            return None
        provider_label = str(
            entry.get("provider_label") or entry.get("provider_id") or ""
        )
        name = self._resolve_name(model)
        pipeline = self._resolve_pipeline(model, provider_label)
        stats = self._format_stats(entry)

        display = dict(model)
        display["name"] = name
        display["pipeline"] = pipeline
        if stats:
            display["stats_text"] = stats
        if "url" not in display:
            display["url"] = model.get("url")
        return display

    def _resolve_name(self, model: Dict[str, object]) -> str:
        for key in ("name", "model_id", "repo_id", "model_name", "endpoint_name"):
            value = model.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        path = model.get("path")
        if isinstance(path, str) and path.strip():
            return path.strip().split("/")[-1]
        endpoint = model.get("endpoint")
        if isinstance(endpoint, str) and endpoint.strip():
            return endpoint.strip()
        return "Model"

    def _resolve_pipeline(self, model: Dict[str, object], provider_label: str) -> str:
        for key in ("pipeline", "task_type", "task", "source"):
            value = model.get(key)
            if isinstance(value, str) and value.strip():
                return f"{shown_task_label(value)} - {provider_label}"
        return provider_label or "Previous selection"

    def _format_stats(self, entry: Dict[str, object]) -> str:
        timestamp = entry.get("last_used")
        provider_label = entry.get("provider_label")
        try:
            if timestamp:
                dt = datetime.datetime.fromtimestamp(float(timestamp))
                formatted = dt.strftime("Last used %Y-%m-%d %H:%M")
                if isinstance(provider_label, str) and provider_label.strip():
                    return f"{formatted} - {provider_label.strip()}"
                return formatted
        except Exception:
            pass
        if isinstance(provider_label, str) and provider_label.strip():
            return provider_label.strip()
        return ""

    def _on_entry_selected(self, entry: Dict[str, object]) -> None:
        model = entry.get("model")
        if not isinstance(model, dict):
            return
        payload = dict(model)
        preferred = payload.get("preferred_provider_id") or entry.get("provider_id")
        if preferred:
            payload["preferred_provider_id"] = preferred
        self.model_selected.emit(payload)

    def _on_entry_remove(self, entry: Dict[str, object]) -> None:
        provider_id = entry.get("provider_id")
        key = entry.get("key")
        if provider_id is None or key is None:
            return
        removed = self._registry.remove_model(str(provider_id), str(key))
        if removed:
            self.registry_updated.emit()
            self.refresh_entries()
