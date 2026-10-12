# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tabbed model-source selector: Saved, Hugging Face and Local tabs.

One implementation merged from the upstream widget and the local baseline (plan
chunk 4). Every tab's selection goes once through
``model_selection.normalize_selection`` and leaves as exactly one
``model_selected(dict)`` emission: the allowlisted legacy fields that existing
consumers read, plus ``payload["model_selection"]``, a ``contracts.ModelSelection``
v1 dict. The payload is plain JSON and carries no credential.

Provenance:

| Behaviour | Source |
|---|---|
| Keyword-only options after ``parent`` | upstream ``83a4d914`` (``docs/rebuild/upstream/model_source_selector_83a4d914.py``) |
| ``model_selected(dict)``, ``refresh_registry()``, ``refresh_from_settings()`` | upstream and local |
| Saved tab when a registry exists | upstream; the local default registry makes it unconditional |
| Default registry from settings; settings passed to the Hugging Face tab; local and Hugging Face selections saved to the registry; tab activation and deactivation hooks; cleanup on close; tab order and labels | local baseline ``8ef099e`` |
| One normalization; hooks only for the tabs that change | chunk 4 |
| No Azure AI Foundry tab: the server cannot run its selections (no model format); the Local tab's model classes follow the ready worker's Capabilities | branch ``rebuild/ui-readiness`` (``docs/rebuild/UI_SURFACE.md``) |
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional

from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtWidgets import QTabWidget, QVBoxLayout, QWidget

from .. import style
from ..contracts import ContractError, ModelSelection
from ..model_registry import ModelRegistry
from ..model_selection import normalize_selection, selection_payload
from ..plugin_settings import PluginSettings
from ..provider_registry import get_provider_registry_or_default
from ..qgis_logging import get_qgis_logger
from .huggingface import HuggingFaceWidget
from .local_widget import LocalFileWidget
from .previous_models_widget import PreviousModelsWidget

logger = get_qgis_logger("nxmndr.ModelSourceSelector")

# Registry slot per saved source kind. Only local and Hugging Face selections are
# saved, and not those whose preferred provider is remote (the server keeps its own
# registry).
_REGISTRY_SLOTS = {
    "local": ("local", "Local (this machine)"),
    "huggingface": ("huggingface", "Hugging Face"),
}


class ModelSourceSelector(QWidget):
    """Tabbed selector aggregating every model source into one widget."""

    model_selected = pyqtSignal(dict)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        debug_mode: bool = False,
        settings: Optional[PluginSettings] = None,
        model_registry: Optional[ModelRegistry] = None,
        worker_capabilities: Optional[Callable[[], Optional[Mapping[str, str]]]] = None,
    ) -> None:
        super().__init__(parent)
        style.apply_plugin_styles(self)
        self.debug_mode = debug_mode
        self.settings = settings or PluginSettings()
        self._owns_registry = model_registry is None
        if model_registry is None:
            model_registry = ModelRegistry(
                self.settings,
                provider_registry=get_provider_registry_or_default(self.settings),
            )
        self.model_registry = model_registry

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self.previous_widget = PreviousModelsWidget(self.model_registry, self)
        self.previous_widget.model_selected.connect(self._on_source_selected)
        self.tabs.addTab(self.previous_widget, "Saved")

        self.hf_widget = HuggingFaceWidget(self, settings=self.settings)
        self.hf_widget.model_selected.connect(self._on_source_selected)
        self.tabs.addTab(self.hf_widget, "Hugging Face")

        self.local_widget = LocalFileWidget(self, worker_capabilities=worker_capabilities)
        self.local_widget.model_selected.connect(self._on_source_selected)
        self.tabs.addTab(self.local_widget, "Local")

        self._active_widget = self.tabs.currentWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)

    # -- selection handling -------------------------------------------------

    def _on_source_selected(self, model_info: Mapping[str, Any]) -> None:
        """Normalize a tab's selection once, save it where appropriate, emit it once."""
        if not isinstance(model_info, Mapping):
            logger.warning("Ignoring a non-dict model selection (%s)", type(model_info).__name__)
            return
        try:
            selection = normalize_selection(model_info)
        except ContractError as exc:
            logger.warning("Ignoring a selection that names no usable model: %s", exc)
            return
        payload = selection_payload(model_info, selection)
        logger.info("Model selected from source: %s", selection.source_kind)
        self._record_selection(selection, payload)
        self.model_selected.emit(payload)

    def _record_selection(self, selection: ModelSelection, payload: Dict[str, Any]) -> None:
        """Save local and Hugging Face selections to the registry. Best effort."""
        slot = _REGISTRY_SLOTS.get(selection.source_kind)
        if slot is None or selection.preferred_provider_id.startswith("remote-"):
            return
        try:
            changed = self.model_registry.record_selection(
                slot[0], slot[1], selection, display=payload
            )
        except Exception as exc:
            logger.warning("Could not save the selection to the model registry: %s", exc)
            return
        if changed:
            self.refresh_registry()

    # -- tab hooks and cleanup -----------------------------------------------

    @staticmethod
    def _call_child(widget: Optional[QWidget], name: str) -> None:
        hook = getattr(widget, name, None) if widget is not None else None
        if callable(hook):
            try:
                hook()
            except Exception as exc:
                logger.warning("%s.%s failed: %s", type(widget).__name__, name, exc, exc_info=True)

    def _on_tab_changed(self, index: int) -> None:
        """Tell the tab that lost focus and the tab that gained it (the Local tab's classes)."""
        current = self.tabs.widget(index)
        previous, self._active_widget = self._active_widget, current
        if previous is current:
            return
        self._call_child(previous, "on_tab_deactivated")
        self._call_child(current, "on_tab_activated")

    def cleanup(self) -> None:
        """Stop background work in the tabs (the search thread). Safe to repeat."""
        self._call_child(self.hf_widget, "cleanup")

    def closeEvent(self, event):  # noqa: N802 (Qt override)
        self.cleanup()
        super().closeEvent(event)

    # -- public refresh API (used by WorkflowManagerWidget) ------------------

    def refresh_registry(self) -> None:
        """Reload the Saved tab from the registry."""
        try:
            self.previous_widget.refresh_entries()
        except Exception as exc:
            logger.warning("Could not reload saved models: %s", exc, exc_info=True)

    def refresh_from_settings(self) -> None:
        """Re-sync every tab after plugin settings change."""
        if self._owns_registry:
            self.model_registry.update_provider_registry(
                get_provider_registry_or_default(self.settings)
            )
        self._call_child(self.hf_widget, "refresh_from_settings")
        self.refresh_registry()


__all__ = ["ModelSourceSelector"]
