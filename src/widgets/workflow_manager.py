# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from typing import Callable, Mapping, Optional

from qgis.PyQt.QtWidgets import QVBoxLayout, QWidget

from .. import style
from ..plugin_settings import PluginSettings
from ..model_registry import ModelRegistry
from ..model_selection import prepare_model_info
from ..provider_registry import get_provider_registry_or_default
from .inference_widget import InferenceWidget
from .model_source_selector import ModelSourceSelector


class WorkflowManagerWidget(QWidget):
    def __init__(
        self,
        parent=None,
        iface=None,
        debug_mode: bool = False,
        settings: PluginSettings | None = None,
        worker_supervisor: Optional[Callable[[], object]] = None,
        worker_capabilities: Optional[Callable[[], Optional[Mapping[str, str]]]] = None,
    ):
        super().__init__(parent)
        style.apply_plugin_styles(self)
        self.iface = iface
        # Returns the local worker's supervisor, creating it on first use (ui.py).
        self.worker_supervisor = worker_supervisor
        # Returns the ready local worker's Capabilities, or None (ui.py).
        self.worker_capabilities = worker_capabilities
        self.settings = settings or PluginSettings()
        registry = get_provider_registry_or_default(self.settings)
        self.model_registry = ModelRegistry(self.settings, provider_registry=registry)
        self.layout = QVBoxLayout(self)
        self.setLayout(self.layout)

        self.model_selector = ModelSourceSelector(
            self,
            debug_mode=debug_mode,
            settings=self.settings,
            model_registry=self.model_registry,
            worker_capabilities=worker_capabilities,
        )
        self.inference_widget = None
        self.layout.addWidget(self.model_selector)

        self.model_selector.model_selected.connect(self.on_model_selected)

    def on_model_selected(self, model_info):
        # Hide selector, show inference widget
        self.model_selector.hide()
        preferred_provider = model_info.get("preferred_provider_id")
        prepared_info = prepare_model_info(model_info, settings=self.settings)
        if preferred_provider:
            providers = prepared_info.get("provider_options") or []
            if any(option.get("id") == preferred_provider for option in providers):
                prepared_info["default_provider"] = preferred_provider
        if self.inference_widget:
            self.inference_widget.cleanup()
            self.layout.removeWidget(self.inference_widget)
            self.inference_widget.deleteLater()
        self.inference_widget = InferenceWidget(
            prepared_info,
            self,
            iface=self.iface,
            settings=self.settings,
            model_registry=self.model_registry,
            worker_supervisor=self.worker_supervisor,
            worker_capabilities=self.worker_capabilities,
        )
        self.inference_widget.back_requested.connect(self._handle_inference_back)
        self.inference_widget.registry_updated.connect(self._handle_registry_updated)
        self.layout.addWidget(self.inference_widget)

    def _handle_inference_back(self):
        if self.inference_widget:
            self.inference_widget.cleanup()
            self.layout.removeWidget(self.inference_widget)
            self.inference_widget.deleteLater()
            self.inference_widget = None
        self.model_selector.refresh_registry()
        self.model_selector.show()

    def cleanup(self):
        """Clean up resources when widget is closed."""
        # Stops the selector's Hugging Face search and Azure fetch threads (chunk 4 request [2]).
        self.model_selector.cleanup()
        if self.inference_widget:
            self.inference_widget.cleanup()

    def closeEvent(self, event):  # noqa: N802 (Qt override)
        """Handle widget close event."""
        self.cleanup()
        super().closeEvent(event)

    def refresh_from_settings(self) -> None:
        registry = get_provider_registry_or_default(self.settings)
        self.model_registry.update_provider_registry(registry)
        self.model_selector.refresh_from_settings()
        if self.inference_widget:
            try:
                self.inference_widget.refresh_provider_options()
            except AttributeError:
                pass

    def _handle_registry_updated(self) -> None:
        self.model_selector.refresh_registry()
