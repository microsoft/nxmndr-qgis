# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tabbed widget for choosing a model source (previous, local, HuggingFace, Azure)."""

from __future__ import annotations

from typing import Callable, Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QTabWidget, QVBoxLayout, QWidget

from .. import style
from ..model_registry import ModelRegistry
from ..plugin_settings import PluginSettings
from .huggingface import HuggingFaceWidget
from .local_widget import LocalFileWidget
from .previous_models_widget import PreviousModelsWidget


class ModelSourceSelector(QWidget):
    """Top-level selector that exposes local, HuggingFace, and previous-model tabs.

    Emits ``model_selected(dict)`` when the user picks a model from any tab.
    """

    model_selected = pyqtSignal(dict)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        debug_mode: bool = False,
        settings: PluginSettings | None = None,
        azure_token_provider: Optional[Callable[[], Optional[str]]] = None,
        open_settings_callback: Optional[Callable[[], None]] = None,
        model_registry: ModelRegistry | None = None,
    ):
        super().__init__(parent)
        style.apply_plugin_styles(self)
        self._settings = settings or PluginSettings()
        self._debug_mode = debug_mode
        self._registry = model_registry

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tabs = QTabWidget()
        layout.addWidget(self._tabs)

        # -- Previous models tab --
        if self._registry is not None:
            self._previous = PreviousModelsWidget(self._registry, parent=self)
            self._previous.model_selected.connect(self.model_selected)
            self._tabs.addTab(self._previous, "Previous")
        else:
            self._previous = None

        # -- Local file tab --
        self._local = LocalFileWidget(parent=self)
        self._local.model_selected.connect(self.model_selected)
        self._tabs.addTab(self._local, "Local")

        # -- HuggingFace tab --
        self._hf = HuggingFaceWidget(parent=self)
        self._hf.model_selected.connect(self.model_selected)
        self._tabs.addTab(self._hf, "HuggingFace")

        # -- Azure AI Foundry tab (optional) --
        self._azure = None
        try:
            from .azure import AzureAIFoundryWidget

            self._azure = AzureAIFoundryWidget(
                parent=self,
                token_provider=azure_token_provider,
                open_settings_callback=open_settings_callback,
            )
            self._azure.model_selected.connect(self.model_selected)
            self._tabs.addTab(self._azure, "Azure")
        except Exception:
            pass  # Azure tab is optional

    # -- Public API used by WorkflowManagerWidget --

    def refresh_registry(self) -> None:
        if self._previous is not None:
            self._previous.refresh_entries()

    def refresh_from_settings(self) -> None:
        if self._previous is not None:
            self._previous.refresh_entries()


__all__ = ["ModelSourceSelector"]
