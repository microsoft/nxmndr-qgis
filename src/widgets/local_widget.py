# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os

from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import style
from ..contracts import ContractError
from ..model_selection import normalize_selection, offered_model_classes, unserved_reason
from ..qgis_logging import get_qgis_logger
from .model_class_selector import ModelClassSelector

local_widget_logger = get_qgis_logger("nxmndr.LocalFileWidget")

# The local files the inference server loads: ONNX without a model class, and .pt or
# .pth checkpoints with one (Ultralytics YOLO, or a torchvision or torchgeo class whose
# state dict the file holds; model_selection.unserved_reason). The server reads both
# extensions with torch.load.
MODEL_FILE_FILTER = "Model files (*.onnx *.pt *.pth)"


class LocalFileWidget(QWidget):
    """Widget for selecting a local model file."""

    model_selected = pyqtSignal(dict)

    def __init__(self, parent=None, worker_capabilities=None):
        super().__init__(parent)
        local_widget_logger.debug("Initializing LocalFileWidget")
        style.apply_plugin_styles(self)
        # Callable returning the ready local worker's Capabilities, or None (ui.py).
        self._worker_capabilities = worker_capabilities
        self.model_class_selector = None
        self.setup_ui()
        self.refresh_model_classes()
        local_widget_logger.debug("LocalFileWidget initialization complete")

    def setup_ui(self):
        local_widget_logger.debug("Setting up LocalFileWidget UI")
        layout = QVBoxLayout()
        self.setLayout(layout)

        # Model class selector (before file path)
        self.model_class_selector = ModelClassSelector(self)
        layout.addWidget(self.model_class_selector)

        # File selection
        file_layout = QHBoxLayout()
        self.file_path = QLineEdit()
        self.file_path.setReadOnly(True)
        self.file_path.setPlaceholderText("Select a model file...")
        self.browse_button = QPushButton("Browse...")
        self.browse_button.clicked.connect(self.on_browse_clicked)
        self.browse_button.setStyleSheet(style.button_style())
        file_layout.addWidget(self.file_path)
        file_layout.addWidget(self.browse_button)

        # Select button
        self.select_button = QPushButton("Select Model")
        self.select_button.clicked.connect(self._on_select)
        self.select_button.setEnabled(False)
        self.select_button.setStyleSheet(style.button_style())

        # Add components to main layout
        layout.addLayout(file_layout)
        layout.addWidget(self.select_button)
        layout.addStretch()

    def refresh_model_classes(self):
        """Offer the model classes of the ready local worker, or the proven list without one."""
        capabilities = None
        if callable(self._worker_capabilities):
            try:
                capabilities = self._worker_capabilities()
            except Exception as exc:  # the list falls back; selection still works
                local_widget_logger.warning("Could not read the local worker's capabilities: %s", exc)
        self.model_class_selector.set_offered_classes(offered_model_classes(capabilities))

    def on_tab_activated(self):
        self.refresh_model_classes()

    def _browse_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Model File",
            "",
            MODEL_FILE_FILTER,
        )
        if file_path:
            self.file_path.setText(file_path)
            self.select_button.setEnabled(True)

    def on_browse_clicked(self):
        local_widget_logger.debug("Browse button clicked - direct handler")
        self._browse_file()

    def _on_select(self):
        file_path = self.file_path.text()
        classes = self.model_class_selector
        if file_path and os.path.exists(file_path):
            reason = classes.class_error()
            if not reason:
                classes.commit()
                payload = {"source": "local", "path": file_path, "model_class": classes.get_selected_class()}
                payload.update(classes.constructor_arguments())
                try:
                    reason = unserved_reason(normalize_selection(payload), catalog_classes=classes.offered_classes())
                except ContractError as exc:
                    reason = str(exc)
            if reason:
                QMessageBox.warning(self, "Model cannot run", reason)
                return
            self.model_selected.emit(payload)
