# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import style
from ..qgis_logging import get_qgis_logger
from .model_class_selector import ModelClassSelector

local_widget_logger = get_qgis_logger("nxmndr.LocalFileWidget")


class LocalFileWidget(QWidget):
    """Widget for selecting a local model file."""

    model_selected = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        local_widget_logger.debug("Initializing LocalFileWidget")
        style.apply_plugin_styles(self)
        self.model_class_selector = None
        self.setup_ui()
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

    def _browse_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Model File",
            "",
            "Model Files (*.pth *.onnx *.safetensors *.bin);;All Files (*.*)",
        )
        if file_path:
            self.file_path.setText(file_path)
            self.select_button.setEnabled(True)

    def on_browse_clicked(self):
        local_widget_logger.debug("Browse button clicked - direct handler")
        self._browse_file()

    def _on_select(self):
        file_path = self.file_path.text()
        model_class = self.model_class_selector.get_selected_class()
        if file_path and os.path.exists(file_path):
            self.model_selected.emit(
                {"source": "local", "path": file_path, "model_class": model_class}
            )
