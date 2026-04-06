# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import torchvision
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QWidget, QSizePolicy

from .. import style


class ModelClassSelector(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        style.apply_plugin_styles(self)
        layout = QHBoxLayout(self)
        self.setLayout(layout)
        self.label = QLabel("Model class:")
        self.label.setStyleSheet(style.control_label_style())
        self.combo = QComboBox()
        self.combo.setStyleSheet(style.combo_box_style())
        self.combo.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Fixed)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(12)
        combo_view = self.combo.view()
        if combo_view is not None and combo_view.minimumWidth() < 220:
            combo_view.setMinimumWidth(220)
        self.combo.addItem("Select model class...")
        self.torchvision_models = [
            name
            for name in dir(torchvision.models)
            if callable(getattr(torchvision.models, name))
            and not name.startswith("_")
            and not name.lower().endswith("weights")
        ]
        self.torchvision_models.sort()
        for name in self.torchvision_models:
            self.combo.addItem(name)
        self.combo.addItem("Other (torch.load)")
        layout.addWidget(self.label)
        layout.addWidget(self.combo)

    def get_selected_class(self):
        idx = self.combo.currentIndex()
        if idx > 0:
            if idx == self.combo.count() - 1:
                return "other"
            else:
                return self.combo.currentText()
        return None

    def set_selected_class(self, class_name):
        idx = self.combo.findText(class_name)
        if idx >= 0:
            self.combo.setCurrentIndex(idx)
