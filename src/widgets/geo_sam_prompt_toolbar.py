# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from qgis.PyQt.QtWidgets import QGroupBox, QHBoxLayout, QComboBox, QLabel


class GeoSamPromptToolbar(QGroupBox):
    def __init__(self, parent=None):
        super().__init__("Geo-SAM Prompt Toolbar", parent)
        toolbar_layout = QHBoxLayout()
        self.text_prompt = QComboBox()
        self.text_prompt.setEditable(True)
        self.text_prompt.setInsertPolicy(QComboBox.InsertPolicy.InsertAtTop)
        self.text_prompt.setMinimumWidth(180)
        self.text_prompt.setToolTip(
            "Text prompt for SAM-style segmentation (e.g. 'field', 'road', 'tree')"
        )
        self.text_prompt.addItem("")
        self.text_prompt.addItem("field")
        self.text_prompt.addItem("road")
        self.text_prompt.addItem("tree")
        toolbar_layout.addWidget(QLabel("Text Prompt:"))
        toolbar_layout.addWidget(self.text_prompt)
        self.setLayout(toolbar_layout)
        self.setVisible(False)
