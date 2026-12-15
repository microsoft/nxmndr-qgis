# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Dialog that takes an OpenAI API key for the Authentication tab's "Log in to OpenAI".

Plain Qt: it is imported while QGIS loads the plugin. It makes no network call; the
caller stores the key (PluginSettings.set_openai_api_key).
"""

from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)


class OpenAILoginDialog(QDialog):
    """Dialog for entering an OpenAI API key."""

    token_received = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OpenAI Login")
        self.setModal(True)
        self.resize(500, 200)

        layout = QVBoxLayout(self)

        heading = QLabel("<b>OpenAI API key</b>")
        layout.addWidget(heading)

        instructions = QLabel(
            "Paste an API key from the OpenAI platform "
            '(<a href="https://platform.openai.com/api-keys">platform.openai.com/api-keys</a>).'
        )
        instructions.setWordWrap(True)
        instructions.setOpenExternalLinks(True)
        layout.addWidget(instructions)

        self.key_edit = QLineEdit(self)
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("sk-...")
        layout.addWidget(self.key_edit)

        layout.addStretch()

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

        self.key_edit.textChanged.connect(self._update_ok_state)
        self._update_ok_state()

    def _ok_button(self):
        return self.button_box.button(QDialogButtonBox.StandardButton.Ok)

    def _update_ok_state(self, *_args):
        self._ok_button().setEnabled(bool(self.key_edit.text().strip()))

    def accept(self):
        key = self.key_edit.text().strip()
        if not key:
            return
        self.token_received.emit(key)
        super().accept()
