# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import time
import webbrowser
from dataclasses import dataclass
from html import escape
from typing import Optional

import requests
from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal, Qt
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel, QMessageBox, QVBoxLayout

from ... import style

AZURE_CLI_CLIENT_ID = "04b07795-8ddb-461a-bbee-02f9e1bf7b46"
AZURE_DEVICE_CODE_URL = (
    "https://login.microsoftonline.com/common/oauth2/v2.0/devicecode"
)
AZURE_TOKEN_URL = "https://login.microsoftonline.com/common/oauth2/v2.0/token"
AZURE_SCOPE = "https://management.azure.com//.default offline_access openid profile"


@dataclass
class DeviceCodeInfo:
    message: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int
    device_code: str


class AzureDeviceCodeWorker(QObject):
    device_code_ready = pyqtSignal(object)
    login_succeeded = pyqtSignal(object)
    login_failed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def start_login(self) -> None:
        try:
            payload = {
                "client_id": AZURE_CLI_CLIENT_ID,
                "scope": AZURE_SCOPE,
            }
            response = requests.post(AZURE_DEVICE_CODE_URL, data=payload, timeout=10)
            response.raise_for_status()
            data = response.json()

            info = DeviceCodeInfo(
                message=data.get("message", ""),
                user_code=data.get("user_code", ""),
                verification_uri=data.get("verification_url")
                or data.get("verification_uri")
                or "https://microsoft.com/devicelogin",
                expires_in=int(data.get("expires_in", 900)),
                interval=int(data.get("interval", 5)),
                device_code=data.get("device_code", ""),
            )

            if not info.device_code:
                raise RuntimeError("Azure login did not return a device code.")

            self.device_code_ready.emit(info)

            expires_at = time.time() + info.expires_in
            interval = max(info.interval, 1)

            while not self._cancelled and time.time() < expires_at:
                time.sleep(interval)
                token_payload = {
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "client_id": AZURE_CLI_CLIENT_ID,
                    "device_code": info.device_code,
                    "scope": AZURE_SCOPE,
                }
                token_response = requests.post(
                    AZURE_TOKEN_URL, data=token_payload, timeout=10
                )

                if token_response.status_code == 200:
                    token_data = token_response.json()
                    self.login_succeeded.emit(token_data)
                    return

                error_data = {}
                try:
                    error_data = token_response.json()
                except ValueError:
                    pass

                error_code = (
                    error_data.get("error") if isinstance(error_data, dict) else None
                )

                if error_code in {"authorization_pending", "slow_down"}:
                    if error_code == "slow_down":
                        interval += 5
                    continue

                if error_code == "authorization_declined":
                    self.login_failed.emit("Login declined in browser.")
                    return

                if error_code == "expired_token":
                    self.login_failed.emit("Login timed out. Please try again.")
                    return

                description = (
                    error_data.get("error_description")
                    if isinstance(error_data, dict)
                    else token_response.text
                )
                raise RuntimeError(description or "Azure login failed.")

            if not self._cancelled:
                self.login_failed.emit("Login timed out. Please try again.")
        except Exception as exc:  # pragma: no cover - network operations
            if not self._cancelled:
                self.login_failed.emit(str(exc))


class AzureLoginDialog(QDialog):
    token_received = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        style.apply_plugin_styles(self)
        self.setWindowTitle("Azure Login")
        self.setModal(True)
        self.resize(460, 240)

        self._worker: Optional[AzureDeviceCodeWorker] = None
        self._thread: Optional[QThread] = None
        self._verification_uri: Optional[str] = None
        self._active = False

        layout = QVBoxLayout(self)

        self.instructions_label = QLabel(
            "Sign in with your Azure account using the device-code flow (similar to <code>az login</code>)."
        )
        self.instructions_label.setTextFormat(Qt.RichText)
        self.instructions_label.setWordWrap(True)
        layout.addWidget(self.instructions_label)

        self.code_label = QLabel(
            "Fetching device code…<br/><br/>A browser window will open automatically."
        )
        self.code_label.setWordWrap(True)
        self.code_label.setTextFormat(Qt.RichText)
        self.code_label.setOpenExternalLinks(True)
        self.code_label.setTextInteractionFlags(Qt.TextBrowserInteraction)
        layout.addWidget(self.code_label)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard
        )
        layout.addWidget(self.status_label)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Close)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)
        QTimer.singleShot(0, self._start_flow)

    def _start_flow(self) -> None:
        if self._active:
            return

        self.status_label.setText("Requesting device code...")
        self._verification_uri = None

        self._worker = AzureDeviceCodeWorker()
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.start_login)
        self._worker.device_code_ready.connect(self._handle_device_code)
        self._worker.login_succeeded.connect(self._handle_success)
        self._worker.login_failed.connect(self._handle_failure)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()
        self._active = True

    def _handle_device_code(self, info: DeviceCodeInfo) -> None:
        self._verification_uri = info.verification_uri
        safe_code = escape(info.user_code) if info.user_code else ""
        display_code = safe_code or info.user_code
        link_html = (
            f'<a href="{info.verification_uri}">{info.verification_uri}</a>'
            if info.verification_uri
            else "https://microsoft.com/devicelogin"
        )
        message_raw = info.message or (
            "To sign in, open {uri} and enter the code.".format(
                uri=info.verification_uri or "https://microsoft.com/devicelogin"
            )
        )
        message_has_uri = bool(
            info.verification_uri and info.verification_uri in message_raw
        )
        if message_has_uri:
            message = message_raw.replace(info.verification_uri, link_html)
        else:
            message = message_raw
        if display_code:
            message = message.replace(info.user_code, f"<code>{display_code}</code>")
        if not message_has_uri and info.verification_uri:
            message = (
                f"{message_raw}<br/><br/>"
                f"Open {link_html} and enter code <code>{display_code}</code>."
            )
        code_markup = (
            f'<div style="margin-top:12px;text-align:center;">'
            f'<span style="font-family:monospace;font-size:{style.SECTION_TITLE_FONT_PX}px;font-weight:bold;">{display_code}</span>'
            "</div>"
        )
        self.code_label.setText(f"{message}{code_markup}")
        self._open_browser()
        self.status_label.setText("Waiting for browser sign-in...")

    def _handle_success(self, token_data: dict) -> None:
        self._cleanup_thread()
        access_token = token_data.get("access_token")
        if not access_token:
            self.status_label.setText(
                "Azure login completed but no access token was returned."
            )
            return

        payload = dict(token_data)
        payload["obtained_at"] = time.time()

        self.status_label.setText(
            "Azure login succeeded. Credentials saved for future sessions."
        )
        self.token_received.emit(payload)
        self._active = False
        QMessageBox.information(self, "Azure Login", "You are now signed in to Azure.")
        self.accept()

    def _handle_failure(self, error: str) -> None:
        self._cleanup_thread()
        self.status_label.setText(f"Azure login failed: {error}")
        self._active = False

    def _open_browser(self) -> None:
        if self._verification_uri:
            webbrowser.open_new_tab(self._verification_uri)

    def reject(self) -> None:
        self._cleanup_thread()
        super().reject()

    def _cleanup_thread(self) -> None:
        if self._worker:
            self._worker.cancel()
            self._worker = None
        if self._thread and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()
        self._thread = None
        self._active = False
