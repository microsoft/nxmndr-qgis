# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import webbrowser
import secrets
import threading
import hashlib
import base64
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from qgis.PyQt.QtCore import pyqtSignal, QTimer
from qgis.PyQt.QtWidgets import (
    QDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

HF_CLIENT_ID = "99029db9-6043-4da0-b673-68943378fb90"
HF_SCOPE = "read-repos"
HF_CALLBACK_PORT = 7860
HF_REDIRECT_URI = f"http://localhost:{HF_CALLBACK_PORT}/callback"
HF_TOKEN_TIMEOUT_SECONDS = 30


class OAuthCallbackHandler(BaseHTTPRequestHandler):
    """HTTP handler for OAuth callback."""

    callback_data = {}

    def do_GET(self):
        """Handle GET request from OAuth redirect."""
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        # Extract code or error
        if "code" in params:
            OAuthCallbackHandler.callback_data["code"] = params["code"][0]
            message = "Authorization successful! You can close this window and return to QGIS."
            status = 200
        elif "error" in params:
            OAuthCallbackHandler.callback_data["error"] = params.get(
                "error_description", ["Unknown error"]
            )[0]
            message = (
                f"Authorization failed: {OAuthCallbackHandler.callback_data['error']}"
            )
            status = 400
        else:
            OAuthCallbackHandler.callback_data["error"] = (
                "No authorization code received"
            )
            message = "Authorization failed: Invalid response"
            status = 400

        # Send response
        self.send_response(status)
        self.send_header("Content-type", "text/html")
        self.end_headers()
        html = f"""
        <html>
        <head><title>HuggingFace OAuth</title></head>
        <body>
            <h2>{message}</h2>
            <p>You can close this window now.</p>
        </body>
        </html>
        """
        self.wfile.write(html.encode())

    def log_message(self, format, *args):
        """Suppress HTTP server logging."""
        pass


class HuggingFaceLoginDialog(QDialog):
    """Dialog for HuggingFace OAuth login."""

    token_received = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Hugging Face Login")
        self.setModal(True)
        self.resize(500, 350)

        self.oauth_server = None
        self.oauth_thread = None
        self.state = None
        self.code_verifier = None
        self.code_challenge = None

        layout = QVBoxLayout(self)

        # OAuth section
        oauth_label = QLabel("<b>HuggingFace OAuth Login</b>")
        layout.addWidget(oauth_label)

        oauth_instructions = QLabel(
            "Click below to authorize QGIS to access your HuggingFace account. "
            "This will open your browser for secure authentication."
        )
        oauth_instructions.setWordWrap(True)
        layout.addWidget(oauth_instructions)

        self.oauth_button = QPushButton("Login with HuggingFace OAuth", self)
        self.oauth_button.clicked.connect(self._start_oauth_flow)
        layout.addWidget(self.oauth_button)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        layout.addStretch()

        # Timer to check OAuth callback
        self.check_timer = QTimer(self)
        self.check_timer.timeout.connect(self._check_oauth_callback)

    def _start_oauth_flow(self):
        """Start OAuth authorization flow with PKCE."""
        try:
            # Generate state for CSRF protection
            self.state = secrets.token_urlsafe(32)

            # Generate PKCE code verifier and challenge
            self.code_verifier = secrets.token_urlsafe(64)
            code_verifier_bytes = self.code_verifier.encode("ascii")
            code_challenge_bytes = hashlib.sha256(code_verifier_bytes).digest()
            self.code_challenge = (
                base64.urlsafe_b64encode(code_challenge_bytes)
                .decode("ascii")
                .rstrip("=")
            )

            # Start local HTTP server for callback
            OAuthCallbackHandler.callback_data = {}
            self.oauth_server = HTTPServer(("localhost", HF_CALLBACK_PORT), OAuthCallbackHandler)

            def run_server():
                self.oauth_server.handle_request()  # Handle one request then stop

            self.oauth_thread = threading.Thread(target=run_server, daemon=True)
            self.oauth_thread.start()

            # Build OAuth URL with PKCE parameters
            oauth_url = (
                f"https://huggingface.co/oauth/authorize?"
                f"client_id={HF_CLIENT_ID}&"
                f"redirect_uri={HF_REDIRECT_URI}&"
                f"scope={HF_SCOPE}&"
                f"state={self.state}&"
                f"response_type=code&"
                f"code_challenge={self.code_challenge}&"
                f"code_challenge_method=S256"
            )

            # Open browser
            self.status_label.setText("Opening browser for authorization...")
            self.oauth_button.setEnabled(False)
            webbrowser.open_new_tab(oauth_url)

            # Start checking for callback
            self.check_timer.start(500)  # Check every 500ms

        except Exception as e:
            QMessageBox.critical(
                self, "OAuth Error", f"Failed to start OAuth flow: {str(e)}"
            )
            self.oauth_button.setEnabled(True)

    def _check_oauth_callback(self):
        """Check if OAuth callback has been received."""
        if not OAuthCallbackHandler.callback_data:
            return

        self.check_timer.stop()

        if "code" in OAuthCallbackHandler.callback_data:
            code = OAuthCallbackHandler.callback_data["code"]
            self.status_label.setText(
                "Authorization successful! Exchanging code for token..."
            )

            # Exchange code for token
            self._exchange_code_for_token(code)
        elif "error" in OAuthCallbackHandler.callback_data:
            error = OAuthCallbackHandler.callback_data["error"]
            self.status_label.setText(f"Authorization failed: {error}")
            QMessageBox.warning(self, "Authorization Failed", error)
            self.oauth_button.setEnabled(True)

    def _exchange_code_for_token(self, code):
        """Exchange authorization code for access token using PKCE."""
        import requests

        try:
            # Exchange code for token using PKCE code_verifier (no client_secret needed)
            response = requests.post(
                "https://huggingface.co/oauth/token",
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": HF_REDIRECT_URI,
                    "client_id": HF_CLIENT_ID,
                    "code_verifier": self.code_verifier,  # PKCE verifier instead of client_secret
                },
                timeout=HF_TOKEN_TIMEOUT_SECONDS,
            )

            if response.status_code == 200:
                data = response.json()
                token = data.get("access_token")
                if token:
                    self.status_label.setText("Token received successfully!")
                    self.token_received.emit(token)
                    self.accept()
                else:
                    raise ValueError("No access token in response")
            else:
                raise ValueError(
                    f"Token exchange failed: {response.status_code} - {response.text}"
                )

        except Exception as e:
            self.status_label.setText(f"Token exchange failed: {str(e)}")
            QMessageBox.critical(
                self,
                "Token Exchange Failed",
                f"Could not exchange authorization code for token:\n{str(e)}",
            )
            self.oauth_button.setEnabled(True)

    def closeEvent(self, event):
        """Clean up resources on close."""
        self.check_timer.stop()
        if self.oauth_server:
            try:
                self.oauth_server.shutdown()
            except Exception:
                pass
        super().closeEvent(event)
