# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Dialog for configuring shared NXMNDR plugin settings."""

import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Union

from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import style
from ..plugin_settings import (
    DEFAULT_AZURE_DIRECT_API_VERSION,
    DEFAULT_AZURE_SHIM_HOST,
    DEFAULT_GPT_IMAGE_DEPLOYMENT,
    PluginSettings,
    QUICK_LABELS_CONNECTION_DIRECT,
    QUICK_LABELS_CONNECTION_PROXY,
    sanitize_host,
)


class PluginSettingsDialog(QDialog):
    """Tabbed settings dialog covering model, quick label, and authentication options."""

    def __init__(
        self,
        parent=None,
        settings=None,
        on_login_huggingface=None,
        on_login_azure=None,
        initial_tab: Optional[Union[str, int]] = None,
    ):
        super().__init__(parent)
        style.apply_plugin_styles(self)
        self._settings = settings or PluginSettings()
        self._on_login_huggingface = on_login_huggingface
        self._on_login_azure = on_login_azure

        self.setWindowTitle("NXMNDR Settings")
        self.setModal(True)
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)

        self.tabs = QTabWidget(self)
        layout.addWidget(self.tabs)

        self._build_auth_tab()
        self._build_inference_tab()
        self._build_quick_labels_tab()
        self._build_library_tab()
        self._select_initial_tab(initial_tab)

        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    # ------------------------------------------------------------------
    # Tab construction helpers

    def _build_quick_labels_tab(self):
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setSpacing(12)

        description = QLabel(
            "Adjust the default behaviour for Quick Labels generation and how the "
            "plugin connects to Azure resources."
        )
        description.setWordWrap(True)
        description.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(description)

        # Connection mode radios
        self.connection_mode_group = QButtonGroup(tab)
        self.connection_mode_group.setExclusive(True)

        connection_widget = QWidget(tab)
        connection_layout = QHBoxLayout(connection_widget)
        connection_layout.setContentsMargins(0, 0, 0, 0)
        connection_layout.setSpacing(12)

        self.proxy_radio = QRadioButton("Use Azure proxy service", connection_widget)
        self.direct_radio = QRadioButton(
            "Use Azure deployment endpoint", connection_widget
        )

        self.connection_mode_group.addButton(self.proxy_radio)
        self.connection_mode_group.addButton(self.direct_radio)

        connection_layout.addWidget(self.proxy_radio)
        connection_layout.addWidget(self.direct_radio)
        connection_layout.addStretch(1)
        tab_layout.addWidget(connection_widget)

        # Endpoint-specific settings stack
        self.endpoint_stack = QStackedWidget(tab)

        proxy_page = QWidget(self.endpoint_stack)
        proxy_form = QFormLayout(proxy_page)
        proxy_form.setContentsMargins(0, 0, 0, 0)
        self.proxy_host_edit = QLineEdit(proxy_page)
        self.proxy_host_edit.setPlaceholderText(DEFAULT_AZURE_SHIM_HOST)
        self.proxy_host_edit.setText(self._settings.azure_shim_host())
        proxy_form.addRow("Proxy URL", self.proxy_host_edit)
        self.endpoint_stack.addWidget(proxy_page)

        direct_page = QWidget(self.endpoint_stack)
        direct_form = QFormLayout(direct_page)
        direct_form.setContentsMargins(0, 0, 0, 0)

        self.direct_endpoint_edit = QLineEdit(direct_page)
        self.direct_endpoint_edit.setPlaceholderText(
            "https://<resource>.openai.azure.com"
        )
        self.direct_endpoint_edit.setText(self._settings.azure_direct_endpoint())
        direct_form.addRow("Endpoint URL", self.direct_endpoint_edit)

        self.direct_api_version_edit = QLineEdit(direct_page)
        self.direct_api_version_edit.setPlaceholderText(
            DEFAULT_AZURE_DIRECT_API_VERSION
        )
        self.direct_api_version_edit.setText(self._settings.azure_direct_api_version())
        direct_form.addRow("API version", self.direct_api_version_edit)

        self.endpoint_stack.addWidget(direct_page)
        tab_layout.addWidget(self.endpoint_stack)

        # Default deployment shared by both modes
        deployment_form = QFormLayout()
        deployment_form.setContentsMargins(0, 0, 0, 0)
        self.default_deployment_edit = QLineEdit(tab)
        self.default_deployment_edit.setPlaceholderText(DEFAULT_GPT_IMAGE_DEPLOYMENT)
        self.default_deployment_edit.setText(self._settings.default_deployment())
        deployment_form.addRow("Default deployment", self.default_deployment_edit)
        tab_layout.addLayout(deployment_form)

        tab_layout.addStretch(1)

        # Initialise radio selection and stack visibility
        mode = self._settings.quick_labels_connection_mode()
        if mode == QUICK_LABELS_CONNECTION_DIRECT:
            self.direct_radio.setChecked(True)
        else:
            self.proxy_radio.setChecked(True)
        self._update_connection_mode_ui()

        self.proxy_radio.toggled.connect(self._update_connection_mode_ui)
        self.direct_radio.toggled.connect(self._update_connection_mode_ui)

        self.tabs.addTab(tab, "Quick Labels")

    def _update_connection_mode_ui(self):
        if not hasattr(self, "endpoint_stack"):
            return

        use_direct = getattr(self, "direct_radio", None)
        if isinstance(use_direct, QRadioButton) and use_direct.isChecked():
            self.endpoint_stack.setCurrentIndex(1)
        else:
            self.endpoint_stack.setCurrentIndex(0)

    def _build_auth_tab(self):
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)

        description = QLabel("Manage authentication flows for external services.")
        description.setWordWrap(True)
        tab_layout.addWidget(description)

        hf_group = QGroupBox("HuggingFace", tab)
        hf_group.setStyleSheet(f"QGroupBox::title {{ {style.section_title_style()} }}")
        hf_layout = QVBoxLayout(hf_group)

        self.hf_login_button = QPushButton("Log in to HuggingFace", hf_group)
        self.hf_login_button.clicked.connect(self._handle_hf_login)
        self.hf_login_button.setEnabled(callable(self._on_login_huggingface))
        self.hf_login_button.setStyleSheet(style.button_style())
        hf_layout.addWidget(self.hf_login_button)

        self.hf_status_label = QLabel(hf_group)
        self.hf_status_label.setStyleSheet(style.control_label_style())
        hf_layout.addWidget(self.hf_status_label)

        self.hf_logout_button = QPushButton("Log out of HuggingFace", hf_group)
        self.hf_logout_button.clicked.connect(self._handle_hf_logout)
        self.hf_logout_button.setStyleSheet(style.button_style())
        hf_layout.addWidget(self.hf_logout_button)

        tab_layout.addWidget(hf_group)

        azure_group = QGroupBox("Azure AI Foundry", tab)
        azure_group.setStyleSheet(
            f"QGroupBox::title {{ {style.section_title_style()} }}"
        )
        azure_layout = QVBoxLayout(azure_group)

        self.azure_enable_checkbox = QCheckBox(
            "Enable Azure AI Foundry integration", azure_group
        )
        self.azure_enable_checkbox.setStyleSheet(style.control_label_style())
        initial_azure_enabled = False
        getter_enabled = getattr(self._settings, "azure_widget_enabled", None)
        if callable(getter_enabled):
            try:
                initial_azure_enabled = bool(getter_enabled())
            except Exception:
                initial_azure_enabled = False
        self.azure_enable_checkbox.setChecked(initial_azure_enabled)
        self.azure_enable_checkbox.toggled.connect(self._refresh_auth_state)
        azure_layout.addWidget(self.azure_enable_checkbox)

        self.azure_login_button = QPushButton("Log in to Azure AI Foundry", azure_group)
        self.azure_login_button.clicked.connect(self._handle_azure_login)
        self.azure_login_button.setStyleSheet(style.button_style())
        azure_layout.addWidget(self.azure_login_button)

        self.azure_status_label = QLabel(azure_group)
        self.azure_status_label.setStyleSheet(style.control_label_style())
        azure_layout.addWidget(self.azure_status_label)

        self.azure_logout_button = QPushButton(
            "Log out of Azure AI Foundry", azure_group
        )
        self.azure_logout_button.clicked.connect(self._handle_azure_logout)
        self.azure_logout_button.setStyleSheet(style.button_style())
        azure_layout.addWidget(self.azure_logout_button)

        tab_layout.addWidget(azure_group)

        tab_layout.addStretch(1)
        self.tabs.addTab(tab, "Authentication")
        self._refresh_auth_state()

    def _build_library_tab(self):
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setSpacing(12)

        description = QLabel(
            "Configure the local nxmndr library path for development and install it"
            " into the active QGIS Python environment."
        )
        description.setWordWrap(True)
        description.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(description)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.nxmndr_path_edit = QLineEdit(tab)
        self.nxmndr_path_edit.setPlaceholderText("/path/to/nxmndr")
        current_path = ""
        try:
            current_path = self._settings.nxmndr_library_path()
        except AttributeError:
            current_path = ""
        self.nxmndr_path_edit.setText(current_path)
        form.addRow("Library path", self.nxmndr_path_edit)
        tab_layout.addLayout(form)

        self.install_library_button = QPushButton(
            "Install nxmndr library (editable)", tab
        )
        self.install_library_button.clicked.connect(self._handle_install_library)
        self.install_library_button.setStyleSheet(style.button_style())
        tab_layout.addWidget(self.install_library_button)

        tab_layout.addStretch(1)

        self.nxmndr_path_edit.textChanged.connect(
            lambda _: self._update_library_actions()
        )
        self._update_library_actions()

        self.tabs.addTab(tab, "Library")

    def _build_inference_tab(self):
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setSpacing(12)

        description = QLabel(
            "Configure remote inference providers. Leave empty to rely on the"
            " built-in local inference option."
        )
        description.setWordWrap(True)
        description.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(description)

        cache_form = QFormLayout()
        cache_form.setContentsMargins(0, 0, 0, 0)

        cache_row = QWidget(tab)
        cache_row_layout = QHBoxLayout(cache_row)
        cache_row_layout.setContentsMargins(0, 0, 0, 0)
        cache_row_layout.setSpacing(8)

        self.local_cache_dir_edit = QLineEdit(cache_row)
        self.local_cache_dir_edit.setPlaceholderText("~/.cache/nxmndr/models")
        self.local_cache_dir_edit.setText(self._settings.local_model_cache_dir())

        browse_cache_button = QPushButton("Browse", cache_row)
        browse_cache_button.setStyleSheet(style.button_style())
        browse_cache_button.clicked.connect(self._browse_local_cache_dir)

        cache_row_layout.addWidget(self.local_cache_dir_edit)
        cache_row_layout.addWidget(browse_cache_button)
        cache_form.addRow("Local cache directory", cache_row)
        tab_layout.addLayout(cache_form)

        self.remote_provider_rows = []

        providers_container = QWidget(tab)
        providers_layout = QVBoxLayout(providers_container)
        providers_layout.setContentsMargins(0, 0, 0, 0)
        providers_layout.setSpacing(8)
        self.remote_providers_layout = providers_layout

        existing_providers = self._settings.remote_inference_providers()
        if not existing_providers:
            existing_providers = [{"name": "", "url": ""}]

        for provider in existing_providers:
            self._add_remote_provider_row(
                provider.get("name", ""),
                provider.get("url", ""),
                provider.get("model_cache_dir", ""),
            )

        tab_layout.addWidget(providers_container)

        self.add_remote_provider_button = QPushButton("Add remote provider", tab)
        self.add_remote_provider_button.clicked.connect(
            lambda _=False: self._add_remote_provider_row("", "")
        )
        self.add_remote_provider_button.setStyleSheet(style.button_style())
        tab_layout.addWidget(self.add_remote_provider_button)
        tab_layout.addStretch(1)

        self.tabs.addTab(tab, "Inference Providers")

    # ------------------------------------------------------------------
    # Slot helpers

    def _select_initial_tab(self, initial_tab: Optional[Union[str, int]]) -> None:
        if initial_tab is None:
            return

        index: Optional[int]
        if isinstance(initial_tab, str):
            key = initial_tab.strip().lower()
            index = None
            for tab_index in range(self.tabs.count()):
                tab_title = self.tabs.tabText(tab_index).strip().lower()
                if tab_title.startswith(key):
                    index = tab_index
                    break
            if index is None:
                try:
                    index = int(initial_tab)
                except ValueError:
                    index = None
        else:
            try:
                index = int(initial_tab)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                index = None

        if index is not None and 0 <= index < self.tabs.count():
            self.tabs.setCurrentIndex(index)

    def _handle_hf_login(self):
        if not callable(self._on_login_huggingface):
            QMessageBox.warning(
                self,
                "Unavailable",
                "HuggingFace login is not currently configured.",
            )
            return

        try:
            if callable(self._on_login_huggingface):
                self._on_login_huggingface(parent=self)
        except Exception as exc:  # pragma: no cover - UI feedback only
            QMessageBox.warning(
                self, "Authentication Error", f"HuggingFace login failed: {exc}"
            )
        finally:
            self._refresh_auth_state()

    def _handle_azure_login(self):
        if (
            not getattr(self, "azure_enable_checkbox", None)
            or not self.azure_enable_checkbox.isChecked()
        ):
            QMessageBox.information(
                self,
                "Azure AI Foundry",
                "Enable Azure AI Foundry integration before signing in.",
            )
            return

        if not callable(self._on_login_azure):
            QMessageBox.warning(
                self,
                "Unavailable",
                "Azure AI Foundry login is not currently configured.",
            )
            return

        try:
            if callable(self._on_login_azure):
                self._on_login_azure(parent=self)
        except Exception as exc:  # pragma: no cover - UI feedback only
            QMessageBox.warning(
                self, "Authentication Error", f"Azure login failed: {exc}"
            )
        finally:
            self._refresh_auth_state()

    def _handle_hf_logout(self):
        self._settings.set_huggingface_token(None)
        QMessageBox.information(
            self,
            "HuggingFace",
            "HuggingFace access token removed.",
        )
        self._refresh_auth_state()

    def _handle_azure_logout(self):
        if hasattr(self._settings, "clear_azure_auth"):
            self._settings.clear_azure_auth()
        QMessageBox.information(
            self,
            "Azure AI Foundry",
            "Azure authentication data removed.",
        )
        self._refresh_auth_state()

    # ------------------------------------------------------------------
    # Dialog lifecycle

    def accept(self):
        mode = (
            QUICK_LABELS_CONNECTION_DIRECT
            if self.direct_radio.isChecked()
            else QUICK_LABELS_CONNECTION_PROXY
        )

        proxy_host_input = self.proxy_host_edit.text().strip()
        sanitized_proxy_host = sanitize_host(proxy_host_input)
        if mode == QUICK_LABELS_CONNECTION_PROXY and not sanitized_proxy_host:
            QMessageBox.warning(
                self,
                "Proxy URL required",
                "Please provide the Azure proxy service URL or switch to the "
                "direct deployment option.",
            )
            self.proxy_host_edit.setFocus()
            return
        if not sanitized_proxy_host:
            sanitized_proxy_host = sanitize_host(DEFAULT_AZURE_SHIM_HOST)

        direct_endpoint = sanitize_host(self.direct_endpoint_edit.text().strip())
        direct_api_version = (
            self.direct_api_version_edit.text().strip()
            or DEFAULT_AZURE_DIRECT_API_VERSION
        )

        if mode == QUICK_LABELS_CONNECTION_DIRECT:
            missing = []
            if not direct_endpoint:
                missing.append("endpoint URL")
            if not direct_api_version:
                missing.append("API version")
            if missing:
                QMessageBox.warning(
                    self,
                    "Azure endpoint details required",
                    "Direct deployment mode is selected, but the following details are "
                    f"missing: {', '.join(missing)}."
                    "\n\nPlease complete the fields or switch back to the proxy option.",
                )
                if not direct_endpoint:
                    self.direct_endpoint_edit.setFocus()
                else:
                    self.direct_api_version_edit.setFocus()
                return

        default_deployment = self.default_deployment_edit.text().strip()
        self._settings.set_azure_shim_host(sanitized_proxy_host)
        self._settings.set_azure_direct_endpoint(direct_endpoint)
        self._settings.set_azure_direct_api_version(direct_api_version)
        self._settings.set_quick_labels_connection_mode(mode)
        self._settings.set_default_deployment(default_deployment)
        if hasattr(self, "azure_enable_checkbox"):
            try:
                self._settings.set_azure_widget_enabled(
                    bool(self.azure_enable_checkbox.isChecked())
                )
            except Exception:
                pass
        library_path = (
            self.nxmndr_path_edit.text().strip()
            if hasattr(self, "nxmndr_path_edit")
            else ""
        )
        self._settings.set_nxmndr_library_path(library_path)

        remote_providers: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for idx, row in enumerate(getattr(self, "remote_provider_rows", []), start=1):
            name_input = row["name_edit"].text().strip()
            url_input = row["url_edit"].text().strip()

            if not name_input and not url_input:
                continue

            sanitized_url = sanitize_host(url_input)
            if url_input and not sanitized_url:
                QMessageBox.warning(
                    self,
                    "Invalid URL",
                    "The remote provider URL appears to be invalid. Please enter a"
                    " fully qualified URL (e.g. https://example.com).",
                )
                row["url_edit"].setFocus()
                return

            if name_input and not sanitized_url:
                QMessageBox.warning(
                    self,
                    "URL required",
                    "A provider name was supplied without a URL. Please complete the"
                    " URL or clear the row.",
                )
                row["url_edit"].setFocus()
                return

            if sanitized_url:
                if sanitized_url in seen_urls:
                    QMessageBox.warning(
                        self,
                        "Duplicate URL",
                        "Each remote provider must have a unique endpoint URL.",
                    )
                    row["url_edit"].setFocus()
                    return
                seen_urls.add(sanitized_url)
                cache_edit = row.get("cache_edit")
                cache_value = cache_edit.text().strip() if cache_edit else ""
                provider_record = {
                    "name": name_input or f"Remote Provider {idx}",
                    "url": sanitized_url,
                }
                if cache_value:
                    provider_record["model_cache_dir"] = cache_value
                remote_providers.append(provider_record)

        self._settings.set_remote_inference_providers(remote_providers)
        cache_dir = (
            self.local_cache_dir_edit.text().strip()
            if hasattr(self, "local_cache_dir_edit")
            else ""
        )
        self._settings.set_local_model_cache_dir(cache_dir)
        super().accept()

    def _add_remote_provider_row(
        self, name: str, url: str, cache_dir: str = ""
    ) -> None:
        row_widget = QWidget(self)
        row_layout = QVBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        name_edit = QLineEdit(row_widget)
        name_edit.setPlaceholderText("Friendly name")
        name_edit.setText(name)

        url_edit = QLineEdit(row_widget)
        url_edit.setPlaceholderText("https://inference.example.com")
        url_edit.setText(url)

        remove_button = QPushButton("Remove", row_widget)
        remove_button.clicked.connect(
            lambda _=False, widget=row_widget: self._remove_remote_provider_row(widget)
        )
        remove_button.setStyleSheet(style.button_style())

        header_row.addWidget(name_edit)
        header_row.addWidget(url_edit)
        header_row.addWidget(remove_button)

        cache_row = QHBoxLayout()
        cache_row.setContentsMargins(0, 0, 0, 0)
        cache_row.setSpacing(8)

        cache_edit = QLineEdit(row_widget)
        cache_edit.setPlaceholderText(
            "Optional server cache directory (e.g. /var/cache/nxmndr)"
        )
        cache_edit.setText(cache_dir or "")
        cache_edit.setToolTip(
            "Hint to the remote server about where model artifacts should be cached."
        )

        browse_button = QPushButton("Browse", row_widget)
        browse_button.clicked.connect(
            lambda _=False, edit=cache_edit: self._browse_remote_cache_dir(edit)
        )
        browse_button.setStyleSheet(style.button_style())
        browse_button.setToolTip(
            "Select a local path to prefill this field; adjust if the server uses a different filesystem."
        )

        cache_row.addWidget(cache_edit)
        cache_row.addWidget(browse_button)

        row_layout.addLayout(header_row)
        row_layout.addLayout(cache_row)

        self.remote_providers_layout.addWidget(row_widget)
        self.remote_provider_rows.append(
            {
                "container": row_widget,
                "name_edit": name_edit,
                "url_edit": url_edit,
                "cache_edit": cache_edit,
                "remove_button": remove_button,
                "browse_button": browse_button,
            }
        )

        self._update_remote_provider_remove_state()

    def _remove_remote_provider_row(self, row_widget: QWidget) -> None:
        for idx, row in enumerate(self.remote_provider_rows):
            if row["container"] is row_widget:
                self.remote_providers_layout.removeWidget(row_widget)
                row_widget.deleteLater()
                self.remote_provider_rows.pop(idx)
                break

        if not self.remote_provider_rows:
            self._add_remote_provider_row("", "", "")

        self._update_remote_provider_remove_state()

    def _update_remote_provider_remove_state(self) -> None:
        allow_remove = len(self.remote_provider_rows) > 1
        for row in self.remote_provider_rows:
            row["remove_button"].setEnabled(allow_remove)

    def _browse_local_cache_dir(self) -> None:
        if not hasattr(self, "local_cache_dir_edit"):
            return

        start_path = self.local_cache_dir_edit.text().strip() or str(Path.home())
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select local cache directory",
            start_path,
            QFileDialog.ShowDirsOnly,
        )
        if selected:
            self.local_cache_dir_edit.setText(selected)

    def _browse_remote_cache_dir(self, target_edit: QLineEdit) -> None:
        start_path = target_edit.text().strip() or str(Path.home())
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select remote cache directory",
            start_path,
            QFileDialog.ShowDirsOnly,
        )
        if selected:
            target_edit.setText(selected)

    def _refresh_auth_state(self):
        token_getter = getattr(self._settings, "huggingface_token", None)
        token_value = token_getter() if callable(token_getter) else ""
        token_present = bool(token_value)
        if token_present:
            self.hf_status_label.setText("Status: Logged in to HuggingFace")
            self.hf_logout_button.setEnabled(True)
            self.hf_login_button.setText("Refresh HuggingFace login")
        else:
            self.hf_status_label.setText("Status: Not logged in")
            self.hf_logout_button.setEnabled(False)
            self.hf_login_button.setText("Log in to HuggingFace")

        azure_enabled = False
        if hasattr(self, "azure_enable_checkbox") and isinstance(
            self.azure_enable_checkbox, QCheckBox
        ):
            azure_enabled = bool(self.azure_enable_checkbox.isChecked())

        azure_getter = getattr(self._settings, "azure_auth", None)
        azure_auth = azure_getter() if callable(azure_getter) else {}
        access_token = (
            azure_auth.get("access_token") if isinstance(azure_auth, dict) else None
        )
        refresh_token = (
            azure_auth.get("refresh_token") if isinstance(azure_auth, dict) else None
        )

        login_callable = callable(self._on_login_azure)

        if not azure_enabled:
            self.azure_status_label.setText("Status: Disabled")
            self.azure_login_button.setText("Log in to Azure AI Foundry")
            self.azure_login_button.setEnabled(False)
            self.azure_logout_button.setEnabled(False)
            return

        if access_token or refresh_token:
            status_parts = ["Status: Logged in to Azure AI Foundry"]
            expires_at = 0.0
            try:
                expires_at = float(azure_auth.get("expires_at", 0.0))
            except (TypeError, ValueError, AttributeError):
                expires_at = 0.0
            if expires_at:
                remaining = max(0, int(expires_at - time.time()))
                minutes = remaining // 60
                status_parts.append(f"(token refresh in ~{minutes} min)")
            self.azure_status_label.setText(" ".join(status_parts))
            self.azure_logout_button.setEnabled(True)
            self.azure_login_button.setText("Refresh Azure login")
            self.azure_login_button.setEnabled(login_callable)
        else:
            self.azure_status_label.setText("Status: Not logged in")
            self.azure_logout_button.setEnabled(False)
            self.azure_login_button.setText("Log in to Azure AI Foundry")
            self.azure_login_button.setEnabled(login_callable)

    def _update_library_actions(self):
        if not hasattr(self, "install_library_button"):
            return
        path_text = self.nxmndr_path_edit.text().strip()
        self.install_library_button.setEnabled(bool(path_text))

    def _handle_install_library(self):
        if not hasattr(self, "nxmndr_path_edit"):
            return

        raw_path = self.nxmndr_path_edit.text().strip()
        if not raw_path:
            QMessageBox.warning(
                self,
                "Library path required",
                "Please provide the path to the nxmndr library before installing.",
            )
            self.nxmndr_path_edit.setFocus()
            return

        library_path = Path(raw_path).expanduser()
        if not library_path.exists():
            QMessageBox.warning(
                self,
                "Invalid path",
                f"The path '{library_path}' does not exist.",
            )
            self.nxmndr_path_edit.setFocus()
            return

        python_dir = Path(sys.executable).parent
        python_candidates = [p for p in python_dir.glob("python3*") if p.is_file()]
        python_exec = str(python_candidates[0]) if python_candidates else sys.executable

        command = [python_exec, "-m", "pip", "install", "-e", str(library_path)]

        try:
            self._settings.set_nxmndr_library_path(str(library_path))
            subprocess.run(command, check=True)
            QMessageBox.information(
                self,
                "Installation complete",
                f"Successfully installed '{library_path}' in editable mode.",
            )
        except subprocess.CalledProcessError as exc:
            QMessageBox.critical(
                self,
                "Installation failed",
                f"Editable install failed: {exc}",
            )
