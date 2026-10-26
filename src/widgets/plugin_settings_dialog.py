# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Dialog for configuring shared NXMNDR plugin settings."""

import dataclasses
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional, Union

from qgis.PyQt.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal
from qgis.PyQt.QtWidgets import (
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
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import style
from ..cloud import (
    CLOUD_AZURE,
    CLOUD_OPENAI,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_TIMEOUT_S,
    CloudConfigError,
    CloudHelperRunner,
    CloudSettings,
    CredentialError,
    cloud_model_catalog_job,
    resolve_provider_secrets,
)
from ..plugin_settings import (
    DEFAULT_AZURE_DIRECT_API_VERSION,
    DEFAULT_AZURE_SHIM_HOST,
    DEFAULT_GPT_IMAGE_DEPLOYMENT,
    PluginSettings,
    QUICK_LABELS_CONNECTION_DIRECT,
    QUICK_LABELS_CONNECTION_PROXY,
    sanitize_grpc_endpoint,
    sanitize_host,
)
from ..runtime import (
    RuntimeSettings,
    WorkerLaunchError,
    build_launch_spec,
    build_worker_env,
    probe_worker,
    qgis_private_prefixes,
)
from ..runtime.qt import QtScheduler

MAX_WORKER_CORES = 512  # spin box bound only; 0 keeps the service default
WORKER_INSTALLER = "install_worker_env.py"
WORKER_PYTHON_PREFIX = "Worker Python: "  # the installer's last line names the new interpreter
SETUP_LOG_LINES = 400  # log view bound only
_MERGED_CHANNELS = QProcess.ProcessChannelMode.MergedChannels
_NOT_RUNNING = QProcess.ProcessState.NotRunning
_FAILED_TO_START = QProcess.ProcessError.FailedToStart


def worker_installer_path(plugin_dir: str = "") -> str:
    """This plugin's ``install_worker_env.py``, or "" when it has none.

    An installed plugin zip carries ``worker/`` inside the plugin directory
    (scripts/build_plugin_zip.py); a source checkout has it next to ``src/``.
    """

    base = plugin_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for candidate in (os.path.join(base, "worker", WORKER_INSTALLER),
                      os.path.join(os.path.dirname(base), "worker", WORKER_INSTALLER)):
        if os.path.isfile(candidate):
            return candidate
    return ""


def worker_setup_command(installer: str, base_python: str, nxmndr_source: str) -> list:
    """Command that creates the worker environment. The base Python runs the installer
    itself: inside QGIS, ``sys.executable`` is QGIS, not a Python. Nothing it runs
    installs into QGIS's Python."""

    return [base_python, "-E", "-s", "-B", installer, "--python", base_python, "--nxmndr", nxmndr_source]


class _ProbeRelay(QObject):
    """Delivers a worker probe report from its thread to the dialog's thread."""

    finished = pyqtSignal(object)


class PluginSettingsDialog(QDialog):
    """Tabbed settings dialog covering model, quick label, and authentication options."""

    def __init__(
        self,
        parent=None,
        settings=None,
        on_login_huggingface=None,
        on_login_openai=None,
        on_login_azure=None,
        initial_tab: Optional[Union[str, int]] = None,
        worker_supervisor=None,
        worker_signals=None,
        azure_token_provider=None,
    ):
        """``worker_supervisor``: the plugin's WorkerSupervisor (or a callable returning
        it) for the connection check and the worker state; ``worker_signals``: its
        ``runtime.qt.SupervisorSignals``; ``azure_token_provider``: returns the current
        Azure sign-in token. All optional: Settings opens without a worker."""

        super().__init__(parent)
        style.apply_plugin_styles(self)
        self._settings = settings or PluginSettings()
        self._on_login_huggingface = on_login_huggingface
        self._on_login_openai = on_login_openai
        self._on_login_azure = on_login_azure
        self._worker_supervisor = worker_supervisor
        self._azure_token_provider = azure_token_provider
        self._scheduler = QtScheduler(self)
        self._connection_run = None
        self._closed = False
        self._probe_relay = _ProbeRelay(self)
        self._probe_relay.finished.connect(self._on_worker_probe_finished)
        self._probe_dir = ""
        self._setup_process = None
        self._setup_worker_python = ""

        self.setWindowTitle("NXMNDR Settings")
        self.setModal(True)
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)

        self.tabs = QTabWidget(self)
        layout.addWidget(self.tabs)

        self._build_auth_tab()
        self._build_inference_tab()
        self._build_quick_labels_tab()
        self._build_runtime_tab()
        self._select_initial_tab(initial_tab)
        if worker_signals is not None:
            worker_signals.stateChanged.connect(self._on_worker_state_changed)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self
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
            "plugin connects to OpenAI or Azure OpenAI."
        )
        description.setWordWrap(True)
        description.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(description)

        # Cloud provider identity, independent of the connection mode below
        self.provider_group = QButtonGroup(tab)
        self.provider_group.setExclusive(True)
        provider_widget = QWidget(tab)
        provider_layout = QHBoxLayout(provider_widget)
        provider_layout.setContentsMargins(0, 0, 0, 0)
        provider_layout.setSpacing(12)
        self.azure_radio = QRadioButton("Azure OpenAI", provider_widget)
        self.openai_radio = QRadioButton("OpenAI", provider_widget)
        self.provider_group.addButton(self.azure_radio)
        self.provider_group.addButton(self.openai_radio)
        provider_layout.addWidget(QLabel("Provider", provider_widget))
        provider_layout.addWidget(self.azure_radio)
        provider_layout.addWidget(self.openai_radio)
        provider_layout.addStretch(1)
        tab_layout.addWidget(provider_widget)

        # Connection mode radios
        self.connection_mode_group = QButtonGroup(tab)
        self.connection_mode_group.setExclusive(True)

        connection_widget = QWidget(tab)
        connection_layout = QHBoxLayout(connection_widget)
        connection_layout.setContentsMargins(0, 0, 0, 0)
        connection_layout.setSpacing(12)

        self.proxy_radio = QRadioButton("Use proxy service", connection_widget)
        self.direct_radio = QRadioButton("Connect directly", connection_widget)

        self.connection_mode_group.addButton(self.proxy_radio)
        self.connection_mode_group.addButton(self.direct_radio)

        connection_layout.addWidget(self.proxy_radio)
        connection_layout.addWidget(self.direct_radio)
        connection_layout.addStretch(1)
        tab_layout.addWidget(connection_widget)

        # Endpoint-specific settings stack: proxy, direct Azure, direct OpenAI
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

        openai_page = QWidget(self.endpoint_stack)
        openai_form = QFormLayout(openai_page)
        openai_form.setContentsMargins(0, 0, 0, 0)
        self.openai_base_url_edit = QLineEdit(openai_page)
        self.openai_base_url_edit.setPlaceholderText(DEFAULT_OPENAI_BASE_URL)
        self.openai_base_url_edit.setText(self._settings.openai_base_url())
        openai_form.addRow("Base URL", self.openai_base_url_edit)
        self.openai_key_hint_label = QLabel(openai_page)
        self.openai_key_hint_label.setWordWrap(True)
        self.openai_key_hint_label.setStyleSheet(style.control_label_style())
        openai_form.addRow("API key", self.openai_key_hint_label)
        self.openai_org_edit = QLineEdit(openai_page)
        self.openai_org_edit.setPlaceholderText("optional")
        self.openai_org_edit.setText(self._settings.openai_organization())
        openai_form.addRow("Organization", self.openai_org_edit)
        self.openai_project_edit = QLineEdit(openai_page)
        self.openai_project_edit.setPlaceholderText("optional")
        self.openai_project_edit.setText(self._settings.openai_project())
        openai_form.addRow("Project", self.openai_project_edit)
        self.endpoint_stack.addWidget(openai_page)
        self._refresh_auth_state()

        tab_layout.addWidget(self.endpoint_stack)

        # Model or deployment, one field per identity so neither leaks into the other
        self.azure_model_widget = QWidget(tab)
        deployment_form = QFormLayout(self.azure_model_widget)
        deployment_form.setContentsMargins(0, 0, 0, 0)
        self.default_deployment_edit = QLineEdit(self.azure_model_widget)
        self.default_deployment_edit.setPlaceholderText(DEFAULT_GPT_IMAGE_DEPLOYMENT)
        self.default_deployment_edit.setText(self._settings.default_deployment())
        deployment_form.addRow("Default deployment", self.default_deployment_edit)
        tab_layout.addWidget(self.azure_model_widget)

        self.openai_model_widget = QWidget(tab)
        openai_model_form = QFormLayout(self.openai_model_widget)
        openai_model_form.setContentsMargins(0, 0, 0, 0)
        self.openai_model_edit = QLineEdit(self.openai_model_widget)
        self.openai_model_edit.setPlaceholderText(DEFAULT_OPENAI_MODEL)
        self.openai_model_edit.setText(self._settings.openai_model())
        openai_model_form.addRow("Model", self.openai_model_edit)
        tab_layout.addWidget(self.openai_model_widget)

        timeout_form = QFormLayout()
        timeout_form.setContentsMargins(0, 0, 0, 0)
        self.timeout_spin = QSpinBox(tab)
        self.timeout_spin.setRange(1, 3600)
        self.timeout_spin.setSuffix(" s")
        self.timeout_spin.setValue(int(round(self._settings.quick_labels_timeout_s())))
        timeout_form.addRow("Request timeout", self.timeout_spin)
        tab_layout.addLayout(timeout_form)

        actions = QHBoxLayout()
        self.test_connection_button = QPushButton("Test connection", tab)
        self.test_connection_button.setStyleSheet(style.button_style())
        self.test_connection_button.clicked.connect(self._handle_test_connection)
        self.restore_cloud_defaults_button = QPushButton("Restore defaults", tab)
        self.restore_cloud_defaults_button.setStyleSheet(style.button_style())
        self.restore_cloud_defaults_button.clicked.connect(self._handle_restore_cloud_defaults)
        actions.addWidget(self.test_connection_button)
        actions.addWidget(self.restore_cloud_defaults_button)
        actions.addStretch(1)
        tab_layout.addLayout(actions)
        self.connection_status_label = QLabel(tab)
        self.connection_status_label.setWordWrap(True)
        self.connection_status_label.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(self.connection_status_label)

        tab_layout.addStretch(1)

        # Initialise radio selection and stack visibility
        if self._settings.quick_labels_cloud_provider() == CLOUD_OPENAI:
            self.openai_radio.setChecked(True)
        else:
            self.azure_radio.setChecked(True)
        mode = self._settings.quick_labels_connection_mode()
        if mode == QUICK_LABELS_CONNECTION_DIRECT:
            self.direct_radio.setChecked(True)
        else:
            self.proxy_radio.setChecked(True)
        self._update_connection_mode_ui()

        self.proxy_radio.toggled.connect(self._update_connection_mode_ui)
        self.direct_radio.toggled.connect(self._update_connection_mode_ui)
        self.azure_radio.toggled.connect(self._update_connection_mode_ui)
        self.openai_radio.toggled.connect(self._update_connection_mode_ui)

        self.tabs.addTab(tab, "Quick Labels")
        # What the form showed when the dialog opened. OK validates and saves this tab only
        # when the form differs from it, so an untouched tab (the default is Azure via a
        # proxy with no proxy URL) never blocks saving the other tabs. Credential references
        # are left out: logging in on the Authentication tab is not a change to this form.
        self._quick_labels_baseline = self._quick_labels_form_state()

    def _update_connection_mode_ui(self):
        if not hasattr(self, "endpoint_stack"):
            return

        openai = getattr(self, "openai_radio", None)
        use_openai = isinstance(openai, QRadioButton) and openai.isChecked()
        use_direct = getattr(self, "direct_radio", None)
        if isinstance(use_direct, QRadioButton) and use_direct.isChecked():
            self.endpoint_stack.setCurrentIndex(2 if use_openai else 1)
        else:
            self.endpoint_stack.setCurrentIndex(0)
        if hasattr(self, "openai_model_widget"):
            self.openai_model_widget.setVisible(use_openai)
            self.azure_model_widget.setVisible(not use_openai)

    def _handle_restore_cloud_defaults(self):
        """Fill the Quick Labels connection fields with defaults (saved on OK).

        Stored credentials are kept."""

        self.azure_radio.setChecked(True)
        self.proxy_radio.setChecked(True)
        self.proxy_host_edit.setText(DEFAULT_AZURE_SHIM_HOST)
        self.direct_endpoint_edit.clear()
        self.direct_api_version_edit.setText(DEFAULT_AZURE_DIRECT_API_VERSION)
        self.default_deployment_edit.setText(DEFAULT_GPT_IMAGE_DEPLOYMENT)
        self.openai_base_url_edit.setText(DEFAULT_OPENAI_BASE_URL)
        self.openai_model_edit.setText(DEFAULT_OPENAI_MODEL)
        self.openai_org_edit.clear()
        self.openai_project_edit.clear()
        self.timeout_spin.setValue(int(DEFAULT_TIMEOUT_S))
        self._update_connection_mode_ui()

    def _quick_labels_form_state(self) -> CloudSettings:
        """The Quick Labels form without credential references, for change detection."""

        return dataclasses.replace(self._form_cloud_settings(), openai_key_ref="", azure_auth_ref="")

    def quick_labels_changed(self) -> bool:
        """True when the Quick Labels form differs from what the dialog opened with."""

        return self._quick_labels_form_state() != self._quick_labels_baseline

    def _form_cloud_settings(self) -> CloudSettings:
        """The cloud settings as currently entered (not saved yet)."""

        return CloudSettings(
            cloud_provider=CLOUD_OPENAI if self.openai_radio.isChecked() else CLOUD_AZURE,
            connection_mode=(
                QUICK_LABELS_CONNECTION_DIRECT
                if self.direct_radio.isChecked()
                else QUICK_LABELS_CONNECTION_PROXY
            ),
            proxy_url=sanitize_host(self.proxy_host_edit.text().strip()),
            azure_endpoint=sanitize_host(self.direct_endpoint_edit.text().strip()),
            azure_api_version=self.direct_api_version_edit.text().strip(),
            azure_deployment=self.default_deployment_edit.text().strip() or DEFAULT_GPT_IMAGE_DEPLOYMENT,
            azure_auth_ref=self._settings.azure_auth_ref(),
            openai_base_url=sanitize_host(self.openai_base_url_edit.text().strip()),
            openai_model=self.openai_model_edit.text().strip() or DEFAULT_OPENAI_MODEL,
            openai_organization=self.openai_org_edit.text().strip(),
            openai_project=self.openai_project_edit.text().strip(),
            openai_key_ref=self._settings.openai_api_key_ref(),
            timeout_s=float(self.timeout_spin.value()),
        )

    # ------------------------------------------------------------------
    # Connection check (asynchronous, through the worker)

    def _handle_test_connection(self):
        if self._connection_run is not None and not self._connection_run.done:
            return
        cloud = self._form_cloud_settings()
        missing = cloud.missing()
        if missing:
            self._set_connection_status(f"Not ready: missing {', '.join(missing)}.")
            return
        try:
            provider = cloud.provider_config()
            secrets = resolve_provider_secrets(
                provider, vault=self._settings.credential_vault, azure_token=self._azure_token
            )
        except (CloudConfigError, CredentialError) as exc:
            self._set_connection_status(f"Not ready: {exc}")
            return
        runner = CloudHelperRunner(self._worker_supervisor, self._scheduler)
        unavailable = runner.availability()
        if unavailable:
            self._set_connection_status(unavailable)
            return
        self.test_connection_button.setEnabled(False)
        self._set_connection_status("Checking the connection (the worker may need to start first)...")
        self._connection_run = runner.submit(
            cloud_model_catalog_job(provider), secrets=secrets, on_event=self._on_connection_event
        )

    def _azure_token(self):
        if callable(self._azure_token_provider):
            return self._azure_token_provider()
        return self._settings.azure_auth().get("access_token")

    def _on_connection_event(self, event):
        if self._closed or event.event == "helper_progress":
            return
        self.test_connection_button.setEnabled(True)
        if event.event == "helper_result":
            result = event.result
            models = result.get("models") or []
            if result.get("listing") == "unavailable":
                text = "Connected. This endpoint does not list deployment names; enter the deployment by hand."
            elif models:
                shown = ", ".join(models[:5]) + (" ..." if len(models) > 5 else "")
                text = f"Connected. {len(models)} model(s) listed: {shown}"
                if not result.get("image_edit_verified"):
                    text += " (not every listed model supports image edits)"
            else:
                text = "Connected. No models were listed; enter the model by hand."
            self._set_connection_status(text)
        elif event.event == "helper_cancelled":
            self._set_connection_status("Connection check cancelled.")
        else:
            self._set_connection_status(f"Connection failed: {event.message}")

    def _set_connection_status(self, text: str) -> None:
        self.connection_status_label.setText(text)

    def done(self, result):
        self._closed = True
        proc = self._setup_process
        if proc is not None and proc.state() != _NOT_RUNNING:
            proc.kill()  # the installer can be run again; it reuses the environment directory
        run, self._connection_run = self._connection_run, None
        if run is not None and not run.done:
            CloudHelperRunner(self._worker_supervisor, self._scheduler).cancel(run)
        super().done(result)

    # ------------------------------------------------------------------
    # Runtime (runtime.settings.RuntimeSettings)

    def _build_runtime_tab(self):
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setSpacing(12)

        description = QLabel(
            "The worker is a separate Python environment that runs models and cloud "
            "requests outside QGIS. Create it below, or with worker/install_worker_env.py, "
            "and enter the Python it prints."
        )
        description.setWordWrap(True)
        description.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(description)

        runtime = self._settings.runtime_settings()
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)

        python_row = QWidget(tab)
        python_layout = QHBoxLayout(python_row)
        python_layout.setContentsMargins(0, 0, 0, 0)
        self.worker_python_edit = QLineEdit(python_row)
        self.worker_python_edit.setPlaceholderText("/path/to/worker-env/bin/python")
        self.worker_python_edit.setText(runtime.worker_python)
        browse_python = QPushButton("Browse", python_row)
        browse_python.setStyleSheet(style.button_style())
        browse_python.clicked.connect(self._browse_worker_python)
        python_layout.addWidget(self.worker_python_edit)
        python_layout.addWidget(browse_python)
        form.addRow("Worker Python", python_row)

        source_row = QWidget(tab)
        source_layout = QHBoxLayout(source_row)
        source_layout.setContentsMargins(0, 0, 0, 0)
        self.worker_source_edit = QLineEdit(source_row)
        self.worker_source_edit.setPlaceholderText("optional: the repository's worker/ directory")
        self.worker_source_edit.setText(runtime.worker_source_dir)
        browse_source = QPushButton("Browse", source_row)
        browse_source.setStyleSheet(style.button_style())
        browse_source.clicked.connect(self._browse_worker_source)
        source_layout.addWidget(self.worker_source_edit)
        source_layout.addWidget(browse_source)
        form.addRow("Worker source directory", source_row)

        self.worker_cores_spin = QSpinBox(tab)
        self.worker_cores_spin.setRange(0, MAX_WORKER_CORES)
        self.worker_cores_spin.setSpecialValueText("service default")
        self.worker_cores_spin.setValue(runtime.max_cores)
        form.addRow("Maximum CPU cores", self.worker_cores_spin)
        tab_layout.addLayout(form)

        cache_note = QLabel(
            "The worker caches models in the local cache directory set on the "
            "Inference Providers tab."
        )
        cache_note.setWordWrap(True)
        cache_note.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(cache_note)

        self.test_worker_button = QPushButton("Test worker", tab)
        self.test_worker_button.setStyleSheet(style.button_style())
        self.test_worker_button.clicked.connect(self._handle_test_worker)
        tab_layout.addWidget(self.test_worker_button)
        self.worker_probe_label = QLabel(tab)
        self.worker_probe_label.setWordWrap(True)
        self.worker_probe_label.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(self.worker_probe_label)

        self.worker_state_label = QLabel(tab)
        self.worker_state_label.setWordWrap(True)
        self.worker_state_label.setStyleSheet(style.control_label_style())
        tab_layout.addWidget(self.worker_state_label)
        self._show_worker_state()

        tab_layout.addWidget(self._build_worker_setup_group(tab))
        tab_layout.addStretch(1)
        self.tabs.addTab(tab, "Runtime")

    def _build_worker_setup_group(self, parent):
        group = QGroupBox("Create the worker environment", parent)
        group.setStyleSheet(f"QGroupBox::title {{ {style.section_title_style()} }}")
        layout = QVBoxLayout(group)
        note = QLabel(
            "Runs worker/install_worker_env.py: a new virtual environment from the pinned "
            "lock (it downloads PyTorch, ONNX Runtime and the other worker packages), then "
            "nxmndr from the source tree or wheel below, then the worker package. Nothing is "
            "installed into QGIS's Python. On success Worker Python above is filled in; "
            "press OK to save it.",
            group,
        )
        note.setWordWrap(True)
        note.setStyleSheet(style.control_label_style())
        layout.addWidget(note)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        base_row = QWidget(group)
        base_layout = QHBoxLayout(base_row)
        base_layout.setContentsMargins(0, 0, 0, 0)
        self.setup_base_python_edit = QLineEdit(base_row)
        self.setup_base_python_edit.setPlaceholderText("CPython 3.12, not QGIS's Python")
        browse_base = QPushButton("Browse", base_row)
        browse_base.setStyleSheet(style.button_style())
        browse_base.clicked.connect(self._browse_setup_base_python)
        base_layout.addWidget(self.setup_base_python_edit)
        base_layout.addWidget(browse_base)
        form.addRow("Base Python", base_row)

        source_row = QWidget(group)
        source_layout = QHBoxLayout(source_row)
        source_layout.setContentsMargins(0, 0, 0, 0)
        self.setup_nxmndr_edit = QLineEdit(source_row)
        self.setup_nxmndr_edit.setPlaceholderText("nxmndr checkout (the directory with pyproject.toml) or wheel")
        self.setup_nxmndr_edit.setText(self._settings.nxmndr_library_path())
        browse_source = QPushButton("Browse", source_row)
        browse_source.setStyleSheet(style.button_style())
        browse_source.clicked.connect(self._browse_setup_nxmndr)
        source_layout.addWidget(self.setup_nxmndr_edit)
        source_layout.addWidget(browse_source)
        form.addRow("nxmndr source", source_row)
        layout.addLayout(form)

        self.setup_worker_button = QPushButton("Create worker environment", group)
        self.setup_worker_button.setStyleSheet(style.button_style())
        self.setup_worker_button.clicked.connect(self._handle_setup_worker)
        layout.addWidget(self.setup_worker_button)
        self.setup_worker_status = QLabel(group)
        self.setup_worker_status.setWordWrap(True)
        self.setup_worker_status.setStyleSheet(style.control_label_style())
        layout.addWidget(self.setup_worker_status)
        self.setup_worker_log = QPlainTextEdit(group)
        self.setup_worker_log.setReadOnly(True)
        self.setup_worker_log.setMaximumBlockCount(SETUP_LOG_LINES)
        self.setup_worker_log.setVisible(False)
        layout.addWidget(self.setup_worker_log)

        if not worker_installer_path():
            self.setup_worker_button.setEnabled(False)
            self.setup_worker_status.setText(
                "This copy of the plugin has no worker/ directory. Run "
                "worker/install_worker_env.py from the plugin repository instead (see the README)."
            )
        return group

    def _browse_setup_base_python(self):
        start = self.setup_base_python_edit.text().strip() or str(Path.home())
        selected, _ = QFileDialog.getOpenFileName(self, "Select the base Python (CPython 3.12)", start)
        if selected:
            self.setup_base_python_edit.setText(selected)

    def _browse_setup_nxmndr(self):
        start = self.setup_nxmndr_edit.text().strip() or str(Path.home())
        selected = QFileDialog.getExistingDirectory(
            self, "Select the nxmndr checkout", start, QFileDialog.Option.ShowDirsOnly
        )
        if selected:
            self.setup_nxmndr_edit.setText(selected)

    def _handle_setup_worker(self):
        """Run install_worker_env.py in a QProcess; QGIS stays responsive while it installs."""

        from qgis.core import QgsApplication

        installer = worker_installer_path()
        base = os.path.expanduser(self.setup_base_python_edit.text().strip())
        source = os.path.expanduser(self.setup_nxmndr_edit.text().strip())
        if not installer:
            return
        if not base or not os.path.isfile(base):
            self.setup_worker_status.setText("Enter the base Python: a CPython 3.12 interpreter that is not QGIS's.")
            return
        if not source or not os.path.exists(source):
            self.setup_worker_status.setText("Enter the nxmndr source: its checkout directory or a wheel.")
            return
        env = build_worker_env(os.environ, private_prefixes=qgis_private_prefixes(extra=[QgsApplication.prefixPath()]))
        process_env = QProcessEnvironment()
        for name, value in env.env.items():
            process_env.insert(name, value)
        command = worker_setup_command(installer, base, source)
        proc = QProcess(self)
        proc.setProcessEnvironment(process_env)
        proc.setProcessChannelMode(_MERGED_CHANNELS)
        proc.setWorkingDirectory(os.path.dirname(installer))
        proc.setProgram(command[0])
        proc.setArguments(command[1:])
        proc.readyReadStandardOutput.connect(self._on_setup_output)
        proc.finished.connect(self._on_setup_finished)
        proc.errorOccurred.connect(self._on_setup_error)
        self._setup_process = proc
        self._setup_worker_python = ""
        self.setup_worker_button.setEnabled(False)
        self.setup_worker_log.clear()
        self.setup_worker_log.setVisible(True)
        self.setup_worker_status.setText("Creating the worker environment...")
        proc.start()

    def _on_setup_output(self):
        proc = self._setup_process
        if proc is None:
            return
        text = bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith(WORKER_PYTHON_PREFIX):
                self._setup_worker_python = line[len(WORKER_PYTHON_PREFIX):].strip()
        self.setup_worker_log.appendPlainText(text.rstrip("\n"))

    def _on_setup_finished(self, exit_code, _exit_status):
        self._on_setup_output()
        self._setup_process = None
        if self._closed:
            return
        self.setup_worker_button.setEnabled(True)
        if exit_code == 0 and self._setup_worker_python:
            self.worker_python_edit.setText(self._setup_worker_python)
            self.setup_worker_status.setText(
                f"Worker environment created: {self._setup_worker_python}. Press OK to save, then Test worker."
            )
        else:
            self.setup_worker_status.setText(f"The setup failed (exit code {exit_code}); see the log.")

    def _on_setup_error(self, error):
        if error != _FAILED_TO_START or self._setup_process is None:
            return
        message = self._setup_process.errorString()
        self._setup_process = None
        if self._closed:
            return
        self.setup_worker_button.setEnabled(True)
        self.setup_worker_status.setText(f"Could not start the base Python: {message}")

    def _form_runtime_settings(self) -> RuntimeSettings:
        cache_dir = (
            self.local_cache_dir_edit.text().strip()
            if hasattr(self, "local_cache_dir_edit")
            else ""
        )
        return RuntimeSettings(
            worker_python=self.worker_python_edit.text().strip(),
            worker_source_dir=self.worker_source_edit.text().strip(),
            model_cache_dir=cache_dir,
            max_cores=int(self.worker_cores_spin.value()),
        )

    def _browse_worker_python(self):
        start = self.worker_python_edit.text().strip() or str(Path.home())
        selected, _ = QFileDialog.getOpenFileName(self, "Select the worker Python", start)
        if selected:
            self.worker_python_edit.setText(selected)

    def _browse_worker_source(self):
        start = self.worker_source_edit.text().strip() or str(Path.home())
        selected = QFileDialog.getExistingDirectory(
            self, "Select the worker source directory", start, QFileDialog.Option.ShowDirsOnly
        )
        if selected:
            self.worker_source_edit.setText(selected)

    def _handle_test_worker(self):
        """Run the worker's --check probe on a background thread (it starts a process)."""

        from qgis.core import QgsApplication

        runtime = self._form_runtime_settings()
        self._probe_dir = tempfile.mkdtemp(prefix="nxmndr-worker-probe-")
        try:
            spec, _env = build_launch_spec(
                runtime,
                work_dir=self._probe_dir,
                private_prefixes=qgis_private_prefixes(extra=[QgsApplication.prefixPath()]),
            )
        except WorkerLaunchError as exc:
            self._cleanup_probe_dir()
            self.worker_probe_label.setText(exc.error.message)
            return
        self.test_worker_button.setEnabled(False)
        self.worker_probe_label.setText("Checking the worker environment...")
        relay = self._probe_relay
        threading.Thread(
            target=lambda: relay.finished.emit(probe_worker(spec)),
            name="nxmndr-worker-probe",
            daemon=True,
        ).start()

    def _on_worker_probe_finished(self, report):
        self._cleanup_probe_dir()
        if self._closed:
            return
        self.test_worker_button.setEnabled(True)
        problems = list(report.get("problems") or [])
        if report.get("ok") and not problems:
            self.worker_probe_label.setText(
                f"Worker environment OK: Python {report.get('python_version', '?')}, "
                f"NumPy {report.get('numpy_version', '?')}."
            )
        else:
            self.worker_probe_label.setText(
                "Worker environment problems:\n- " + "\n- ".join(problems or ["the check failed"])
            )

    def _cleanup_probe_dir(self):
        if self._probe_dir:
            shutil.rmtree(self._probe_dir, ignore_errors=True)
            self._probe_dir = ""

    def _current_supervisor(self):
        sup = self._worker_supervisor
        if callable(sup) and not hasattr(sup, "submit_helper"):
            try:
                sup = sup()
            except Exception:  # the plugin could not build its supervisor
                return None
        return sup

    def _show_worker_state(self):
        sup = self._current_supervisor()
        if sup is None:
            self.worker_state_label.setText(
                "No worker is running. It starts when a local model or Quick Labels needs it."
            )
            return
        self._on_worker_state_changed(sup.state, sup.error)

    def _on_worker_state_changed(self, state, error):
        text = f"Worker state: {state}."
        if error is not None:
            text += f"\n{error.message}"
            if error.details:
                text += f"\n{error.details}"
        self.worker_state_label.setText(text)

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

        openai_group = QGroupBox("OpenAI", tab)
        openai_group.setStyleSheet(f"QGroupBox::title {{ {style.section_title_style()} }}")
        openai_layout = QVBoxLayout(openai_group)

        self.openai_login_button = QPushButton("Log in to OpenAI", openai_group)
        self.openai_login_button.clicked.connect(self._handle_openai_login)
        self.openai_login_button.setEnabled(callable(self._on_login_openai))
        self.openai_login_button.setStyleSheet(style.button_style())
        openai_layout.addWidget(self.openai_login_button)

        self.openai_status_label = QLabel(openai_group)
        self.openai_status_label.setStyleSheet(style.control_label_style())
        openai_layout.addWidget(self.openai_status_label)

        self.openai_logout_button = QPushButton("Log out of OpenAI", openai_group)
        self.openai_logout_button.clicked.connect(self._handle_openai_logout)
        self.openai_logout_button.setStyleSheet(style.button_style())
        openai_layout.addWidget(self.openai_logout_button)

        tab_layout.addWidget(openai_group)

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
        self._auth_tab = tab
        self.tabs.addTab(tab, "Authentication")
        self._refresh_auth_state()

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
            self._add_remote_provider_row(provider.get("name", ""), provider.get("url", ""))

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

    def _handle_openai_login(self):
        if not callable(self._on_login_openai):
            QMessageBox.warning(
                self,
                "Unavailable",
                "OpenAI login is not currently configured.",
            )
            return

        try:
            if callable(self._on_login_openai):
                self._on_login_openai(parent=self)
        except Exception as exc:  # pragma: no cover - UI feedback only
            QMessageBox.warning(
                self, "Authentication Error", f"OpenAI login failed: {exc}"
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

    def _handle_openai_logout(self):
        self._settings.clear_openai_api_key()
        QMessageBox.information(
            self,
            "OpenAI",
            "OpenAI API key removed.",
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
        quick_labels_changed = self.quick_labels_changed()
        mode = (
            QUICK_LABELS_CONNECTION_DIRECT
            if self.direct_radio.isChecked()
            else QUICK_LABELS_CONNECTION_PROXY
        )

        proxy_host_input = self.proxy_host_edit.text().strip()
        sanitized_proxy_host = sanitize_host(proxy_host_input)
        if quick_labels_changed and mode == QUICK_LABELS_CONNECTION_PROXY and not sanitized_proxy_host:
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

        cloud_provider = CLOUD_OPENAI if self.openai_radio.isChecked() else CLOUD_AZURE
        openai_base_url = sanitize_host(self.openai_base_url_edit.text().strip())
        has_openai_key = bool(self._settings.openai_api_key_ref())

        if quick_labels_changed and mode == QUICK_LABELS_CONNECTION_DIRECT and cloud_provider == CLOUD_AZURE:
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

        if quick_labels_changed and mode == QUICK_LABELS_CONNECTION_DIRECT and cloud_provider == CLOUD_OPENAI:
            missing = []
            if not openai_base_url:
                missing.append("base URL")
            if not has_openai_key:
                missing.append("API key")
            if missing:
                advice = "Please complete the fields or switch to the proxy option."
                if not has_openai_key:
                    advice = (
                        "Log in to OpenAI in the Authentication tab first."
                        if openai_base_url
                        else "Please complete the base URL and log in to OpenAI in the "
                        "Authentication tab first."
                    )
                QMessageBox.warning(
                    self,
                    "OpenAI details required",
                    "Direct OpenAI mode is selected, but the following details are "
                    f"missing: {', '.join(missing)}."
                    f"\n\n{advice}",
                )
                if not has_openai_key:
                    self.tabs.setCurrentWidget(self._auth_tab)
                    self.openai_login_button.setFocus()
                else:
                    self.openai_base_url_edit.setFocus()
                return

        if quick_labels_changed:
            default_deployment = self.default_deployment_edit.text().strip()
            self._settings.set_azure_shim_host(sanitized_proxy_host)
            self._settings.set_azure_direct_endpoint(direct_endpoint)
            self._settings.set_azure_direct_api_version(direct_api_version)
            self._settings.set_quick_labels_connection_mode(mode)
            self._settings.set_default_deployment(default_deployment)
            self._settings.set_quick_labels_cloud_provider(cloud_provider)
            self._settings.set_openai_base_url(openai_base_url)
            self._settings.set_openai_model(self.openai_model_edit.text().strip())
            self._settings.set_openai_organization(self.openai_org_edit.text().strip())
            self._settings.set_openai_project(self.openai_project_edit.text().strip())
            self._settings.set_quick_labels_timeout_s(float(self.timeout_spin.value()))
        if hasattr(self, "azure_enable_checkbox"):
            try:
                self._settings.set_azure_widget_enabled(
                    bool(self.azure_enable_checkbox.isChecked())
                )
            except Exception:
                pass
        self._settings.set_nxmndr_library_path(self.setup_nxmndr_edit.text().strip())

        remote_providers: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for idx, row in enumerate(getattr(self, "remote_provider_rows", []), start=1):
            name_input = row["name_edit"].text().strip()
            url_input = row["url_edit"].text().strip()

            if not name_input and not url_input:
                continue

            try:
                sanitized_url = sanitize_grpc_endpoint(url_input)
            except ValueError as exc:
                QMessageBox.warning(
                    self,
                    "Invalid URL",
                    f"The remote provider address {exc}.",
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
                remote_providers.append({"name": name_input or f"Remote Provider {idx}", "url": sanitized_url})

        self._settings.set_remote_inference_providers(remote_providers)
        cache_dir = (
            self.local_cache_dir_edit.text().strip()
            if hasattr(self, "local_cache_dir_edit")
            else ""
        )
        self._settings.set_local_model_cache_dir(cache_dir)
        if hasattr(self, "worker_python_edit"):
            self._settings.set_runtime_settings(self._form_runtime_settings())
        super().accept()

    def _add_remote_provider_row(self, name: str, url: str) -> None:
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
        url_edit.setPlaceholderText("host:port, or https://host:port for TLS")
        url_edit.setText(url)

        remove_button = QPushButton("Remove", row_widget)
        remove_button.clicked.connect(
            lambda _=False, widget=row_widget: self._remove_remote_provider_row(widget)
        )
        remove_button.setStyleSheet(style.button_style())

        header_row.addWidget(name_edit)
        header_row.addWidget(url_edit)
        header_row.addWidget(remove_button)

        row_layout.addLayout(header_row)

        self.remote_providers_layout.addWidget(row_widget)
        self.remote_provider_rows.append(
            {
                "container": row_widget,
                "name_edit": name_edit,
                "url_edit": url_edit,
                "remove_button": remove_button,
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
            self._add_remote_provider_row("", "")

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
            QFileDialog.Option.ShowDirsOnly,
        )
        if selected:
            self.local_cache_dir_edit.setText(selected)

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

        openai_present = bool(self._settings.openai_api_key_ref())
        if openai_present:
            self.openai_status_label.setText("Status: Logged in to OpenAI")
            self.openai_logout_button.setEnabled(True)
            self.openai_login_button.setText("Refresh OpenAI login")
        else:
            self.openai_status_label.setText("Status: Not logged in")
            self.openai_logout_button.setEnabled(False)
            self.openai_login_button.setText("Log in to OpenAI")
        if hasattr(self, "openai_key_hint_label"):  # the Quick Labels tab is built after this one
            self.openai_key_hint_label.setText(
                "Stored (see the Authentication tab)"
                if openai_present
                else "Not set. Log in to OpenAI in the Authentication tab."
            )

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
