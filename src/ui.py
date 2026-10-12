# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import sys
import time
from typing import Any, Dict, List, Optional

import requests
from qgis.PyQt.QtCore import QObject, Qt, pyqtSignal
from qgis.PyQt.QtGui import QAction
from qgis.PyQt.QtWidgets import (
    QDialog,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .cloud import CredentialError
from .qgis_logging import get_qgis_logger
from .plugin_settings import PluginSettings
from .provider_registry import initialize_provider_registry
from .widgets.azure.azure_login_dialog import (
    AzureLoginDialog,
    AZURE_TOKEN_URL,
    AZURE_CLI_CLIENT_ID,
    AZURE_SCOPE,
)
from .widgets.openai_login_dialog import OpenAILoginDialog
from .widgets.plugin_settings_dialog import PluginSettingsDialog

logger = get_qgis_logger(__name__)


class NxmndrPlugin(QObject):
    def __init__(self, iface):
        super().__init__()
        self.iface = iface
        self.ui = ModelBrowserUI(iface.mainWindow(), iface)

    def initGui(self):
        self.ui.initGui()

    def unload(self):
        self.ui.unload()
        purge_plugin_modules()


def purge_plugin_modules() -> List[str]:
    """Remove this plugin's package and all its modules from ``sys.modules``; return their names.

    QGIS's ``unloadPlugin`` forgets only the modules its import hook recorded. Modules
    loaded through ``importlib`` (the lazy ``widgets`` exports, ``core`` and ``inference``
    submodules) and parent packages reached by ``from .a.b import c`` stay in
    ``sys.modules``, so reinstalling the plugin without restarting QGIS would run their
    old code (wave4-chunk-8.md interface request [5]). Called last in ``unload``: live
    objects keep their module globals, and the next load imports every module afresh.
    """

    package = __name__.rpartition(".")[0]
    names = [name for name in sys.modules if name == package or name.startswith(package + ".")]
    for name in names:
        sys.modules.pop(name, None)
    return names


class ModelBrowserUI(QObject):
    """Main UI class for the model browser panel."""

    modelSelected = pyqtSignal(str)  # Emitted when a model is selected for inference

    def __init__(self, main_window, iface=None):
        super().__init__()
        self.main_window = main_window
        self.iface = iface
        self.dock_widget = None
        self.quick_labels_dock_widget = None
        self.quick_labels_widget = None
        self._worker_supervisor = None
        self._worker_signals = None
        self.azure_token = None
        self._azure_auth: Dict[str, Any] = {}
        self._azure_refresh_failure_ts = 0.0
        self.plugin_settings = PluginSettings()
        self.provider_registry = initialize_provider_registry(self.plugin_settings)
        self._restore_azure_auth()
        logger.debug("ModelBrowserUI initialized.")

    def initGui(self):
        """Initialize the GUI elements."""
        logger.debug(
            "initGui called: Creating 'Models' menu and 'Browse models' action"
        )
        # Create menu entry
        menu_bar = self.main_window.menuBar()
        self.menu = menu_bar.addMenu("Models")
        self.action = QAction("Browse models", self.main_window)
        self.action.triggered.connect(self.show_panel)
        self.menu.addAction(self.action)

        # Add Quick Labels action
        self.quick_labels_action = QAction("Quick Labels", self.main_window)
        self.quick_labels_action.triggered.connect(self.show_quick_labels_panel)
        self.menu.addAction(self.quick_labels_action)

        # Add settings action for plugin-wide configuration
        self.settings_action = QAction("Settings...", self.main_window)
        # Qt's text heuristic gives an action called "Settings..." the Preferences role and,
        # with the native macOS menu bar, moves it out of this menu into the application
        # menu, where QGIS's own Options action already sits. Keep it here.
        self.settings_action.setMenuRole(QAction.MenuRole.NoRole)
        self.settings_action.triggered.connect(self.show_settings_dialog)
        self.menu.addAction(self.settings_action)
        self.menu.show()
        menu_bar.repaint()

    def login_huggingface(self, parent=None):
        logger.info("HuggingFace login flow started")
        parent_widget = parent if isinstance(parent, QWidget) else self.main_window

        # Lazy: the huggingface package imports nxmndr at module scope (owner 4).
        from .widgets.huggingface import HuggingFaceLoginDialog

        dialog = HuggingFaceLoginDialog(parent_widget)
        captured_token = {"value": None}

        def _store_token(token: str) -> None:
            captured_token["value"] = token

        dialog.token_received.connect(_store_token)
        result = dialog.exec()

        token_value = captured_token["value"]
        if result == QDialog.DialogCode.Accepted and token_value:
            self.plugin_settings.set_huggingface_token(token_value)
            logger.info("HuggingFace access token stored in plugin settings")
            QMessageBox.information(
                parent_widget,
                "HuggingFace Login",
                "HuggingFace access token saved.",
            )
            return True

        logger.info("HuggingFace login dialog dismissed without saving a token")
        return False

    def login_openai(self, parent=None):
        logger.info("OpenAI login flow started")
        parent_widget = parent if isinstance(parent, QWidget) else self.main_window

        dialog = OpenAILoginDialog(parent_widget)
        captured_key = {"value": None}

        def _store_key(key: str) -> None:
            captured_key["value"] = key

        dialog.token_received.connect(_store_key)
        result = dialog.exec()

        key_value = captured_key["value"]
        if result == QDialog.DialogCode.Accepted and key_value:
            try:
                _ref, persistent, error = self.plugin_settings.set_openai_api_key(key_value)
            except CredentialError as exc:  # no store took it, not even for this session
                logger.warning("OpenAI API key not stored: %s", exc)
                QMessageBox.warning(
                    parent_widget,
                    "OpenAI Login",
                    f"The API key could not be stored ({exc}).",
                )
                return False
            if persistent:
                logger.info("OpenAI API key stored in the QGIS authentication database")
                QMessageBox.information(
                    parent_widget,
                    "OpenAI Login",
                    "OpenAI API key saved.",
                )
            else:
                logger.warning("OpenAI API key kept for this session only: %s", error)
                QMessageBox.warning(
                    parent_widget,
                    "OpenAI Login",
                    "The API key could not be stored in the QGIS authentication database "
                    f"({error}). It is kept for this QGIS session only.",
                )
            return True

        logger.info("OpenAI login dialog dismissed without saving a key")
        return False

    def login_azure_foundry(self, parent=None):
        logger.info("Azure AI Foundry login flow started")
        parent_widget = parent if isinstance(parent, QWidget) else self.main_window
        dlg = AzureLoginDialog(parent_widget)
        dlg.token_received.connect(self.set_azure_token)
        result = dlg.exec()
        if result == QDialog.DialogCode.Accepted:
            logger.info("Azure AI Foundry login dialog completed successfully")
            return True
        logger.info("Azure AI Foundry login dialog dismissed")
        return False

    def set_azure_token(self, token_payload):
        if isinstance(token_payload, dict):
            stored = self._store_azure_auth(token_payload)
            if stored:
                logger.info("Azure AI Foundry credentials persisted for reuse.")
            else:
                logger.warning(
                    "Azure AI Foundry login did not yield usable credentials; ignoring payload."
                )
        elif isinstance(token_payload, str):
            logger.warning(
                "Received legacy Azure token string; persisting in-memory only."
            )
            self.azure_token = token_payload.strip() or None
            if self.azure_token:
                self._azure_auth = {"access_token": self.azure_token}
                self._azure_refresh_failure_ts = 0.0
                if hasattr(self.plugin_settings, "set_azure_auth"):
                    self.plugin_settings.set_azure_auth(self._azure_auth)
        else:
            logger.warning(
                "Unexpected Azure token payload type: %s", type(token_payload)
            )

    def get_azure_token(self):
        if not self._azure_auth:
            self._restore_azure_auth()

        if not self._azure_auth:
            return None

        expires_at = 0.0
        try:
            expires_at = float(self._azure_auth.get("expires_at", 0.0) or 0.0)
        except (TypeError, ValueError):
            expires_at = 0.0

        if expires_at:
            now = time.time()
            if now >= max(0.0, expires_at) - 60:
                refreshed = self._refresh_azure_token(self._azure_auth)
                if refreshed:
                    self._azure_auth = refreshed
                else:
                    logger.debug(
                        "Azure token refresh skipped or failed; using cached token"
                    )

        token = self._azure_auth.get("access_token")
        if isinstance(token, str) and token.strip():
            self.azure_token = token.strip()
            return self.azure_token

        return None

    def _restore_azure_auth(self):
        stored = {}
        getter = getattr(self.plugin_settings, "azure_auth", None)
        if callable(getter):
            try:
                stored = getter()
            except Exception as exc:
                logger.warning(
                    "Failed to load stored Azure auth from settings: %s", exc
                )
                stored = {}
        if not isinstance(stored, dict):
            stored = {}

        self._azure_auth = stored
        token = stored.get("access_token") if isinstance(stored, dict) else None
        if isinstance(token, str) and token.strip():
            self.azure_token = token.strip()
        else:
            self.azure_token = None

    def _store_azure_auth(
        self, token_payload: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(token_payload, dict):
            return None

        access_token = str(token_payload.get("access_token") or "").strip()
        refresh_token = str(token_payload.get("refresh_token") or "").strip()

        if not access_token and not refresh_token:
            logger.warning("Azure login response did not include tokens to persist.")
            self.azure_token = None
            self._azure_auth = {}
            if hasattr(self.plugin_settings, "clear_azure_auth"):
                self.plugin_settings.clear_azure_auth()
            return None

        try:
            obtained_at_raw = token_payload.get("obtained_at")
            obtained_at = (
                float(obtained_at_raw) if obtained_at_raw is not None else time.time()
            )
        except (TypeError, ValueError):
            obtained_at = time.time()

        expires_in_raw = token_payload.get("expires_in")
        expires_in = None
        try:
            if expires_in_raw is not None:
                expires_in = int(expires_in_raw)
        except (TypeError, ValueError):
            expires_in = None

        expires_at = None
        if expires_in and expires_in > 0:
            expires_at = obtained_at + expires_in
        else:
            expires_at_raw = token_payload.get("expires_at")
            try:
                if expires_at_raw:
                    expires_at = float(expires_at_raw)
            except (TypeError, ValueError):
                expires_at = None

        auth_record: Dict[str, Any] = {}
        if access_token:
            auth_record["access_token"] = access_token
        if refresh_token:
            auth_record["refresh_token"] = refresh_token
        if expires_in and expires_in > 0:
            auth_record["expires_in"] = int(expires_in)
        if expires_at:
            auth_record["expires_at"] = float(expires_at)
        auth_record["obtained_at"] = obtained_at

        scope = token_payload.get("scope")
        if isinstance(scope, str) and scope.strip():
            auth_record["scope"] = scope.strip()

        token_type = token_payload.get("token_type")
        if isinstance(token_type, str) and token_type.strip():
            auth_record["token_type"] = token_type.strip()

        self._azure_auth = auth_record
        self.azure_token = access_token if access_token else None
        self._azure_refresh_failure_ts = 0.0

        if hasattr(self.plugin_settings, "set_azure_auth"):
            self.plugin_settings.set_azure_auth(auth_record)

        return auth_record

    def _refresh_azure_token(
        self, auth_record: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        refresh_token = (
            auth_record.get("refresh_token") if isinstance(auth_record, dict) else None
        )
        if not isinstance(refresh_token, str) or not refresh_token.strip():
            logger.warning(
                "Azure token refresh requested but no refresh token is stored."
            )
            return None

        now = time.time()
        if now - self._azure_refresh_failure_ts < 60:
            logger.debug("Skipping Azure token refresh due to recent failure.")
            return None

        payload = {
            "grant_type": "refresh_token",
            "client_id": AZURE_CLI_CLIENT_ID,
            "refresh_token": refresh_token,
            "scope": AZURE_SCOPE,
        }

        try:
            response = requests.post(AZURE_TOKEN_URL, data=payload, timeout=15)
            response.raise_for_status()
            token_data = response.json()
        except requests.RequestException as exc:
            self._azure_refresh_failure_ts = now
            logger.warning("Failed to refresh Azure token: %s", exc)
            return None
        except ValueError as exc:
            self._azure_refresh_failure_ts = now
            logger.warning("Azure token refresh returned invalid JSON: %s", exc)
            return None

        token_dict = dict(token_data)
        token_dict.setdefault("refresh_token", refresh_token)
        token_dict["obtained_at"] = time.time()

        updated = self._store_azure_auth(token_dict)
        if updated:
            logger.info("Azure access token refreshed successfully.")
            self._azure_refresh_failure_ts = 0.0
        else:
            self._azure_refresh_failure_ts = now

        return updated

    def worker_supervisor(self):
        """The local worker's supervisor, created on first local use (not at initGui).

        Chunk 2's constructor (wave-1 request [1]). The launch spec is built per launch from
        ``PluginSettings.runtime_settings()`` (chunk 5 request [0]), so Runtime settings
        changed in Settings apply to the next start. Callers start it (``start()``, then
        ``endpoint`` in state ``ready``); ``unload()`` stops it.
        """
        if self._worker_supervisor is None:
            from qgis.core import QgsApplication

            from .runtime import WorkerSupervisor, build_launch_spec, qgis_private_prefixes
            from .runtime.qt import QProcessTransport, QtScheduler

            work_dir = self._worker_work_dir()

            def spec_factory():
                spec, _env = build_launch_spec(
                    self.plugin_settings.runtime_settings(),
                    work_dir=work_dir,
                    private_prefixes=qgis_private_prefixes(extra=[QgsApplication.prefixPath()]),
                )
                return spec

            self._worker_supervisor = WorkerSupervisor(
                spec_factory,
                QProcessTransport,
                QtScheduler(),
                listener=self.worker_signals(),
            )
        return self._worker_supervisor

    def worker_capabilities(self) -> Optional[Dict[str, str]]:
        """The ready local worker's Capabilities, or None when no worker is ready.

        Reads what the worker announced when it became ready; starts nothing. The Local
        tab offers the model classes listed there (model_selection.offered_model_classes).
        """
        supervisor = self._worker_supervisor
        if supervisor is None:
            return None
        from .runtime import READY

        info = supervisor.ready_info if supervisor.state == READY else None
        return dict(info.capabilities) if info is not None else None

    def worker_signals(self):
        """The supervisor's Qt signals (``runtime.qt.SupervisorSignals``); created on first use.

        Separate from the supervisor so the Settings dialog can follow the worker state
        before any worker was needed. Creating it starts nothing.
        """
        if self._worker_signals is None:
            from .runtime.qt import SupervisorSignals

            self._worker_signals = SupervisorSignals()
        return self._worker_signals

    @staticmethod
    def _worker_work_dir() -> str:
        """Private working directory under the QGIS profile (sys.path[0] of the worker under -m)."""
        from qgis.core import QgsApplication

        path = os.path.join(QgsApplication.qgisSettingsDirPath(), "nxmndr", "worker")
        os.makedirs(path, mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)
        return path

    def unload(self):
        """Clean up resources and remove the dock widget and menu from the main window."""
        if self.dock_widget:
            # Clean up workflow manager before closing dock
            if hasattr(self, "workflow_manager") and self.workflow_manager:
                self.workflow_manager.cleanup()
            self.main_window.removeDockWidget(self.dock_widget)
            self.dock_widget.close()
        if self._worker_supervisor is not None:
            # Bounded: at most shutdown_s + kill_s + 5 s (chunk 2's Timeouts), then no child remains.
            try:
                self._worker_supervisor.stop()
            except Exception as exc:  # unload must continue
                logger.warning("Worker shutdown at unload failed: %s", exc)
            self._worker_supervisor = None
            self._worker_signals = None
        if self.quick_labels_dock_widget:
            self.main_window.removeDockWidget(self.quick_labels_dock_widget)
            self.quick_labels_dock_widget.close()
        # Remove the Models menu if it exists
        if hasattr(self, "menu") and self.menu:
            self.main_window.menuBar().removeAction(self.menu.menuAction())
            self.menu = None

    def show_panel(self):
        """Show the main model browser panel."""
        logger.debug("show_panel called: Attempting to show/create model browser panel")
        if self.dock_widget is None:
            logger.debug("Creating model browser panel")
            # Create the dock widget
            self.dock_widget = QDockWidget("Model Browser", self.main_window)
            self.dock_widget.setObjectName("ModelBrowserDockWidget")
            self.dock_widget.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)

            # Create main container
            main_widget = QWidget()
            main_widget.setObjectName("ModelBrowserMainWidget")
            layout = QVBoxLayout(main_widget)
            layout.setSpacing(10)
            layout.setContentsMargins(10, 10, 10, 10)

            # Import and create our workflow manager widget (lazy: not on the load path)
            from .widgets.workflow_manager import WorkflowManagerWidget

            self.workflow_manager = WorkflowManagerWidget(
                parent=main_widget,
                iface=self.iface,
                settings=self.plugin_settings,
                worker_supervisor=self.worker_supervisor,
                worker_capabilities=self.worker_capabilities,
            )
            layout.addWidget(self.workflow_manager)

            logger.debug("Added WorkflowManagerWidget to main layout")
            # Set the dock widget's content
            self.dock_widget.setWidget(main_widget)
            self.main_window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_widget)
            logger.debug("Model browser panel created and shown")
        else:
            logger.debug("Dock widget already exists, showing it")
            self.dock_widget.show()
        # Do not remove the menu when showing the panel; only remove in unload()

    def show_settings_dialog(self, focus_tab: Optional[str] = None):
        """Open the plugin settings dialog and refresh dependent widgets."""

        if isinstance(focus_tab, bool):  # triggered signal passes a bool
            focus_tab = None

        dialog = PluginSettingsDialog(
            self.main_window,
            settings=self.plugin_settings,
            on_login_huggingface=self.login_huggingface,
            on_login_openai=self.login_openai,
            on_login_azure=self.login_azure_foundry,
            initial_tab=focus_tab,
            worker_supervisor=self.worker_supervisor,
            worker_signals=self.worker_signals(),
            azure_token_provider=self.get_azure_token,
        )
        result = dialog.exec()
        self._restore_azure_auth()
        self.provider_registry = initialize_provider_registry(self.plugin_settings)
        if hasattr(self, "workflow_manager") and getattr(
            self, "workflow_manager", None
        ):
            try:
                self.workflow_manager.refresh_from_settings()
            except AttributeError:
                pass

        if result == QDialog.DialogCode.Accepted:
            logger.debug("Plugin settings dialog accepted; notifying widgets")
            if self.quick_labels_widget:
                self.quick_labels_widget.on_settings_changed()
            return True

        logger.debug("Plugin settings dialog dismissed")
        return False

    def show_quick_labels_panel(self):
        """Show the quick labels panel."""
        try:
            logger.debug(
                "show_quick_labels_panel called: Attempting to show/create quick labels panel"
            )
            if self.quick_labels_dock_widget is None:
                logger.debug("Creating quick labels panel")

                # Create the dock widget
                logger.debug("Creating QDockWidget")
                self.quick_labels_dock_widget = QDockWidget(
                    "Quick Labels", self.main_window
                )
                self.quick_labels_dock_widget.setObjectName("QuickLabelsDockWidget")
                self.quick_labels_dock_widget.setAllowedAreas(
                    Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
                )

                # Create the quick labels widget (lazy: not on the load path)
                logger.debug("Creating QuickLabelsWidget")
                from .widgets.quick_labels_widget import QuickLabelsWidget

                self.quick_labels_widget = QuickLabelsWidget(
                    parent=self.quick_labels_dock_widget,
                    iface=self.iface,
                    settings=self.plugin_settings,
                    open_settings_callback=self.show_settings_dialog,
                    azure_token_provider=self.get_azure_token,
                    worker_supervisor=self.worker_supervisor,
                )
                logger.debug("QuickLabelsWidget created successfully")

                # Set the dock widget's content
                logger.debug("Setting dock widget content")
                self.quick_labels_dock_widget.setWidget(self.quick_labels_widget)
                self.main_window.addDockWidget(
                    Qt.DockWidgetArea.RightDockWidgetArea, self.quick_labels_dock_widget
                )
                logger.debug("Quick labels panel created and added to main window")

            # Show the dock widget
            logger.debug("Showing quick labels dock widget")
            self.quick_labels_dock_widget.show()
            logger.debug("Quick labels panel shown successfully")

        except Exception as e:
            logger.error(f"Error creating/showing quick labels panel: {e}")
            logger.error(f"Exception type: {type(e).__name__}")
            import traceback

            logger.error(f"Traceback: {traceback.format_exc()}")
            QMessageBox.critical(
                self.main_window,
                "Error",
                f"Failed to show Quick Labels panel: {str(e)}",
            )

    def _on_model_selected(self, model_info):
        """Handle model selection from any source."""
        logger.debug(f"Model selected: {model_info}")
        self.modelSelected.emit(str(model_info))

    def show_error(self, message):
        """Show an error message in the UI."""
        logger.error(message)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setSpacing(10)

        # Error message label
        error_label = QLabel(message)
        error_label.setStyleSheet("color: red;")
        error_label.setWordWrap(True)
        layout.addWidget(error_label)

        # Search bar (optional, for UI consistency)
        search_layout = QHBoxLayout()
        search_input = QLineEdit()
        search_input.setPlaceholderText("Search HuggingFace models...")
        search_button = QPushButton("Search")
        search_layout.addWidget(search_input)
        search_layout.addWidget(search_button)
        layout.addLayout(search_layout)

        # Results area with scroll (empty for error)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        empty_results = QWidget()
        scroll.setWidget(empty_results)
        layout.addWidget(scroll)

        # Pagination controls (disabled for error)
        pagination = QHBoxLayout()
        prev_button = QPushButton("Previous")
        next_button = QPushButton("Next")
        page_label = QLabel("Page 1")
        prev_button.setEnabled(False)
        next_button.setEnabled(False)
        pagination.addWidget(prev_button)
        pagination.addWidget(page_label)
        pagination.addWidget(next_button)
        layout.addLayout(pagination)

        layout.addStretch()
        return page

    def create_url_page(self):
        """Create the URL input page."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setSpacing(10)

        # URL input
        url_input = QLineEdit()
        url_input.setPlaceholderText("Enter model weights URL...")
        layout.addWidget(url_input)

        # Load button
        load_button = QPushButton("Load Model")
        layout.addWidget(load_button)

        # Status label
        status_label = QLabel()
        status_label.setWordWrap(True)
        layout.addWidget(status_label)

        layout.addStretch()
        return page

    def create_local_page(self):
        """Create the local file selection page."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setSpacing(10)

        # File selection button
        select_button = QPushButton("Select Model File")
        layout.addWidget(select_button)

        # Status label
        status_label = QLabel()
        status_label.setWordWrap(True)
        layout.addWidget(status_label)

        layout.addStretch()
        return page
