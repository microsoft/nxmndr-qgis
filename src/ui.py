# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import time
from typing import Any, Dict, Optional

import requests
from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAction,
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

from .debug_state import is_debug_mode, set_debug_mode
from .qgis_logging import get_qgis_logger
from .plugin_settings import PluginSettings
from .provider_registry import initialize_provider_registry
from .widgets import WorkflowManagerWidget, QuickLabelsWidget
from .widgets.huggingface import HuggingFaceLoginDialog
from .widgets.azure.azure_login_dialog import (
    AzureLoginDialog,
    AZURE_TOKEN_URL,
    AZURE_CLI_CLIENT_ID,
    AZURE_SCOPE,
)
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
        self.debug_mode = is_debug_mode()
        self.debug_action = None
        self.controller = None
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
        self.settings_action.triggered.connect(self.show_settings_dialog)
        self.menu.addAction(self.settings_action)

        # Add debug mode checkbox
        self.debug_action = QAction("Debug mode", self.main_window)
        self.debug_action.setCheckable(True)
        self.debug_action.setChecked(self.debug_mode)
        self.debug_action.toggled.connect(self.set_debug_mode)
        self.menu.addAction(self.debug_action)
        self.menu.show()
        menu_bar.repaint()

    def login_huggingface(self, parent=None):
        logger.info("HuggingFace login flow started")
        parent_widget = parent if isinstance(parent, QWidget) else self.main_window

        dialog = HuggingFaceLoginDialog(parent_widget)
        captured_token = {"value": None}

        def _store_token(token: str) -> None:
            captured_token["value"] = token

        dialog.token_received.connect(_store_token)
        result = dialog.exec_()

        token_value = captured_token["value"]
        if result == QDialog.Accepted and token_value:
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

    def login_azure_foundry(self, parent=None):
        logger.info("Azure AI Foundry login flow started")
        parent_widget = parent if isinstance(parent, QWidget) else self.main_window
        dlg = AzureLoginDialog(parent_widget)
        dlg.token_received.connect(self.set_azure_token)
        result = dlg.exec_()
        if result == QDialog.Accepted:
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

    def set_debug_mode(self, checked):
        self.debug_mode = bool(checked)
        set_debug_mode(self.debug_mode)
        logger.info(f"Debug mode set to {self.debug_mode}")
        if self.controller:
            self.controller.debug_mode = self.debug_mode

    def unload(self):
        """Clean up resources and remove the dock widget and menu from the main window."""
        if self.dock_widget:
            # Clean up workflow manager before closing dock
            if hasattr(self, "workflow_manager") and self.workflow_manager:
                self.workflow_manager.cleanup()
            self.main_window.removeDockWidget(self.dock_widget)
            self.dock_widget.close()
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
            self.dock_widget.setAllowedAreas(Qt.RightDockWidgetArea)

            # Create main container
            main_widget = QWidget()
            main_widget.setObjectName("ModelBrowserMainWidget")
            layout = QVBoxLayout(main_widget)
            layout.setSpacing(10)
            layout.setContentsMargins(10, 10, 10, 10)

            # Import and create our workflow manager widget
            self.workflow_manager = WorkflowManagerWidget(
                parent=main_widget,
                iface=self.iface,
                debug_mode=is_debug_mode(),
                settings=self.plugin_settings,
                azure_token_provider=self.get_azure_token,
                open_settings_callback=self.show_settings_dialog,
            )
            layout.addWidget(self.workflow_manager)

            logger.debug("Added WorkflowManagerWidget to main layout")
            # Set the dock widget's content
            self.dock_widget.setWidget(main_widget)
            self.main_window.addDockWidget(Qt.RightDockWidgetArea, self.dock_widget)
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
            on_login_azure=self.login_azure_foundry,
            initial_tab=focus_tab,
        )
        result = dialog.exec_()
        self._restore_azure_auth()
        self.provider_registry = initialize_provider_registry(self.plugin_settings)
        if hasattr(self, "workflow_manager") and getattr(
            self, "workflow_manager", None
        ):
            try:
                self.workflow_manager.refresh_from_settings()
            except AttributeError:
                pass

        if result == QDialog.Accepted:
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
                    Qt.RightDockWidgetArea | Qt.LeftDockWidgetArea
                )

                # Create the quick labels widget
                logger.debug("Creating QuickLabelsWidget")
                self.quick_labels_widget = QuickLabelsWidget(
                    parent=self.quick_labels_dock_widget,
                    iface=self.iface,
                    settings=self.plugin_settings,
                    open_settings_callback=self.show_settings_dialog,
                    azure_token_provider=self.get_azure_token,
                )
                logger.debug("QuickLabelsWidget created successfully")

                # Set the dock widget's content
                logger.debug("Setting dock widget content")
                self.quick_labels_dock_widget.setWidget(self.quick_labels_widget)
                self.main_window.addDockWidget(
                    Qt.RightDockWidgetArea, self.quick_labels_dock_widget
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
        layout.setAlignment(Qt.AlignTop)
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
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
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
        layout.setAlignment(Qt.AlignTop)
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
        layout.setAlignment(Qt.AlignTop)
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
