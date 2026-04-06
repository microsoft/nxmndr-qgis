# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from typing import Callable, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PyQt5.QtCore import pyqtSignal, QThread, QObject, Qt
from PyQt5.QtWidgets import (
    QVBoxLayout,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QSizePolicy,
    QProgressBar,
    QMessageBox,
    QGroupBox,
    QFormLayout,
)

from ... import style
from ...qgis_logging import get_qgis_logger

aifoundry_logger = get_qgis_logger("nxmndr.AzureAIFoundryWidget")


class TokenExpiredError(Exception):
    """Raised when Azure reports that the access token is invalid or expired."""


class AzureResourceFetcher(QObject):
    """Worker class to fetch Azure AI Foundry resources in a separate thread."""

    resources_fetched = pyqtSignal(
        dict
    )  # subscription_id -> {resource_groups: [...], deployments: [...]}
    error_occurred = pyqtSignal(str)

    def __init__(self, access_token: str, parent=None):
        super().__init__(parent)
        self.access_token = access_token
        self._cancelled = False
        self._session = requests.Session()
        retry_config = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods={"GET"},
        )
        adapter = HTTPAdapter(max_retries=retry_config)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def _validate_response(self, response: requests.Response, *, action: str) -> None:
        """Raise helpful errors for non-success responses."""
        if response.status_code == 401:
            raise TokenExpiredError(
                f"Azure authentication expired while attempting to {action}."
            )
        if response.status_code != 200:
            raise Exception(
                f"Failed to {action}: {response.status_code} - {response.text}"
            )

    def cancel(self):
        self._cancelled = True
        try:
            self._session.close()
        except Exception:  # pragma: no cover - defensive
            pass

    def fetch_resources(self):
        """Fetch subscriptions, resource groups, and AI Foundry deployments."""
        try:
            headers = {
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json",
            }

            # Get subscriptions
            subscriptions_url = (
                "https://management.azure.com/subscriptions?api-version=2020-01-01"
            )
            aifoundry_logger.debug(f"Fetching subscriptions from: {subscriptions_url}")

            response = self._session.get(subscriptions_url, headers=headers, timeout=30)
            self._validate_response(response, action="fetch subscriptions")

            subscriptions = response.json().get("value", [])
            aifoundry_logger.debug(f"Found {len(subscriptions)} subscriptions")

            results = {}

            for subscription in subscriptions:
                if self._cancelled:
                    return

                sub_id = subscription["subscriptionId"]
                sub_name = subscription["displayName"]
                aifoundry_logger.debug(
                    f"Processing subscription: {sub_name} ({sub_id})"
                )

                # Get resource groups for this subscription
                rg_url = f"https://management.azure.com/subscriptions/{sub_id}/resourceGroups?api-version=2021-04-01"
                rg_response = self._session.get(rg_url, headers=headers, timeout=30)

                resource_groups = []
                ai_foundry_resources = []

                if rg_response.status_code == 401:
                    raise TokenExpiredError(
                        f"Azure authentication expired while fetching resource groups for subscription {sub_name}."
                    )
                if rg_response.status_code == 200:
                    resource_groups = rg_response.json().get("value", [])
                    aifoundry_logger.debug(
                        f"Found {len(resource_groups)} resource groups in subscription {sub_name}"
                    )

                    # Look for AI Foundry resources (Machine Learning workspaces)
                    ml_url = f"https://management.azure.com/subscriptions/{sub_id}/providers/Microsoft.MachineLearningServices/workspaces?api-version=2023-04-01"
                    ml_response = self._session.get(ml_url, headers=headers, timeout=30)

                    if ml_response.status_code == 401:
                        raise TokenExpiredError(
                            f"Azure authentication expired while listing ML workspaces for subscription {sub_name}."
                        )
                    if ml_response.status_code == 200:
                        workspaces = ml_response.json().get("value", [])
                        aifoundry_logger.debug(
                            f"Found {len(workspaces)} ML workspaces in subscription {sub_name}"
                        )

                        for workspace in workspaces:
                            if self._cancelled:
                                return

                            workspace_name = workspace["name"]
                            workspace_id = workspace.get("id", "")
                            try:
                                resource_group = workspace_id.split("/")[4]
                            except IndexError:
                                resource_group = ""

                            endpoints_url = (
                                f"https://management.azure.com/subscriptions/{sub_id}/resourceGroups/{resource_group}"
                                f"/providers/Microsoft.MachineLearningServices/workspaces/{workspace_name}/onlineEndpoints?api-version=2023-04-01"
                            )

                            try:
                                endpoints_response = self._session.get(
                                    endpoints_url, headers=headers, timeout=30
                                )
                                if endpoints_response.status_code == 401:
                                    raise TokenExpiredError(
                                        "Azure authentication expired while fetching online endpoints."
                                    )
                                if endpoints_response.status_code != 200:
                                    aifoundry_logger.warning(
                                        "Failed to fetch online endpoints for workspace %s (HTTP %s)",
                                        workspace_name,
                                        endpoints_response.status_code,
                                    )
                                    continue
                                endpoints = endpoints_response.json().get("value", [])
                                aifoundry_logger.debug(
                                    "Found %d online endpoints in workspace %s",
                                    len(endpoints),
                                    workspace_name,
                                )

                                for endpoint in endpoints:
                                    if self._cancelled:
                                        return
                                    endpoint_name = endpoint.get("name", "")
                                    endpoint_props = (
                                        endpoint.get("properties", {}) or {}
                                    )
                                    endpoint_url = endpoint_props.get("scoringUri", "")
                                    traffic = endpoint_props.get("traffic", {}) or {}
                                    deployments = []
                                    deployments_url = (
                                        f"https://management.azure.com/subscriptions/{sub_id}/resourceGroups/{resource_group}"
                                        f"/providers/Microsoft.MachineLearningServices/workspaces/{workspace_name}"
                                        f"/onlineEndpoints/{endpoint_name}/deployments?api-version=2023-04-01"
                                    )
                                    try:
                                        dep_response = self._session.get(
                                            deployments_url, headers=headers, timeout=30
                                        )
                                        if dep_response.status_code == 401:
                                            raise TokenExpiredError(
                                                "Azure authentication expired while fetching endpoint deployments."
                                            )
                                        if dep_response.status_code != 200:
                                            aifoundry_logger.warning(
                                                "Failed to fetch deployments for endpoint %s (HTTP %s)",
                                                endpoint_name,
                                                dep_response.status_code,
                                            )
                                        else:
                                            dep_items = dep_response.json().get(
                                                "value", []
                                            )
                                            for deployment in dep_items:
                                                if self._cancelled:
                                                    return
                                                dep_props = (
                                                    deployment.get("properties", {})
                                                    or {}
                                                )
                                                model_details = (
                                                    dep_props.get("model", {}) or {}
                                                )
                                                deployments.append(
                                                    {
                                                        "name": deployment.get(
                                                            "name", ""
                                                        ),
                                                        "model_name": model_details.get(
                                                            "name", ""
                                                        ),
                                                        "model_version": model_details.get(
                                                            "version", ""
                                                        ),
                                                        "traffic_percentage": traffic.get(
                                                            deployment.get("name", ""),
                                                            0,
                                                        ),
                                                    }
                                                )
                                    except Exception as dep_error:
                                        aifoundry_logger.warning(
                                            "Error retrieving deployments for endpoint %s: %s",
                                            endpoint_name,
                                            dep_error,
                                        )
                                    ai_foundry_resources.append(
                                        {
                                            "endpoint_name": endpoint_name,
                                            "workspace": workspace_name,
                                            "resource_group": resource_group,
                                            "endpoint_url": endpoint_url,
                                            "subscription_id": sub_id,
                                            "subscription_name": sub_name,
                                            "deployments": deployments,
                                            "location": endpoint.get("location", ""),
                                        }
                                    )
                            except Exception as endpoint_error:
                                aifoundry_logger.warning(
                                    "Failed to fetch endpoints for workspace %s: %s",
                                    workspace_name,
                                    endpoint_error,
                                )
                else:
                    aifoundry_logger.warning(
                        f"Failed to fetch resource groups for subscription {sub_name}: {rg_response.status_code}"
                    )

                results[sub_id] = {
                    "subscription_name": sub_name,
                    "resource_groups": [rg["name"] for rg in resource_groups],
                    "ai_foundry_resources": ai_foundry_resources,
                }

            self.resources_fetched.emit(results)

        except TokenExpiredError as expired:
            if self._cancelled:
                return
            aifoundry_logger.info(
                "Azure token expired while fetching resources: %s", expired
            )
            self.error_occurred.emit(f"TOKEN_EXPIRED::{expired}")
        except requests.exceptions.RequestException as req_exc:
            if self._cancelled:
                return
            aifoundry_logger.error(f"Network error fetching Azure resources: {req_exc}")
            friendly = (
                "Unable to reach Azure management endpoints. "
                "Check network connectivity, VPN/proxy configuration, and that outbound HTTPS (TCP 443) to management.azure.com is permitted."
            )
            self.error_occurred.emit(f"{friendly}\n\nDetails: {req_exc}")
        except Exception as e:
            if self._cancelled:
                return
            aifoundry_logger.error(f"Error fetching Azure resources: {e}")
            self.error_occurred.emit(str(e))
        finally:
            try:
                self._session.close()
            except Exception:  # pragma: no cover - defensive
                pass


class AzureAIFoundryWidget(QWidget):
    """Widget for remote inference using Azure AI Foundry."""

    model_selected = pyqtSignal(dict)

    def __init__(
        self,
        parent=None,
        token_provider: Optional[Callable[[], Optional[str]]] = None,
        open_settings_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        aifoundry_logger.debug("Initializing AzureAIFoundryWidget")

        # External integrations
        self.token_provider = token_provider
        self.open_settings_callback = open_settings_callback

        # Internal state
        self.access_token: Optional[str] = None
        self.azure_resources: dict = {}
        self._fetcher_thread: Optional[QThread] = None
        self._fetcher_worker: Optional[AzureResourceFetcher] = None
        self._is_active_tab: bool = False
        self._activation_initialized: bool = False
        self._pending_settings_refresh: bool = True
        self._token_expired: bool = False

        self.setup_ui()
        self._set_inactive_state()

        aifoundry_logger.debug("AzureAIFoundryWidget initialization complete")

    def setup_ui(self):
        style.apply_plugin_styles(self)

        layout = QVBoxLayout()
        self.setLayout(layout)

        # Authentication section
        auth_group = QGroupBox("Authentication")
        auth_group.setStyleSheet(
            f"QGroupBox::title {{ {style.section_title_style()} }}"
        )
        auth_layout = QVBoxLayout(auth_group)

        self.refresh_button = QPushButton("Refresh Azure Resources")
        self.refresh_button.clicked.connect(self._on_refresh_clicked)
        self.refresh_button.setStyleSheet(style.button_style())
        auth_layout.addWidget(self.refresh_button)
        self.refresh_button.setVisible(False)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setFormat("%p%")
        auth_layout.addWidget(self.progress_bar)

        self.auth_status_label = QLabel("Checking Azure login status…")
        self.auth_status_label.setStyleSheet(style.control_label_style())
        auth_layout.addWidget(self.auth_status_label)

        if callable(self.open_settings_callback):
            self.open_settings_button = QPushButton("Open Authentication Settings")
            self.open_settings_button.clicked.connect(self._on_open_settings)
            self.open_settings_button.setStyleSheet(style.button_style())
            auth_layout.addWidget(self.open_settings_button)
        else:
            self.open_settings_button = None

        layout.addWidget(auth_group)

        # Resources section (hidden until authenticated)
        self.resources_group = QGroupBox("Azure AI Foundry Resources")
        self.resources_group.setStyleSheet(
            f"QGroupBox::title {{ {style.section_title_style()} }}"
        )
        resources_layout = QFormLayout(self.resources_group)

        # Subscription selection
        self.subscription_combo = QComboBox()
        self.subscription_combo.setEnabled(False)
        self._configure_combo(self.subscription_combo, min_chars=16)
        self.subscription_combo.currentTextChanged.connect(
            self._on_subscription_changed
        )
        resources_layout.addRow("Subscription:", self.subscription_combo)

        # Endpoint selection
        self.deployment_combo = QComboBox()
        self.deployment_combo.setEnabled(False)
        self._configure_combo(self.deployment_combo, min_chars=18)
        self.deployment_combo.currentTextChanged.connect(self._on_deployment_changed)
        resources_layout.addRow("Endpoint:", self.deployment_combo)

        # Deployment selection within endpoint
        self.model_combo = QComboBox()
        self.model_combo.setEnabled(False)
        self._configure_combo(self.model_combo, min_chars=18)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        resources_layout.addRow("Deployment / Model:", self.model_combo)

        # Endpoint URL (auto-populated)
        self.endpoint_label = QLabel("Endpoint will be populated automatically")
        self.endpoint_label.setStyleSheet(
            style.compose_styles(
                style.color_rule("gray"),
                style.italic_rule(),
                style.font_rule(),
            )
        )
        resources_layout.addRow("Endpoint URL:", self.endpoint_label)

        layout.addWidget(self.resources_group)
        self.resources_group.setVisible(False)

        # Selection section
        self.selection_group = QGroupBox("Model Selection")
        self.selection_group.setStyleSheet(
            f"QGroupBox::title {{ {style.section_title_style()} }}"
        )
        selection_layout = QVBoxLayout(self.selection_group)

        # Select button
        self.select_button = QPushButton("Select Azure Model")
        self.select_button.clicked.connect(self._on_select)
        self.select_button.setEnabled(False)
        self.select_button.setStyleSheet(style.button_style())
        selection_layout.addWidget(self.select_button)

        layout.addWidget(self.selection_group)
        self.selection_group.setVisible(False)
        layout.addStretch()

    def _set_inactive_state(self) -> None:
        """Prepare the widget for when the tab is not yet activated."""
        self._clear_resource_lists()
        self.resources_group.setVisible(False)
        self.selection_group.setVisible(False)
        self.refresh_button.setVisible(False)
        self.refresh_button.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.auth_status_label.setText(
            "Select the Azure AI Foundry tab to load your Azure resources."
        )
        self.auth_status_label.setVisible(True)
        if self.open_settings_button:
            self.open_settings_button.setVisible(False)

    def on_tab_activated(self) -> None:
        """Called by the parent when the Azure tab becomes active."""
        self._is_active_tab = True
        initial_activation = not self._activation_initialized
        if initial_activation:
            self._activation_initialized = True

        should_force = self._pending_settings_refresh or initial_activation
        if should_force:
            self._pending_settings_refresh = False
            self._refresh_auth_state(initial=initial_activation, force_fetch=True)
        else:
            self._refresh_auth_state()

    def on_tab_deactivated(self) -> None:
        """Called by the parent when the Azure tab is no longer active."""
        self._is_active_tab = False

    def _on_refresh_clicked(self) -> None:
        """Refresh Azure authentication state and reload resources."""
        aifoundry_logger.debug("Refresh button clicked; re-checking Azure token")
        self._pending_settings_refresh = False
        self._refresh_auth_state(force_fetch=True)

    def _on_open_settings(self) -> None:
        """Open the plugin settings dialog for Azure authentication."""
        if not callable(self.open_settings_callback):
            return

        try:
            try:
                self.open_settings_callback("authentication")
            except TypeError:
                self.open_settings_callback()
        except Exception as exc:  # pragma: no cover - UI feedback only
            aifoundry_logger.error(f"Failed to open settings dialog: {exc}")
            QMessageBox.warning(
                self,
                "Settings Error",
                "Unable to open the settings dialog. Please try again.",
            )
        finally:
            # Give the main loop a moment, then refresh token state
            self._pending_settings_refresh = True
            if self._is_active_tab:
                self._pending_settings_refresh = False
                self._refresh_auth_state(force_fetch=True)

    def _current_token(self) -> Optional[str]:
        """Retrieve the current Azure token from the provider."""
        if not callable(self.token_provider):
            return None

        try:
            token = self.token_provider()
        except Exception as exc:
            aifoundry_logger.error(f"Azure token provider raised an error: {exc}")
            return None

        if not token:
            return None

        token_str = str(token).strip()
        return token_str or None

    def _refresh_auth_state(
        self, *, initial: bool = False, force_fetch: bool = False
    ) -> None:
        token = self._current_token()
        token_changed = token != self.access_token
        if token_changed:
            self._token_expired = False
        self.access_token = token
        self.progress_bar.setFormat("%p%")

        if not token:
            self._token_expired = False
            status_msg = (
                "Not signed in. Use Settings > Authentication to log in to Azure."
            )
            self.auth_status_label.setText(status_msg)
            self.auth_status_label.setVisible(True)
            if self.open_settings_button:
                self.open_settings_button.setVisible(True)
            self.refresh_button.setEnabled(True)
            self.refresh_button.setVisible(False)
            self.progress_bar.setVisible(False)
            self.resources_group.setVisible(False)
            self.selection_group.setVisible(False)
            self._clear_resource_lists()
            return

        if self._token_expired and not token_changed and not force_fetch:
            self._show_token_expired_ui(
                "Azure sign-in expired. Open Authentication Settings to sign in again."
            )
            return

        self.auth_status_label.setText("Signed in via Settings")
        self.auth_status_label.setVisible(False)
        if self.open_settings_button:
            self.open_settings_button.setVisible(False)
        self.refresh_button.setVisible(True)
        self.refresh_button.setEnabled(True)
        self.resources_group.setVisible(True)
        self.selection_group.setVisible(True)
        self.progress_bar.setVisible(False)

        should_fetch = (
            token_changed or force_fetch or initial or not self.azure_resources
        )
        if should_fetch:
            self._fetch_azure_resources()
        else:
            self.refresh_button.setEnabled(True)

    def _show_token_expired_ui(self, message: str) -> None:
        """Update UI when Azure reports that the token has expired."""
        self._token_expired = True
        self._clear_resource_lists()
        self.resources_group.setVisible(False)
        self.selection_group.setVisible(False)
        self.refresh_button.setVisible(True)
        self.refresh_button.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFormat("%p%")
        self.auth_status_label.setText(message)
        self.auth_status_label.setVisible(True)
        if self.open_settings_button:
            self.open_settings_button.setVisible(True)

    def _clear_resource_lists(self) -> None:
        """Reset combo boxes and labels to their default state."""
        self.azure_resources = {}
        self.subscription_combo.clear()
        self.subscription_combo.addItem("Select a subscription...", None)
        self.subscription_combo.setEnabled(False)

        self.deployment_combo.clear()
        self.deployment_combo.addItem("Select an endpoint...", None)
        self.deployment_combo.setEnabled(False)

        self.model_combo.clear()
        self.model_combo.addItem("Select a deployment...", None)
        self.model_combo.setEnabled(False)

        self.endpoint_label.setText("Endpoint will be populated automatically")
        self.endpoint_label.setStyleSheet(
            style.compose_styles(
                style.color_rule("gray"),
                style.italic_rule(),
                style.font_rule(),
            )
        )
        self.select_button.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFormat("%p%")

    def _configure_combo(self, combo: QComboBox, *, min_chars: int = 16) -> None:
        combo.setStyleSheet(style.combo_box_style())
        combo.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Fixed)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(min_chars)
        combo.setMinimumWidth(0)
        view = combo.view()
        if view is not None and view.minimumWidth() < 240:
            view.setMinimumWidth(240)

    def _fetch_azure_resources(self):
        """Fetch Azure AI Foundry resources in background."""
        if not self.access_token:
            aifoundry_logger.debug("No Azure token available; skipping resource fetch")
            self.refresh_button.setEnabled(True)
            self.refresh_button.setVisible(True)
            self.progress_bar.setVisible(False)
            self.progress_bar.setFormat("%p%")
            return

        # Show progress
        self.refresh_button.setVisible(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate progress
        self.progress_bar.setFormat("Refreshing Azure Resources")
        self.refresh_button.setEnabled(False)

        # Disable controls while loading
        self.subscription_combo.setEnabled(False)
        self.deployment_combo.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.select_button.setEnabled(False)

        # Clean up previous worker
        self._cleanup_fetcher()

        # Create worker and thread
        self._fetcher_worker = AzureResourceFetcher(self.access_token)
        self._fetcher_thread = QThread()

        # Connect signals
        self._fetcher_worker.moveToThread(self._fetcher_thread)
        self._fetcher_thread.started.connect(self._fetcher_worker.fetch_resources)
        self._fetcher_worker.resources_fetched.connect(self._on_resources_fetched)
        self._fetcher_worker.error_occurred.connect(self._on_fetch_error)
        self._fetcher_thread.finished.connect(self._fetcher_thread.deleteLater)

        # Start the thread
        self._fetcher_thread.start()

    def _cleanup_fetcher(self):
        """Clean up the resource fetcher thread and worker."""
        if self._fetcher_worker:
            self._fetcher_worker.cancel()
            self._fetcher_worker = None
        if self._fetcher_thread and self._fetcher_thread.isRunning():
            self._fetcher_thread.quit()
            self._fetcher_thread.wait()
        self._fetcher_thread = None

    def _on_resources_fetched(self, resources: dict):
        """Handle successful resource fetching."""
        aifoundry_logger.debug(f"Received resources for {len(resources)} subscriptions")
        self._token_expired = False
        self.azure_resources = resources

        # Hide progress
        self.progress_bar.setVisible(False)
        self.progress_bar.setFormat("%p%")
        self.refresh_button.setVisible(True)
        self.refresh_button.setEnabled(True)

        # Populate subscription dropdown
        self.subscription_combo.clear()
        self.subscription_combo.addItem("Select a subscription...", None)
        self.model_combo.clear()
        self.model_combo.addItem("Select a deployment...", None)
        self.model_combo.setEnabled(False)

        for sub_id, sub_data in resources.items():
            sub_name = sub_data["subscription_name"]
            self.subscription_combo.addItem(f"{sub_name} ({sub_id})", sub_id)

        if len(resources) > 0:
            self.subscription_combo.setEnabled(True)
        else:
            aifoundry_logger.warning("No subscriptions found")
            QMessageBox.information(
                self,
                "No Subscriptions",
                "No Azure subscriptions were found. Please check your permissions.",
            )

    def _on_fetch_error(self, error_message: str):
        """Handle resource fetching errors."""
        aifoundry_logger.error(f"Error fetching Azure resources: {error_message}")
        self.progress_bar.setVisible(False)
        self.progress_bar.setFormat("%p%")
        self.refresh_button.setVisible(True)
        self.refresh_button.setEnabled(True)
        display_message = error_message
        if error_message.startswith("TOKEN_EXPIRED::"):
            display_message = error_message.split("::", 1)[1] or (
                "Azure authentication expired. Please sign in again."
            )
            self._show_token_expired_ui(
                "Azure sign-in expired. Open Authentication Settings to sign in again."
            )
            if self.open_settings_button:
                self.open_settings_button.setVisible(True)

            dialog = QMessageBox(self)
            dialog.setWindowTitle("Azure Authentication Expired")
            dialog.setIcon(QMessageBox.Information)
            dialog.setText(
                "Your Azure sign-in has expired. Open Authentication Settings to sign in again."
            )
            settings_button = dialog.addButton(
                "Open Authentication Settings", QMessageBox.ActionRole
            )
            dialog.addButton(QMessageBox.Ok)
            dialog.exec_()
            if dialog.clickedButton() is settings_button:
                self._on_open_settings()
            return

        self._clear_resource_lists()
        self.resources_group.setVisible(False)
        self.selection_group.setVisible(False)
        self.auth_status_label.setText(
            "Failed to retrieve Azure resources. Use Refresh to try again."
        )
        self.auth_status_label.setVisible(True)
        if self.open_settings_button:
            self.open_settings_button.setVisible(True)

        QMessageBox.critical(
            self,
            "Error Fetching Resources",
            f"Failed to fetch Azure resources:\n\n{display_message}\n\n"
            "Please check your Azure permissions and try again.",
        )

    def _on_subscription_changed(self, text: str):
        """Handle subscription selection change."""
        current_data = self.subscription_combo.currentData()
        if not current_data:
            self.deployment_combo.clear()
            self.deployment_combo.setEnabled(False)
            self.model_combo.clear()
            self.model_combo.addItem("Select a deployment...", None)
            self.model_combo.setEnabled(False)
            return

        sub_id = current_data
        sub_data = self.azure_resources.get(sub_id, {})
        ai_resources = sub_data.get("ai_foundry_resources", [])

        # Populate deployment dropdown
        self.deployment_combo.clear()
        self.deployment_combo.addItem("Select an endpoint...", None)
        self.model_combo.clear()
        self.model_combo.addItem("Select a deployment...", None)
        self.model_combo.setEnabled(False)

        for resource in ai_resources:
            endpoint_name = (
                resource.get("endpoint_name")
                or resource.get("name")
                or "Unknown endpoint"
            )
            workspace_name = resource.get("workspace", "")
            if workspace_name:
                resource_name = f"{endpoint_name} ({workspace_name})"
            else:
                resource_name = endpoint_name
            self.deployment_combo.addItem(resource_name, resource)

        if len(ai_resources) > 0:
            self.deployment_combo.setEnabled(True)
        else:
            aifoundry_logger.warning(
                f"No AI Foundry resources found in subscription {sub_id}"
            )
            QMessageBox.information(
                self,
                "No AI Resources",
                "No Azure AI Foundry resources were found in the selected subscription.\n\n"
                "Please ensure you have ML workspaces with online endpoints deployed.",
            )

    def _on_deployment_changed(self, text: str):
        """Handle deployment selection change."""
        current_data = self.deployment_combo.currentData()
        if not current_data:
            self.endpoint_label.setText("Endpoint will be populated automatically")
            self.endpoint_label.setStyleSheet(
                style.compose_styles(
                    style.color_rule("gray"),
                    style.italic_rule(),
                    style.font_rule(),
                )
            )
            self.model_combo.clear()
            self.model_combo.addItem("Select a deployment...", None)
            self.model_combo.setEnabled(False)
            self.select_button.setEnabled(False)
            return

        resource = current_data
        endpoint_url = resource.get("endpoint_url", "")

        if endpoint_url:
            self.endpoint_label.setText(endpoint_url)
            self.endpoint_label.setStyleSheet(
                style.compose_styles(style.color_rule("black"), style.font_rule())
            )
            deployments = resource.get("deployments", []) or []
            self.model_combo.clear()
            self.model_combo.addItem("Select a deployment...", None)
            for deployment in deployments:
                deployment_name = deployment.get("name") or "Unnamed deployment"
                model_name = deployment.get("model_name") or "Unknown model"
                model_version = deployment.get("model_version") or ""
                label = (
                    f"{deployment_name} → {model_name}"
                    if model_name
                    else deployment_name
                )
                if model_version:
                    label = f"{label} (v{model_version})"
                traffic = deployment.get("traffic_percentage")
                if isinstance(traffic, (int, float)) and traffic:
                    label = f"{label} [{traffic}%]"
                self.model_combo.addItem(label, deployment)
            has_deployments = self.model_combo.count() > 1
            self.model_combo.setEnabled(has_deployments)
            self.select_button.setEnabled(False)
        else:
            self.endpoint_label.setText("No endpoint URL available for this resource")
            self.endpoint_label.setStyleSheet(
                style.compose_styles(style.color_rule("red"), style.font_rule())
            )
            self.model_combo.clear()
            self.model_combo.addItem("No deployments available", None)
            self.model_combo.setEnabled(False)
            self.select_button.setEnabled(False)

    def _on_model_changed(self, text: str):
        """Handle deployment selection change."""
        current_deployment = self.model_combo.currentData()
        if not current_deployment:
            self.select_button.setEnabled(False)
            return
        endpoint_data = self.deployment_combo.currentData()
        endpoint_url = endpoint_data.get("endpoint_url", "") if endpoint_data else ""
        if endpoint_url:
            self.select_button.setEnabled(True)
        else:
            self.select_button.setEnabled(False)

    def _on_select(self):
        """Handle model selection."""
        current_endpoint = self.deployment_combo.currentData()
        current_deployment = self.model_combo.currentData()

        if not current_endpoint or not current_deployment:
            QMessageBox.warning(
                self,
                "Incomplete Selection",
                "Please select an Azure AI Foundry endpoint and deployment.",
            )
            return

        if not self.access_token:
            QMessageBox.warning(
                self, "Authentication Required", "Please sign in to Azure first."
            )
            return

        endpoint_url = current_endpoint.get("endpoint_url", "")
        if not endpoint_url:
            QMessageBox.warning(
                self,
                "Invalid Resource",
                "The selected resource does not have a valid endpoint URL.",
            )
            return

        model_name = (
            current_deployment.get("model_name") or current_deployment.get("name") or ""
        )
        deployment_name = current_deployment.get("name", "")
        model_version = current_deployment.get("model_version", "")
        endpoint_name = current_endpoint.get("endpoint_name") or current_endpoint.get(
            "name", ""
        )

        # Emit the model selection with all necessary details
        self.model_selected.emit(
            {
                "source": "azure_foundry",
                "endpoint": endpoint_url,
                "access_token": self.access_token,  # Use OAuth token instead of API key
                "model_name": model_name,
                "workspace": current_endpoint.get("workspace", ""),
                "resource_group": current_endpoint.get("resource_group", ""),
                "deployment_name": deployment_name,
                "model_version": model_version,
                "endpoint_name": endpoint_name,
            }
        )

        aifoundry_logger.info(
            f"Selected Azure AI Foundry model: {model_name} from {endpoint_url}"
        )

    def refresh_from_settings(self) -> None:
        """Public helper to sync with the latest Azure login state."""
        self._pending_settings_refresh = True
        if self._is_active_tab:
            self._pending_settings_refresh = False
            self._refresh_auth_state(force_fetch=True)

    @property
    def endpoint_input(self):
        """Backward compatibility property - return the deployment combo for focus."""
        return self.deployment_combo

    def closeEvent(self, event):
        """Clean up when widget is closed."""
        self._cleanup_fetcher()
        super().closeEvent(event)
