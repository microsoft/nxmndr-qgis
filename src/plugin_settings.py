# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared persistent settings for the NXMNDR QGIS plugin."""

import json
import os
from pathlib import Path
from typing import Any, Dict

from qgis.core import QgsSettings  # type: ignore

DEFAULT_AZURE_SHIM_HOST = ""
DEFAULT_GPT_IMAGE_DEPLOYMENT = "gpt-image-1"
DEFAULT_AZURE_DIRECT_API_VERSION = "2024-05-13"
QUICK_LABELS_DEFAULT_ALIGN_OUTPUT = True
QUICK_LABELS_DEFAULT_VECTORIZE_OUTPUT = False
QUICK_LABELS_DEFAULT_CONNECTION_MODE = "proxy"
QUICK_LABELS_CONNECTION_PROXY = "proxy"
QUICK_LABELS_CONNECTION_DIRECT = "direct"

SETTINGS_PREFIX = "plugins/nxmndr"
NETWORK_KEY_AZURE_HOST = "network/azure_shim_host"
NETWORK_KEY_DEFAULT_DEPLOYMENT = "network/default_deployment"
QUICK_LABELS_KEY_LAST_MODEL = "quick_labels/last_selected_model"
QUICK_LABELS_KEY_ALIGN_OUTPUT = "quick_labels/align_output"
QUICK_LABELS_KEY_VECTORIZE_OUTPUT = "quick_labels/vectorize_output"
QUICK_LABELS_KEY_CONNECTION_MODE = "quick_labels/connection_mode"
QUICK_LABELS_KEY_DIRECT_ENDPOINT = "quick_labels/direct_endpoint"
QUICK_LABELS_KEY_DIRECT_API_VERSION = "quick_labels/direct_api_version"
HUGGINGFACE_KEY_TOKEN = "huggingface/token"
NXMNDR_KEY_LIBRARY_PATH = "nxmndr/library_path"
INFERENCE_KEY_REMOTE_ENDPOINT = "inference/remote_endpoint"
INFERENCE_KEY_REMOTE_PROVIDERS = "inference/remote_providers"
MODEL_REGISTRY_KEY = "inference/model_registry"
AZURE_KEY_AUTH_STATE = "azure/auth_state"
AZURE_KEY_WIDGET_ENABLED = "azure/widget_enabled"
INFERENCE_KEY_LOCAL_CACHE_DIR = "inference/local_cache_dir"


def _default_local_cache_dir() -> str:
    base = Path.home() / ".cache" / "nxmndr" / "models"
    return str(base)


def sanitize_host(host_value: str) -> str:
    """Normalize host strings to avoid duplicate slashes and missing scheme."""

    if host_value is None:
        return ""

    host_value = str(host_value).strip()
    if not host_value:
        return ""

    if not host_value.lower().startswith(("http://", "https://")):
        host_value = f"https://{host_value}"

    return host_value.rstrip("/")


class PluginSettings:
    """Lightweight wrapper around QSettings for shared plugin configuration."""

    def __init__(self) -> None:
        self._settings = QgsSettings()

    @staticmethod
    def _qualified_key(key: str, prefix: str) -> str:
        key = key.strip("/")
        prefix = prefix.strip("/")
        if not prefix:
            return key
        if not key:
            return prefix
        return f"{prefix}/{key}"

    def _get_value(self, key: str, default: str = "") -> str:
        primary_key = self._qualified_key(key, SETTINGS_PREFIX)
        value = self._settings.value(primary_key, None, type=str)

        if value in (None, ""):
            return default
        return value

    def _set_value(self, key: str, value: str | None) -> None:
        primary_key = self._qualified_key(key, SETTINGS_PREFIX)
        if value is None:
            self._settings.remove(primary_key)
        else:
            self._settings.setValue(primary_key, value)

        # Ensure changes are persisted through QGIS profiles
        self._settings.sync()

    def _get_bool(self, key: str, default: bool) -> bool:
        primary_key = self._qualified_key(key, SETTINGS_PREFIX)
        value = self._settings.value(primary_key, None)

        if value is None:
            return default

        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes", "on"}:
                return True
            if lowered in {"false", "0", "no", "off"}:
                return False
        return default

    def _set_bool(self, key: str, value: bool) -> None:
        primary_key = self._qualified_key(key, SETTINGS_PREFIX)
        self._settings.setValue(primary_key, bool(value))

        self._settings.sync()

    # Azure shim host -----------------------------------------------------

    def azure_shim_host(self) -> str:
        stored_host = self._get_value(NETWORK_KEY_AZURE_HOST, DEFAULT_AZURE_SHIM_HOST)
        sanitized = sanitize_host(stored_host)
        if not sanitized:
            sanitized = sanitize_host(DEFAULT_AZURE_SHIM_HOST)
        return sanitized

    def set_azure_shim_host(self, host: str) -> str:
        sanitized = sanitize_host(host) or sanitize_host(DEFAULT_AZURE_SHIM_HOST)
        self._set_value(NETWORK_KEY_AZURE_HOST, sanitized)
        return sanitized

    # Default deployment --------------------------------------------------

    def default_deployment(self) -> str:
        value = (
            self._get_value(
                NETWORK_KEY_DEFAULT_DEPLOYMENT, DEFAULT_GPT_IMAGE_DEPLOYMENT
            )
            or ""
        ).strip()
        return value or DEFAULT_GPT_IMAGE_DEPLOYMENT

    def set_default_deployment(self, deployment: str) -> str:
        normalized = (deployment or "").strip()
        if not normalized:
            normalized = DEFAULT_GPT_IMAGE_DEPLOYMENT
        self._set_value(NETWORK_KEY_DEFAULT_DEPLOYMENT, normalized)
        return normalized

    # Quick labels state --------------------------------------------------

    def last_selected_model(self) -> str:
        value = self._get_value(QUICK_LABELS_KEY_LAST_MODEL, "")
        return (value or "").strip()

    def set_last_selected_model(self, model: str | None) -> None:
        normalized = (model or "").strip()
        if normalized:
            self._set_value(QUICK_LABELS_KEY_LAST_MODEL, normalized)
        else:
            self._set_value(QUICK_LABELS_KEY_LAST_MODEL, None)

    def quick_labels_align_output(self) -> bool:
        return self._get_bool(
            QUICK_LABELS_KEY_ALIGN_OUTPUT, QUICK_LABELS_DEFAULT_ALIGN_OUTPUT
        )

    def set_quick_labels_align_output(self, enabled: bool) -> None:
        self._set_bool(QUICK_LABELS_KEY_ALIGN_OUTPUT, bool(enabled))

    def quick_labels_vectorize_output(self) -> bool:
        return self._get_bool(
            QUICK_LABELS_KEY_VECTORIZE_OUTPUT, QUICK_LABELS_DEFAULT_VECTORIZE_OUTPUT
        )

    def set_quick_labels_vectorize_output(self, enabled: bool) -> None:
        self._set_bool(QUICK_LABELS_KEY_VECTORIZE_OUTPUT, bool(enabled))

    # Utilities -----------------------------------------------------------

    def build_api_url(self, path: str) -> str:
        mode = self.quick_labels_connection_mode()
        if mode == QUICK_LABELS_CONNECTION_DIRECT:
            base = self.azure_direct_endpoint()
            if not base:
                base = self.azure_shim_host()
        else:
            base = self.azure_shim_host()

        base = base or sanitize_host(DEFAULT_AZURE_SHIM_HOST)
        return f"{base}/{path.lstrip('/')}"

    # Connection mode ----------------------------------------------------

    def quick_labels_connection_mode(self) -> str:
        value = (
            (
                self._get_value(
                    QUICK_LABELS_KEY_CONNECTION_MODE,
                    QUICK_LABELS_DEFAULT_CONNECTION_MODE,
                )
                or ""
            )
            .strip()
            .lower()
        )
        if value not in {QUICK_LABELS_CONNECTION_PROXY, QUICK_LABELS_CONNECTION_DIRECT}:
            return QUICK_LABELS_DEFAULT_CONNECTION_MODE
        return value

    def set_quick_labels_connection_mode(self, mode: str) -> str:
        normalized = (mode or "").strip().lower()
        if normalized not in {
            QUICK_LABELS_CONNECTION_PROXY,
            QUICK_LABELS_CONNECTION_DIRECT,
        }:
            normalized = QUICK_LABELS_DEFAULT_CONNECTION_MODE
        self._set_value(QUICK_LABELS_KEY_CONNECTION_MODE, normalized)
        return normalized

    # Direct endpoint settings ------------------------------------------

    def azure_direct_endpoint(self) -> str:
        raw = self._get_value(QUICK_LABELS_KEY_DIRECT_ENDPOINT, "")
        return sanitize_host(raw)

    def set_azure_direct_endpoint(self, endpoint: str) -> str:
        sanitized = sanitize_host(endpoint)
        self._set_value(
            QUICK_LABELS_KEY_DIRECT_ENDPOINT, sanitized if sanitized else None
        )
        return sanitized

    def azure_direct_api_version(self) -> str:
        value = (
            self._get_value(
                QUICK_LABELS_KEY_DIRECT_API_VERSION, DEFAULT_AZURE_DIRECT_API_VERSION
            )
            or ""
        ).strip()
        return value or DEFAULT_AZURE_DIRECT_API_VERSION

    def set_azure_direct_api_version(self, version: str) -> str:
        normalized = (version or "").strip() or DEFAULT_AZURE_DIRECT_API_VERSION
        self._set_value(QUICK_LABELS_KEY_DIRECT_API_VERSION, normalized)
        return normalized

    # HuggingFace authentication -----------------------------------------

    def huggingface_token(self) -> str:
        value = self._get_value(HUGGINGFACE_KEY_TOKEN, "")
        return (value or "").strip()

    def set_huggingface_token(self, token: str | None) -> None:
        normalized = (token or "").strip()
        self._set_value(HUGGINGFACE_KEY_TOKEN, normalized if normalized else None)

    # Azure widget enablement ----------------------------------------

    def azure_widget_enabled(self) -> bool:
        return self._get_bool(AZURE_KEY_WIDGET_ENABLED, False)

    def set_azure_widget_enabled(self, enabled: bool) -> None:
        self._set_bool(AZURE_KEY_WIDGET_ENABLED, bool(enabled))

    # Azure authentication state --------------------------------------

    def azure_auth(self) -> Dict[str, Any]:
        raw = self._get_value(AZURE_KEY_AUTH_STATE, "")
        if not raw:
            return {}

        try:
            data = json.loads(raw)
        except Exception:
            return {}

        if not isinstance(data, dict):
            return {}

        auth_record: Dict[str, Any] = {}

        access_token = data.get("access_token")
        if isinstance(access_token, str) and access_token.strip():
            auth_record["access_token"] = access_token.strip()

        refresh_token = data.get("refresh_token")
        if isinstance(refresh_token, str) and refresh_token.strip():
            auth_record["refresh_token"] = refresh_token.strip()

        scope = data.get("scope")
        if isinstance(scope, str) and scope.strip():
            auth_record["scope"] = scope.strip()

        token_type = data.get("token_type")
        if isinstance(token_type, str) and token_type.strip():
            auth_record["token_type"] = token_type.strip()

        for key in ("expires_at", "expires_in", "obtained_at"):
            value = data.get(key)
            if value is None:
                continue
            try:
                auth_record[key] = float(value)
            except (TypeError, ValueError):
                continue

        return auth_record

    def set_azure_auth(self, auth: Dict[str, Any] | None) -> None:
        if not auth:
            self._set_value(AZURE_KEY_AUTH_STATE, None)
            return

        payload: Dict[str, Any] = {}

        access_token = auth.get("access_token")
        if isinstance(access_token, str) and access_token.strip():
            payload["access_token"] = access_token.strip()

        refresh_token = auth.get("refresh_token")
        if isinstance(refresh_token, str) and refresh_token.strip():
            payload["refresh_token"] = refresh_token.strip()

        scope = auth.get("scope")
        if isinstance(scope, str) and scope.strip():
            payload["scope"] = scope.strip()

        token_type = auth.get("token_type")
        if isinstance(token_type, str) and token_type.strip():
            payload["token_type"] = token_type.strip()

        for key in ("expires_at", "expires_in", "obtained_at"):
            value = auth.get(key)
            if value is None:
                continue
            try:
                payload[key] = float(value)
            except (TypeError, ValueError):
                continue

        if not payload.get("access_token") and not payload.get("refresh_token"):
            # Nothing meaningful to persist
            self._set_value(AZURE_KEY_AUTH_STATE, None)
            return

        self._set_value(AZURE_KEY_AUTH_STATE, json.dumps(payload))

    def clear_azure_auth(self) -> None:
        self._set_value(AZURE_KEY_AUTH_STATE, None)

    # NXMNDR library path ------------------------------------------------

    def nxmndr_library_path(self) -> str:
        value = self._get_value(NXMNDR_KEY_LIBRARY_PATH, "")
        return (value or "").strip()

    def set_nxmndr_library_path(self, path: str | None) -> None:
        normalized = (path or "").strip()
        self._set_value(NXMNDR_KEY_LIBRARY_PATH, normalized if normalized else None)

    # Inference provider configuration ----------------------------------

    def remote_inference_providers(self) -> list[dict[str, str]]:
        """Return configured remote inference providers including cache dirs."""

        raw = self._get_value(INFERENCE_KEY_REMOTE_PROVIDERS, "")
        providers: list[dict[str, str]] = []

        if raw:
            try:
                data = json.loads(raw)
            except Exception:
                data = []

            if isinstance(data, list):
                for entry in data:
                    if not isinstance(entry, dict):
                        continue
                    name = str(entry.get("name", "")).strip()
                    url = sanitize_host(entry.get("url", ""))
                    if not url:
                        continue
                    record: dict[str, str] = {
                        "name": name or "Remote Provider",
                        "url": url,
                    }
                    cache_dir = str(entry.get("model_cache_dir", "") or "").strip()
                    if cache_dir:
                        record["model_cache_dir"] = cache_dir
                    providers.append(record)

        if providers:
            return providers

        legacy_url = sanitize_host(self._get_value(INFERENCE_KEY_REMOTE_ENDPOINT, ""))
        if legacy_url:
            return [{"name": "Remote Provider", "url": legacy_url}]

        return []

    def set_remote_inference_providers(
        self, providers: list[dict[str, str]] | None
    ) -> None:
        normalized: list[dict[str, str]] = []

        for entry in providers or []:
            if not isinstance(entry, dict):
                continue
            url = sanitize_host(entry.get("url", ""))
            if not url:
                continue
            name = str(entry.get("name", "")).strip() or "Remote Provider"
            record: dict[str, str] = {"name": name, "url": url}
            cache_dir = str(entry.get("model_cache_dir", "") or "").strip()
            if cache_dir:
                record["model_cache_dir"] = cache_dir
            normalized.append(record)

        if normalized:
            self._set_value(INFERENCE_KEY_REMOTE_PROVIDERS, json.dumps(normalized))
        else:
            self._set_value(INFERENCE_KEY_REMOTE_PROVIDERS, None)

        # Clear legacy single-endpoint key after migrating
        self._set_value(INFERENCE_KEY_REMOTE_ENDPOINT, None)

    def remote_inference_endpoint(self) -> str:
        providers = self.remote_inference_providers()
        if providers:
            return providers[0].get("url", "")
        return ""

    def set_remote_inference_endpoint(self, endpoint: str | None) -> None:
        if endpoint:
            self.set_remote_inference_providers(
                [{"name": "Remote Provider", "url": endpoint}]
            )
        else:
            self.set_remote_inference_providers([])

    # Model registry ------------------------------------------------------

    def model_registry(self) -> Dict[str, Any]:
        raw = self._get_value(MODEL_REGISTRY_KEY, "")
        if not raw:
            return {}

        try:
            data = json.loads(raw)
        except Exception:
            return {}

        return data if isinstance(data, dict) else {}

    def set_model_registry(self, registry: Dict[str, Any] | None) -> None:
        if registry:
            try:
                payload = json.dumps(registry)
            except (TypeError, ValueError):
                payload = ""
            if payload:
                self._set_value(MODEL_REGISTRY_KEY, payload)
                return

        self._set_value(MODEL_REGISTRY_KEY, None)

    # Model cache directories ------------------------------------------------

    def local_model_cache_dir(self) -> str:
        value = self._get_value(
            INFERENCE_KEY_LOCAL_CACHE_DIR, _default_local_cache_dir()
        )
        normalized = (value or "").strip()
        if not normalized:
            normalized = _default_local_cache_dir()
        expanded = os.path.expandvars(os.path.expanduser(normalized))
        return expanded

    def set_local_model_cache_dir(self, path: str | None) -> None:
        normalized = (path or "").strip()
        if not normalized:
            self._set_value(INFERENCE_KEY_LOCAL_CACHE_DIR, None)
            return
        self._set_value(INFERENCE_KEY_LOCAL_CACHE_DIR, normalized)

    def get_cache_dir(self) -> str:
        """
        Get the general plugin cache directory for embeddings and temporary files.

        Returns:
            Absolute path to cache directory
        """
        base_cache = Path.home() / ".cache" / "nxmndr"
        base_cache.mkdir(parents=True, exist_ok=True)
        return str(base_cache)


__all__ = [
    "DEFAULT_AZURE_SHIM_HOST",
    "DEFAULT_GPT_IMAGE_DEPLOYMENT",
    "DEFAULT_AZURE_DIRECT_API_VERSION",
    "QUICK_LABELS_DEFAULT_ALIGN_OUTPUT",
    "QUICK_LABELS_DEFAULT_VECTORIZE_OUTPUT",
    "QUICK_LABELS_DEFAULT_CONNECTION_MODE",
    "QUICK_LABELS_CONNECTION_PROXY",
    "QUICK_LABELS_CONNECTION_DIRECT",
    "PluginSettings",
    "sanitize_host",
    "NXMNDR_KEY_LIBRARY_PATH",
    "INFERENCE_KEY_REMOTE_ENDPOINT",
    "INFERENCE_KEY_REMOTE_PROVIDERS",
    "INFERENCE_KEY_LOCAL_CACHE_DIR",
    "MODEL_REGISTRY_KEY",
    "AZURE_KEY_AUTH_STATE",
    "AZURE_KEY_WIDGET_ENABLED",
]
