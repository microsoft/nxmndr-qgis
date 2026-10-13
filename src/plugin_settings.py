# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared persistent settings for the NXMNDR QGIS plugin."""

import dataclasses
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Tuple

from qgis.core import QgsSettings  # type: ignore

from .cloud.credentials import SCHEME_MEMORY, CredentialError, default_vault
from .cloud.providers import (
    CLOUD_AZURE,
    CLOUD_OPENAI,
    DEFAULT_CLOUD_PROVIDER,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_TIMEOUT_S,
    CloudSettings,
)
from .runtime.settings import RuntimeSettings

_log = logging.getLogger("nxmndr.settings")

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
# Form of the stored remote provider endpoints (CONTRACTS.md decision 46): absent or 1,
# an earlier build's (a scheme it may have added); 2, decision 44's (a scheme only as typed).
INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA = "inference/remote_providers_schema"
REMOTE_PROVIDERS_SCHEMA = 2
MODEL_REGISTRY_KEY = "inference/model_registry"
AZURE_KEY_AUTH_STATE = "azure/auth_state"
AZURE_KEY_WIDGET_ENABLED = "azure/widget_enabled"
INFERENCE_KEY_LOCAL_CACHE_DIR = "inference/local_cache_dir"
# Cloud provider identity, independent of the connection mode above (chunk 5).
QUICK_LABELS_KEY_CLOUD_PROVIDER = "quick_labels/cloud_provider"
QUICK_LABELS_KEY_TIMEOUT = "quick_labels/timeout_s"
QUICK_LABELS_KEY_LAST_MODEL_OPENAI = "quick_labels/last_selected_model_openai"
OPENAI_KEY_BASE_URL = "openai/base_url"
OPENAI_KEY_MODEL = "openai/model"
OPENAI_KEY_ORGANIZATION = "openai/organization"
OPENAI_KEY_PROJECT = "openai/project"
# References only (``<scheme>:<id>``); the secrets live in the credential store.
OPENAI_KEY_API_KEY_REF = "openai/api_key_ref"
AZURE_KEY_AUTH_REF = "azure/auth_ref"
CLOUD_PROVIDERS = (CLOUD_AZURE, CLOUD_OPENAI)
# Keys that existed before the provider identity did: their presence means the
# user configured the Azure-shaped Quick Labels connection.
_LEGACY_CONNECTION_KEYS = (
    NETWORK_KEY_AZURE_HOST,
    NETWORK_KEY_DEFAULT_DEPLOYMENT,
    QUICK_LABELS_KEY_CONNECTION_MODE,
    QUICK_LABELS_KEY_DIRECT_ENDPOINT,
    QUICK_LABELS_KEY_DIRECT_API_VERSION,
)
# What "reset" restores to defaults: the cloud connection settings. Stored
# credentials, the Azure sign-in and Quick Labels output preferences are kept.
CLOUD_RESET_KEYS = _LEGACY_CONNECTION_KEYS + (
    QUICK_LABELS_KEY_CLOUD_PROVIDER,
    QUICK_LABELS_KEY_TIMEOUT,
    OPENAI_KEY_BASE_URL,
    OPENAI_KEY_MODEL,
    OPENAI_KEY_ORGANIZATION,
    OPENAI_KEY_PROJECT,
)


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


_GRPC_ENDPOINT_SCHEMES = ("https", "http", "grpc")
_GRPC_ENDPOINT_HINT = (
    "enter host:port for plaintext gRPC or https://host:port for TLS "
    "(http:// and grpc:// are plaintext too)"
)


def sanitize_grpc_endpoint(value: str) -> str:
    """Normalize a remote inference provider's gRPC endpoint (CONTRACTS.md decision 44).

    Strips whitespace and trailing slashes and never adds a scheme: a bare
    ``host[:port]`` and ``http://`` or ``grpc://`` endpoints are plaintext, and
    ``https://`` is TLS, as the wire client's ``parse_endpoint`` reads them
    (decision 43). Returns "" for an empty value. Raises ValueError, with a message
    for the settings dialog, for another scheme, a missing host, or a path, query or
    user name. Cloud HTTP endpoints use ``sanitize_host`` instead.
    """

    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    scheme, sep, rest = text.partition("://")
    if sep and scheme.lower() not in _GRPC_ENDPOINT_SCHEMES:
        raise ValueError(f"{text!r} has an unsupported scheme; {_GRPC_ENDPOINT_HINT}")
    authority = (rest if sep else text).rstrip("/")
    if not authority:
        raise ValueError(f"{text!r} names no host; {_GRPC_ENDPOINT_HINT}")
    if any(char in authority for char in "/?#@"):
        raise ValueError(f"{text!r} has a path, query or user name; {_GRPC_ENDPOINT_HINT}")
    return f"{scheme}://{authority}" if sep else authority


def _stored_grpc_endpoint(value) -> str:
    """A stored provider endpoint, normalized. An invalid one (stored by an earlier
    build) is returned as stored, stripped, so Settings shows it for correction."""

    try:
        return sanitize_grpc_endpoint(value)
    except ValueError:
        return str(value or "").strip()


def _earlier_build_endpoint(value) -> str | None:
    """The bare ``host[:port]`` for an ``https://`` or ``http://`` endpoint without a path,
    else None (CONTRACTS.md decision 46). A form the normalizer refuses is left as stored."""

    try:
        url = sanitize_grpc_endpoint(value)
    except ValueError:
        return None
    scheme, sep, authority = url.partition("://")
    if sep and scheme.lower() in ("https", "http"):
        return authority
    return None


class PluginSettings:
    """Lightweight wrapper around QSettings for shared plugin configuration.

    Secrets (the OpenAI API key, the Azure sign-in record) are kept in a credential
    store and referenced from settings by ``credential_ref``; ``credential_vault``
    replaces the default store (the QGIS authentication database) in tests.
    """

    def __init__(self, credential_vault=None) -> None:
        self._settings = QgsSettings()
        self._vault = credential_vault
        self._session_refs: Dict[str, str] = {}  # settings key -> memory-store reference
        self._migrate_cloud_provider()
        self._migrate_remote_provider_endpoints()

    @property
    def credential_vault(self):
        """The credential store; the default one is built on first use only."""

        if self._vault is None:
            self._vault = default_vault()
        return self._vault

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

    def _credential_ref(self, key: str) -> str:
        """The credential reference under ``key``: this session's memory-store reference, else
        the saved one. A saved ``memory:`` reference (earlier builds saved them) counts as none:
        its secret ended with the QGIS session that stored it."""

        if key in self._session_refs:
            return self._session_refs[key]
        ref = (self._get_value(key, "") or "").strip()
        return "" if ref.startswith(f"{SCHEME_MEMORY}:") else ref

    def _set_credential_ref(self, key: str, ref: str | None) -> None:
        """Record ``ref`` under ``key``. A memory-store reference is kept on this object, never
        saved: after a restart it would name a secret that no longer exists."""

        if ref and ref.startswith(f"{SCHEME_MEMORY}:"):
            self._session_refs[key] = ref
            self._set_value(key, None)
        else:
            self._session_refs.pop(key, None)
            self._set_value(key, ref or None)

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

    def _last_model_key(self, cloud_provider: str | None) -> str:
        identity = cloud_provider or self.quick_labels_cloud_provider()
        if identity == CLOUD_OPENAI:
            return QUICK_LABELS_KEY_LAST_MODEL_OPENAI
        return QUICK_LABELS_KEY_LAST_MODEL

    def last_selected_model(self, cloud_provider: str | None = None) -> str:
        """Last model chosen in Quick Labels, kept per cloud provider identity."""

        value = self._get_value(self._last_model_key(cloud_provider), "")
        return (value or "").strip()

    def set_last_selected_model(self, model: str | None, cloud_provider: str | None = None) -> None:
        key = self._last_model_key(cloud_provider)
        normalized = (model or "").strip()
        if normalized:
            self._set_value(key, normalized)
        else:
            self._set_value(key, None)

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

    # Cloud provider identity (independent of the connection mode) -------

    def _migrate_cloud_provider(self) -> None:
        """Record the Azure identity for connections configured before OpenAI existed.

        The old direct/proxy settings were Azure-shaped; their keys are kept as they
        are and now form the Azure configuration. Idempotent; writes nothing for a
        fresh profile.
        """

        if self._settings.contains(self._qualified_key(QUICK_LABELS_KEY_CLOUD_PROVIDER, SETTINGS_PREFIX)):
            return
        for key in _LEGACY_CONNECTION_KEYS:
            if self._settings.contains(self._qualified_key(key, SETTINGS_PREFIX)):
                self._set_value(QUICK_LABELS_KEY_CLOUD_PROVIDER, CLOUD_AZURE)
                return

    def quick_labels_cloud_provider(self) -> str:
        value = (self._get_value(QUICK_LABELS_KEY_CLOUD_PROVIDER, DEFAULT_CLOUD_PROVIDER) or "").strip().lower()
        return value if value in CLOUD_PROVIDERS else DEFAULT_CLOUD_PROVIDER

    def set_quick_labels_cloud_provider(self, provider: str) -> str:
        normalized = (provider or "").strip().lower()
        if normalized not in CLOUD_PROVIDERS:
            normalized = DEFAULT_CLOUD_PROVIDER
        self._set_value(QUICK_LABELS_KEY_CLOUD_PROVIDER, normalized)
        return normalized

    def quick_labels_timeout_s(self) -> float:
        try:
            value = float(self._get_value(QUICK_LABELS_KEY_TIMEOUT, "") or DEFAULT_TIMEOUT_S)
        except ValueError:
            return DEFAULT_TIMEOUT_S
        return value if value > 0 else DEFAULT_TIMEOUT_S

    def set_quick_labels_timeout_s(self, seconds: float | None) -> float:
        try:
            value = float(seconds) if seconds is not None else DEFAULT_TIMEOUT_S
        except (TypeError, ValueError):
            value = DEFAULT_TIMEOUT_S
        if not value > 0:
            value = DEFAULT_TIMEOUT_S
        self._set_value(QUICK_LABELS_KEY_TIMEOUT, repr(value))
        return value

    # OpenAI -------------------------------------------------------------

    def openai_base_url(self) -> str:
        return sanitize_host(self._get_value(OPENAI_KEY_BASE_URL, DEFAULT_OPENAI_BASE_URL)) or DEFAULT_OPENAI_BASE_URL

    def set_openai_base_url(self, url: str) -> str:
        sanitized = sanitize_host(url) or DEFAULT_OPENAI_BASE_URL
        self._set_value(OPENAI_KEY_BASE_URL, sanitized)
        return sanitized

    def openai_model(self) -> str:
        return (self._get_value(OPENAI_KEY_MODEL, DEFAULT_OPENAI_MODEL) or "").strip() or DEFAULT_OPENAI_MODEL

    def set_openai_model(self, model: str) -> str:
        normalized = (model or "").strip() or DEFAULT_OPENAI_MODEL
        self._set_value(OPENAI_KEY_MODEL, normalized)
        return normalized

    def openai_organization(self) -> str:
        return (self._get_value(OPENAI_KEY_ORGANIZATION, "") or "").strip()

    def set_openai_organization(self, organization: str | None) -> None:
        normalized = (organization or "").strip()
        self._set_value(OPENAI_KEY_ORGANIZATION, normalized or None)

    def openai_project(self) -> str:
        return (self._get_value(OPENAI_KEY_PROJECT, "") or "").strip()

    def set_openai_project(self, project: str | None) -> None:
        normalized = (project or "").strip()
        self._set_value(OPENAI_KEY_PROJECT, normalized or None)

    def openai_api_key_ref(self) -> str:
        """Reference of the stored OpenAI API key ("" when none is stored)."""

        return self._credential_ref(OPENAI_KEY_API_KEY_REF)

    def set_openai_api_key(self, secret: str) -> Tuple[str, bool, str]:
        """Store the key in the credential store; settings keep only its reference.

        Returns ``(ref, persistent, error)``: ``persistent`` is False when the QGIS
        authentication database refused it and the key is kept for this session only
        (its reference is then not saved either).
        """

        vault = self.credential_vault
        old_ref = self.openai_api_key_ref()
        ref = vault.put((secret or "").strip(), label="OpenAI API key", ref=old_ref)
        if old_ref and old_ref != ref:
            vault.delete(old_ref)
        self._set_credential_ref(OPENAI_KEY_API_KEY_REF, ref)
        return ref, vault.last_put_persistent, vault.last_put_error

    def clear_openai_api_key(self) -> None:
        ref = self.openai_api_key_ref()
        if ref:
            self.credential_vault.delete(ref)
        self._set_credential_ref(OPENAI_KEY_API_KEY_REF, None)

    def cloud_settings(self) -> CloudSettings:
        """Snapshot of the Quick Labels cloud configuration (references, no secrets)."""

        return CloudSettings(
            cloud_provider=self.quick_labels_cloud_provider(),
            connection_mode=self.quick_labels_connection_mode(),
            proxy_url=self.azure_shim_host(),
            azure_endpoint=self.azure_direct_endpoint(),
            azure_api_version=self.azure_direct_api_version(),
            azure_deployment=self.default_deployment(),
            azure_auth_ref=self.azure_auth_ref(),
            openai_base_url=self.openai_base_url(),
            openai_model=self.openai_model(),
            openai_organization=self.openai_organization(),
            openai_project=self.openai_project(),
            openai_key_ref=self.openai_api_key_ref(),
            timeout_s=self.quick_labels_timeout_s(),
        )

    def reset_cloud_settings(self) -> None:
        """Restore the default cloud connection settings.

        Stored credentials (OpenAI API key, Azure sign-in) and the Quick Labels output
        preferences are kept; clear them explicitly.
        """

        for key in CLOUD_RESET_KEYS:
            self._settings.remove(self._qualified_key(key, SETTINGS_PREFIX))
        self._settings.sync()

    # Worker runtime (chunk 2's RuntimeSettings) --------------------------

    def runtime_settings(self) -> RuntimeSettings:
        """Worker launch settings. The model cache directory is the Inference tab's
        explicit local cache directory, so the plugin keeps one such setting."""

        loaded = RuntimeSettings.load(lambda key, default: self._settings.value(key, default))
        return dataclasses.replace(loaded, model_cache_dir=self._explicit_local_cache_dir())

    def set_runtime_settings(self, runtime: RuntimeSettings) -> None:
        runtime.save(self._settings.setValue)
        self._settings.sync()

    def _explicit_local_cache_dir(self) -> str:
        return (self._get_value(INFERENCE_KEY_LOCAL_CACHE_DIR, "") or "").strip()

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
        raw = self._azure_auth_payload()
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
            self.clear_azure_auth()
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
            self.clear_azure_auth()
            return

        vault = self.credential_vault
        old_ref = self._credential_ref(AZURE_KEY_AUTH_REF)
        ref = vault.put(json.dumps(payload), label="Azure AI Foundry sign-in", ref=old_ref)
        if old_ref and old_ref != ref:
            vault.delete(old_ref)
        if not vault.last_put_persistent:
            _log.warning("Azure sign-in kept for this session only: %s", vault.last_put_error)
        self._set_credential_ref(AZURE_KEY_AUTH_REF, ref)
        self._set_value(AZURE_KEY_AUTH_STATE, None)  # never plaintext again

    def clear_azure_auth(self) -> None:
        ref = self._credential_ref(AZURE_KEY_AUTH_REF)
        if ref:
            self.credential_vault.delete(ref)
        self._set_credential_ref(AZURE_KEY_AUTH_REF, None)
        self._set_value(AZURE_KEY_AUTH_STATE, None)

    def azure_auth_ref(self) -> str:
        """Where the Azure sign-in record is stored ("" when not signed in)."""

        self._azure_auth_payload()  # moves a legacy plaintext record into the store first
        return self._credential_ref(AZURE_KEY_AUTH_REF)

    def _azure_auth_payload(self) -> str:
        """The stored sign-in JSON, moving a legacy plaintext record into the store.

        The legacy ``azure/auth_state`` value is removed only after the store has
        persisted it, so a failed migration never loses the sign-in.
        """

        ref = self._credential_ref(AZURE_KEY_AUTH_REF)
        if ref:
            try:
                return self.credential_vault.get(ref) or ""
            except CredentialError as exc:
                _log.warning("Azure sign-in could not be read from the credential store: %s", exc)
                return ""
        legacy = self._get_value(AZURE_KEY_AUTH_STATE, "")
        if legacy:
            vault = self.credential_vault
            try:
                new_ref = vault.put(legacy, label="Azure AI Foundry sign-in")
            except CredentialError as exc:
                _log.warning("Azure sign-in left in its old place; the credential store failed: %s", exc)
                return legacy
            if vault.last_put_persistent:
                self._set_value(AZURE_KEY_AUTH_REF, new_ref)
                self._set_value(AZURE_KEY_AUTH_STATE, None)
            else:
                vault.delete(new_ref)
        return legacy

    # NXMNDR library path ------------------------------------------------

    def nxmndr_library_path(self) -> str:
        value = self._get_value(NXMNDR_KEY_LIBRARY_PATH, "")
        return (value or "").strip()

    def set_nxmndr_library_path(self, path: str | None) -> None:
        normalized = (path or "").strip()
        self._set_value(NXMNDR_KEY_LIBRARY_PATH, normalized if normalized else None)

    # Inference provider configuration ----------------------------------

    def _migrate_remote_provider_endpoints(self) -> None:
        """Rewrite remote provider endpoints saved before decision 44 to ``host[:port]``, once
        per profile (CONTRACTS.md decision 46).

        Every earlier build saved a typed ``host:port`` as ``https://host:port`` and its wire
        client dialed it in plaintext, so a stored ``https://`` there is no choice of TLS.
        While the schema marker is absent or below 2, each ``https://`` or ``http://`` endpoint
        without a path (provider list and the legacy ``inference/remote_endpoint`` key) loses
        its scheme, with one log line naming the old and new value; then the marker is
        written, so an endpoint saved afterwards keeps the scheme typed (decision 44). A
        fresh profile only gets the marker.
        """

        marker_key = self._qualified_key(INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA, SETTINGS_PREFIX)
        try:
            if int(self._settings.value(marker_key, 0)) >= REMOTE_PROVIDERS_SCHEMA:
                return
        except (TypeError, ValueError):
            pass

        raw = self._get_value(INFERENCE_KEY_REMOTE_PROVIDERS, "")
        try:
            data = json.loads(raw) if raw else None
        except ValueError:
            data = None
        if isinstance(data, list):
            changed = False
            for entry in data:
                if not isinstance(entry, dict):
                    continue
                bare = _earlier_build_endpoint(entry.get("url", ""))
                if bare is not None:
                    _log.info("Remote provider %r: endpoint %r, saved by an earlier version, is now %r "
                              "(plaintext; type https:// for TLS)", entry.get("name", ""), entry.get("url"), bare)
                    entry["url"] = bare
                    changed = True
            if changed:
                self._set_value(INFERENCE_KEY_REMOTE_PROVIDERS, json.dumps(data))

        legacy = self._get_value(INFERENCE_KEY_REMOTE_ENDPOINT, "")
        bare = _earlier_build_endpoint(legacy)
        if bare is not None:
            _log.info("Remote endpoint %r, saved by an earlier version, is now %r "
                      "(plaintext; type https:// for TLS)", legacy, bare)
            self._set_value(INFERENCE_KEY_REMOTE_ENDPOINT, bare)

        self._settings.setValue(marker_key, REMOTE_PROVIDERS_SCHEMA)
        self._settings.sync()

    def remote_inference_providers(self) -> list[dict[str, str]]:
        """Return the configured remote inference providers, ``{"name", "url"}`` each.

        A ``model_cache_dir`` stored with an entry by an earlier build (the removed "Optional
        server cache directory" field, which no code sent to a server) is ignored, and the next
        save drops it (CONTRACTS.md decision 49).
        """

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
                    url = _stored_grpc_endpoint(entry.get("url", ""))
                    if not url:
                        continue
                    providers.append({"name": name or "Remote Provider", "url": url})

        if providers:
            return providers

        legacy_url = _stored_grpc_endpoint(self._get_value(INFERENCE_KEY_REMOTE_ENDPOINT, ""))
        if legacy_url:
            return [{"name": "Remote Provider", "url": legacy_url}]

        return []

    def set_remote_inference_providers(
        self, providers: list[dict[str, str]] | None
    ) -> None:
        """Store the remote providers; raises ValueError, before writing anything,
        for a URL ``sanitize_grpc_endpoint`` refuses."""

        normalized: list[dict[str, str]] = []

        for entry in providers or []:
            if not isinstance(entry, dict):
                continue
            url = sanitize_grpc_endpoint(entry.get("url", ""))
            if not url:
                continue
            name = str(entry.get("name", "")).strip() or "Remote Provider"
            normalized.append({"name": name, "url": url})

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
    "sanitize_grpc_endpoint",
    "NXMNDR_KEY_LIBRARY_PATH",
    "INFERENCE_KEY_REMOTE_ENDPOINT",
    "INFERENCE_KEY_REMOTE_PROVIDERS",
    "INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA",
    "INFERENCE_KEY_LOCAL_CACHE_DIR",
    "MODEL_REGISTRY_KEY",
    "AZURE_KEY_AUTH_STATE",
    "AZURE_KEY_AUTH_REF",
    "AZURE_KEY_WIDGET_ENABLED",
    "CLOUD_RESET_KEYS",
    "OPENAI_KEY_API_KEY_REF",
    "OPENAI_KEY_BASE_URL",
    "OPENAI_KEY_MODEL",
    "OPENAI_KEY_ORGANIZATION",
    "OPENAI_KEY_PROJECT",
    "QUICK_LABELS_KEY_CLOUD_PROVIDER",
    "QUICK_LABELS_KEY_TIMEOUT",
]
