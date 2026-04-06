# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Persistent registry for previously used models grouped by inference provider."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional

from nxmndr import client as nx_client

from .plugin_settings import PluginSettings
from .provider_registry import (
    ProviderRegistry,
    get_provider_registry_or_default,
)

_MAX_ENTRIES_PER_PROVIDER = 20


class ModelRegistry:
    """Persist and retrieve model selections for quick reuse."""

    def __init__(
        self,
        settings: PluginSettings,
        *,
        provider_registry: ProviderRegistry | None = None,
        max_entries_per_provider: int = _MAX_ENTRIES_PER_PROVIDER,
    ) -> None:
        self._settings = settings
        self._max_entries = max(1, int(max_entries_per_provider))
        self._provider_registry = provider_registry or get_provider_registry_or_default(
            settings
        )

    def update_provider_registry(self, registry: ProviderRegistry) -> None:
        self._provider_registry = registry

    # Public API -----------------------------------------------------

    def providers(self) -> List[Dict[str, Any]]:
        """Return providers that have cached entries."""

        directory_map = {item["id"]: item for item in self._provider_registry.all()}
        data = self._load()
        stored = data.get("providers", {}) if isinstance(data, dict) else {}

        providers: List[Dict[str, Any]] = []

        for provider_id, descriptor in directory_map.items():
            label = str(descriptor.get("label") or provider_id)
            record: Dict[str, Any] = {
                "id": provider_id,
                "label": label,
                "is_remote": bool(descriptor.get("is_remote")),
            }
            for key in ("endpoint", "provider_name", "model_cache_dir"):
                value = descriptor.get(key)
                if value:
                    record[key] = value

            if descriptor.get("is_remote"):
                record["entries"] = None
            else:
                payload = stored.get(provider_id)
                entries_source = None
                if isinstance(payload, dict):
                    entries_source = payload.get("entries")
                entries = self._normalize_entries(provider_id, label, entries_source)
                record["entries"] = entries
            providers.append(record)

        # Include any legacy providers not present in the directory
        for provider_id, payload in stored.items():
            if provider_id in directory_map:
                continue
            if not isinstance(payload, dict):
                continue
            label = str(payload.get("label") or provider_id)
            entries = self._normalize_entries(
                provider_id, label, payload.get("entries")
            )
            if not entries:
                continue
            providers.append(
                {
                    "id": provider_id,
                    "label": label,
                    "entries": entries,
                    "is_remote": self._is_remote_provider(provider_id),
                }
            )

        return providers

    def configured_remote_providers(self) -> List[Dict[str, str]]:
        """Return remote providers defined in settings regardless of registry state."""

        providers: List[Dict[str, str]] = []
        for descriptor in self._provider_registry.remote():
            providers.append(dict(descriptor))
        return providers

    def list_models(self, provider_id: str) -> List[Dict[str, Any]]:
        """List cached models for a specific provider."""

        provider_id = str(provider_id or "").strip()
        if not provider_id:
            return []

        if self._is_remote_provider(provider_id):
            descriptor = self._resolve_remote_provider(provider_id)
            if not descriptor:
                return []
            return self._list_remote_entries(descriptor)

        data = self._load()
        payload = data.get("providers", {}).get(provider_id)
        if not isinstance(payload, dict):
            return []
        return self._normalize_entries(
            provider_id,
            str(payload.get("label") or provider_id),
            payload.get("entries"),
        )

    def register_model(
        self,
        provider_id: str,
        provider_label: str,
        model_info: Dict[str, Any],
    ) -> bool:
        """Persist a model for the given provider. Returns True when data changed."""

        provider_id = str(provider_id or "local").strip() or "local"
        if self._is_remote_provider(provider_id):
            # Remote providers maintain their own registry on the server.
            return False
        provider_label = str(provider_label or provider_id).strip() or provider_id
        sanitized = self._sanitize_model_info(model_info)
        if not sanitized:
            return False

        sanitized.setdefault("preferred_provider_id", provider_id)

        model_key = self._compute_model_key(sanitized)
        if not model_key:
            model_key = f"{provider_id}:{int(time.time() * 1000)}"

        record = {
            "key": model_key,
            "model": sanitized,
            "last_used": time.time(),
        }

        data = self._load()
        providers = data.setdefault("providers", {})
        provider_payload = providers.get(provider_id)
        if not isinstance(provider_payload, dict):
            provider_payload = {"label": provider_label, "entries": []}
        entries = provider_payload.get("entries")
        if not isinstance(entries, list):
            entries = []

        # Drop any existing entry with the same key
        entries = [entry for entry in entries if entry.get("key") != model_key]
        entries.insert(0, record)
        if len(entries) > self._max_entries:
            entries = entries[: self._max_entries]

        provider_payload["label"] = provider_label
        provider_payload["entries"] = entries
        providers[provider_id] = provider_payload

        self._save(data)
        return True

    def remove_model(self, provider_id: str, entry_key: str) -> bool:
        """Remove a cached model."""

        provider_id = str(provider_id or "").strip()
        entry_key = str(entry_key or "").strip()
        if not provider_id or not entry_key:
            return False

        if self._is_remote_provider(provider_id):
            descriptor = self._resolve_remote_provider(provider_id)
            if not descriptor:
                return False
            endpoint = descriptor.get("endpoint")
            if not endpoint:
                return False
            client = self._create_grpc_client(endpoint)
            if client is None:
                return False
            try:
                return client.evict_model_registry_entry(
                    entry_key, descriptor.get("id")
                )
            except nx_client.InferenceGrpcError:
                return False

        data = self._load()
        providers = data.get("providers")
        if not isinstance(providers, dict) or provider_id not in providers:
            return False

        payload = providers[provider_id]
        if not isinstance(payload, dict):
            return False

        entries = payload.get("entries")
        if not isinstance(entries, list):
            return False

        new_entries = [entry for entry in entries if entry.get("key") != entry_key]
        if len(new_entries) == len(entries):
            return False

        if new_entries:
            payload["entries"] = new_entries
            providers[provider_id] = payload
        else:
            providers.pop(provider_id, None)

        self._save(data)
        return True

    # Internal helpers ------------------------------------------------

    def _normalize_entries(
        self,
        provider_id: str,
        provider_label: str,
        entries: Optional[Iterable[Any]],
    ) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        if not entries:
            return normalized
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            key = entry.get("key")
            model = entry.get("model")
            if not key or not isinstance(model, dict):
                continue
            record = {
                "key": str(key),
                "model": model,
                "last_used": float(entry.get("last_used") or 0.0),
                "provider_id": provider_id,
                "provider_label": provider_label,
            }
            normalized.append(record)
        normalized.sort(key=lambda item: item.get("last_used", 0.0), reverse=True)
        return normalized

    def _compute_model_key(self, model: Dict[str, Any]) -> Optional[str]:
        for field in ("model_id", "path", "repo_id", "endpoint", "url", "name"):
            value = model.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
        identifier = model.get("id")
        if isinstance(identifier, str) and identifier.strip():
            return identifier.strip()
        return None

    def _sanitize_model_info(self, info: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(info, dict):
            return {}

        sanitized: Dict[str, Any] = {}
        for key, value in info.items():
            if key in {
                "provider_options",
                "default_provider",
                "preview_image",
                "access_token",
            }:
                continue
            sanitized[key] = self._coerce_json(value)

        if "source" not in sanitized:
            source = info.get("source")
            if isinstance(source, str) and source.strip():
                sanitized["source"] = source.strip()

        # Ensure we record a friendly name where possible
        if not sanitized.get("name"):
            name = self._derive_name(sanitized)
            if name:
                sanitized["name"] = name

        return sanitized

    def _derive_name(self, info: Dict[str, Any]) -> Optional[str]:
        for field in ("model_id", "repo_id", "endpoint_name", "model_name", "name"):
            value = info.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
        path = info.get("path")
        if isinstance(path, str) and path.strip():
            return os.path.basename(path.strip())
        url = info.get("url")
        if isinstance(url, str) and url.strip():
            return url.strip()
        return None

    def _coerce_json(self, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            result: Dict[str, Any] = {}
            for key, val in value.items():
                result[str(key)] = self._coerce_json(val)
            return result
        if isinstance(value, (list, tuple, set)):
            return [self._coerce_json(item) for item in value]
        try:
            text = str(value)
        except Exception:
            text = ""
        return text if text else None

    def _load(self) -> Dict[str, Any]:
        getter = getattr(self._settings, "model_registry", None)
        if callable(getter):
            try:
                raw = getter()  # type: ignore[misc]
            except Exception:
                raw = {}
        else:
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        if "providers" not in raw:
            # Support legacy flat mapping if present
            raw = {"providers": raw}
        providers = raw.get("providers")
        if not isinstance(providers, dict):
            providers = {}
        return {"providers": providers}

    def _save(self, data: Dict[str, Any]) -> None:
        payload = {"providers": data.get("providers", {})}
        setter = getattr(self._settings, "set_model_registry", None)
        if callable(setter):
            try:
                setter(payload)
            except Exception:
                pass

    # Remote helpers -------------------------------------------------

    def _iter_remote_providers(self) -> Iterable[Dict[str, str]]:
        for descriptor in self._provider_registry.remote():
            yield descriptor

    def _resolve_remote_provider(self, provider_id: str) -> Optional[Dict[str, str]]:
        descriptor = self._provider_registry.get(provider_id)
        if descriptor and descriptor.get("is_remote"):
            return descriptor
        return None

    @staticmethod
    def _is_remote_provider(provider_id: str) -> bool:
        return isinstance(provider_id, str) and provider_id.startswith("remote-")

    @staticmethod
    def _create_grpc_client(endpoint: str) -> Optional[Any]:
        endpoint = endpoint.strip()
        if not endpoint:
            return None
        try:
            return nx_client.InferenceGrpcClient(endpoint)
        except Exception:
            return None

    def _list_remote_entries(self, descriptor: Dict[str, str]) -> List[Dict[str, Any]]:
        endpoint = descriptor.get("endpoint") or ""
        client = self._create_grpc_client(endpoint)
        if client is None:
            return []
        provider_id = descriptor.get("id", "remote")
        try:
            entries = client.list_model_registry(provider_id)
        except nx_client.InferenceGrpcError:
            return []
        provider_label = descriptor.get("label", provider_id)
        normalized: List[Dict[str, Any]] = []
        for entry in entries:
            model_payload = {
                "model_id": entry.model_id,
                "name": entry.display_name,
                "source": entry.source,
                "task_type": entry.task,
                "format": entry.format,
                "metadata": dict(entry.metadata),
                "preferred_provider_id": provider_id,
                "registry_entry_id": entry.entry_id,
            }
            artifact_path = entry.metadata.get("artifact_path")
            if artifact_path:
                model_payload.setdefault("path", artifact_path)
            artifact_sha = entry.metadata.get("artifact_sha256")
            if artifact_sha:
                model_payload.setdefault("artifact_sha256", artifact_sha)
            provider_cache_dir = entry.metadata.get("provider_cache_dir")
            if provider_cache_dir:
                model_payload.setdefault("provider_cache_dir", provider_cache_dir)
            normalized.append(
                {
                    "key": entry.entry_id,
                    "model": model_payload,
                    "last_used": float(entry.last_used_epoch_ms) / 1000.0,
                    "provider_id": provider_id,
                    "provider_label": provider_label,
                }
            )
        normalized.sort(key=lambda item: item.get("last_used", 0.0), reverse=True)
        return normalized


__all__ = ["ModelRegistry"]
