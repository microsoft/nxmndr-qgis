# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Persistent registry for previously used models grouped by inference provider.

Serialization is allowlisted and credential-free (plan bug 8): a stored entry holds
``model_selection.selection_payload`` output, that is the allowlisted legacy fields
plus ``contracts.ModelSelection``. Entries written by older versions are cleaned the
same way when read, so the next write drops any credential they held.

Load-path rule (CONTRACTS.md 1.4): standard library, ``contracts`` and
``model_selection`` at module scope. The nxmndr wire client (remote registries) and
the Qt provider registry are imported when first needed.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional

from .contracts import ContractError, ModelSelection
from .model_selection import (
    SELECTION_KEY,
    normalize_selection,
    sanitize_payload,
    selection_payload,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .plugin_settings import PluginSettings
    from .provider_registry import ProviderRegistry

logger = logging.getLogger("nxmndr.ModelRegistry")

_MAX_ENTRIES_PER_PROVIDER = 20


def _clean_model(model: Mapping[str, Any]) -> Dict[str, Any]:
    """Allowlisted copy of a stored model payload; an invalid embedded selection is dropped."""

    cleaned = sanitize_payload(model)
    embedded = model.get(SELECTION_KEY)
    if isinstance(embedded, Mapping):
        try:
            cleaned[SELECTION_KEY] = ModelSelection.from_dict(embedded).to_dict()
        except ContractError:
            pass  # re-derived from the legacy fields when the entry is selected
    return cleaned


class ModelRegistry:
    """Persist and retrieve model selections for quick reuse."""

    def __init__(
        self,
        settings: "PluginSettings",
        *,
        provider_registry: "ProviderRegistry | None" = None,
        max_entries_per_provider: int = _MAX_ENTRIES_PER_PROVIDER,
    ) -> None:
        self._settings = settings
        self._max_entries = max(1, int(max_entries_per_provider))
        if provider_registry is None:
            from .provider_registry import get_provider_registry_or_default

            provider_registry = get_provider_registry_or_default(settings)
        self._provider_registry = provider_registry

    def update_provider_registry(self, registry: "ProviderRegistry") -> None:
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
            for key in ("endpoint", "provider_name"):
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

    def record_selection(
        self,
        provider_id: str,
        provider_label: str,
        selection: ModelSelection,
        *,
        display: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Persist ``selection`` under ``provider_id``. Returns True when data changed.

        The one write path. The stored model is ``selection_payload(display,
        selection)``: the allowlisted legacy fields of ``display`` (names, task labels,
        run preferences) plus the canonical selection, never a credential or an
        object. Entries are keyed by the selection's locator, so choosing a model
        again moves its entry to the front instead of adding a duplicate.
        """

        if not isinstance(selection, ModelSelection):
            raise TypeError(f"expected a ModelSelection, got {type(selection).__name__}")
        provider_id = str(provider_id or "local").strip() or "local"
        if self._is_remote_provider(provider_id):
            # Remote providers maintain their own registry on the server.
            return False
        provider_label = str(provider_label or provider_id).strip() or provider_id
        model = selection_payload(display or {}, selection)
        if not model.get("name"):
            model["name"] = self._derive_name(model) or selection.locator

        model_key = selection.locator
        record = {
            "key": model_key,
            "model": model,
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
            nx_client = self._wire_client()
            client = self._create_grpc_client(endpoint, nx_client)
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
        # Clean every stored model now, so whatever is written next is allowlisted.
        for payload in providers.values():
            if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
                continue
            payload["entries"] = [
                {**entry, "model": _clean_model(entry["model"])}
                for entry in payload["entries"]
                if isinstance(entry, dict) and isinstance(entry.get("model"), dict)
            ]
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
    def _wire_client() -> Optional[Any]:
        """The nxmndr wire client module, imported on first remote use (CONTRACTS.md 1.5)."""

        try:
            from nxmndr import client as nx_client
        except Exception as exc:  # host runtime missing: remote registries unavailable
            logger.warning("Remote model registry unavailable: %s", exc)
            return None
        return nx_client

    @staticmethod
    def _create_grpc_client(endpoint: str, nx_client: Optional[Any]) -> Optional[Any]:
        endpoint = endpoint.strip()
        if not endpoint or nx_client is None:
            return None
        try:
            return nx_client.InferenceGrpcClient(endpoint)
        except Exception:
            return None

    def _list_remote_entries(self, descriptor: Dict[str, str]) -> List[Dict[str, Any]]:
        endpoint = descriptor.get("endpoint") or ""
        nx_client = self._wire_client()
        client = self._create_grpc_client(endpoint, nx_client)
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
            normalized.append(
                {
                    "key": entry.entry_id,
                    "model": _clean_model(model_payload),
                    "last_used": float(entry.last_used_epoch_ms) / 1000.0,
                    "provider_id": provider_id,
                    "provider_label": provider_label,
                }
            )
        normalized.sort(key=lambda item: item.get("last_used", 0.0), reverse=True)
        return normalized


class ModelUsageRegistryMixin:
    """Usage recording of ``InferenceWidget`` (moved out of the inference view at da59c95).

    One allowlisted path: the view's ``model_info`` plus the run's task label is
    normalized into a ``ModelSelection`` and stored with
    ``ModelRegistry.record_selection``. Needs ``model_registry``, ``model_info``,
    ``inference_settings`` and the ``registry_updated`` signal on the view.
    """

    def _register_model_usage(self, provider_id: str, provider_label: str) -> None:
        if not self.model_registry or not isinstance(self.model_info, dict):
            return
        display: Dict[str, Any] = dict(self.model_info)
        for key in ("pipeline", "task_type"):
            value = self.inference_settings.get(key)
            if value:
                display[key] = value
        if "model_id" not in display:
            identifier = display.get("path") or display.get("repo_id") or display.get("name")
            if identifier:
                display["model_id"] = str(identifier)
        try:
            selection = normalize_selection(display, preferred_provider_id=provider_id)
            saved = self.model_registry.record_selection(
                provider_id, provider_label, selection, display=display
            )
        except Exception as exc:
            if hasattr(self, "logger"):
                try:
                    self.logger.debug("Failed to register model: %s", exc)
                except Exception:
                    pass
            return
        if saved:
            self.registry_updated.emit()


__all__ = ["ModelRegistry", "ModelUsageRegistryMixin"]
