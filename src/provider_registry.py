# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Central registry for inference providers derived from plugin settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from qgis.PyQt.QtWidgets import QComboBox

from .contracts import ProviderConfig
from .plugin_settings import PluginSettings, sanitize_grpc_endpoint

_DEFAULT_LOCAL_ID = "local"
_DEFAULT_LOCAL_LABEL = "Local (this machine)"


@dataclass(frozen=True)
class ProviderRecord:
    """Immutable representation of a provider entry."""

    id: str
    label: str
    is_remote: bool
    endpoint: str = ""
    provider_name: str = ""
    max_gpu_devices: int = 0
    max_cpu_cores: int = 0

    def as_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "is_remote": self.is_remote,
            "max_gpu_devices": self.max_gpu_devices,
            "max_cpu_cores": self.max_cpu_cores,
        }
        if self.endpoint:
            payload["endpoint"] = self.endpoint
        if self.provider_name:
            payload["provider_name"] = self.provider_name
        return payload


class ProviderRegistry:
    """Immutable list of providers available to the plugin."""

    def __init__(self, providers: Iterable[ProviderRecord]) -> None:
        normalized: List[ProviderRecord] = []
        index: Dict[str, ProviderRecord] = {}
        has_local = False
        for provider in providers:
            if provider.id in index:
                continue
            normalized.append(provider)
            index[provider.id] = provider
            if provider.id == _DEFAULT_LOCAL_ID:
                has_local = True
        if not has_local:
            local = ProviderRecord(id=_DEFAULT_LOCAL_ID, label=_DEFAULT_LOCAL_LABEL, is_remote=False)
            normalized.insert(0, local)
            index[local.id] = local  # get() and provider_config() know the implicit local provider too
        self._providers = tuple(normalized)
        self._index = index

    def all(self) -> List[Dict[str, Any]]:
        return [provider.as_dict() for provider in self._providers]

    def remote(self) -> List[Dict[str, Any]]:
        return [
            provider.as_dict() for provider in self._providers if provider.is_remote
        ]

    def get(self, provider_id: str) -> Optional[Dict[str, Any]]:
        provider = self._index.get(str(provider_id))
        return provider.as_dict() if provider else None

    def provider_config(self, provider_id: str, *, timeout_s: float) -> ProviderConfig:
        """``ProviderConfig`` v1 for a local or remote provider.

        ``timeout_s`` is the caller's: the contract gives it no default (CONTRACTS.md
        section 4). Raises KeyError for an unknown id and ValueError
        (``contracts.ContractError``) for an endpoint the contract refuses.
        """

        provider = self._index.get(str(provider_id))
        if provider is None:
            raise KeyError(provider_id)
        if provider.is_remote:
            return ProviderConfig(provider_id=provider.id, compute_kind="remote", timeout_s=timeout_s,
                                  endpoint=provider.endpoint)
        return ProviderConfig(provider_id=provider.id, compute_kind="local", timeout_s=timeout_s)


_PROVIDER_REGISTRY: ProviderRegistry | None = None


def _build_registry_from_settings(
    settings: Optional[PluginSettings],
) -> ProviderRegistry:
    records: List[ProviderRecord] = []

    local_gpu_devices = 0
    local_cpu_cores = 0
    if settings is not None:
        try:
            local_gpu_devices = max(0, int(settings.local_inference_max_gpus()))
        except Exception:
            local_gpu_devices = 0
        try:
            local_cpu_cores = max(0, int(settings.local_inference_max_cpus()))
        except Exception:
            local_cpu_cores = 0

    records.append(
        ProviderRecord(
            id=_DEFAULT_LOCAL_ID,
            label=_DEFAULT_LOCAL_LABEL,
            is_remote=False,
            max_gpu_devices=local_gpu_devices,
            max_cpu_cores=local_cpu_cores,
        )
    )

    remote_records: List[Dict[str, Any]] = []
    if settings is not None:
        try:
            remote_records = settings.remote_inference_providers()
        except Exception:
            remote_records = []

    for idx, descriptor in enumerate(remote_records):
        if not isinstance(descriptor, dict):
            continue
        try:
            endpoint = sanitize_grpc_endpoint(descriptor.get("url", ""))
        except ValueError:  # stored by an earlier build: listed as stored; a job on it fails
            endpoint = str(descriptor.get("url") or "").strip()
        if not endpoint:
            continue
        name = str(descriptor.get("name") or "").strip() or "Remote Provider"
        label = f"{name} ({endpoint})" if name else endpoint
        gpu_devices = 0
        cpu_cores = 0
        try:
            gpu_devices = max(0, int(descriptor.get("max_gpu_devices", 0)))
        except Exception:
            gpu_devices = 0
        try:
            cpu_cores = max(0, int(descriptor.get("max_cpu_cores", 0)))
        except Exception:
            cpu_cores = 0
        records.append(
            ProviderRecord(
                id=f"remote-{idx}",
                label=label,
                is_remote=True,
                endpoint=endpoint,
                provider_name=name,
                max_gpu_devices=gpu_devices,
                max_cpu_cores=cpu_cores,
            )
        )

    return ProviderRegistry(records)


def cloud_provider_config(settings: PluginSettings, *, model: str = "") -> ProviderConfig:
    """``ProviderConfig`` v1 for the Quick Labels cloud provider (OpenAI or Azure OpenAI,
    direct or proxy). It names its credential by reference only. Raises
    ``cloud.CloudConfigError`` when the settings are incomplete."""

    return settings.cloud_settings().provider_config(model=model)


def initialize_provider_registry(settings: PluginSettings) -> ProviderRegistry:
    registry = _build_registry_from_settings(settings)
    set_provider_registry(registry)
    return registry


def set_provider_registry(registry: ProviderRegistry) -> None:
    global _PROVIDER_REGISTRY
    _PROVIDER_REGISTRY = registry


def get_provider_registry() -> ProviderRegistry:
    if _PROVIDER_REGISTRY is None:
        raise RuntimeError("Provider registry has not been initialized.")
    return _PROVIDER_REGISTRY


def get_provider_registry_or_default(
    settings: Optional[PluginSettings] = None,
) -> ProviderRegistry:
    if _PROVIDER_REGISTRY is not None:
        return _PROVIDER_REGISTRY
    registry = _build_registry_from_settings(settings)
    set_provider_registry(registry)
    return registry


def _select_default_provider(
    options: List[Dict[str, Any]], preferred: Optional[str]
) -> str:
    if preferred:
        for option in options:
            if option.get("id") == preferred:
                return preferred
    for candidate in (_DEFAULT_LOCAL_ID,):
        for option in options:
            if option.get("id") == candidate:
                return candidate
    return options[0].get("id", _DEFAULT_LOCAL_ID) if options else _DEFAULT_LOCAL_ID


def build_provider_options(
    model_info: Dict[str, Any],
    *,
    preferred_provider: Optional[str] = None,
    settings: Optional[PluginSettings] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    registry = get_provider_registry_or_default(settings)
    include_remote = bool(model_info.get("model_spec"))
    preferred = preferred_provider or model_info.get("preferred_provider_id")
    if (
        not include_remote
        and isinstance(preferred, str)
        and preferred.startswith("remote-")
    ):
        include_remote = True
    if not include_remote:
        source_value = str(model_info.get("source") or "").strip().lower()
        if source_value == "remote":
            include_remote = True

    options: List[Dict[str, Any]] = []
    for descriptor in registry.all():
        provider_id = descriptor.get("id")
        if not provider_id:
            continue
        if descriptor.get("is_remote") and not include_remote:
            continue
        entry: Dict[str, Any] = {
            "id": provider_id,
            "label": descriptor.get("label") or provider_id,
            "is_remote": bool(descriptor.get("is_remote")),
            "max_gpu_devices": int(descriptor.get("max_gpu_devices", 0) or 0),
            "max_cpu_cores": int(descriptor.get("max_cpu_cores", 0) or 0),
        }
        endpoint = descriptor.get("endpoint")
        if endpoint:
            entry["endpoint"] = endpoint
        provider_name = descriptor.get("provider_name")
        if provider_name:
            entry["provider_name"] = provider_name
        options.append(entry)

    default_provider = _select_default_provider(
        options, preferred if isinstance(preferred, str) else None
    )
    return options, default_provider


def populate_provider_combo(
    combo: QComboBox,
    model_info: Dict[str, Any],
    *,
    preferred_provider: Optional[str] = None,
    settings: Optional[PluginSettings] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], str, Optional[str]]:
    providers, default_provider = build_provider_options(
        model_info,
        preferred_provider=preferred_provider,
        settings=settings,
    )
    provider_map: Dict[str, Dict[str, Any]] = {
        p["id"]: p for p in providers if p.get("id")
    }

    combo.blockSignals(True)
    combo.clear()
    for option in providers:
        provider_id = option.get("id")
        label = option.get("label")
        if not provider_id or not label:
            continue
        combo.addItem(label, provider_id)
    combo.blockSignals(False)

    selected_provider_id: Optional[str] = None
    if default_provider and provider_map.get(default_provider):
        index = combo.findData(default_provider)
        if index >= 0:
            combo.setCurrentIndex(index)
            selected_provider_id = default_provider
    if selected_provider_id is None and combo.count():
        combo.setCurrentIndex(0)
        selected_provider_id = combo.itemData(0)

    return providers, provider_map, default_provider, selected_provider_id


__all__ = [
    "ProviderRegistry",
    "ProviderRecord",
    "cloud_provider_config",
    "initialize_provider_registry",
    "set_provider_registry",
    "get_provider_registry",
    "get_provider_registry_or_default",
    "build_provider_options",
    "populate_provider_combo",
]
