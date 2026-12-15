# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""ModelSelection v1 and ProviderConfig v1.

Both are pure data: no Python classes, Qt objects, arrays or credential values.
A credential is named by ``credential_ref`` and resolved just before use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Mapping

from .common import (
    ContractError,
    check_fields,
    check_header,
    header,
    req_float,
    req_str,
    str_map,
)

SOURCE_KINDS = ("local", "huggingface", "url", "azure_foundry")
MODEL_FORMATS = ("", "pytorch", "onnx", "huggingface", "torchhub")
TASKS = ("", "classification", "segmentation", "object_detection", "embedding", "custom")

COMPUTE_KINDS = ("local", "remote", "cloud")
CLOUD_PROVIDERS = ("openai", "azure_openai")
CONNECTION_MODES = ("direct", "proxy")
CREDENTIAL_SCHEMES = ("qgis_auth", "os_keyring", "memory")


def validate_credential_ref(value: str, where: str) -> str:
    """``""`` (no credential) or ``"<scheme>:<id>"`` with a known scheme."""

    req_str(value, where)
    if not value:
        return value
    scheme, sep, ident = value.partition(":")
    if not sep or not ident or scheme not in CREDENTIAL_SCHEMES:
        raise ContractError(
            f"{where}: {value!r} must be '<scheme>:<id>' with scheme in {list(CREDENTIAL_SCHEMES)}"
        )
    return value


@dataclass(frozen=True)
class ModelSelection:
    """One canonical, normalized model choice emitted by the selector."""

    CONTRACT: ClassVar[str] = "model_selection"
    VERSION: ClassVar[int] = 1

    source_kind: str
    locator: str
    format: str = ""
    task: str = ""
    model_class: str = ""
    revision: str = ""
    source_metadata: Dict[str, str] = field(default_factory=dict)
    preferred_provider_id: str = ""

    def __post_init__(self) -> None:
        where = self.CONTRACT
        req_str(self.source_kind, f"{where}.source_kind", choices=SOURCE_KINDS)
        req_str(self.locator, f"{where}.locator", non_empty=True)
        req_str(self.format, f"{where}.format", choices=MODEL_FORMATS)
        req_str(self.task, f"{where}.task", choices=TASKS)
        req_str(self.model_class, f"{where}.model_class")
        req_str(self.revision, f"{where}.revision")
        object.__setattr__(
            self, "source_metadata", str_map(self.source_metadata, f"{where}.source_metadata")
        )
        req_str(self.preferred_provider_id, f"{where}.preferred_provider_id")

    def to_dict(self) -> Dict[str, Any]:
        out = header(self.CONTRACT, self.VERSION)
        out.update(
            source_kind=self.source_kind,
            locator=self.locator,
            format=self.format,
            task=self.task,
            model_class=self.model_class,
            revision=self.revision,
            source_metadata=dict(self.source_metadata),
            preferred_provider_id=self.preferred_provider_id,
        )
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelSelection":
        check_header(data, cls.CONTRACT, cls.VERSION)
        check_fields(
            data,
            cls.CONTRACT,
            required=("source_kind", "locator"),
            optional=(
                "format",
                "task",
                "model_class",
                "revision",
                "source_metadata",
                "preferred_provider_id",
            ),
        )
        return cls(
            source_kind=data["source_kind"],
            locator=data["locator"],
            format=data.get("format", ""),
            task=data.get("task", ""),
            model_class=data.get("model_class", ""),
            revision=data.get("revision", ""),
            source_metadata=data.get("source_metadata", {}),
            preferred_provider_id=data.get("preferred_provider_id", ""),
        )


@dataclass(frozen=True)
class ProviderConfig:
    """Where and how a job runs. Cloud identity is separate from connection mode."""

    CONTRACT: ClassVar[str] = "provider_config"
    VERSION: ClassVar[int] = 1

    provider_id: str
    compute_kind: str
    timeout_s: float
    endpoint: str = ""
    cloud_provider: str = ""
    connection_mode: str = ""
    model: str = ""
    api_version: str = ""
    organization: str = ""
    project: str = ""
    credential_ref: str = ""

    def __post_init__(self) -> None:
        where = self.CONTRACT
        req_str(self.provider_id, f"{where}.provider_id", non_empty=True)
        req_str(self.compute_kind, f"{where}.compute_kind", choices=COMPUTE_KINDS)
        object.__setattr__(
            self,
            "timeout_s",
            req_float(self.timeout_s, f"{where}.timeout_s", minimum=0.0, exclusive_minimum=True),
        )
        for name in ("endpoint", "cloud_provider", "connection_mode", "model", "api_version",
                     "organization", "project"):
            req_str(getattr(self, name), f"{where}.{name}")
        validate_credential_ref(self.credential_ref, f"{where}.credential_ref")
        if "@" in self.endpoint:
            raise ContractError(f"{where}.endpoint: must not embed user credentials ('@')")

        if self.compute_kind == "cloud":
            req_str(self.cloud_provider, f"{where}.cloud_provider", choices=CLOUD_PROVIDERS)
            req_str(self.connection_mode, f"{where}.connection_mode", choices=CONNECTION_MODES)
            req_str(self.endpoint, f"{where}.endpoint", non_empty=True)
            req_str(self.model, f"{where}.model", non_empty=True)
            if self.cloud_provider != "azure_openai" and self.api_version:
                raise ContractError(f"{where}.api_version: only valid for azure_openai")
            if self.cloud_provider != "openai" and (self.organization or self.project):
                raise ContractError(f"{where}.organization/project: only valid for openai")
        else:
            for name in ("cloud_provider", "connection_mode", "api_version", "organization",
                         "project"):
                if getattr(self, name):
                    raise ContractError(f"{where}.{name}: only valid when compute_kind == 'cloud'")
            if self.compute_kind == "remote":
                req_str(self.endpoint, f"{where}.endpoint", non_empty=True)

    def to_dict(self) -> Dict[str, Any]:
        out = header(self.CONTRACT, self.VERSION)
        out.update(
            provider_id=self.provider_id,
            compute_kind=self.compute_kind,
            timeout_s=self.timeout_s,
            endpoint=self.endpoint,
            cloud_provider=self.cloud_provider,
            connection_mode=self.connection_mode,
            model=self.model,
            api_version=self.api_version,
            organization=self.organization,
            project=self.project,
            credential_ref=self.credential_ref,
        )
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProviderConfig":
        check_header(data, cls.CONTRACT, cls.VERSION)
        optional = ("endpoint", "cloud_provider", "connection_mode", "model", "api_version",
                    "organization", "project", "credential_ref")
        check_fields(
            data,
            cls.CONTRACT,
            required=("provider_id", "compute_kind", "timeout_s"),
            optional=optional,
        )
        return cls(
            provider_id=data["provider_id"],
            compute_kind=data["compute_kind"],
            timeout_s=data["timeout_s"],
            **{name: data.get(name, "") for name in optional},
        )


__all__ = [
    "CLOUD_PROVIDERS",
    "COMPUTE_KINDS",
    "CONNECTION_MODES",
    "CREDENTIAL_SCHEMES",
    "MODEL_FORMATS",
    "ModelSelection",
    "ProviderConfig",
    "SOURCE_KINDS",
    "TASKS",
    "validate_credential_ref",
]
