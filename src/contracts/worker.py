# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Process-control messages between QGIS and the isolated worker (v1).

Newline-delimited JSON: QGIS writes WorkerCommand lines to the worker's stdin; the
worker writes WorkerEvent lines to stdout. stderr carries logs only. Tiles and
inference results never use this channel; they use nxmndr gRPC.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Mapping, Optional, Union

from .common import (
    CONTRACTS_VERSION,
    ContractError,
    as_mapping,
    check_fields,
    check_header,
    header,
    json_value,
    req_float,
    req_int,
    req_str,
    str_map,
)
from .jobs import HELPER_OPERATIONS, JobRequest
from .selection import validate_credential_ref

WORKER_COMMANDS = ("start_helper", "cancel", "shutdown")
WORKER_EVENTS = (
    "ready",
    "helper_progress",
    "helper_result",
    "helper_error",
    "helper_cancelled",
    "cancel_ack",
    "shutdown_ack",
    "fatal",
)
HELPER_TERMINAL_EVENTS = frozenset({"helper_result", "helper_error", "helper_cancelled"})
REDACTED = "***"


@dataclass(frozen=True)
class WorkerCommand:
    """One line QGIS sends to the worker.

    ``secrets`` maps a credential_ref to its resolved value. It is the only place a
    secret appears in any contract; it exists only on ``start_helper`` for the
    job's own provider credential, is excluded from ``repr`` and must be logged via
    :meth:`redacted_dict` only.
    """

    CONTRACT: ClassVar[str] = "worker_command"
    VERSION: ClassVar[int] = 1

    command: str
    request_id: str
    job: Optional[JobRequest] = None
    target_request_id: str = ""
    secrets: Dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        where = self.CONTRACT
        req_str(self.command, f"{where}.command", choices=WORKER_COMMANDS)
        req_str(self.request_id, f"{where}.request_id", non_empty=True)
        req_str(self.target_request_id, f"{where}.target_request_id")
        secrets = str_map(self.secrets, f"{where}.secrets", forbid_secret_keys=False)
        for ref in secrets:
            validate_credential_ref(ref, f"{where}.secrets key")
        object.__setattr__(self, "secrets", secrets)
        if self.job is not None and not isinstance(self.job, JobRequest):
            raise ContractError(f"{where}.job: expected JobRequest")

        if self.command == "start_helper":
            if self.job is None:
                raise ContractError(f"{where}: start_helper needs job")
            if self.job.operation not in HELPER_OPERATIONS:
                raise ContractError(f"{where}: {self.job.operation} is not a helper operation")
            if self.target_request_id:
                raise ContractError(f"{where}: start_helper does not take target_request_id")
            allowed_ref = self.job.provider.credential_ref if self.job.provider else ""
            extra = sorted(ref for ref in secrets if ref != allowed_ref)
            if extra:
                raise ContractError(f"{where}.secrets: only the job provider's credential_ref may be sent")
        else:
            if self.job is not None or secrets:
                raise ContractError(f"{where}: {self.command} takes no job or secrets")
            if self.command == "cancel":
                req_str(self.target_request_id, f"{where}.target_request_id", non_empty=True)
            elif self.target_request_id:
                raise ContractError(f"{where}: shutdown does not take target_request_id")

    def to_dict(self) -> Dict[str, Any]:
        out = header(self.CONTRACT, self.VERSION)
        out.update(
            command=self.command,
            request_id=self.request_id,
            job=self.job.to_dict() if self.job else None,
            target_request_id=self.target_request_id,
            secrets=dict(self.secrets),
        )
        return out

    def redacted_dict(self) -> Dict[str, Any]:
        out = self.to_dict()
        out["secrets"] = {ref: REDACTED for ref in self.secrets}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkerCommand":
        check_header(data, cls.CONTRACT, cls.VERSION)
        check_fields(
            data, cls.CONTRACT,
            required=("command", "request_id"),
            optional=("job", "target_request_id", "secrets"),
        )
        job = data.get("job")
        return cls(
            command=data["command"],
            request_id=data["request_id"],
            job=None if job is None else JobRequest.from_dict(job),
            target_request_id=data.get("target_request_id", ""),
            secrets=data.get("secrets", {}),
        )


@dataclass(frozen=True)
class WorkerReady:
    """Payload of the ``ready`` event: the startup/version handshake."""

    worker_version: str
    contracts_version: int
    python_version: str
    numpy_version: str
    grpc_endpoint: str
    pid: int
    capabilities: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        req_str(self.worker_version, "ready.worker_version", non_empty=True)
        req_int(self.contracts_version, "ready.contracts_version", minimum=1)
        req_str(self.python_version, "ready.python_version", non_empty=True)
        req_str(self.numpy_version, "ready.numpy_version")
        req_str(self.grpc_endpoint, "ready.grpc_endpoint", non_empty=True)
        req_int(self.pid, "ready.pid", minimum=1)
        object.__setattr__(self, "capabilities", str_map(self.capabilities, "ready.capabilities"))

    @property
    def compatible(self) -> bool:
        return self.contracts_version == CONTRACTS_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "worker_version": self.worker_version,
            "contracts_version": self.contracts_version,
            "python_version": self.python_version,
            "numpy_version": self.numpy_version,
            "grpc_endpoint": self.grpc_endpoint,
            "pid": self.pid,
            "capabilities": dict(self.capabilities),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "WorkerReady":
        data = as_mapping(data, "ready")
        required = ("worker_version", "contracts_version", "python_version", "numpy_version", "grpc_endpoint", "pid")
        check_fields(data, "ready", required=required, optional=("capabilities",), headered=False)
        return cls(capabilities=data.get("capabilities", {}), **{k: data[k] for k in required})


@dataclass(frozen=True)
class WorkerEvent:
    """One line the worker writes. Helper events carry the helper's request_id;
    each helper request gets exactly one of helper_result/helper_error/helper_cancelled."""

    CONTRACT: ClassVar[str] = "worker_event"
    VERSION: ClassVar[int] = 1

    event: str
    request_id: str = ""
    ready: Optional[WorkerReady] = None
    progress: Optional[float] = None
    message: str = ""
    error_code: str = ""
    result: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        where = self.CONTRACT
        req_str(self.event, f"{where}.event", choices=WORKER_EVENTS)
        req_str(self.request_id, f"{where}.request_id")
        req_str(self.message, f"{where}.message")
        req_str(self.error_code, f"{where}.error_code")
        if self.ready is not None and not isinstance(self.ready, WorkerReady):
            raise ContractError(f"{where}.ready: expected WorkerReady")
        object.__setattr__(self, "result", json_value(self.result, f"{where}.result"))
        if not isinstance(self.result, dict):
            raise ContractError(f"{where}.result: expected a JSON object")
        if self.progress is not None:
            object.__setattr__(
                self, "progress", req_float(self.progress, f"{where}.progress", minimum=0.0, maximum=1.0)
            )

        ev = self.event
        if (ev == "ready") != (self.ready is not None):
            raise ContractError(f"{where}: ready payload only and always on the ready event")
        if ev in ("ready", "fatal"):
            if self.request_id:
                raise ContractError(f"{where}: {ev} has no request_id")
        else:
            req_str(self.request_id, f"{where}.request_id", non_empty=True)
        if (ev == "helper_progress") != (self.progress is not None):
            raise ContractError(f"{where}: progress only and always on helper_progress")
        if ev in ("helper_error", "fatal"):
            req_str(self.message, f"{where}.message", non_empty=True)
        if ev != "helper_result" and self.result:
            raise ContractError(f"{where}: result only on helper_result")

    def to_dict(self) -> Dict[str, Any]:
        out = header(self.CONTRACT, self.VERSION)
        out.update(
            event=self.event,
            request_id=self.request_id,
            ready=self.ready.to_dict() if self.ready else None,
            progress=self.progress,
            message=self.message,
            error_code=self.error_code,
            result=json_value(self.result, "result"),
        )
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkerEvent":
        check_header(data, cls.CONTRACT, cls.VERSION)
        check_fields(
            data, cls.CONTRACT,
            required=("event",),
            optional=("request_id", "ready", "progress", "message", "error_code", "result"),
        )
        ready = data.get("ready")
        return cls(
            event=data["event"],
            request_id=data.get("request_id", ""),
            ready=None if ready is None else WorkerReady.from_dict(ready),
            progress=data.get("progress"),
            message=data.get("message", ""),
            error_code=data.get("error_code", ""),
            result=data.get("result", {}),
        )


def encode_line(message: Union[WorkerCommand, WorkerEvent]) -> str:
    """One NDJSON line (with trailing newline). Never log the result for commands
    that carry secrets; log ``redacted_dict()`` instead."""

    return json.dumps(message.to_dict(), separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n"


def decode_line(line: str) -> Union[WorkerCommand, WorkerEvent]:
    try:
        data = json.loads(line)
    except ValueError as exc:
        raise ContractError(f"not a JSON line: {exc}") from exc
    data = as_mapping(data, "line")
    kind = data.get("contract")
    if kind == WorkerCommand.CONTRACT:
        return WorkerCommand.from_dict(data)
    if kind == WorkerEvent.CONTRACT:
        return WorkerEvent.from_dict(data)
    raise ContractError(f"unknown process-control contract {kind!r}")


__all__ = [
    "HELPER_TERMINAL_EVENTS",
    "REDACTED",
    "WORKER_COMMANDS",
    "WORKER_EVENTS",
    "WorkerCommand",
    "WorkerEvent",
    "WorkerReady",
    "decode_line",
    "encode_line",
]
