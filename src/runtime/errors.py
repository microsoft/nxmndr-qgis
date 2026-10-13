# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Actionable worker errors (standard library only)."""

from __future__ import annotations

from dataclasses import dataclass

# What went wrong, as a stable key for UI and tests.
ERROR_KINDS = (
    "missing_interpreter",       # no worker Python configured, or it does not exist / is not executable
    "incompatible_environment",  # worker environment is QGIS's own, or lacks/mismatches required packages
    "incompatible_version",      # handshake: contracts or worker version this plugin cannot talk to
    "startup_timeout",           # no ready line within the startup bound
    "startup_failed",            # worker reported fatal or exited before it was ready
    "crashed",                   # worker exited while ready (not asked to stop)
    "protocol_error",            # worker wrote a line that is not a valid process-control event
    "cancel_timeout",            # a cancelled helper did not stop in time; the worker was restarted
)

INSTALL_HINT = (
    "Create or repair the worker environment with worker/install_worker_env.py and set "
    "Settings > Runtime > Worker Python to the python it prints."
)


@dataclass(frozen=True)
class WorkerError:
    """One failure, with a message a user can act on.

    ``details`` holds supporting text such as the tail of the worker's stderr. It never
    holds environment values or secrets.
    """

    kind: str
    message: str
    details: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ERROR_KINDS:
            raise ValueError(f"unknown worker error kind {self.kind!r}")

    def __str__(self) -> str:
        return self.message if not self.details else f"{self.message}\n{self.details}"


class WorkerLaunchError(RuntimeError):
    """The worker cannot be launched; carries the actionable :class:`WorkerError`."""

    def __init__(self, error: WorkerError) -> None:
        super().__init__(str(error))
        self.error = error


class WorkerNotReady(RuntimeError):
    """A helper was submitted while the worker was not ready."""


__all__ = ["ERROR_KINDS", "INSTALL_HINT", "WorkerError", "WorkerLaunchError", "WorkerNotReady"]
