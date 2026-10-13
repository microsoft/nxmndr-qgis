# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Ownership checks for the worker's process group (standard library only).

On POSIX the worker makes itself a session and process-group leader before it
starts anything else (``os.setsid``), so every process it spawns (the gRPC
service's Torch RPC child, helper subprocesses) shares its group ID, which equals
the worker's PID. The supervisor records that group only after checking, while
the worker is alive and unreaped, that it really leads its own group and that the
group is not QGIS's. Only such a verified group is ever signalled: the supervisor
never signals a PID or group it did not launch. Windows has no process groups in
this sense; there the supervisor terminates only the worker process itself.

After the worker exits, the supervisor sweeps the recorded group once. The system
does not reuse a group ID while any member is alive, so the sweep can reach only
the worker's leftover descendants. Residual risk: if none are left and the PID space
wraps within milliseconds to a new process that makes itself a group leader with
that same ID, the sweep would signal it. A descendant that calls ``setsid`` itself
leaves the group and is not swept.
"""

from __future__ import annotations

import os
import signal
from typing import Optional


def owned_group(pid: Optional[int]) -> Optional[int]:
    """The worker's process group if it leads its own group distinct from ours, else None."""

    if not pid or not hasattr(os, "getpgid"):
        return None
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return None
    if pgid != pid or pgid == os.getpgrp():
        return None
    return pgid


def signal_group(pgid: Optional[int], sig: int = getattr(signal, "SIGKILL", signal.SIGTERM)) -> bool:
    """Send ``sig`` to a verified worker group. False if nothing was signalled."""

    if not pgid or not hasattr(os, "killpg") or pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


__all__ = ["owned_group", "signal_group"]
