# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Build the worker command line and check the configured interpreter (standard library only).

The worker always runs as ``<worker_python> -E -s -B -u ...``: ``-E`` ignores any
PYTHON* variable that might survive, ``-s`` skips the per-user site-packages that
every Python of that version shares, ``-B`` writes no bytecode (a source checkout
of the worker or the plugin's contracts is never written to; ``-E`` also drops
PYTHONDONTWRITEBYTECODE), ``-u`` keeps the protocol unbuffered. The
contracts package is passed by path (``--contracts-dir``) so the worker validates
messages with exactly the code the plugin uses; its parent directory (the plugin)
is never put on the worker's ``sys.path``.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from typing import Mapping, Optional, Sequence, Tuple

from .environment import WorkerEnvironment, build_worker_env
from .errors import INSTALL_HINT, WorkerError, WorkerLaunchError
from .settings import RuntimeSettings
from .transport import LaunchSpec

WORKER_MODULE = "nxmndr_worker"
SOURCE_LAUNCHER = "run_worker.py"
INTERPRETER_FLAGS = ("-E", "-s", "-B", "-u")


def default_contracts_dir() -> str:
    """The plugin's own contracts package directory."""

    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "contracts")


def check_interpreter(path: str, *, platform: str = sys.platform) -> Optional[WorkerError]:
    """Static checks on the configured worker Python; None when it looks usable."""

    if not path:
        return WorkerError("missing_interpreter", f"No worker Python is configured. {INSTALL_HINT}")
    if not os.path.isfile(path):
        return WorkerError("missing_interpreter", f"Worker Python {path} does not exist. {INSTALL_HINT}")
    if not platform.startswith("win") and not os.access(path, os.X_OK):
        return WorkerError("missing_interpreter", f"Worker Python {path} is not executable. {INSTALL_HINT}")
    return None


def environment_has_module(python: str, module: str) -> bool:
    """Whether the environment of the interpreter ``python`` has the top-level package ``module``.

    A static check like :func:`check_interpreter`: it reads the directory layout of a virtual
    environment (``<env>/bin/python`` with ``<env>/lib/python*/site-packages``; on Windows
    ``<env>/Scripts/python.exe`` with ``<env>/Lib/site-packages``) and starts no process.
    False for an empty path and for an interpreter with another layout; the ready worker's
    Capabilities then say what it serves.
    """

    if not python:
        return False
    root = os.path.dirname(os.path.dirname(os.path.abspath(python)))
    site_packages = glob.glob(os.path.join(glob.escape(root), "lib", "python*", "site-packages"))
    site_packages.append(os.path.join(root, "Lib", "site-packages"))
    return any(os.path.isfile(os.path.join(directory, module, "__init__.py")) for directory in site_packages)


def worker_entry_args(settings: RuntimeSettings) -> Tuple[str, ...]:
    if settings.worker_source_dir:
        launcher = os.path.join(settings.worker_source_dir, SOURCE_LAUNCHER)
        if not os.path.isfile(launcher):
            raise WorkerLaunchError(WorkerError(
                "missing_interpreter",
                f"Worker source directory {settings.worker_source_dir} has no {SOURCE_LAUNCHER}; "
                "point it at the repository's worker/ directory or clear it to use the installed worker.",
            ))
        return (launcher,)
    return ("-m", WORKER_MODULE)


def build_launch_spec(
    settings: RuntimeSettings,
    *,
    work_dir: str,
    contracts_dir: str = "",
    parent_env: Optional[Mapping[str, str]] = None,
    private_prefixes: Optional[Sequence[str]] = None,
    platform: str = sys.platform,
) -> Tuple[LaunchSpec, WorkerEnvironment]:
    """Command, scrubbed environment and working directory for one worker launch.

    ``work_dir`` must be a private directory: with ``-m`` it is the first entry of
    the worker's ``sys.path``. Raises :class:`WorkerLaunchError` with an actionable
    message when the interpreter or source directory is unusable.
    """

    error = check_interpreter(settings.worker_python, platform=platform)
    if error is not None:
        raise WorkerLaunchError(error)
    os.makedirs(work_dir, exist_ok=True)
    args = list(INTERPRETER_FLAGS) + list(worker_entry_args(settings))
    args += ["--contracts-dir", contracts_dir or default_contracts_dir()]
    if settings.model_cache_dir:
        args += ["--model-cache-dir", settings.model_cache_dir]
    if settings.max_cores:
        args += ["--max-cores", str(settings.max_cores)]
    env = build_worker_env(os.environ if parent_env is None else parent_env,
                           platform=platform, private_prefixes=private_prefixes)
    return LaunchSpec(program=settings.worker_python, args=tuple(args), env=env.env, cwd=work_dir), env


def probe_worker(spec: LaunchSpec, *, timeout_s: float = 60.0) -> dict:
    """Run the worker's ``--check`` mode with the same command and environment.

    Returns its JSON report (Python and package versions and paths, ``problems``).
    Fast: it resolves packages without importing torch or nxmndr's server. Blocking,
    so call it off the Qt main thread.
    """

    argv = spec.argv() + ["--check"]
    try:
        proc = subprocess.run(argv, capture_output=True, env=dict(spec.env), cwd=spec.cwd,
                              timeout=timeout_s, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "problems": [f"could not run {spec.program}: {exc}"]}
    try:
        report = json.loads(proc.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])
    except (ValueError, IndexError):
        tail = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()[-5:]
        return {"ok": False, "problems": [f"worker check exited with {proc.returncode}: " + " | ".join(tail)]}
    report.setdefault("ok", proc.returncode == 0)
    return report


__all__ = [
    "INTERPRETER_FLAGS",
    "WORKER_MODULE",
    "build_launch_spec",
    "check_interpreter",
    "default_contracts_dir",
    "environment_has_module",
    "probe_worker",
    "worker_entry_args",
]
