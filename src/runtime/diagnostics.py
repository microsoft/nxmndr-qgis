# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Host versus worker environment comparison (standard library only).

Shows that QGIS and the worker import from different installations: different
``sys.prefix``, no shared ``sys.path`` entry, and a different NumPy (QGIS 3.44
ships NumPy 1.26; the worker runs NumPy 2). Reads the host side without importing
anything new; the worker side comes from its ``ready`` capabilities.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from typing import Dict, List

from ..contracts import WorkerReady


def _real(path: str) -> str:
    return os.path.normcase(os.path.realpath(path)) if path else ""


def _numpy_host() -> Dict[str, str]:
    module = sys.modules.get("numpy")
    if module is not None:
        return {"numpy_version": getattr(module, "__version__", ""),
                "numpy_path": os.path.dirname(getattr(module, "__file__", "") or "")}
    spec = importlib.util.find_spec("numpy")
    if spec is None or not spec.origin:
        return {"numpy_version": "", "numpy_path": ""}
    try:
        version = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        version = ""
    return {"numpy_version": version, "numpy_path": os.path.dirname(spec.origin)}


def host_environment() -> Dict[str, object]:
    info: Dict[str, object] = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "sys_prefix": os.path.realpath(sys.prefix),
        "sys_path": [p for p in sys.path if p],
    }
    info.update(_numpy_host())
    return info


def worker_environment(ready: WorkerReady) -> Dict[str, object]:
    caps = ready.capabilities
    try:
        paths: List[str] = json.loads(caps.get("worker.sys_path", "[]"))
    except ValueError:
        paths = []
    return {
        "python_executable": caps.get("worker.python_executable", ""),
        "python_version": ready.python_version,
        "sys_prefix": caps.get("worker.sys_prefix", ""),
        "sys_path": paths,
        "numpy_version": ready.numpy_version,
        "numpy_path": caps.get("worker.numpy_path", ""),
        "pid": ready.pid,
        "grpc_endpoint": ready.grpc_endpoint,
        "worker_version": ready.worker_version,
    }


def compare_environments(host: Dict[str, object], worker: Dict[str, object]) -> Dict[str, object]:
    """``isolated``: different prefixes, different NumPy files, and no shared third-party
    package directory. Two virtual environments built on the same base interpreter
    legitimately share that interpreter's standard-library paths; QGIS and a worker
    environment share nothing (``shared_import_paths`` is empty)."""

    host_paths = {_real(p) for p in host.get("sys_path", [])}
    worker_paths = {_real(p) for p in worker.get("sys_path", [])}
    shared = sorted(p for p in host_paths & worker_paths if p)
    shared_site = [p for p in shared if "site-packages" in p or "dist-packages" in p]
    prefix_differs = _real(str(host.get("sys_prefix", ""))) != _real(str(worker.get("sys_prefix", "")))
    numpy_path_differs = _real(str(host.get("numpy_path", ""))) != _real(str(worker.get("numpy_path", "")))
    return {
        "host": host,
        "worker": worker,
        "prefix_differs": prefix_differs,
        "shared_import_paths": shared,
        "shared_site_packages": shared_site,
        "numpy_path_differs": numpy_path_differs,
        "numpy_version_differs": host.get("numpy_version") != worker.get("numpy_version"),
        "isolated": prefix_differs and numpy_path_differs and not shared_site,
    }


__all__ = ["compare_environments", "host_environment", "worker_environment"]
