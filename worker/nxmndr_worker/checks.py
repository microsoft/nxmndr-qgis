# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Environment report and requirement checks for the worker (standard library only).

Resolves packages with importlib metadata and find_spec, without importing torch or
nxmndr's server, so the host can run it as a fast probe (``--check``). The same
report feeds the ready line's diagnostics.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

# (distribution, import name). All must resolve in the worker environment.
REQUIRED = (
    ("nxmndr", "nxmndr"),
    ("numpy", "numpy"),
    ("grpcio", "grpc"),
    ("protobuf", "google.protobuf"),
)
# Only this Python minor has been verified with the worker lock (worker/pyproject.toml).
VERIFIED_PYTHON = (3, 12)
# nxmndr's server evaluates PEP 604 annotations (``str | Path``) at import time.
MINIMUM_PYTHON = (3, 10)


def _version_tuple(text: str) -> Tuple[int, ...]:
    parts = []
    for piece in text.split("."):
        match = re.match(r"\d+", piece)
        if not match:
            break
        parts.append(int(match.group()))
    return tuple(parts)


def satisfies(version: str, spec: str) -> bool:
    """``spec`` is a comma-separated list of ``>=X`` / ``<X`` / ``==X`` clauses."""

    have = _version_tuple(version)
    for clause in (c.strip() for c in spec.split(",") if c.strip()):
        op = re.match(r"(>=|<=|==|<|>)", clause).group()
        want = _version_tuple(clause[len(op):])
        width = max(len(have), len(want))
        a, b = have + (0,) * (width - len(have)), want + (0,) * (width - len(want))
        if not {">=": a >= b, "<=": a <= b, "==": a == b, "<": a < b, ">": a > b}[op]:
            return False
    return True


def _package(dist: str, module: str) -> Dict[str, str]:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    try:
        version = importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        version = ""
    loaded = sys.modules.get(module)
    if loaded is not None and getattr(loaded, "__version__", ""):
        version = loaded.__version__
    origin = spec.origin if spec is not None and spec.origin else ""
    if not origin and spec is not None and spec.submodule_search_locations:
        origin = list(spec.submodule_search_locations)[0]
    path = os.path.dirname(origin) if origin.endswith(".py") else origin
    return {"version": version, "path": path, "found": "yes" if spec is not None else ""}


def report(floors: Sequence[Tuple[str, str]] = (), required: Sequence[Tuple[str, str]] = REQUIRED) -> dict:
    """Versions and paths of this interpreter and its required packages, plus problems.

    ``floors`` are ``(distribution, spec)`` pairs, e.g. contracts.host.HOST_REQUIREMENT_FLOORS,
    which the generated gRPC code imposes on both sides of the wire.
    """

    packages = {dist: _package(dist, module) for dist, module in required}
    problems: List[str] = []
    warnings: List[str] = []
    if sys.version_info[:2] < MINIMUM_PYTHON:
        problems.append(f"Python {platform.python_version()} is too old; the worker needs "
                        f"{'.'.join(map(str, VERIFIED_PYTHON))}")
    elif sys.version_info[:2] != VERIFIED_PYTHON:
        warnings.append(f"Python {platform.python_version()} is not the verified "
                        f"{'.'.join(map(str, VERIFIED_PYTHON))}.x")
    for dist, info in packages.items():
        if not info["found"]:
            problems.append(f"{dist} is not installed in the worker environment")
    for dist, spec in floors:
        version: Optional[str] = packages.get(dist, {}).get("version")
        if version and not satisfies(version, spec):
            problems.append(f"{dist} {version} does not satisfy {spec}")
    numpy = packages.get("numpy", {})
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "sys_prefix": os.path.realpath(sys.prefix),
        "sys_path": [p for p in sys.path if p],
        "numpy_version": numpy.get("version", ""),
        "numpy_path": numpy.get("path", ""),
        "packages": packages,
        "problems": problems,
        "warnings": warnings,
        "ok": not problems,
    }


__all__ = ["REQUIRED", "report", "satisfies"]
