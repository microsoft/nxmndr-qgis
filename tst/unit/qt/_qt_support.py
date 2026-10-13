# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared helpers for chunk 6's Qt tests (standard library only on import).

pytest runs in the dev venv, which has no qgis. Tests that need Qt or QGIS therefore
run a script or unittest module in QGIS's own Python (``run_qgis_python``) and assert
on the JSON it prints. Inside that interpreter, ``register_plugin_package`` makes the
plugin's ``src/`` importable as package ``nxmndr_qgis`` without executing
``src/__init__.py`` (same technique as ``tst/unit/runtime/_runtime_support.py``).
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")
PKG = "nxmndr_qgis"

MACOS_QGIS_PYTHON = "/Applications/QGIS.app/Contents/MacOS/python"
# The shared host-deps directory (read-only here); src/host_deps.py appends it at load.
MACOS_HOST_DEPS = os.path.expanduser("~/Library/Application Support/nxmndr/host-deps/cpython-312-darwin")
RESULT_MARK = "@@QT_RESULT@@"


@functools.lru_cache(maxsize=None)
def qgis_bindings_path() -> list:
    """Directories a child QGIS Python needs on PYTHONPATH to import ``qgis`` (Linux), else [].

    qgis.org's Debian packages of QGIS 4 install the bindings only in ``<prefix>/share/qgis/python``,
    which the qgis/qgis images reach through their own ``PYTHONPATH`` (ci-linux-smoke interface [4]);
    QGIS's Ubuntu 3.44 packages also put them in dist-packages. The prefix is the one of ``qgis`` on PATH.
    """

    if not sys.platform.startswith("linux"):
        return []
    qgis_bin = shutil.which("qgis")
    if not qgis_bin:
        return []
    share = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(qgis_bin))), "share", "qgis", "python")
    return [share] if os.path.isdir(os.path.join(share, "qgis")) else []


@functools.lru_cache(maxsize=None)
def qgis_python() -> str:
    """QGIS's Python: the macOS bundle's, else a ``python3`` that imports qgis (Linux lanes), else ""."""

    if sys.platform == "darwin" and os.access(MACOS_QGIS_PYTHON, os.X_OK):
        return MACOS_QGIS_PYTHON
    found = shutil.which("python3") if sys.platform.startswith("linux") else None
    if found:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(qgis_bindings_path()))
        probe = subprocess.run([found, "-c", "import qgis.core"], capture_output=True, timeout=120, env=env)
        if probe.returncode == 0:
            return found
    return ""


def qgis_python_command(python: str, *args: str) -> list:
    """Force the arm64 slice on Apple silicon (the QGIS binary is universal)."""

    cmd = [python, "-B", *args]
    if sys.platform == "darwin":
        try:
            arm = subprocess.run(["sysctl", "-n", "hw.optional.arm64"], capture_output=True, text=True).stdout.strip()
        except OSError:
            arm = ""
        if arm == "1":
            cmd = ["arch", "-arm64", *cmd]
    return cmd


def qgis_env(extra=None) -> dict:
    """Scrubbed child environment for a headless QGIS Python run."""

    try:
        import _harness_hygiene as hygiene  # chunk 7's scrub rules, when running under pytest

        env = hygiene.subprocess_env()
    except ImportError:  # inside QGIS's Python the harness is not on sys.path
        env = dict(os.environ)
    env.update(
        QT_QPA_PLATFORM="offscreen",
        QT_ENABLE_HIGHDPI_SCALING="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join([HERE] + qgis_bindings_path()),
    )
    if extra:
        env.update(extra)
    return env


def run_qgis_python(python: str, args, *, env=None, timeout=300, cwd=None):
    """Run QGIS's Python; return (completed process, parsed result or None).

    The child prints one line ``RESULT_MARK + json`` with its facts.
    """

    proc = subprocess.run(
        qgis_python_command(python, *args),
        env=qgis_env(env),
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=cwd or HERE,
    )
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith(RESULT_MARK):
            result = json.loads(line[len(RESULT_MARK):])
    return proc, result


def emit_result(data) -> None:
    sys.stdout.write(RESULT_MARK + json.dumps(data, default=str) + "\n")
    sys.stdout.flush()


def register_plugin_package(src: str = SRC, name: str = PKG):
    """Make ``src`` importable as package ``name`` without running its ``__init__``."""

    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [src]
        sys.modules[name] = pkg
    return sys.modules[name]


def describe(proc) -> str:
    return (
        f"exit={proc.returncode}\n--- stdout (tail)\n{proc.stdout[-4000:]}\n"
        f"--- stderr (tail)\n{proc.stderr[-4000:]}"
    )
