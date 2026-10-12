# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helpers for the release-check tests (chunk 8): run scripts/*.py on this checkout or on a copy."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPTS = os.path.join(REPO, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)  # refresh_wire_wheel: provenance reader
COPIED = ("wheels", "src", "worker", "metadata.txt", "pyproject.toml", "requirements.txt", "requirements-host.txt")


def run_script(name: str, *args: str, timeout: float = 300.0) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", os.path.join(SCRIPTS, name), *args],
                          capture_output=True, text=True, timeout=timeout, env=env)


def statuses(output: str) -> dict:
    """``{check: [status, ...]}`` from release_check.py output lines ``STATUS check: detail``."""

    found = {}
    for line in output.splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[0] in ("PASS", "FAIL", "WARN", "SKIP") and parts[1].endswith(":"):
            found.setdefault(parts[1][:-1], []).append(parts[0])
    return found


def copy_repo(target: str) -> str:
    """A copy of the files the release check reads, to mutate without touching the checkout."""

    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "build", "*.egg-info")
    for name in COPIED:
        source = os.path.join(REPO, name)
        if os.path.isdir(source):
            shutil.copytree(source, os.path.join(target, name), ignore=ignore)
        else:
            shutil.copy2(source, os.path.join(target, name))
    return target
