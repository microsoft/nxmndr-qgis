# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helpers for the release-check tests: run scripts/*.py on this checkout or on a copy."""

from __future__ import annotations

import contextlib
import functools
import http.server
import os
import shutil
import subprocess
import sys
import threading
import zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPTS = os.path.join(REPO, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)  # refresh_wire_wheel, release_check
COPIED = ("src", "worker", "metadata.txt", "LICENSE", "LICENSE-THIRD-PARTY.md", "pyproject.toml", "requirements.txt", "requirements-host.txt")
PORTS = range(25000, 25500)  # loopback ports the release tests may bind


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


def fake_wire_wheel(path: str, payload: bytes = b"") -> str:
    """A minimal wheel that pip accepts as nxmndr-wire 0.1.0; ``payload`` changes its sha256."""

    info = "nxmndr_wire-0.1.0.dist-info"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("nxmndr_wire_fake.py", b"PAYLOAD = %r\n" % payload)
        zf.writestr(f"{info}/METADATA", "Metadata-Version: 2.1\nName: nxmndr-wire\nVersion: 0.1.0\n")
        zf.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        zf.writestr(f"{info}/RECORD", "")
    return path


@contextlib.contextmanager
def serve(directory: str):
    """``http://127.0.0.1:<port>`` serving ``directory`` from a thread of this process (404 for missing files)."""

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):  # keep test output clean
            pass

    handler = functools.partial(Handler, directory=directory)
    for port in PORTS:
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    else:
        raise RuntimeError(f"no free loopback port in {PORTS}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
