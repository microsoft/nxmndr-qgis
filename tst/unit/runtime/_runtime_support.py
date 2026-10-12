# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared helpers for the runtime tests (standard library only).

Registers the plugin's src/ as package ``nxmndr_qgis`` WITHOUT executing
src/__init__.py (which imports qgis), so ``from nxmndr_qgis import runtime`` and
``from nxmndr_qgis.contracts import ...`` resolve the plugin's relative imports
exactly as inside QGIS. Also puts src/ on sys.path for the stdlib-only top-level
module host_deps. Provides a manual scheduler and a fake transport for driving the
supervisor state machine without processes or Qt.
"""

import heapq
import itertools
import os
import shutil
import subprocess
import sys
import types

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")
WORKER_SRC = os.path.join(REPO_ROOT, "worker")
CONTRACTS_DIR = os.path.join(SRC, "contracts")
BOOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_runtime_worker_boot.py")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
PKG = "nxmndr_qgis"
if PKG not in sys.modules:
    _pkg = types.ModuleType(PKG)
    _pkg.__path__ = [SRC]
    sys.modules[PKG] = _pkg

# Interpreter of an nxmndr worker environment (numpy 2, torch, grpcio). Real-service
# tests are skipped when it is not set; nothing is ever installed into it.
WORKER_PYTHON_ENV = "NXMNDR_TEST_WORKER_PYTHON"


def worker_python():
    path = os.environ.get(WORKER_PYTHON_ENV, "")
    return path if path and os.path.isfile(path) else ""


def _starts_isolated(python):
    try:
        return subprocess.run([python, "-E", "-s", "-c", "pass"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


_STUB = []


def stub_python():
    """Interpreter for the stub worker (stdlib only), or "" if none can start.

    Prefers NXMNDR_TEST_WORKER_PYTHON, then this interpreter, then python3 on PATH.
    QGIS's bundled Python needs PYTHONHOME to find its stdlib, so it cannot start
    under the worker's -E flag (which is the point: it must never be the worker).
    """

    if not _STUB:
        candidates = [worker_python(), sys.executable, shutil.which("python3") or ""]
        _STUB.append(next((c for c in candidates if c and _starts_isolated(c)), ""))
    return _STUB[0]


def interpreter_prefix(python):
    out = subprocess.run([python, "-E", "-s", "-c", "import os, sys; print(os.path.realpath(sys.prefix))"],
                         capture_output=True, text=True, check=True).stdout
    return out.strip()


class ManualScheduler:
    """Deterministic scheduler: time moves only through advance()."""

    def __init__(self):
        self._now = 0.0
        self._timers = []
        self._seq = itertools.count()

    def now(self):
        return self._now

    def call_later(self, delay, fn):
        handle = _Handle(fn)
        heapq.heappush(self._timers, (self._now + max(0.0, delay), next(self._seq), handle))
        return handle

    def post(self, fn):
        fn()

    def advance(self, seconds):
        end = self._now + seconds
        while self._timers and self._timers[0][0] <= end:
            when, _, handle = heapq.heappop(self._timers)
            self._now = when
            handle.fire()
        self._now = end

    def run_until(self, predicate, timeout):
        # Everything is synchronous here; fire timers up to the deadline.
        if predicate():
            return True
        deadline = self._now + timeout
        while self._timers and self._timers[0][0] <= deadline:
            self.advance(self._timers[0][0] - self._now)
            if predicate():
                return True
        self._now = max(self._now, deadline)
        return predicate()


class _Handle:
    def __init__(self, fn):
        self._fn = fn
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.cancelled = True
            self._fn()


class FakeTransport:
    """In-memory transport. The test plays the worker via emit_* and exit()."""

    instances = []
    # Far above any real PID limit (macOS 99998, Linux <= 4194304), so group checks on
    # fake PIDs can never reach a real process.
    next_pid = 900_000_000

    def __init__(self):
        FakeTransport.instances.append(self)
        FakeTransport.next_pid += 1
        self._pid = FakeTransport.next_pid
        self.sink = None
        self.spec = None
        self.written = []
        self.stdin_closed = False
        self.signals = []
        self.alive = False
        self.fail_start = ""

    # Transport interface
    def start(self, spec, sink):
        self.spec = spec
        self.sink = sink
        if self.fail_start:
            sink.transport_failed(self.fail_start)
            return
        self.alive = True
        sink.transport_started(self._pid)

    def write(self, data):
        if not self.alive or self.stdin_closed:
            return False
        self.written.append(data.decode("utf-8"))
        return True

    def close_stdin(self):
        self.stdin_closed = True

    def terminate(self):
        self.signals.append("terminate")

    def kill(self):
        self.signals.append("kill")

    @property
    def pid(self):
        return self._pid if self.alive else None

    def running(self):
        return self.alive

    # Test side
    def emit(self, event):
        from nxmndr_qgis.contracts import encode_line

        self.sink.transport_stdout(encode_line(event).rstrip("\n"))

    def emit_raw(self, line):
        self.sink.transport_stdout(line)

    def emit_stderr(self, line):
        self.sink.transport_stderr(line)

    def exit(self, code=0, crashed=False):
        self.alive = False
        self.sink.transport_exited(code, crashed)

    def commands(self):
        from nxmndr_qgis.contracts import decode_line

        return [decode_line(line) for line in self.written]


def group_members(pgid):
    """PIDs whose process group is ``pgid`` (POSIX, via ps)."""

    out = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True, check=True).stdout
    members = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == str(pgid) and not parts[2].startswith("Z"):
            members.append(int(parts[0]))
    return members


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")
