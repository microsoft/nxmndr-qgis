# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Process transport for the worker (standard library only).

The supervisor talks to a ``Transport`` and receives callbacks on a
``TransportSink``. Two transports implement the same interface: the QProcess one
in ``runtime.qt`` (inside QGIS) and :class:`SubprocessTransport` here (standalone
harness and tests). The supervisor is single-threaded: every sink callback and
timer runs on the thread that drives the scheduler. :class:`EventLoop` is the
standard-library scheduler; ``runtime.qt.QtScheduler`` is the Qt one.
"""

from __future__ import annotations

import heapq
import itertools
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

# A process-control line longer than this is a protocol error (the channel never
# carries tiles or large payloads). Bounds host memory if the worker misbehaves.
MAX_LINE_BYTES = 1 << 20


@dataclass(frozen=True)
class LaunchSpec:
    """Exactly what to execute. ``env`` is the complete environment (nothing inherited)."""

    program: str
    args: Tuple[str, ...]
    env: Dict[str, str] = field(repr=False)
    cwd: str

    def argv(self) -> List[str]:
        return [self.program, *self.args]


class LineSplitter:
    """Split a byte stream into text lines; an over-long line is cut at the limit."""

    def __init__(self, limit: int = MAX_LINE_BYTES) -> None:
        self._limit = limit
        self._buf = bytearray()
        self._skipping = False

    def feed(self, data: bytes) -> List[str]:
        lines = []
        self._buf.extend(data)
        while True:
            idx = self._buf.find(b"\n")
            if idx < 0:
                if len(self._buf) > self._limit:
                    if not self._skipping:
                        lines.append(self._decode(self._buf[: self._limit]))
                    self._skipping = True
                    del self._buf[:]
                return lines
            line = bytes(self._buf[:idx])
            del self._buf[: idx + 1]
            if self._skipping:
                self._skipping = False
                continue
            lines.append(self._decode(line[: self._limit]))

    def flush(self) -> List[str]:
        rest, self._buf = bytes(self._buf), bytearray()
        skipping, self._skipping = self._skipping, False
        return [] if not rest or skipping else [self._decode(rest[: self._limit])]

    @staticmethod
    def _decode(raw: bytes) -> str:
        return raw.decode("utf-8", errors="replace").rstrip("\r")


class TransportSink:
    """Callbacks from a transport. All run on the scheduler's thread."""

    def transport_started(self, pid: int) -> None: ...

    def transport_stdout(self, line: str) -> None: ...

    def transport_stderr(self, line: str) -> None: ...

    def transport_exited(self, exit_code: int, crashed: bool) -> None: ...

    def transport_failed(self, message: str) -> None: ...


class _Timer:
    __slots__ = ("fn", "cancelled")

    def __init__(self, fn: Callable[[], None]) -> None:
        self.fn = fn
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class EventLoop:
    """Standard-library scheduler. ``post`` is the only thread-safe method."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._posted: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._timers: list = []
        self._seq = itertools.count()

    def now(self) -> float:
        return self._clock()

    def post(self, fn: Callable[[], None]) -> None:
        self._posted.put(fn)

    def call_later(self, delay: float, fn: Callable[[], None]) -> _Timer:
        timer = _Timer(fn)
        heapq.heappush(self._timers, (self._clock() + max(0.0, delay), next(self._seq), timer))
        return timer

    def run_until(self, predicate: Callable[[], bool], timeout: float) -> bool:
        """Run callbacks on this thread until ``predicate()`` or ``timeout`` seconds pass."""

        deadline = self._clock() + timeout
        while True:
            self._run_due_timers()
            self._drain_posted()
            if predicate():
                return True
            now = self._clock()
            if now >= deadline:
                return False
            wait = deadline - now
            if self._timers:
                wait = min(wait, max(0.0, self._timers[0][0] - now))
            try:
                fn = self._posted.get(timeout=max(wait, 0.001))
            except queue.Empty:
                continue
            fn()

    def _run_due_timers(self) -> None:
        now = self._clock()
        while self._timers and self._timers[0][0] <= now:
            _, _, timer = heapq.heappop(self._timers)
            if not timer.cancelled:
                timer.cancelled = True
                timer.fn()

    def _drain_posted(self) -> None:
        while True:
            try:
                fn = self._posted.get_nowait()
            except queue.Empty:
                return
            fn()


class SubprocessTransport:
    """``subprocess``-based transport; reader threads post into an :class:`EventLoop`.

    stdout is framed into lines; stderr lines are forwarded as logs. The exit
    callback is posted after the stdout reader has drained, so the supervisor sees
    every protocol line before the exit. stderr may stay open in a grandchild, so it
    is waited for only briefly.
    """

    def __init__(self, loop: EventLoop) -> None:
        self._loop = loop
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._exited = False

    def start(self, spec: LaunchSpec, sink: TransportSink) -> None:
        try:
            self._proc = subprocess.Popen(
                spec.argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=dict(spec.env), cwd=spec.cwd or None, close_fds=True, bufsize=0,
            )
        except OSError as exc:
            message = f"{exc.strerror or exc} ({spec.program})"
            self._loop.post(lambda: sink.transport_failed(message))
            return
        pid = self._proc.pid
        self._loop.post(lambda: sink.transport_started(pid))
        out = threading.Thread(target=self._pump, args=(self._proc.stdout, sink.transport_stdout), daemon=True)
        err = threading.Thread(target=self._pump, args=(self._proc.stderr, sink.transport_stderr), daemon=True)
        out.start()
        err.start()
        threading.Thread(target=self._wait, args=(sink, out, err), daemon=True).start()

    def _pump(self, stream, callback) -> None:
        splitter = LineSplitter()
        while True:
            try:
                data = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
            except (OSError, ValueError):
                data = b""
            if not data:
                break
            for line in splitter.feed(data):
                self._loop.post(lambda line=line: callback(line))
        for line in splitter.flush():
            self._loop.post(lambda line=line: callback(line))
        stream.close()  # by its reader: closing from another thread could block on the buffer lock

    def _wait(self, sink, out, err) -> None:
        code = self._proc.wait()
        out.join(timeout=5.0)
        err.join(timeout=0.5)
        with self._lock:
            self._exited = True
        self.close_stdin()
        crashed = code < 0 if sys.platform != "win32" else False
        self._loop.post(lambda: sink.transport_exited(code, crashed))

    def write(self, data: bytes) -> bool:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdin.closed:
            return False
        try:
            proc.stdin.write(data)
            proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def close_stdin(self) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:  # EPIPE when the worker already exited
                pass

    def terminate(self) -> None:
        if self.running():
            try:
                self._proc.terminate()
            except OSError:
                pass

    def kill(self) -> None:
        if self.running():
            try:
                self._proc.kill()
            except OSError:
                pass

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self.running() else None

    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and not self._exited


__all__ = ["EventLoop", "LaunchSpec", "LineSplitter", "MAX_LINE_BYTES", "SubprocessTransport", "TransportSink"]
