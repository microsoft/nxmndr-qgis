# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Qt binding for the worker supervisor: QProcess transport, QTimer scheduler, signals.

Imports only ``qgis.PyQt`` (Qt5 and Qt6). Everything runs on the thread that owns
these objects, normally QGIS's main thread; QProcess signals and timers arrive
through the Qt event loop, so the supervisor stays single-threaded.
"""

from __future__ import annotations

import sys
import time
from typing import Callable, Optional

from qgis.PyQt.QtCore import QCoreApplication, QEventLoop, QObject, QProcess, QProcessEnvironment, Qt, QTimer, pyqtSignal

from .errors import WorkerError
from .supervisor import SupervisorListener
from .transport import LaunchSpec, LineSplitter, TransportSink


def _enum(owner, scope: str, name: str):
    """Scoped enum member (Qt6 style), falling back to the unscoped Qt5 spelling."""

    group = getattr(owner, scope, None)
    return getattr(group, name) if group is not None and hasattr(group, name) else getattr(owner, name)


_CRASH_EXIT = _enum(QProcess, "ExitStatus", "CrashExit")
_FAILED_TO_START = _enum(QProcess, "ProcessError", "FailedToStart")
_NOT_RUNNING = _enum(QProcess, "ProcessState", "NotRunning")
_QUEUED = _enum(Qt, "ConnectionType", "QueuedConnection")


class QProcessTransport(QObject):
    """Transport over QProcess. The child gets exactly ``spec.env`` (nothing inherited)."""

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._proc: Optional[QProcess] = None
        self._sink: Optional[TransportSink] = None
        self._out = LineSplitter()
        self._err = LineSplitter()

    def start(self, spec: LaunchSpec, sink: TransportSink) -> None:
        self._sink = sink
        # Owned by the application, not by this object: the supervisor may drop this
        # transport inside the finished handler, and a QProcess must not be destroyed
        # during its own signal emission. It is released with deleteLater().
        proc = QProcess(QCoreApplication.instance())
        env = QProcessEnvironment()
        for name, value in spec.env.items():
            env.insert(name, value)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(spec.cwd)
        proc.setProgram(spec.program)
        proc.setArguments(list(spec.args))
        proc.started.connect(self._on_started)
        proc.readyReadStandardOutput.connect(self._on_stdout)
        proc.readyReadStandardError.connect(self._on_stderr)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        self._proc = proc
        proc.start()

    def _on_started(self) -> None:
        self._sink.transport_started(int(self._proc.processId()))

    def _on_stdout(self) -> None:
        for line in self._out.feed(bytes(self._proc.readAllStandardOutput())):
            self._sink.transport_stdout(line)

    def _on_stderr(self) -> None:
        for line in self._err.feed(bytes(self._proc.readAllStandardError())):
            self._sink.transport_stderr(line)

    def _on_finished(self, exit_code: int, exit_status) -> None:
        self._on_stdout()
        self._on_stderr()
        for line in self._out.flush():
            self._sink.transport_stdout(line)
        for line in self._err.flush():
            self._sink.transport_stderr(line)
        proc, self._proc = self._proc, None
        self._sink.transport_exited(int(exit_code), exit_status == _CRASH_EXIT)
        proc.deleteLater()

    def _on_error(self, error) -> None:
        if error == _FAILED_TO_START and self._proc is not None:
            proc, self._proc = self._proc, None
            self._sink.transport_failed(proc.errorString())
            proc.deleteLater()

    def write(self, data: bytes) -> bool:
        if not self.running():
            return False
        return self._proc.write(data) == len(data)

    def close_stdin(self) -> None:
        if self._proc is not None:
            self._proc.closeWriteChannel()

    def terminate(self) -> None:
        if not self.running():
            return
        if sys.platform.startswith("win"):
            self._proc.kill()  # QProcess.terminate posts WM_CLOSE, which console programs ignore
        else:
            self._proc.terminate()

    def kill(self) -> None:
        if self.running():
            self._proc.kill()

    @property
    def pid(self) -> Optional[int]:
        return int(self._proc.processId()) if self.running() else None

    def running(self) -> bool:
        return self._proc is not None and self._proc.state() != _NOT_RUNNING


class _TimerHandle:
    def __init__(self, timer: QTimer, fn: Callable[[], None]) -> None:
        self._timer = timer
        self._fn = fn
        timer.timeout.connect(self._fire)

    def _fire(self) -> None:
        fn, self._fn = self._fn, None
        self._timer.deleteLater()
        if fn is not None:
            fn()

    def cancel(self) -> None:
        if self._fn is not None:
            self._fn = None
            self._timer.stop()
            self._timer.deleteLater()


class QtScheduler(QObject):
    """Scheduler on the Qt event loop of the thread that owns it."""

    _posted = pyqtSignal(object)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._posted.connect(self._run_posted, _QUEUED)

    def now(self) -> float:
        return time.monotonic()

    def post(self, fn: Callable[[], None]) -> None:
        self._posted.emit(fn)  # queued: runs on this object's thread

    def _run_posted(self, fn) -> None:
        fn()

    def call_later(self, delay: float, fn: Callable[[], None]) -> _TimerHandle:
        timer = QTimer(self)
        timer.setSingleShot(True)
        handle = _TimerHandle(timer, fn)
        timer.start(int(max(0.0, delay) * 1000))
        return handle

    def run_until(self, predicate: Callable[[], bool], timeout: float) -> bool:
        """Spin a nested event loop in 20 ms slices until ``predicate()`` or timeout."""

        deadline = time.monotonic() + timeout
        loop = QEventLoop()
        tick = QTimer()
        tick.setInterval(20)
        tick.timeout.connect(loop.quit)
        tick.start()
        run = loop.exec
        try:
            while not predicate():
                if time.monotonic() >= deadline:
                    return False
                run()
            return True
        finally:
            tick.stop()


class SupervisorSignals(QObject, SupervisorListener):
    """Supervisor listener that re-emits notifications as Qt signals."""

    stateChanged = pyqtSignal(str, object)  # state, WorkerError or None
    ready = pyqtSignal(object)              # contracts.WorkerReady
    logLine = pyqtSignal(str)

    def worker_state_changed(self, state: str, error: Optional[WorkerError]) -> None:
        self.stateChanged.emit(state, error)

    def worker_ready(self, ready) -> None:
        self.ready.emit(ready)

    def worker_log(self, line: str) -> None:
        self.logLine.emit(line)


__all__ = ["QProcessTransport", "QtScheduler", "SupervisorSignals"]
