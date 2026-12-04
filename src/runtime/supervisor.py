# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Worker supervisor: lifecycle state machine over a transport (standard library only).

States: ``idle`` (no process), ``starting`` (launched, waiting for the ready line
within ``Timeouts.startup_s``), ``ready``, ``stopping`` (shutdown sent or
termination in progress), ``failed`` (with an actionable :class:`WorkerError`).

- Handshake: the first stdout line must be ``ready`` (or ``fatal``). The plugin
  requires contracts v1, the expected worker major.minor version, a loopback
  gRPC endpoint, the launched PID (POSIX), and a worker ``sys.prefix`` that is not
  QGIS's. Anything else stops the process and reports why.
- Helpers: ``submit_helper`` sends ``start_helper``; every request gets exactly one
  terminal event. If the worker dies first, the supervisor synthesizes it
  (``helper_cancelled`` if cancellation was requested, else ``helper_error``).
  Host temp files registered with a request are deleted after its terminal event.
- Cancel: ``cancel_helper`` sends ``cancel``; the worker answers ``cancel_ack`` and
  later the terminal. No terminal within ``Timeouts.cancel_s`` restarts the worker.
- Shutdown: ``shutdown`` command, then after ``shutdown_s`` a terminate signal,
  then after ``kill_s`` a forced kill. ``stop()`` does this and waits (plugin unload).
- Crash: an exit while ready is a crash; the worker is restarted automatically up
  to ``max_auto_restarts`` times per explicit ``start()``. A process that never
  became ready is a failed startup and is not restarted automatically.
- Ownership: only the process this supervisor launched, and on POSIX its verified
  process group, is ever signalled (see ``runtime.processes``).
- Log: every stderr line of the worker goes to the ``nxmndr.runtime`` logger (in
  QGIS, the Log Messages panel, tab nxmndr), so a failed start can be read whole;
  an error's ``details`` keep only the last lines.

Tiled inference does not pass through here: it talks gRPC to ``endpoint``.
"""

from __future__ import annotations

import collections
import logging
import os
import shutil
import sys
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

from ..contracts import CONTRACTS_VERSION, ContractError, JobRequest, WorkerCommand, WorkerEvent, WorkerReady
from ..contracts import decode_line, encode_line
from ..contracts.worker import HELPER_TERMINAL_EVENTS

from .errors import INSTALL_HINT, WorkerError, WorkerLaunchError, WorkerNotReady
from .processes import owned_group, signal_group
from .settings import Timeouts
from .transport import LaunchSpec, TransportSink

IDLE, STARTING, READY, STOPPING, FAILED = "idle", "starting", "ready", "stopping", "failed"
STATES = (IDLE, STARTING, READY, STOPPING, FAILED)

# The worker package major.minor this plugin speaks to. Plugin and worker are
# released together; a different major.minor is refused at the handshake.
EXPECTED_WORKER_VERSION = "0.1"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]", "::1")
STDERR_TAIL = 40
WORKER_LOG = "the worker log (QGIS's Log Messages panel, tab nxmndr)"

log = logging.getLogger("nxmndr.runtime")

HelperCallback = Callable[[WorkerEvent], None]


class SupervisorListener:
    """Supervisor notifications; override what you need. Called on the scheduler thread."""

    def worker_state_changed(self, state: str, error: Optional[WorkerError]) -> None: ...

    def worker_ready(self, ready: WorkerReady) -> None: ...

    def worker_log(self, line: str) -> None: ...


@dataclass
class _Helper:
    request_id: str
    on_event: Optional[HelperCallback]
    temp_paths: Sequence[str]
    cancel_requested: bool = False
    cancel_timer: object = None


class _Sink(TransportSink):
    """Forwards callbacks of one launch; callbacks of an earlier launch are ignored."""

    def __init__(self, owner: "WorkerSupervisor", generation: int) -> None:
        self._owner = owner
        self._generation = generation

    def _live(self) -> bool:
        return self._owner._generation == self._generation

    def transport_started(self, pid):
        if self._live():
            self._owner._on_started(pid)

    def transport_stdout(self, line):
        if self._live():
            self._owner._on_stdout(line)

    def transport_stderr(self, line):
        if self._live():
            self._owner._on_stderr(line)

    def transport_exited(self, exit_code, crashed):
        if self._live():
            self._owner._on_exited(exit_code, crashed)

    def transport_failed(self, message):
        if self._live():
            self._owner._on_failed(message)


class WorkerSupervisor:
    def __init__(
        self,
        spec_factory: Callable[[], LaunchSpec],
        transport_factory: Callable[[], object],
        scheduler,
        *,
        timeouts: Timeouts = Timeouts(),
        listener: Optional[SupervisorListener] = None,
        max_auto_restarts: int = 1,
        expected_worker_version: str = EXPECTED_WORKER_VERSION,
        host_sys_prefix: Optional[str] = sys.prefix,
        platform: str = sys.platform,
    ) -> None:
        """``spec_factory`` builds a fresh :class:`LaunchSpec` per launch and may raise
        :class:`WorkerLaunchError`. ``transport_factory`` makes one transport per launch.
        ``host_sys_prefix`` is QGIS's ``sys.prefix``; a worker reporting the same prefix
        is refused (None disables the check, for tests that reuse the host interpreter).
        """

        self._spec_factory = spec_factory
        self._transport_factory = transport_factory
        self._scheduler = scheduler
        self._timeouts = timeouts
        self._listener = listener or SupervisorListener()
        self._max_auto_restarts = max_auto_restarts
        self._expected_version = expected_worker_version
        self._host_prefix = host_sys_prefix
        self._posix = not platform.startswith("win")

        self._state = IDLE
        self._error: Optional[WorkerError] = None
        self._ready: Optional[WorkerReady] = None
        self._transport = None
        self._generation = 0
        self._pid: Optional[int] = None
        self._pgid: Optional[int] = None
        self._timers: list = []
        self._helpers: Dict[str, _Helper] = {}
        self._stderr = collections.deque(maxlen=STDERR_TAIL)
        self._fatal = ""
        self._intent: Optional[str] = None  # "stop" | "restart" | "abort" while stopping
        self._pending_error: Optional[WorkerError] = None
        self._start_after_stop = False
        self._auto_restarts_left = max_auto_restarts

    # ---- public state ----
    @property
    def state(self) -> str:
        return self._state

    @property
    def error(self) -> Optional[WorkerError]:
        return self._error

    @property
    def ready_info(self) -> Optional[WorkerReady]:
        return self._ready

    @property
    def endpoint(self) -> str:
        """Loopback ``host:port`` of the worker's nxmndr gRPC service while ready."""

        return self._ready.grpc_endpoint if self._ready and self._state == READY else ""

    @property
    def pid(self) -> Optional[int]:
        return self._pid

    @property
    def process_group(self) -> Optional[int]:
        return self._pgid

    def pending_requests(self):
        return sorted(self._helpers)

    def stderr_tail(self):
        return list(self._stderr)

    # ---- lifecycle ----
    def start(self) -> None:
        """Launch the worker unless it is already starting or ready."""

        if self._state in (STARTING, READY):
            return
        if self._state == STOPPING:
            self._start_after_stop = True
            return
        self._auto_restarts_left = self._max_auto_restarts
        self._launch()

    def restart(self) -> None:
        if self._transport is None:
            self.start()
            return
        self._intent = "restart"
        self._pending_error = None
        self._begin_stop(graceful=self._state == READY)

    def shutdown(self) -> None:
        """Begin a graceful shutdown with bounded escalation; returns immediately."""

        self._start_after_stop = False
        if self._transport is None or self._state == STOPPING:
            if self._state == STOPPING and self._intent == "restart":
                self._intent = "stop"  # an abort keeps its intent so the failure is still reported
            return
        self._intent = "stop"
        self._begin_stop(graceful=self._state == READY)

    def stop(self, timeout: Optional[float] = None) -> bool:
        """Shut down and wait (plugin unload). True when no worker process remains."""

        self.shutdown()
        budget = timeout if timeout is not None else self._timeouts.shutdown_s + self._timeouts.kill_s + 5.0
        return self._scheduler.run_until(lambda: self._transport is None, budget)

    def wait_ready(self, timeout: float) -> bool:
        self._scheduler.run_until(lambda: self._state in (READY, FAILED, IDLE), timeout)
        return self._state == READY

    # ---- helpers ----
    def submit_helper(
        self,
        job: JobRequest,
        *,
        secrets: Optional[Dict[str, str]] = None,
        on_event: Optional[HelperCallback] = None,
        temp_paths: Sequence[str] = (),
    ) -> str:
        """Start a helper operation; returns its request_id.

        ``secrets`` maps the job provider's credential_ref to its value, resolved by the
        caller just before this call. ``temp_paths`` are host files or directories that
        the helper reads; they are deleted after the request's terminal event.
        """

        if self._state != READY:
            raise WorkerNotReady(f"the worker is {self._state}, not ready")
        request_id = uuid.uuid4().hex
        command = WorkerCommand("start_helper", request_id, job=job, secrets=dict(secrets or {}))
        if not self._send(command):
            raise WorkerNotReady("the worker's command channel is closed")
        self._helpers[request_id] = _Helper(request_id, on_event, tuple(temp_paths))
        return request_id

    def cancel_helper(self, request_id: str) -> bool:
        helper = self._helpers.get(request_id)
        if helper is None or self._state != READY:
            return False
        if helper.cancel_requested:
            return True
        helper.cancel_requested = True
        self._send(WorkerCommand("cancel", uuid.uuid4().hex, target_request_id=request_id))
        helper.cancel_timer = self._scheduler.call_later(
            self._timeouts.cancel_s, lambda: self._on_cancel_timeout(request_id)
        )
        return True

    # ---- internals: launch and stop ----
    def _launch(self, error: Optional[WorkerError] = None) -> None:
        self._cancel_timers()
        self._error, self._ready, self._pid, self._pgid = error, None, None, None
        self._stderr.clear()
        self._fatal = ""
        self._intent, self._pending_error = None, None
        try:
            spec = self._spec_factory()
        except WorkerLaunchError as exc:
            self._fail(exc.error)
            return
        self._generation += 1
        self._transport = self._transport_factory()
        self._set_state(STARTING)
        self._arm(self._timeouts.startup_s, self._on_startup_timeout)
        self._transport.start(spec, _Sink(self, self._generation))

    def _begin_stop(self, *, graceful: bool) -> None:
        self._cancel_timers()
        self._set_state(STOPPING)
        for helper in self._helpers.values():
            helper.cancel_requested = True
        if graceful and self._send(WorkerCommand("shutdown", uuid.uuid4().hex)):
            self._close_stdin()
            self._arm(self._timeouts.shutdown_s, self._escalate_terminate)
        else:
            self._close_stdin()
            self._escalate_terminate()

    def _abort(self, error: WorkerError) -> None:
        """Stop a worker that cannot be used; report ``error`` once it has exited."""

        self._intent = "abort"
        self._pending_error = error
        self._begin_stop(graceful=False)

    def _escalate_terminate(self) -> None:
        if self._transport is not None and self._transport.running():
            self._transport.terminate()
        self._arm(self._timeouts.kill_s, self._escalate_kill)

    def _escalate_kill(self) -> None:
        if self._transport is not None and self._transport.running():
            self._log("worker did not exit in time; killing it")
            signal_group(self._pgid)
            self._transport.kill()

    def _on_startup_timeout(self) -> None:
        if self._state == STARTING:
            self._abort(WorkerError(
                "startup_timeout",
                f"The worker did not report ready within {self._timeouts.startup_s:g} s. "
                f"Check {WORKER_LOG}; a first start after installing can be slow.",
                details=self._tail(),
            ))

    def _on_cancel_timeout(self, request_id: str) -> None:
        if request_id in self._helpers and self._state == READY:
            self._intent = "restart"
            self._pending_error = WorkerError(
                "cancel_timeout",
                f"A cancelled helper did not stop within {self._timeouts.cancel_s:g} s; "
                "the worker was restarted to stop it.",
            )
            self._begin_stop(graceful=False)

    # ---- internals: transport callbacks ----
    def _on_started(self, pid: int) -> None:
        self._pid = pid

    def _on_failed(self, message: str) -> None:
        self._cancel_timers()
        self._transport = None
        self._fail(WorkerError("startup_failed", f"Could not start the worker: {message}. {INSTALL_HINT}"))

    def _on_stderr(self, line: str) -> None:
        self._stderr.append(line)
        log.info("[worker] %s", line)
        self._listener.worker_log(line)

    def _on_stdout(self, line: str) -> None:
        try:
            message = decode_line(line)
            if not isinstance(message, WorkerEvent):
                raise ContractError("a command, not an event")
        except ContractError as exc:
            if self._state == STARTING:
                self._abort(WorkerError(
                    "protocol_error",
                    "The worker wrote output that is not a process-control event before it was ready "
                    f"({exc}). Check that Worker Python is the worker environment's interpreter.",
                    details=line[:200],
                ))
            else:
                self._log(f"protocol error, line ignored: {exc}")
            return

        kind = message.event
        if kind == "ready":
            self._on_ready(message.ready)
        elif kind == "fatal":
            self._fatal = message.message
            self._log(f"worker fatal: {message.message}")
            if self._state == STARTING:
                self._abort(WorkerError("startup_failed", f"The worker failed to start: {message.message} "
                                        f"See {WORKER_LOG}.", details=self._tail()))
        elif kind == "shutdown_ack":
            self._log("worker acknowledged shutdown")
        else:
            self._route_helper_event(message)

    def _on_ready(self, ready: WorkerReady) -> None:
        if self._state != STARTING:
            self._log(f"ready line ignored while {self._state}")
            return
        error = self._check_ready(ready)
        if error is not None:
            self._abort(error)
            return
        self._cancel_timers()
        self._ready, self._error = ready, None
        if self._posix:
            self._pgid = owned_group(self._pid)
        self._set_state(READY)
        self._listener.worker_ready(ready)

    def _check_ready(self, ready: WorkerReady) -> Optional[WorkerError]:
        if not ready.compatible:
            return WorkerError(
                "incompatible_version",
                f"The worker speaks process-control contracts v{ready.contracts_version}; this plugin needs "
                f"v{CONTRACTS_VERSION}. {INSTALL_HINT}",
            )
        version = ".".join(ready.worker_version.split(".")[:2])
        if version != self._expected_version:
            return WorkerError(
                "incompatible_version",
                f"The worker is version {ready.worker_version}; this plugin needs {self._expected_version}.x. "
                f"{INSTALL_HINT}",
            )
        if self._posix and self._pid is not None and ready.pid != self._pid:
            return WorkerError(
                "startup_failed",
                f"The worker reported PID {ready.pid} but the launched process is {self._pid}. Set Worker "
                "Python to the environment's interpreter itself, not a wrapper such as 'conda run'.",
            )
        host = ready.grpc_endpoint.rsplit(":", 1)[0]
        if host not in LOOPBACK_HOSTS:
            return WorkerError("protocol_error", f"The worker announced a non-loopback endpoint {ready.grpc_endpoint}.")
        worker_prefix = ready.capabilities.get("worker.sys_prefix", "")
        if self._host_prefix and worker_prefix and _same_path(worker_prefix, self._host_prefix):
            return WorkerError(
                "incompatible_environment",
                f"Worker Python runs in QGIS's own environment ({worker_prefix}). The worker needs its own "
                f"environment. {INSTALL_HINT}",
            )
        return None

    def _on_exited(self, exit_code: int, crashed: bool) -> None:
        self._cancel_timers()
        signal_group(self._pgid)  # descendants the worker left behind; verified group only
        previous, intent = self._state, self._intent
        self._transport, self._pid, self._pgid, self._ready = None, None, None, None
        self._intent = None
        self._finish_helpers(exit_code)

        if intent == "stop":
            self._error = None
            self._set_state(IDLE)
        elif intent == "restart":
            self._launch(error=self._pending_error)
        elif intent == "abort" or previous == STARTING:
            self._fail(self._pending_error or WorkerError(
                "startup_failed",
                f"The worker exited with code {exit_code} before it was ready."
                + (f" It reported: {self._fatal}" if self._fatal else f" See {WORKER_LOG}."),
                details=self._tail(),
            ))
        else:
            how = "was killed by a signal" if crashed else f"exited with code {exit_code}"
            error = WorkerError(
                "crashed",
                f"The worker process {how} unexpectedly." + (f" It reported: {self._fatal}" if self._fatal else ""),
                details=self._tail(),
            )
            if self._auto_restarts_left > 0:
                self._auto_restarts_left -= 1
                self._launch(error=error)
            else:
                self._fail(error)
        if self._start_after_stop and self._state in (IDLE, FAILED):
            self._start_after_stop = False
            self.start()

    # ---- internals: helper routing ----
    def _route_helper_event(self, event: WorkerEvent) -> None:
        helper = self._helpers.get(event.request_id)
        if helper is None:
            self._log(f"{event.event} for unknown or finished request {event.request_id} dropped")
            return
        if event.event in HELPER_TERMINAL_EVENTS:
            self._terminal(helper, event)
        else:
            self._deliver(helper, event)

    def _terminal(self, helper: _Helper, event: WorkerEvent) -> None:
        self._helpers.pop(helper.request_id, None)
        if helper.cancel_timer is not None:
            helper.cancel_timer.cancel()
        self._deliver(helper, event)
        for path in helper.temp_paths:
            try:
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                elif os.path.lexists(path):
                    os.remove(path)
            except OSError as exc:
                self._log(f"could not remove helper temp path: {exc}")

    def _deliver(self, helper: _Helper, event: WorkerEvent) -> None:
        if helper.on_event is None:
            return
        try:
            helper.on_event(event)
        except Exception:  # a consumer bug must not break supervision
            log.exception("helper event callback failed")

    def _finish_helpers(self, exit_code: int) -> None:
        for request_id, helper in list(self._helpers.items()):
            if helper.cancel_requested:
                event = WorkerEvent("helper_cancelled", request_id=request_id,
                                    message="the worker stopped before the helper finished")
            else:
                event = WorkerEvent("helper_error", request_id=request_id, error_code="worker_exited",
                                    message=f"the worker process exited (code {exit_code}) before the helper finished")
            self._terminal(helper, event)

    # ---- internals: plumbing ----
    def _send(self, command: WorkerCommand) -> bool:
        if self._transport is None:
            return False
        # The line may carry secrets: it is written, never logged.
        return bool(self._transport.write(encode_line(command).encode("utf-8")))

    def _close_stdin(self) -> None:
        if self._transport is not None:
            self._transport.close_stdin()

    def _arm(self, delay: float, fn: Callable[[], None]) -> None:
        self._timers.append(self._scheduler.call_later(delay, fn))

    def _cancel_timers(self) -> None:
        for timer in self._timers:
            timer.cancel()
        self._timers = []

    def _fail(self, error: WorkerError) -> None:
        self._error = error
        self._ready = None
        self._set_state(FAILED)

    def _set_state(self, state: str) -> None:
        self._state = state
        self._listener.worker_state_changed(state, self._error)

    def _log(self, message: str) -> None:
        log.info(message)
        self._listener.worker_log(f"[supervisor] {message}")

    def _tail(self) -> str:
        return "\n".join(list(self._stderr)[-10:])


def _same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


__all__ = [
    "EXPECTED_WORKER_VERSION",
    "FAILED",
    "IDLE",
    "READY",
    "STARTING",
    "STATES",
    "STOPPING",
    "SupervisorListener",
    "WorkerSupervisor",
]
