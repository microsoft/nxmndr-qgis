# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run cloud helper jobs on the worker without blocking QGIS (standard library only).

The worker supervisor (``runtime.WorkerSupervisor``, chunk 2) belongs to the plugin; this
runner gets it from a provider callable and never stops it. ``submit`` starts the worker
when it is idle, waits for ``ready`` by polling on the supervisor's scheduler (Qt timers
in QGIS), then sends the job. Every run ends with exactly one terminal
``WorkerEvent``: the worker's own, or one made here when the worker is unavailable,
never became ready, or the run was cancelled before it was sent.

``run_blocking`` waits for the terminal event in a nested event loop
(``scheduler.run_until``): QGIS keeps processing events and the caller can cancel.
"""

from __future__ import annotations

import logging
import uuid
from typing import Callable, Dict, Optional

from ..contracts import JobRequest, WorkerEvent
from ..contracts.worker import HELPER_TERMINAL_EVENTS
from ..runtime.errors import WorkerNotReady
from ..runtime.supervisor import FAILED, READY

log = logging.getLogger("nxmndr.cloud")

# Researcher dial: how often a run waiting for the worker checks its state. Short
# enough that a ready worker is used at once, long enough to cost nothing.
READY_POLL_S = 0.1
WORKER_UNAVAILABLE = "worker_unavailable"
NOT_CONFIGURED_MESSAGE = (
    "Quick Labels sends cloud requests from the local worker, and no worker is connected. "
    "Set Settings > Runtime > Worker Python, then retry."
)

EventCallback = Callable[[WorkerEvent], None]


class HelperRun:
    """One submitted helper job; ``terminal`` is set exactly once."""

    def __init__(self, job: JobRequest) -> None:
        self.job = job
        self.request_id = ""
        self.local_id = f"local-{uuid.uuid4().hex[:12]}"
        self.terminal: Optional[WorkerEvent] = None
        self.cancel_requested = False
        self._on_event: Optional[EventCallback] = None
        # The pending readiness poll. Kept here because a Qt timer handle that nobody
        # references can be collected before it fires.
        self._poll = None

    @property
    def done(self) -> bool:
        return self.terminal is not None

    def _deliver(self, event: WorkerEvent) -> None:
        if self.terminal is not None:
            return
        if event.event in HELPER_TERMINAL_EVENTS:
            self.terminal = event
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:  # a consumer bug must not break the run bookkeeping
                log.exception("cloud helper event callback failed")


class CloudHelperRunner:
    def __init__(self, supervisor_provider, scheduler) -> None:
        """``supervisor_provider``: a WorkerSupervisor, a callable returning one (or None),
        or None. ``scheduler``: object with ``call_later(delay, fn)`` and
        ``run_until(predicate, timeout)`` (``runtime.qt.QtScheduler`` in QGIS)."""

        self._provider = supervisor_provider
        self._scheduler = scheduler

    def supervisor(self):
        provider = self._provider
        if callable(provider) and not hasattr(provider, "submit_helper"):
            try:
                return provider()
            except Exception as exc:  # the plugin could not build its supervisor
                log.warning("worker supervisor unavailable: %s", exc)
                return None
        return provider

    def availability(self) -> str:
        """"" when a worker is connected (it may still need to start), else why not."""

        sup = self.supervisor()
        if sup is None:
            return NOT_CONFIGURED_MESSAGE
        if sup.state == FAILED and sup.error is not None:
            return f"The local worker failed: {sup.error.message}"
        return ""

    # ---- async ----
    def submit(self, job: JobRequest, *, secrets: Optional[Dict[str, str]] = None,
               on_event: Optional[EventCallback] = None, startup_timeout_s: float = 120.0) -> HelperRun:
        run = HelperRun(job)
        run._on_event = on_event
        sup = self.supervisor()
        if sup is None:
            self._fail(run, NOT_CONFIGURED_MESSAGE)
            return run
        if sup.state != READY:
            sup.start()
        self._send_when_ready(sup, run, dict(secrets or {}), startup_timeout_s)
        return run

    def cancel(self, run: HelperRun) -> None:
        if run.done or run.cancel_requested:
            return
        run.cancel_requested = True
        if not run.request_id:
            run._deliver(WorkerEvent("helper_cancelled", request_id=run.local_id,
                                     message="cancelled before the request was sent"))
            return
        sup = self.supervisor()
        if sup is None or not sup.cancel_helper(run.request_id):
            run._deliver(WorkerEvent("helper_cancelled", request_id=run.request_id,
                                     message="cancelled; the worker had already stopped the request"))

    def _send_when_ready(self, sup, run: HelperRun, secrets: Dict[str, str], remaining_s: float) -> None:
        if run.done:
            return
        state = sup.state
        if state == READY:
            try:
                run.request_id = sup.submit_helper(run.job, secrets=secrets, on_event=run._deliver)
            except WorkerNotReady as exc:
                self._fail(run, f"The local worker is not ready: {exc}")
            return
        if state == FAILED:
            error = sup.error
            self._fail(run, "The local worker failed to start: " + (error.message if error else "unknown error"))
            return
        if remaining_s <= 0:
            self._fail(run, "The local worker did not become ready in time.")
            return
        run._poll = self._scheduler.call_later(
            READY_POLL_S, lambda: self._send_when_ready(sup, run, secrets, remaining_s - READY_POLL_S)
        )

    @staticmethod
    def _fail(run: HelperRun, message: str) -> None:
        run._deliver(WorkerEvent("helper_error", request_id=run.request_id or run.local_id,
                                 error_code=WORKER_UNAVAILABLE, message=message))

    # ---- blocking (nested event loop) ----
    def run_blocking(self, job: JobRequest, *, secrets: Optional[Dict[str, str]] = None,
                     on_event: Optional[EventCallback] = None,
                     should_cancel: Optional[Callable[[], bool]] = None,
                     timeout_s: float = 600.0) -> WorkerEvent:
        """Submit and wait for the terminal event while the event loop keeps running.

        ``should_cancel`` is polled; once it returns True the run is cancelled and this
        waits for the worker's cancellation. On timeout the run is cancelled and a
        ``helper_error`` with ``error_code="timeout"`` is returned.
        """

        run = self.submit(job, secrets=secrets, on_event=on_event)

        def finished() -> bool:
            if not run.done and not run.cancel_requested and should_cancel is not None and should_cancel():
                self.cancel(run)
            return run.done

        if not self._scheduler.run_until(finished, timeout_s):
            self.cancel(run)
            if not run.done:
                run._deliver(WorkerEvent("helper_error", request_id=run.request_id or run.local_id,
                                         error_code="timeout",
                                         message=f"No answer from the worker within {timeout_s:g} s."))
        return run.terminal


__all__ = [
    "CloudHelperRunner",
    "HelperRun",
    "NOT_CONFIGURED_MESSAGE",
    "READY_POLL_S",
    "WORKER_UNAVAILABLE",
]
