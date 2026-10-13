# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Qt side of a tiled inference job.

``JobRunner`` (main thread) owns one job: it builds the tile manifest, resolves the
gRPC endpoint (the local worker's, read only while the supervisor is ``ready``,
or the remote provider's), starts a ``TiledInferenceTask`` and republishes the
job's ``contracts.JobEvent`` stream on its ``job_event`` signal. For a local job
whose worker is not ready, it starts the worker and waits for readiness without
blocking the main thread, and says so on its ``worker_starting`` signal (the
supervisor fails with an actionable error when no worker is configured or it does
not start in time). The task runs
``inference.orchestrator.run_tiled_job`` on a QGIS task thread with its own GDAL
handle and gRPC channels; it never touches the project, layers or the canvas.

Events are emitted from the task thread in ``seq`` order and arrive on the main
thread through queued signal delivery while the job runs, one by one. The job's
single terminal event carries the finished outputs; only the main thread turns
them into layers (``inference.io.attach_job_outputs``) after a ``result`` (plan
item 4; CONTRACTS.md 7), and the inference view shows a raster output earlier,
from the job's ``output_progress`` events (decision 51). A cancelled or failed job
attaches nothing, its shown layers are removed, and it leaves no output files.

``JobRunner`` is also the runner of ``InferenceController.start_job(manifest,
runner)``: ``start(emit)`` returns at once and hands every event to ``emit`` as
well, from the producing thread and in ``seq`` order; ``cancel()`` cancels.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any, Callable, Optional

from qgis.PyQt.QtCore import QObject, QTimer, pyqtSignal
from qgis.core import QgsApplication, QgsTask

from ..cloud.runner import READY_POLL_S
from ..contracts import JobEvent, JobRequest, ProviderConfig
from ..inference.orchestrator import JobControl, JobOutcome, build_manifest, cancel_job, fail_job, run_tiled_job
from ..qgis_logging import get_qgis_logger
from ..runtime.errors import WorkerNotReady
from ..runtime.supervisor import FAILED, IDLE, READY

TASK_ALIASES = {
    "embedding_visualization": "embedding",
    "embedding_generation": "embedding",
    "features": "embedding",
    "feature": "embedding",
}

DEFAULT_TASK = "segmentation"


def normalize_task(task_value: Optional[str]) -> Optional[str]:
    if not task_value:
        return task_value
    lowered = task_value.lower()
    return TASK_ALIASES.get(lowered, lowered)


def resolve_endpoint(provider: ProviderConfig, supervisor=None) -> str:
    """gRPC endpoint for ``provider``: the remote endpoint, or the ready local worker's.

    The supervisor's endpoint is read only in state ``ready``; after a worker restart
    it changes, so it is resolved again for every job (chunk 2 wave-1 request [5]).
    """

    if provider.compute_kind == "remote":
        return provider.endpoint
    if provider.compute_kind != "local":
        raise ValueError(f"tiled inference runs on a local or remote provider, not {provider.compute_kind!r}")
    if supervisor is None:
        raise WorkerNotReady(
            "The local inference worker is not configured. Set the worker Python in "
            "Settings > Runtime, or choose a remote provider."
        )
    state = getattr(supervisor, "state", "")
    endpoint = supervisor.endpoint if state == "ready" else ""
    if not endpoint:
        raise WorkerNotReady(f"The local inference worker is not ready (state: {state or 'unknown'}); start it and retry.")
    return endpoint


def _default_transport(endpoint: str, *, timeout_s: float, model_token=None):
    from ..inference.streaming import GrpcTileSession

    return GrpcTileSession(endpoint, timeout_s=timeout_s, model_token=model_token)


def _default_adapter(descriptor):
    from ..core.adapters import open_adapter

    return open_adapter(descriptor)


class TiledInferenceTask(QgsTask):
    """Runs one job on a QGIS task thread; reports through ``emit`` (thread-safe)."""

    def __init__(
        self,
        request: JobRequest,
        manifest,
        *,
        endpoint: str,
        emit: Callable[[JobEvent], None],
        control: JobControl,
        max_inflight: Optional[int] = None,
        model_token: Optional[Callable[[], str]] = None,
        transport_factory: Callable[..., Any] = _default_transport,
        adapter_factory: Callable[[Any], Any] = _default_adapter,
    ) -> None:
        super().__init__(f"nxmndr tiled inference {request.job_id[:8]}", QgsTask.Flag.CanCancel)
        self.request = request
        self.manifest = manifest
        self.endpoint = endpoint
        self.outcome: Optional[JobOutcome] = None
        self._emit_event = emit
        self._control = control
        self._max_inflight = max_inflight
        self._model_token = model_token
        self._transport_factory = transport_factory
        self._adapter_factory = adapter_factory

    def _emit(self, event: JobEvent) -> None:
        if event.kind == "progress" and event.progress is not None:
            self.setProgress(100.0 * event.progress)
        self._emit_event(event)

    def run(self) -> bool:  # task thread
        try:
            adapter = self._adapter_factory(self.request.input)
            transport = self._transport_factory(
                self.endpoint, timeout_s=self.request.provider.timeout_s, model_token=self._model_token
            )
        except Exception as exc:  # noqa: BLE001 - reported as the job's terminal error
            self.outcome = self._control.outcome = fail_job(
                self.manifest, f"{type(exc).__name__}: {exc}", error_code="transport_failed", emit=self._emit
            )
            return False
        self.outcome = self._control.outcome = run_tiled_job(
            self.request,
            self.manifest,
            adapter=adapter,
            transport=transport,
            emit=self._emit,
            control=self._control,
            max_inflight=self._max_inflight,
        )
        return self.outcome.kind == "result"

    def cancel(self) -> None:  # main thread (task manager UI or JobRunner)
        _cancel_async(self._control, "cancelled by user")
        super().cancel()


def _cancel_async(control: JobControl, reason: str) -> None:
    """``JobControl.cancel`` off the caller's thread; it sends no RPC (CONTRACTS.md decision 47)."""

    threading.Thread(target=control.cancel, args=(reason,), name="nxmndr-cancel", daemon=True).start()


class JobRunner(QObject):
    """Main-thread owner of one tiled job; see the module docstring.

    ``worker_supervisor``: the plugin's ``WorkerSupervisor`` or a zero-argument callable
    returning it (``ui.ModelBrowserUI.worker_supervisor``); used for local jobs only.
    ``endpoint_resolver`` defaults to ``resolve_endpoint(provider, supervisor)``.
    ``model_token`` (Hugging Face token) is called on the main thread just before the
    task that opens the session is queued, so it may read QgsSettings; the value goes to
    OpenSession's ModelSpec and is never stored in the request.
    """

    job_event = pyqtSignal(object)  # contracts.JobEvent
    # True when a local job begins to wait for its worker to start, False when the worker is ready
    # and the job goes on. Until then no tile is sent, so the job has no progress to show, and a cold
    # start can take most of a minute: the view says what the job waits for. A wait that ends in
    # failure or cancellation ends with the job's terminal event instead.
    worker_starting = pyqtSignal(bool)

    def __init__(
        self,
        request: JobRequest,
        *,
        endpoint_resolver: Optional[Callable[[ProviderConfig], str]] = None,
        worker_supervisor=None,
        max_inflight: Optional[int] = None,
        model_token: Optional[Callable[[], str]] = None,
        task_factory: Callable[..., QgsTask] = TiledInferenceTask,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        if request.operation != "tiled_inference":
            raise ValueError("JobRunner runs tiled_inference jobs")
        self.request = request
        self.manifest = build_manifest(request, session_id=uuid.uuid4().hex)
        self.control = JobControl()
        self.task: Optional[QgsTask] = None
        self._worker_supervisor = worker_supervisor
        self._endpoint_resolver = endpoint_resolver or (lambda provider: resolve_endpoint(provider, self._supervisor()))
        self._max_inflight = max_inflight
        self._model_token = model_token
        self._task_factory = task_factory
        self._emit: Optional[Callable[[JobEvent], None]] = None
        self._waiting_for_worker = False
        self.logger = get_qgis_logger("nxmndr.JobRunner")

    @property
    def outcome(self) -> Optional[JobOutcome]:
        """The job's outcome once it ended (the task object itself is owned by QGIS)."""

        return self.control.outcome

    def start(self, emit: Optional[Callable[[JobEvent], None]] = None) -> None:
        """Resolve the endpoint and queue the task (main thread).

        ``emit`` (optional, the ``InferenceController.start_job`` runner protocol)
        receives every event besides the ``job_event`` signal. It is called from the
        thread that produces the event, while the producer's lock is held, so it sees
        ``seq`` in order; it must be thread-safe and must not block.
        """

        self._emit = emit
        if self.request.provider.compute_kind == "local":
            supervisor = self._supervisor()
            if supervisor is not None and supervisor.state != READY:
                supervisor.start()  # no-op while starting; a launch error ends in state failed
                self._await_worker(supervisor)
                return
        self._launch()

    def _supervisor(self):
        supervisor = self._worker_supervisor
        if callable(supervisor) and not hasattr(supervisor, "start"):
            supervisor = supervisor()
        return supervisor

    def _await_worker(self, supervisor) -> None:
        """Poll the supervisor on the main thread until the worker is ready, failed or the job cancelled."""

        if self.control.cancelled:
            self.control.outcome = cancel_job(self.manifest, self.control.reason or "cancelled by user",
                                              emit=self._publish)
            return
        state = supervisor.state
        if state == READY:
            if self._waiting_for_worker:
                self._waiting_for_worker = False
                self.worker_starting.emit(False)
            self._launch()
            return
        if state in (FAILED, IDLE):
            error = supervisor.error
            message = f"The local inference worker did not start: {error.message}" if error else (
                f"The local inference worker is {state}; start it in Settings > Runtime and retry.")
            self.control.outcome = fail_job(self.manifest, message, error_code="transport_failed", emit=self._publish)
            return
        if not self._waiting_for_worker:
            self._waiting_for_worker = True
            self.worker_starting.emit(True)
        QTimer.singleShot(int(READY_POLL_S * 1000), lambda: self._await_worker(supervisor))

    def _launch(self) -> None:
        try:
            endpoint = self._endpoint_resolver(self.request.provider)
        except Exception as exc:  # noqa: BLE001 - the job ends with one terminal error event
            self.control.outcome = fail_job(self.manifest, str(exc), error_code="transport_failed",
                                            emit=self._publish)
            return
        token = self._model_token() if self._model_token is not None else ""
        self.task = self._task_factory(
            self.request,
            self.manifest,
            endpoint=endpoint,
            emit=self._publish,
            control=self.control,
            max_inflight=self._max_inflight,
            model_token=(lambda: token) if token else None,
        )
        if not QgsApplication.taskManager().addTask(self.task):
            self.task = None
            self.control.outcome = fail_job(self.manifest, "QGIS refused to queue the inference task",
                                            error_code="internal", emit=self._publish)

    def _publish(self, event: JobEvent) -> None:
        """Any thread: the ``job_event`` signal (queued to its receivers), then ``emit``."""

        self.job_event.emit(event)
        if self._emit is not None:
            self._emit(event)

    def cancel(self, reason: str = "cancelled by user") -> None:
        _cancel_async(self.control, reason)


__all__ = [
    "DEFAULT_TASK",
    "JobRunner",
    "TiledInferenceTask",
    "WorkerNotReady",
    "normalize_task",
    "resolve_endpoint",
]
