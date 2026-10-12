# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Inference controller: owns the running job and relays its events to the widgets (chunk 6).

Tile status is ``contracts.JobEvent`` based and keyed by job ID plus tile ID
(CONTRACTS.md 2.7, 4). Producers call ``post_event`` from any thread; the controller
receives every event on the main thread through a queued connection, filters it through
the job's ``TileStateBoard`` (``JobEventGuard``) and emits:

- ``job_started(board)`` when a job begins (all tiles pending, the previous job's board
  is replaced, so its late events are dropped);
- ``tile_state_changed(job_id, tile_id, state)`` for each accepted transition;
- ``progress(int)`` for accepted progress events;
- ``output_progress(job_id, path, role, info_json, metadata)`` for each accepted
  ``output_progress`` event: a raster output the job is writing, with what it holds so
  far (CONTRACTS.md decision 51; the view shows it while the job runs);
- ``job_finished(job_id, kind, message)`` for the single terminal event.

Completion (agreed shape for chunk 3, see ``start_job``): the producer writes outputs off
the main thread and reports them in the terminal ``result`` event's ``outputs``
(``OutputRef``). It never touches ``QgsProject``. The controller attaches the layers on the
main thread (``inference.io.attach_job_outputs``, the one attacher) and emits
``finished(layers)``. The runner is ``widgets.inference_worker.JobRunner``.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

from qgis.PyQt.QtCore import QObject, Qt, pyqtSignal, pyqtSlot

from ..contracts import JobEvent, OutputRef, TileManifest
from ..inference.io import attach_job_outputs
from ..qgis_logging import get_qgis_logger
from ..qt_compat import is_main_thread
from .tile_state import TileStateBoard


class InferenceController(QObject):
    """Owns the running job, delegates to its runner, and relays events on the main thread."""

    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)
    job_started = pyqtSignal(object)  # TileStateBoard
    tile_state_changed = pyqtSignal(str, str, str)  # job_id, tile_id, state
    job_finished = pyqtSignal(str, str, str)  # job_id, terminal kind, message
    output_progress = pyqtSignal(str, str, str, str, object)  # job_id, path, role, info JSON, OutputRef metadata
    _event_posted = pyqtSignal(object)

    def __init__(
        self,
        iface=None,
        logger=None,
        parent=None,
        *,
        worker_supervisor: Optional[Callable[[], object]] = None,
        layer_attacher: Callable[[Iterable[OutputRef]], list] = attach_job_outputs,
    ):
        super().__init__(parent)
        self.iface = iface
        self.logger = logger or get_qgis_logger("nxmndr.InferenceController")
        # Callable returning the local worker's supervisor, created on first use (ui.py).
        self.worker_supervisor = worker_supervisor
        self._layer_attacher = layer_attacher
        self._runner = None
        self._board: Optional[TileStateBoard] = None
        self._closed = False
        # Queued: whatever thread posts, _on_event runs on this object's (main) thread.
        self._event_posted.connect(self._on_event, Qt.ConnectionType.QueuedConnection)

    @property
    def board(self) -> Optional[TileStateBoard]:
        return self._board

    # ---- JobEvent producers (chunk 3's streaming pipeline)
    def post_event(self, event: JobEvent) -> None:
        """Hand one event to the controller. Any thread; delivery is queued to the main thread."""

        if not self._closed:
            self._event_posted.emit(event)

    def begin_job(self, manifest: TileManifest) -> TileStateBoard:
        """Show a new job: every manifest tile pending; the previous job's events are dropped from now on."""

        return self._begin(TileStateBoard.from_manifest(manifest))

    def start_job(self, manifest: TileManifest, runner) -> TileStateBoard:
        """Begin a job and start its runner (main thread).

        ``runner.start(emit)`` must return promptly and call ``emit(JobEvent)`` from any
        thread for the job ``manifest.job_id``: tile states per CONTRACTS.md 2.7, then
        exactly one terminal event. For ``result`` it lists the written output files in
        ``outputs``; the controller attaches them on the main thread. ``runner.cancel()``
        requests cancellation (the runner still emits the cancelled tiles and the terminal
        ``cancelled`` event).
        """

        self.stop()
        board = self.begin_job(manifest)
        self._runner = runner
        runner.start(self.post_event)
        return board

    def _begin(self, board: TileStateBoard) -> TileStateBoard:
        if not is_main_thread():
            raise RuntimeError("InferenceController jobs start on the main thread")
        self._board = board
        self.job_started.emit(board)
        return board

    @pyqtSlot(object)
    def _on_event(self, event) -> None:
        board = self._board
        if self._closed or board is None or not board.apply(event):
            return
        if event.kind == "tile_state":
            self.tile_state_changed.emit(board.job_id, event.tile_id, event.tile_state)
        elif event.kind == "progress":
            self.progress.emit(int(round(event.progress * 100)))
        elif event.kind == "output_progress":
            (output,) = event.outputs
            self.output_progress.emit(board.job_id, output.path, output.role, event.message, dict(output.metadata))
        elif event.is_terminal:
            self._runner = None
            if event.kind == "result":
                try:
                    layers = self._layer_attacher(event.outputs)
                except Exception as exc:  # a bad output must not leave the UI running
                    self.logger.error("Attaching job outputs failed: %s", exc)
                    self.job_finished.emit(board.job_id, "error", str(exc))
                    self.error.emit(str(exc))
                    return
                self.job_finished.emit(board.job_id, "result", event.message)
                self.finished.emit(layers)
            elif event.kind == "error":
                self.job_finished.emit(board.job_id, "error", event.message)
                self.error.emit(event.message)
            else:
                self.job_finished.emit(board.job_id, "cancelled", event.message)

    def cancel(self):
        """Cancel the running job; its runner still emits the cancelled tiles and the terminal event."""

        if self._runner is not None:
            try:
                self._runner.cancel()
            except Exception:
                pass

    def stop(self):
        """Cancel a running job's runner and forget it (a new job starts, or teardown)."""

        if self._runner is not None:
            try:
                self._runner.cancel()
            except Exception:
                pass
            self._runner = None

    def shutdown(self):
        """Widget teardown or plugin unload: stop, then ignore every event still queued."""

        self._closed = True
        self.stop()
        self._board = None
