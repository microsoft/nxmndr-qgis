# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import QObject, QThread, pyqtSignal

from ..inference.contracts import InferenceRequest
from ..inference.runners import create_runner
from ..qgis_logging import get_qgis_logger


class InferenceController(QObject):
    """Owns the worker thread, delegates to task-specific runner, and relays signals."""

    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)
    tile_status = pyqtSignal(int, str)

    def __init__(self, iface=None, logger=None, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.logger = logger or get_qgis_logger("nxmndr.InferenceController")
        self.thread: Optional[QThread] = None
        self.worker = None

    def run(self, request: InferenceRequest):
        self.stop()

        runner = create_runner(request, self.iface, logger=self.logger)
        self.worker = runner.build_worker()
        self.worker.progress.connect(self.progress.emit)
        self.worker.tile_status.connect(self.tile_status.emit)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)

        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.error.connect(self.thread.quit)
        self.worker.error.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def cancel(self):
        if self.worker:
            try:
                self.worker.cancel()
            except Exception:
                pass
        if self.thread and self.thread.isRunning():
            self.thread.quit()

    def stop(self):
        # Disconnect and stop any existing thread/worker
        if self.thread:
            try:
                self.thread.quit()
                self.thread.wait(2000)
            except Exception:
                pass
            self.thread = None
        self.worker = None

    def _on_finished(self, result):
        self.finished.emit(result)

    def _on_error(self, message):
        self.error.emit(message)
