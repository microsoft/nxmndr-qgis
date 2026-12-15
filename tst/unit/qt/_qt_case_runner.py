# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""JobRunner as the runner of InferenceController.start_job, and its local-worker wait.

A local job whose worker is not ready starts it and waits for readiness without blocking
the main thread; the endpoint is read only in state ``ready`` and resolved again for every
job. Runs in QGIS's own Python (test_qt_cases.py). ``FakeSupervisor`` has the surface of
``WorkerSupervisor`` that JobRunner uses (``state``, ``start()``, ``endpoint``,
``error``); the task factory records the endpoint and ends the job at once instead of
streaming (the real stream is the QGIS.app probe,
tst/integration/pipeline/test_pipeline_qgis_app.py).
"""

import time
import unittest

from _qt_support import register_plugin_package

register_plugin_package()

from qgis.testing import start_app  # noqa: E402

APP = start_app()

from qgis.core import QgsTask  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication  # noqa: E402

from nxmndr_qgis.contracts import InputDescriptor, JobRequest, ModelSelection, ProviderConfig, TilingSpec  # noqa: E402
from nxmndr_qgis.inference.orchestrator import fail_job  # noqa: E402
from nxmndr_qgis.runtime.errors import WorkerError  # noqa: E402
from nxmndr_qgis.widgets.inference_controller import InferenceController  # noqa: E402
from nxmndr_qgis.widgets.inference_worker import JobRunner  # noqa: E402


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


def request(job_id, provider):
    return JobRequest(
        job_id=job_id,
        operation="tiled_inference",
        output_dir="/tmp/nxmndr-runner-test",
        model=ModelSelection(source_kind="local", locator="/models/m.onnx", format="onnx", task="segmentation"),
        provider=provider,
        input=InputDescriptor(mode="native", source_uri="/data/in.tif", provider_key="gdal", crs="EPSG:3857",
                              geotransform=(0.0, 1.0, 0.0, 32.0, 0.0, -1.0), width=32, height=32, bands=(1,),
                              dtype="uint8"),
        tiling=TilingSpec(16, 16, 16, 16, 16, 16),
    )


LOCAL = ProviderConfig(provider_id="local", compute_kind="local", timeout_s=30.0)
REMOTE = ProviderConfig(provider_id="remote-0", compute_kind="remote", timeout_s=30.0, endpoint="127.0.0.1:6000")


class FakeSupervisor:
    def __init__(self, state="idle", endpoint="", fail_on_start=None):
        self.state = state
        self.endpoint = endpoint
        self.error = None
        self.starts = 0
        self._fail_on_start = fail_on_start

    def start(self):
        self.starts += 1
        if self._fail_on_start is not None:
            self.state, self.error = "failed", self._fail_on_start
        elif self.state != "ready":
            self.state = "starting"

    def become_ready(self, endpoint):
        self.state, self.endpoint = "ready", endpoint


class Recorder:
    """Task factory and event sink: records endpoints and the events handed to emit."""

    def __init__(self):
        self.endpoints = []
        self.tokens = []
        self.events = []

    def task(self, request, manifest, *, endpoint, emit, control, max_inflight, model_token):
        self.endpoints.append(endpoint)
        self.tokens.append(model_token() if model_token is not None else None)
        return _EndingTask(manifest, emit, control)

    def emit(self, event):
        self.events.append(event)

    @property
    def terminal(self):
        return next((e for e in self.events if e.is_terminal), None)


class _EndingTask(QgsTask):
    def __init__(self, manifest, emit, control):
        super().__init__("nxmndr runner test", QgsTask.Flag.CanCancel)
        self._manifest, self._emit, self._control = manifest, emit, control

    def run(self):
        self._control.outcome = fail_job(self._manifest, "test task: no stream", error_code="internal", emit=self._emit)
        return False


class LocalWorkerWaitTest(unittest.TestCase):
    def runner(self, provider, supervisor, recorder):
        return JobRunner(request(f"job-{len(recorder.endpoints)}-{time.monotonic_ns()}", provider),
                         worker_supervisor=lambda: supervisor, task_factory=recorder.task)

    def test_a_worker_that_is_not_ready_is_started_and_awaited(self):
        sup, rec = FakeSupervisor(), Recorder()
        runner = self.runner(LOCAL, sup, rec)
        runner.start(rec.emit)
        self.assertEqual((sup.starts, sup.state, rec.endpoints), (1, "starting", []))
        QCoreApplication.processEvents()
        time.sleep(0.3)
        QCoreApplication.processEvents()
        self.assertEqual(rec.endpoints, [], "no task before the worker is ready")
        sup.become_ready("127.0.0.1:5555")
        self.assertTrue(wait_until(lambda: rec.endpoints == ["127.0.0.1:5555"]))
        self.assertTrue(wait_until(lambda: rec.terminal is not None))
        self.assertEqual([e.seq for e in rec.events], sorted({e.seq for e in rec.events}))

    def test_a_worker_that_fails_to_start_ends_the_job_with_its_message(self):
        error = WorkerError("missing_interpreter", "No worker Python is configured.")
        sup, rec = FakeSupervisor(fail_on_start=error), Recorder()
        controller = InferenceController()
        self.addCleanup(controller.shutdown)
        errors = []
        controller.error.connect(errors.append)
        runner = self.runner(LOCAL, sup, rec)
        board = controller.start_job(runner.manifest, runner)
        self.assertTrue(wait_until(lambda: board.terminal == "error"))
        self.assertEqual(rec.endpoints, [])
        self.assertEqual(set(board.states().values()), {"error"})
        self.assertEqual(len(errors), 1)
        self.assertIn("No worker Python is configured", errors[0])

    def test_cancel_while_waiting_ends_the_job_cancelled_and_never_starts_a_task(self):
        sup, rec = FakeSupervisor(), Recorder()
        runner = self.runner(LOCAL, sup, rec)
        runner.start(rec.emit)
        runner.cancel()
        self.assertTrue(wait_until(lambda: rec.terminal is not None))
        self.assertEqual(rec.terminal.kind, "cancelled")
        tiles = [e for e in rec.events if e.kind == "tile_state"]
        self.assertEqual({e.tile_state for e in tiles}, {"cancelled"})
        self.assertEqual(len(tiles), len(runner.manifest.tiles))
        sup.become_ready("127.0.0.1:5555")
        time.sleep(0.3)
        QCoreApplication.processEvents()
        self.assertEqual(rec.endpoints, [])

    def test_a_ready_worker_is_resolved_again_for_every_job(self):
        sup, rec = FakeSupervisor(state="ready", endpoint="127.0.0.1:1111"), Recorder()
        self.runner(LOCAL, sup, rec).start(rec.emit)
        sup.endpoint = "127.0.0.1:2222"  # a restarted worker listens elsewhere
        self.runner(LOCAL, sup, rec).start(rec.emit)
        self.assertEqual(rec.endpoints, ["127.0.0.1:1111", "127.0.0.1:2222"])
        self.assertEqual(sup.starts, 0)

    def test_a_remote_job_does_not_touch_the_worker(self):
        sup, rec = FakeSupervisor(), Recorder()
        self.runner(REMOTE, sup, rec).start(rec.emit)
        self.assertEqual(rec.endpoints, ["127.0.0.1:6000"])
        self.assertEqual((sup.starts, sup.state), (0, "idle"))

    def test_model_token_is_resolved_on_the_main_thread_before_the_task_is_queued(self):
        import threading

        sup, rec = FakeSupervisor(state="ready", endpoint="127.0.0.1:1111"), Recorder()
        calls = []

        def token():
            calls.append(threading.current_thread() is threading.main_thread())
            return "hf_dummy_token_for_test"

        runner = JobRunner(request("job-token", LOCAL), worker_supervisor=sup, task_factory=rec.task, model_token=token)
        self.assertNotIn("hf_dummy_token_for_test", repr(runner.request.to_dict()))
        runner.start(rec.emit)
        self.assertEqual(calls, [True])
        self.assertEqual(rec.tokens, ["hf_dummy_token_for_test"])

    def test_no_supervisor_ends_the_local_job_with_the_configuration_hint(self):
        rec = Recorder()
        runner = JobRunner(request("job-none", LOCAL), task_factory=rec.task)
        runner.start(rec.emit)
        self.assertEqual(rec.terminal.kind, "error")
        self.assertIn("not configured", rec.terminal.message)


if __name__ == "__main__":
    unittest.main()
