# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Supervisor state machine against a fake transport and a manual clock (no processes, no Qt)."""

import logging
import os
import tempfile
import unittest

from _runtime_support import FakeTransport, ManualScheduler

from nxmndr_qgis.contracts import (
    InputDescriptor,
    JobRequest,
    ProviderConfig,
    WorkerEvent,
    WorkerReady,
)
from nxmndr_qgis.runtime import (
    FAILED,
    IDLE,
    READY,
    STARTING,
    STOPPING,
    LaunchSpec,
    SupervisorListener,
    Timeouts,
    WorkerError,
    WorkerLaunchError,
    WorkerNotReady,
    WorkerSupervisor,
)

SPEC = LaunchSpec(program="/fake/python", args=("-E",), env={}, cwd="/")
TIMEOUTS = Timeouts(startup_s=120.0, shutdown_s=10.0, kill_s=5.0, cancel_s=10.0)
INPUT = {"mode": "rendered", "source_uri": "/tmp/in.tif", "provider_key": "gdal", "crs": "EPSG:3857",
         "geotransform": [0.0, 1.0, 0.0, 0.0, 0.0, -1.0], "width": 8, "height": 8, "bands": [1, 2, 3],
         "dtype": "uint8"}


def helper_job(name="test.echo", **options):
    return JobRequest(job_id="job-1", operation="processing_helper", output_dir="/tmp/out",
                      input=InputDescriptor.from_dict(INPUT), options={"helper": name, **options})


def cloud_job():
    provider = ProviderConfig(provider_id="openai", compute_kind="cloud", timeout_s=30.0,
                              endpoint="https://api.openai.com/v1", cloud_provider="openai",
                              connection_mode="direct", model="gpt-image-1", credential_ref="memory:k")
    return JobRequest(job_id="job-2", operation="cloud_image_edit", output_dir="/tmp/out", provider=provider,
                      input=InputDescriptor.from_dict(INPUT))


class Recorder(SupervisorListener):
    def __init__(self):
        self.states = []
        self.ready = []
        self.logs = []

    def worker_state_changed(self, state, error):
        self.states.append((state, error.kind if error else None))

    def worker_ready(self, ready):
        self.ready.append(ready)

    def worker_log(self, line):
        self.logs.append(line)


class SupervisorTest(unittest.TestCase):
    def setUp(self):
        FakeTransport.instances = []
        self.sched = ManualScheduler()
        self.listener = Recorder()
        self.spec_error = None

    def make(self, **kwargs):
        def spec():
            if self.spec_error:
                raise WorkerLaunchError(self.spec_error)
            return SPEC

        kwargs.setdefault("host_sys_prefix", "/qgis/prefix")
        return WorkerSupervisor(spec, FakeTransport, self.sched, timeouts=TIMEOUTS, listener=self.listener,
                                **kwargs)

    @property
    def proc(self):
        return FakeTransport.instances[-1]

    def ready_event(self, **overrides):
        fields = dict(worker_version="0.1.0", contracts_version=1, python_version="3.12.0", numpy_version="2.4.3",
                      grpc_endpoint="127.0.0.1:50999", pid=self.proc._pid,
                      capabilities={"worker.sys_prefix": "/venvs/worker"})
        fields.update(overrides)
        return WorkerEvent("ready", ready=WorkerReady(**fields))

    def started(self, sup):
        sup.start()
        self.proc.emit(self.ready_event())
        self.assertEqual(sup.state, READY)
        return self.proc

    # ---- launch and handshake ----
    def test_missing_interpreter_fails_without_a_process(self):
        self.spec_error = WorkerError("missing_interpreter", "No worker Python is configured.")
        sup = self.make()
        sup.start()
        self.assertEqual(sup.state, FAILED)
        self.assertEqual(sup.error.kind, "missing_interpreter")
        self.assertEqual(FakeTransport.instances, [])

    def test_ready_handshake(self):
        sup = self.make()
        sup.start()
        self.assertEqual(sup.state, STARTING)
        self.assertEqual(sup.endpoint, "")
        self.proc.emit(self.ready_event())
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.endpoint, "127.0.0.1:50999")
        self.assertEqual(len(self.listener.ready), 1)
        self.assertEqual(self.listener.states, [(STARTING, None), (READY, None)])
        self.assertIsNone(sup.process_group)  # fake PID: no real group to own

    def assert_rejected(self, kind, **overrides):
        sup = self.make()
        sup.start()
        self.proc.emit(self.ready_event(**overrides))
        self.assertEqual(sup.state, STOPPING)
        self.assertEqual(self.proc.signals, ["terminate"])
        self.proc.exit(1)
        self.assertEqual(sup.state, FAILED)
        self.assertEqual(sup.error.kind, kind)
        return sup

    def test_incompatible_contracts_version(self):
        sup = self.assert_rejected("incompatible_version", contracts_version=2)
        self.assertIn("v2", sup.error.message)

    def test_incompatible_worker_version(self):
        self.assert_rejected("incompatible_version", worker_version="0.2.0")

    def test_pid_mismatch_means_a_wrapper(self):
        sup = self.assert_rejected("startup_failed", pid=4242)
        self.assertIn("wrapper", sup.error.message)

    def test_non_loopback_endpoint_refused(self):
        self.assert_rejected("protocol_error", grpc_endpoint="0.0.0.0:50999")

    def test_worker_in_qgis_environment_refused(self):
        self.assert_rejected("incompatible_environment", capabilities={"worker.sys_prefix": "/qgis/prefix"})

    def test_non_protocol_output_before_ready(self):
        sup = self.make()
        sup.start()
        self.proc.emit_raw("Python 3.12 banner from a wrapper script")
        self.assertEqual(sup.state, STOPPING)
        self.proc.exit(0)
        self.assertEqual(sup.error.kind, "protocol_error")

    def test_non_protocol_output_after_ready_is_ignored(self):
        sup = self.make()
        proc = self.started(sup)
        proc.emit_raw("not json")
        self.assertEqual(sup.state, READY)
        self.assertTrue(any("protocol error" in line for line in self.listener.logs))

    def test_fatal_before_ready(self):
        sup = self.make()
        sup.start()
        self.proc.emit(WorkerEvent("fatal", message="grpc server failed to bind"))
        self.proc.exit(3)
        self.assertEqual(sup.state, FAILED)
        self.assertEqual(sup.error.kind, "startup_failed")
        self.assertIn("grpc server failed to bind", sup.error.message)

    def test_exit_before_ready_reports_code_and_stderr(self):
        sup = self.make()
        sup.start()
        self.proc.emit_stderr("ModuleNotFoundError: No module named 'nxmndr'")
        self.proc.exit(1)
        self.assertEqual(sup.state, FAILED)
        self.assertEqual(sup.error.kind, "startup_failed")
        self.assertIn("code 1", sup.error.message)
        self.assertIn("nxmndr", sup.error.details)
        self.assertEqual(len(FakeTransport.instances), 1)  # a failed startup is not retried

    def test_every_worker_log_line_reaches_the_plugin_log(self):
        """The error keeps a 10-line tail; the whole log, startup included, goes to the plugin's log."""

        sup = self.make()
        sup.start()
        lines = [f"startup line {n}" for n in range(30)]
        with self.assertLogs("nxmndr.runtime", level=logging.INFO) as captured:
            for line in lines:
                self.proc.emit_stderr(line)
            self.proc.emit(WorkerEvent("fatal", message="Deadline Exceeded"))
            self.proc.exit(3)
        self.assertEqual(sup.state, FAILED)
        logged = [record.getMessage() for record in captured.records]
        self.assertEqual([m for m in logged if m.startswith("[worker] ")], [f"[worker] {line}" for line in lines])
        self.assertIn("Log Messages", sup.error.message)

    def test_startup_timeout_escalates_then_fails(self):
        sup = self.make()
        sup.start()
        self.sched.advance(119.9)
        self.assertEqual(sup.state, STARTING)
        self.sched.advance(0.2)
        self.assertEqual(self.proc.signals, ["terminate"])
        self.sched.advance(5.0)
        self.assertEqual(self.proc.signals, ["terminate", "kill"])
        self.proc.exit(-9, crashed=True)
        self.assertEqual(sup.state, FAILED)
        self.assertEqual(sup.error.kind, "startup_timeout")

    def test_transport_failed_to_start(self):
        sup = WorkerSupervisor(lambda: SPEC, self._failing_transport, self.sched, timeouts=TIMEOUTS)
        sup.start()
        self.assertEqual(sup.state, FAILED)
        self.assertEqual(sup.error.kind, "startup_failed")
        self.assertIn("No such file", sup.error.message)
        self.sched.advance(1000)  # the startup timer was cancelled
        self.assertEqual(sup.state, FAILED)

    @staticmethod
    def _failing_transport():
        transport = FakeTransport()
        transport.fail_start = "No such file or directory"
        return transport

    # ---- helpers ----
    def test_helper_progress_then_single_terminal_and_temp_cleanup(self):
        sup = self.make()
        proc = self.started(sup)
        events = []
        tmp = tempfile.mkdtemp()
        rid = sup.submit_helper(helper_job(), on_event=events.append, temp_paths=[tmp])
        (cmd,) = proc.commands()
        self.assertEqual((cmd.command, cmd.request_id, cmd.job.options["helper"]), ("start_helper", rid, "test.echo"))
        proc.emit(WorkerEvent("helper_progress", request_id=rid, progress=0.5))
        self.assertTrue(os.path.isdir(tmp))
        proc.emit(WorkerEvent("helper_result", request_id=rid, result={"ok": True}))
        proc.emit(WorkerEvent("helper_result", request_id=rid, result={"ok": True}))  # duplicate dropped
        proc.emit(WorkerEvent("helper_progress", request_id=rid, progress=1.0))  # late dropped
        self.assertEqual([e.event for e in events], ["helper_progress", "helper_result"])
        self.assertFalse(os.path.exists(tmp))
        self.assertEqual(sup.pending_requests(), [])

    def test_submit_requires_ready(self):
        sup = self.make()
        with self.assertRaises(WorkerNotReady):
            sup.submit_helper(helper_job())
        sup.start()
        with self.assertRaises(WorkerNotReady):
            sup.submit_helper(helper_job())

    def test_cancel_ack_then_cancelled(self):
        sup = self.make()
        proc = self.started(sup)
        events = []
        rid = sup.submit_helper(helper_job("test.block"), on_event=events.append)
        self.assertTrue(sup.cancel_helper(rid))
        self.assertTrue(sup.cancel_helper(rid))  # idempotent: one cancel command
        cancels = [c for c in proc.commands() if c.command == "cancel"]
        self.assertEqual([c.target_request_id for c in cancels], [rid])
        proc.emit(WorkerEvent("cancel_ack", request_id=rid))
        proc.emit(WorkerEvent("helper_cancelled", request_id=rid, message="stopped"))
        self.assertEqual([e.event for e in events], ["cancel_ack", "helper_cancelled"])
        self.sched.advance(60)  # cancel timer was disarmed by the terminal
        self.assertEqual(sup.state, READY)
        self.assertFalse(sup.cancel_helper(rid))

    def test_cancel_timeout_restarts_worker(self):
        sup = self.make()
        proc = self.started(sup)
        events, other = [], []
        rid = sup.submit_helper(helper_job("test.block", ignore_cancel="true"), on_event=events.append)
        rid2 = sup.submit_helper(helper_job(), on_event=other.append)
        sup.cancel_helper(rid)
        proc.emit(WorkerEvent("cancel_ack", request_id=rid))
        self.sched.advance(10.0)
        self.assertEqual(sup.state, STOPPING)
        self.assertEqual(proc.signals, ["terminate"])
        self.assertTrue(proc.stdin_closed)
        proc.exit(0)
        self.assertEqual([e.event for e in events], ["cancel_ack", "helper_cancelled"])
        self.assertEqual(other[-1].event, "helper_cancelled")  # a restart stops everything it was running
        self.assertNotEqual(rid, rid2)
        self.assertEqual(len(FakeTransport.instances), 2)
        self.assertEqual(sup.state, STARTING)
        self.assertEqual(sup.error.kind, "cancel_timeout")
        self.proc.emit(self.ready_event())
        self.assertEqual(sup.state, READY)
        self.assertIsNone(sup.error)

    def test_crash_restarts_once_then_fails(self):
        sup = self.make()
        proc = self.started(sup)
        events = []
        rid = sup.submit_helper(helper_job("test.crash"), on_event=events.append)
        proc.exit(-11, crashed=True)
        self.assertEqual(events[-1].event, "helper_error")
        self.assertEqual(events[-1].error_code, "worker_exited")
        self.assertEqual(events[-1].request_id, rid)
        self.assertEqual(sup.state, STARTING)
        self.assertEqual(sup.error.kind, "crashed")
        self.assertIn("signal", sup.error.message)
        self.proc.emit(self.ready_event())
        self.assertEqual(sup.state, READY)
        self.proc.exit(1)
        self.assertEqual(sup.state, FAILED)
        self.assertEqual(sup.error.kind, "crashed")
        self.assertEqual(len(FakeTransport.instances), 2)
        sup.start()  # an explicit start resets the budget
        self.assertEqual(len(FakeTransport.instances), 3)
        self.proc.emit(self.ready_event())
        self.proc.exit(1)
        self.assertEqual(sup.state, STARTING)

    def test_events_from_a_previous_process_are_ignored(self):
        sup = self.make()
        old = self.started(sup)
        old.exit(1)  # crash, auto restart
        self.assertEqual(sup.state, STARTING)
        old.emit(WorkerEvent("fatal", message="late line from the dead process"))
        old.exit(1)
        self.assertEqual(sup.state, STARTING)
        self.proc.emit(self.ready_event())
        self.assertEqual(sup.state, READY)

    # ---- shutdown ----
    def test_graceful_shutdown(self):
        sup = self.make()
        proc = self.started(sup)
        sup.shutdown()
        self.assertEqual(sup.state, STOPPING)
        self.assertEqual(proc.commands()[-1].command, "shutdown")
        self.assertTrue(proc.stdin_closed)
        proc.emit(WorkerEvent("shutdown_ack", request_id=proc.commands()[-1].request_id))
        proc.exit(0)
        self.assertEqual(sup.state, IDLE)
        self.assertIsNone(sup.error)
        self.assertEqual(proc.signals, [])

    def test_shutdown_escalates_to_terminate_then_kill(self):
        sup = self.make()
        proc = self.started(sup)
        events = []
        sup.submit_helper(helper_job("test.block"), on_event=events.append)
        sup.shutdown()
        self.sched.advance(9.9)
        self.assertEqual(proc.signals, [])
        self.sched.advance(0.2)
        self.assertEqual(proc.signals, ["terminate"])
        self.sched.advance(5.0)
        self.assertEqual(proc.signals, ["terminate", "kill"])
        proc.exit(-9, crashed=True)
        self.assertEqual(sup.state, IDLE)
        self.assertEqual(events[-1].event, "helper_cancelled")

    def test_stop_blocks_until_exit_or_bound(self):
        sup = self.make()
        proc = self.started(sup)
        proc.kill = lambda: (proc.signals.append("kill"), proc.exit(-9, crashed=True))
        self.assertTrue(sup.stop())
        self.assertEqual(sup.state, IDLE)
        self.assertEqual(proc.signals, ["terminate", "kill"])

        sup2 = self.make()
        proc2 = self.started(sup2)
        self.assertFalse(sup2.stop(timeout=3.0))  # never exits within the bound
        self.assertEqual(proc2.signals, [])

    def test_start_while_stopping_starts_after_exit(self):
        sup = self.make()
        proc = self.started(sup)
        sup.shutdown()
        sup.start()
        proc.exit(0)
        self.assertEqual(sup.state, STARTING)
        self.assertEqual(len(FakeTransport.instances), 2)

    def test_shutdown_cancels_a_pending_restart_but_not_an_abort(self):
        sup = self.make()
        proc = self.started(sup)
        sup.restart()
        sup.shutdown()
        proc.exit(0)
        self.assertEqual(sup.state, IDLE)
        self.assertEqual(len(FakeTransport.instances), 1)

        sup.start()
        self.proc.emit(self.ready_event(contracts_version=2))  # abort: incompatible
        sup.shutdown()
        self.proc.exit(0)
        self.assertEqual(sup.state, FAILED)
        self.assertEqual(sup.error.kind, "incompatible_version")

    def test_restart_is_graceful(self):
        sup = self.make()
        proc = self.started(sup)
        sup.restart()
        self.assertEqual(proc.commands()[-1].command, "shutdown")
        proc.exit(0)
        self.assertEqual(sup.state, STARTING)
        self.assertIsNone(sup.error)

    # ---- secrets ----
    def test_secrets_reach_the_channel_but_never_the_logs(self):
        secret = "sk-test-value-123456"
        sup = self.make()
        proc = self.started(sup)
        with self.assertLogs("nxmndr.runtime", level=logging.DEBUG) as captured:
            logging.getLogger("nxmndr.runtime").debug("marker")
            rid = sup.submit_helper(cloud_job(), secrets={"memory:k": secret})
            proc.emit(WorkerEvent("helper_error", request_id=rid, message="upstream rejected key ***"))
            proc.emit_raw("garbage")
        self.assertIn(secret, proc.written[-1])
        self.assertNotIn(secret, "\n".join(captured.output))
        self.assertNotIn(secret, "\n".join(self.listener.logs))


if __name__ == "__main__":
    unittest.main()
