# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Standalone harness: real worker subprocesses under the stdlib transport and event loop.

The worker is the production ``nxmndr_worker`` control loop started through the test
bootstrap with a stub service (a loopback socket instead of gRPC) and fake helpers,
so this runs with any Python 3.9+, including QGIS's. The same scenarios against the
real nxmndr gRPC service are in test_runtime_real_service.py.
"""

import os
import signal
import socket
import tempfile
import unittest

from _runtime_support import (
    BOOT, CONTRACTS_DIR, WORKER_SRC, group_members, interpreter_prefix, pid_alive, stub_python,
)

from nxmndr_qgis.contracts import InputDescriptor, JobRequest
from nxmndr_qgis.runtime import (
    FAILED,
    IDLE,
    READY,
    STARTING,
    EventLoop,
    LaunchSpec,
    RuntimeSettings,
    SubprocessTransport,
    SupervisorListener,
    Timeouts,
    WorkerLaunchError,
    WorkerSupervisor,
    build_launch_spec,
    build_worker_env,
)

POSIX = os.name == "posix"
INPUT = {"mode": "rendered", "source_uri": "/tmp/in.tif", "provider_key": "gdal", "crs": "EPSG:3857",
         "geotransform": [0.0, 1.0, 0.0, 0.0, 0.0, -1.0], "width": 8, "height": 8, "bands": [1, 2, 3],
         "dtype": "uint8"}


def helper_job(name, **options):
    return JobRequest(job_id="job", operation="processing_helper", output_dir="/tmp/out",
                      input=InputDescriptor.from_dict(INPUT), options={"helper": name, **options})


def boot_spec(python, mode="--stub", extra_env=None, contracts_dir=CONTRACTS_DIR, work_dir=None):
    """Launch spec for the test bootstrap, with the production scrubbed environment."""

    env = build_worker_env(dict(os.environ, **(extra_env or {})), private_prefixes=()).env
    args = ("-E", "-s", "-B", "-u", BOOT, "--worker-src", WORKER_SRC, mode, "--", "--contracts-dir", contracts_dir)
    return LaunchSpec(program=python, args=args, env=env, cwd=work_dir or tempfile.mkdtemp())


class Log(SupervisorListener):
    def __init__(self):
        self.states, self.lines = [], []

    def worker_state_changed(self, state, error):
        self.states.append((state, error.kind if error else None))

    def worker_log(self, line):
        self.lines.append(line)


class Harness:
    """A supervisor on a stdlib event loop, driving one kind of worker launch."""

    def __init__(self, spec_factory, timeouts=Timeouts(startup_s=60.0, shutdown_s=10.0, kill_s=5.0, cancel_s=10.0),
                 host_sys_prefix=None):
        self.loop = self.make_loop()
        self.log = Log()
        self.sup = WorkerSupervisor(spec_factory, self.make_transport, self.loop,
                                    timeouts=timeouts, listener=self.log, host_sys_prefix=host_sys_prefix)
        self.events = []

    def make_loop(self):
        return EventLoop()

    def make_transport(self):
        return SubprocessTransport(self.loop)

    def wait(self, predicate, timeout=30.0):
        return self.loop.run_until(predicate, timeout)

    def start(self, timeout=60.0):
        self.sup.start()
        return self.sup.wait_ready(timeout)

    def submit(self, job):
        return self.sup.submit_helper(job, on_event=self.events.append)

    def events_for(self, rid):
        return [e.event for e in self.events if e.request_id == rid]

    def terminal(self, rid, timeout=30.0):
        terminals = ("helper_result", "helper_error", "helper_cancelled")
        self.wait(lambda: any(e in terminals for e in self.events_for(rid)), timeout)
        return [e for e in self.events if e.request_id == rid and e.event in terminals]


@unittest.skipUnless(stub_python(), "no Python that starts with -E -s for the stub worker")
class ProcessHarnessTest(unittest.TestCase):
    python = stub_python()
    mode = "--stub"
    startup = 30.0
    harness_class = Harness

    def harness(self, **kwargs):
        h = self.harness_class(lambda: boot_spec(self.python, self.mode, **kwargs), host_sys_prefix=None)
        self.addCleanup(self._stop, h)
        return h

    def _stop(self, h):
        h.sup.stop()
        self.assertEqual(h.sup.state in (IDLE, FAILED), True)

    def assert_group_gone(self, pgid, pids=()):
        if not POSIX:
            return
        ok = EventLoop().run_until(
            lambda: not group_members(pgid) and not any(pid_alive(p) for p in pids), 10.0)
        self.assertTrue(ok, f"left behind: group {pgid} members {group_members(pgid)}")

    def test_start_exchange_events_and_stop(self):
        h = self.harness()
        self.assertTrue(h.start(self.startup), h.sup.error)
        ready = h.sup.ready_info
        self.assertEqual(ready.pid, h.sup.pid)
        host, port = h.sup.endpoint.rsplit(":", 1)
        self.assertEqual(host, "127.0.0.1")
        with socket.create_connection((host, int(port)), timeout=5):
            pass  # the announced port is really listening
        if POSIX:
            self.assertEqual(h.sup.process_group, ready.pid)
            self.assertNotEqual(h.sup.process_group, os.getpgrp())

        rid = h.submit(helper_job("test.echo", x="1"))
        (terminal,) = h.terminal(rid)
        self.assertEqual(h.events_for(rid), ["helper_progress", "helper_result"])
        self.assertEqual(terminal.result["echo"]["x"], "1")

        rid = h.submit(helper_job("test.print"))
        self.assertEqual(h.terminal(rid)[0].result, {"printed": True})
        self.assertTrue(h.wait(lambda: any("stray native write" in line for line in h.log.lines), 5))
        self.assertTrue(any("stray print from a helper" in line for line in h.log.lines))

        pid, pgid = h.sup.pid, h.sup.process_group
        self.assertTrue(h.sup.stop())
        self.assertEqual(h.sup.state, IDLE)
        self.assertTrue(any("acknowledged shutdown" in line for line in h.log.lines))
        self.assertFalse(pid_alive(pid))
        self.assert_group_gone(pgid)

    def test_cancel_blocked_job(self):
        h = self.harness()
        self.assertTrue(h.start(self.startup), h.sup.error)
        rid = h.submit(helper_job("test.block"))
        h.wait(lambda: "helper_progress" in h.events_for(rid), 10)
        self.assertTrue(h.sup.cancel_helper(rid))
        terminal = h.terminal(rid)
        self.assertEqual(h.events_for(rid), ["helper_progress", "cancel_ack", "helper_cancelled"])
        self.assertEqual(terminal[0].message, "stopped after cancel")
        self.assertEqual(h.sup.state, READY)
        rid2 = h.submit(helper_job("test.echo"))
        self.assertEqual(h.terminal(rid2)[0].event, "helper_result")  # worker still serves

    def test_uncooperative_blocked_job_restarts_worker(self):
        timeouts = Timeouts(startup_s=self.startup, shutdown_s=10.0, kill_s=5.0, cancel_s=1.0)
        h = self.harness_class(lambda: boot_spec(self.python, self.mode), timeouts=timeouts)
        self.addCleanup(self._stop, h)
        self.assertTrue(h.start(self.startup), h.sup.error)
        old_pid, old_pgid = h.sup.pid, h.sup.process_group
        rid = h.submit(helper_job("test.block", ignore_cancel="true"))
        h.wait(lambda: "helper_progress" in h.events_for(rid), 10)
        h.sup.cancel_helper(rid)
        self.assertEqual(h.terminal(rid, 20)[0].event, "helper_cancelled")
        self.assertIn(("starting", "cancel_timeout"), h.log.states)
        self.assertTrue(h.sup.wait_ready(self.startup), h.sup.error)
        self.assertNotEqual(h.sup.pid, old_pid)
        self.assertFalse(pid_alive(old_pid))
        self.assert_group_gone(old_pgid)

    def test_restart_after_crash(self):
        h = self.harness()
        self.assertTrue(h.start(self.startup), h.sup.error)
        old_pid = h.sup.pid
        rid = h.submit(helper_job("test.crash", code="17"))
        (terminal,) = h.terminal(rid)
        self.assertEqual((terminal.event, terminal.error_code), ("helper_error", "worker_exited"))
        self.assertIn("code 17", terminal.message)
        self.assertIn(("starting", "crashed"), h.log.states)
        self.assertTrue(h.sup.wait_ready(self.startup), h.sup.error)
        self.assertNotEqual(h.sup.pid, old_pid)
        rid = h.submit(helper_job("test.echo"))
        self.assertEqual(h.terminal(rid)[0].event, "helper_result")

    @unittest.skipUnless(POSIX, "signals and process groups are POSIX")
    def test_external_kill_restarts_and_sweeps_grandchildren(self):
        h = self.harness()
        self.assertTrue(h.start(self.startup), h.sup.error)
        rid = h.submit(helper_job("test.spawn"))
        child = h.terminal(rid)[0].result["child_pid"]
        pid, pgid = h.sup.pid, h.sup.process_group
        self.assertIn(child, group_members(pgid))
        os.kill(pid, signal.SIGKILL)  # the worker dies; its grandchild would be orphaned
        self.assertTrue(h.wait(lambda: h.sup.state == STARTING and h.sup.pid != pid, 10))
        self.assertEqual(h.sup.error.kind, "crashed")
        self.assertIn("signal", h.sup.error.message)
        self.assert_group_gone(pgid, [pid, child])
        self.assertTrue(h.sup.wait_ready(self.startup), h.sup.error)

    @unittest.skipUnless(POSIX, "process groups are POSIX")
    def test_no_children_left_after_stop(self):
        h = self.harness()
        self.assertTrue(h.start(self.startup), h.sup.error)
        children = [h.terminal(h.submit(helper_job("test.spawn")))[0].result["child_pid"] for _ in range(2)]
        blocked = h.submit(helper_job("test.block"))
        pid, pgid = h.sup.pid, h.sup.process_group
        self.assertTrue(h.sup.stop())
        self.assertEqual(h.events_for(blocked)[-1], "helper_cancelled")
        self.assert_group_gone(pgid, [pid, *children])

    def test_startup_failure_is_reported(self):
        h = self.harness(extra_env={"NXMNDR_TEST_STUB_FAIL": "1"})
        self.assertFalse(h.start(self.startup))
        self.assertEqual(h.sup.state, FAILED)
        self.assertEqual(h.sup.error.kind, "startup_failed")
        self.assertIn("stub service asked to fail", h.sup.error.message)

    def test_startup_timeout_kills_the_process(self):
        timeouts = Timeouts(startup_s=1.0, shutdown_s=2.0, kill_s=2.0, cancel_s=2.0)
        slow = {"NXMNDR_TEST_STUB_DELAY": "30"}
        h = self.harness_class(lambda: boot_spec(self.python, "--stub", extra_env=slow), timeouts=timeouts)
        self.addCleanup(self._stop, h)
        h.sup.start()
        self.assertTrue(h.wait(lambda: h.sup.pid is not None, 10))
        pid = h.sup.pid
        self.assertFalse(h.sup.wait_ready(15))
        self.assertTrue(h.wait(lambda: h.sup.state == FAILED, 10))
        self.assertEqual(h.sup.error.kind, "startup_timeout")
        self.assertFalse(pid_alive(pid))

    def test_wrong_contracts_dir_is_fatal(self):
        h = self.harness(contracts_dir=tempfile.mkdtemp())
        self.assertFalse(h.start(self.startup))
        self.assertEqual(h.sup.error.kind, "startup_failed")
        self.assertIn("cannot load the plugin's contracts", h.sup.error.message)

    def test_missing_interpreter(self):
        settings = RuntimeSettings(worker_python=os.path.join(tempfile.mkdtemp(), "python"))
        h = self.harness_class(lambda: build_launch_spec(settings, work_dir=tempfile.mkdtemp())[0])
        h.sup.start()
        self.assertEqual(h.sup.state, FAILED)
        self.assertEqual(h.sup.error.kind, "missing_interpreter")
        with self.assertRaises(WorkerLaunchError):
            build_launch_spec(settings, work_dir=tempfile.mkdtemp())

    def test_same_environment_as_host_is_refused(self):
        # Pretend the host runs in the worker interpreter's own environment.
        h = self.harness_class(lambda: boot_spec(self.python, "--stub"),
                               host_sys_prefix=interpreter_prefix(self.python))
        self.addCleanup(self._stop, h)
        self.assertFalse(h.start(self.startup))
        self.assertEqual(h.sup.error.kind, "incompatible_environment")


if __name__ == "__main__":
    unittest.main()
