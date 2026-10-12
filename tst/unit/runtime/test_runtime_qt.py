# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The harness scenarios through the Qt binding: QProcess transport and QTimer scheduler.

Needs ``qgis.PyQt`` (run with QGIS's Python); skipped elsewhere. Uses a
QCoreApplication, no GUI. With ``NXMNDR_TEST_WORKER_PYTHON`` set, the real nxmndr
service is also started through QProcess.
"""

import os
import unittest

import test_runtime_process as base  # module import: unittest must not re-collect the stub cases
from _runtime_support import worker_python

# The Qt binding itself, not find_spec("qgis"): on Debian QGIS 4 the qgis package is visible
# through the image PYTHONPATH in a venv that has no PyQt6 (ci-linux-smoke interface [4]).
try:
    from qgis.PyQt.QtCore import QCoreApplication

    HAVE_QT = True
except ImportError:
    HAVE_QT = False
if HAVE_QT:
    from nxmndr_qgis.runtime import LaunchSpec, WorkerSupervisor
    from nxmndr_qgis.runtime.qt import QProcessTransport, QtScheduler, SupervisorSignals

APP = None


def setUpModule():
    global APP
    if HAVE_QT:
        APP = QCoreApplication.instance() or QCoreApplication([])


class QtHarness(base.Harness):
    def make_loop(self):
        return QtScheduler()

    def make_transport(self):
        return QProcessTransport()


@unittest.skipUnless(HAVE_QT, "qgis.PyQt not importable; run with QGIS's Python")
class QtProcessHarnessTest(base.ProcessHarnessTest):
    harness_class = QtHarness

    def test_failed_to_start_is_reported(self):
        missing = os.path.join(os.path.dirname(os.path.abspath(__file__)), "no-such-python")
        h = QtHarness(lambda: LaunchSpec(program=missing, args=(), env={}, cwd="/"))
        h.sup.start()
        self.assertTrue(h.wait(lambda: h.sup.state == "failed", 10))
        self.assertEqual(h.sup.error.kind, "startup_failed")
        self.assertIsNone(h.sup.pid)

    def test_signals_listener(self):
        signals = SupervisorSignals()
        seen = []
        signals.stateChanged.connect(lambda state, error: seen.append(state))
        signals.ready.connect(lambda ready: seen.append(ready.pid))
        sup = WorkerSupervisor(lambda: base.boot_spec(self.python, "--stub"), QProcessTransport, QtScheduler(),
                               listener=signals, host_sys_prefix=None)
        self.addCleanup(sup.stop)
        sup.start()
        self.assertTrue(sup.wait_ready(30))
        pid = sup.pid
        self.assertTrue(sup.stop())
        self.assertEqual(seen, ["starting", "ready", pid, "stopping", "idle"])


@unittest.skipUnless(HAVE_QT and worker_python(), "needs qgis.PyQt and NXMNDR_TEST_WORKER_PYTHON")
class QtRealServiceHarnessTest(QtProcessHarnessTest):
    python = worker_python()
    mode = "--real"
    startup = 120.0

    def harness(self, **kwargs):
        env = dict(kwargs.pop("extra_env", {}) or {}, HOME=base.tempfile.mkdtemp(prefix="nxmndr-worker-home-"))
        return super().harness(extra_env=env, **kwargs)

    def test_startup_failure_is_reported(self):
        self.skipTest("stub-only fault injection")

    def test_startup_timeout_kills_the_process(self):
        self.skipTest("stub-only fault injection")

    def test_same_environment_as_host_is_refused(self):
        self.skipTest("covered by the stub harness")

    def test_signals_listener(self):
        self.skipTest("covered by the stub harness")


if __name__ == "__main__":
    unittest.main()
