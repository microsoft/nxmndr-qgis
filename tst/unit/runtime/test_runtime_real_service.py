# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The harness scenarios against the REAL nxmndr gRPC service in a worker environment.

Needs ``NXMNDR_TEST_WORKER_PYTHON`` = the interpreter of an nxmndr worker environment
(NumPy 2, torch, grpcio, nxmndr). Skipped otherwise. Offline: no model is loaded or
downloaded; HOME points at a temporary directory so nxmndr's registry and caches
stay out of the user's home. Run the host side under QGIS's Python to see the
NumPy 1 versus NumPy 2 split in the diagnostics test.
"""

import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest

from _runtime_support import WORKER_SRC, interpreter_prefix, worker_python
import test_runtime_process as base  # module import: unittest must not re-collect the stub cases

from nxmndr_qgis.runtime import (
    IDLE,
    READY,
    RuntimeSettings,
    Timeouts,
    build_launch_spec,
    compare_environments,
    host_environment,
    probe_worker,
    worker_environment,
)

WORKER_PYTHON = worker_python()
SKIP = "set NXMNDR_TEST_WORKER_PYTHON to an nxmndr worker environment's python"
HOST_HAS_GRPC = importlib.util.find_spec("grpc") is not None and importlib.util.find_spec("nxmndr") is not None


def _home():
    return tempfile.mkdtemp(prefix="nxmndr-worker-home-")


@unittest.skipUnless(WORKER_PYTHON, SKIP)
class RealServiceHarnessTest(base.ProcessHarnessTest):
    """Same scenarios as the stub harness, with the real gRPC service (``--real``)."""

    python = WORKER_PYTHON
    mode = "--real"
    startup = 120.0

    def harness(self, **kwargs):
        env = dict(kwargs.pop("extra_env", {}) or {}, HOME=_home())
        return super().harness(extra_env=env, **kwargs)

    def test_startup_failure_is_reported(self):
        self.skipTest("stub-only fault injection")

    def test_startup_timeout_kills_the_process(self):
        self.skipTest("stub-only fault injection")

    def test_same_environment_as_host_is_refused(self):
        self.skipTest("covered by the stub harness")


@unittest.skipUnless(WORKER_PYTHON, SKIP)
class ProductionLaunchTest(unittest.TestCase):
    """The production launch path: settings -> launch spec -> run_worker.py -> real service."""

    @classmethod
    def setUpClass(cls):
        cls.home = _home()
        cls.settings = RuntimeSettings(worker_python=WORKER_PYTHON, worker_source_dir=WORKER_SRC,
                                       model_cache_dir=os.path.join(cls.home, "models"), max_cores=2)
        cls.parent_env = dict(os.environ, HOME=cls.home)
        # A venv-hosted test run shares the worker's environment; only then is the
        # same-environment refusal switched off.
        same = interpreter_prefix(WORKER_PYTHON) == os.path.realpath(sys.prefix)
        cls.host_prefix = None if same else sys.prefix

    def spec(self, settings=None):
        return build_launch_spec(settings or self.settings, work_dir=tempfile.mkdtemp(),
                                 parent_env=self.parent_env)[0]

    def test_installed_worker_package(self):
        """``-m nxmndr_worker`` from the worker environment (as worker/install_worker_env.py leaves it)."""

        installed = subprocess.run([WORKER_PYTHON, "-E", "-s", "-c", "import nxmndr_worker"],
                                   cwd=tempfile.mkdtemp(), capture_output=True).returncode == 0
        if not installed:
            self.skipTest("nxmndr_worker is not installed in the worker environment")
        settings = RuntimeSettings(worker_python=WORKER_PYTHON, model_cache_dir=os.path.join(self.home, "models"))
        spec = self.spec(settings)
        self.assertEqual(spec.args[4:6], ("-m", "nxmndr_worker"))
        h = base.Harness(lambda: spec, timeouts=Timeouts(startup_s=120.0), host_sys_prefix=self.host_prefix)
        self.addCleanup(h.sup.stop)
        self.assertTrue(h.start(120.0), h.sup.error)
        caps = h.sup.ready_info.capabilities
        self.assertTrue(caps["worker.python_executable"].startswith(os.path.dirname(os.path.dirname(WORKER_PYTHON))))
        self.assertTrue(h.sup.stop())

    def test_the_warm_up_leaves_the_first_start_caches_in_home(self):
        """``--warm-up`` (the installer's last step) with the plugin's worker environment in a new home:
        the service starts once, and the font cache matplotlib builds during the first Capabilities
        is in that home afterwards, so the plugin's first start reads it instead of building it."""

        home = _home()
        settings = RuntimeSettings(worker_python=WORKER_PYTHON, worker_source_dir=WORKER_SRC)
        spec = build_launch_spec(settings, work_dir=tempfile.mkdtemp(), parent_env=dict(os.environ, HOME=home))[0]
        proc = subprocess.run(spec.argv() + ["--warm-up"], env=dict(spec.env), cwd=spec.cwd, capture_output=True,
                              text=True, timeout=300, stdin=subprocess.DEVNULL)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("warm-up: the service started", proc.stderr)
        caches = [name for _root, _dirs, files in os.walk(home) for name in files
                  if name.startswith("fontlist-") and name.endswith(".json")]
        self.assertTrue(caches, proc.stderr[-3000:])

    def test_probe_reports_worker_environment(self):
        report = probe_worker(self.spec())
        self.assertTrue(report["ok"], report["problems"])
        self.assertTrue(report["numpy_version"].startswith("2."), report["numpy_version"])
        for dist in ("nxmndr", "grpcio", "protobuf", "numpy"):
            self.assertTrue(report["packages"][dist]["version"], dist)

    def test_real_service_ready_serves_grpc_and_stops_clean(self):
        h = base.Harness(self.spec, timeouts=Timeouts(startup_s=120.0), host_sys_prefix=self.host_prefix)
        self.addCleanup(h.sup.stop)
        self.assertTrue(h.start(120.0), h.sup.error)
        ready = h.sup.ready_info
        self.assertTrue(ready.numpy_version.startswith("2."), ready.numpy_version)
        self.assertEqual(ready.capabilities.get("max_cores"), "2")
        self.assertIn("cuda", ready.capabilities)
        host, port = h.sup.endpoint.rsplit(":", 1)
        self.assertEqual(host, "127.0.0.1")
        if HOST_HAS_GRPC:
            import grpc
            from nxmndr.inference import inference_pb2, inference_pb2_grpc

            with grpc.insecure_channel(h.sup.endpoint) as channel:
                stub = inference_pb2_grpc.InferenceServiceStub(channel)
                self.assertTrue(stub.Health(inference_pb2.HealthRequest(), timeout=10).ready)
                self.assertEqual(len(stub.ListModels(inference_pb2.ListModelsRequest(), timeout=10).models), 0)
        else:
            with socket.create_connection((host, int(port)), timeout=5):
                pass

        host = host_environment()
        # test_runtime_control imports the worker package in-process, which puts worker/ on
        # THIS test process's sys.path; QGIS itself never has it.
        host["sys_path"] = [p for p in host["sys_path"] if os.path.realpath(p) != os.path.realpath(WORKER_SRC)]
        report = compare_environments(host, worker_environment(ready))
        shown = ("python_executable", "sys_prefix", "numpy_version", "numpy_path")
        summary = {k: v for k, v in report.items() if k not in ("host", "worker")}
        for side in ("host", "worker"):
            summary[side] = {k: report[side][k] for k in shown}
        sys.stderr.write("\nworker environment diagnostics:\n" + json.dumps(summary, indent=1) + "\n")
        if self.host_prefix is not None:
            self.assertTrue(report["isolated"], report)
            self.assertEqual(report["shared_site_packages"], [])
            self.assertTrue(report["numpy_path_differs"])
            if str(report["host"]["numpy_version"]).startswith("1."):  # QGIS 3.44 host
                self.assertEqual(report["shared_import_paths"], [])
                self.assertTrue(report["numpy_version_differs"])
                self.assertTrue(str(report["worker"]["numpy_version"]).startswith("2."))

        pid = h.sup.pid
        self.assertTrue(h.sup.stop())
        self.assertEqual(h.sup.state, IDLE)
        self.assertNotEqual(h.sup.state, READY)
        with self.assertRaises(OSError):
            os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
