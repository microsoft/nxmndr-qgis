# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""worker/install_worker_env.py plans and refusals (``--dry-run`` only: offline, changes nothing),
and the committed locks (worker/locks/*.txt)."""

import contextlib
import glob
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from _runtime_support import WORKER_SRC, stub_python, worker_python

INSTALLER = os.path.join(WORKER_SRC, "install_worker_env.py")
LOCKS = sorted(glob.glob(os.path.join(WORKER_SRC, "locks", "*.txt")))
YOLO = os.path.join(WORKER_SRC, "requirements-yolo.txt")  # what --with-yolo adds


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cpython(python):
    """A CPython that starts in isolated mode (QGIS's macOS bundle Python does not)."""

    if not python:
        return False
    out = subprocess.run([python, "-E", "-s", "-c", "import sys; print(sys.implementation.name)"],
                         capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() == "cpython"


def _run(*args):
    return subprocess.run([sys.executable, INSTALLER, *args], capture_output=True, text=True, timeout=120)


BASE = next((p for p in (worker_python(), stub_python()) if _cpython(p)), "")


class InstallerTest(unittest.TestCase):
    @unittest.skipUnless(BASE, "needs a CPython that is not QGIS's")
    def test_dry_run_plan(self):
        venv = os.path.join(tempfile.mkdtemp(), "env")
        lock = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        lock.write("numpy==2.4.3\n")
        lock.close()
        out = _run("--python", BASE, "--nxmndr", WORKER_SRC, "--venv", venv, "--lock", lock.name, "--dry-run")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = [line for line in out.stdout.splitlines() if line.startswith("$ ")]
        self.assertEqual(len(lines), 6)
        self.assertIn("-E -s -m venv", lines[0])
        self.assertIn("--only-binary=:all: -r " + lock.name, lines[1])
        self.assertIn("--no-deps " + WORKER_SRC, lines[2])
        self.assertIn("-E -s -m nxmndr_worker --check --contracts-dir", lines[4])
        # Last, the new worker starts its service once (the caches a first start builds).
        self.assertIn(os.path.join(venv, "bin", "python") + " -E -s -B -m nxmndr_worker --warm-up --contracts-dir",
                      lines[5])
        self.assertFalse(os.path.exists(venv))  # dry run changes nothing

    @unittest.skipUnless(BASE, "needs a CPython that is not QGIS's")
    def test_a_lock_of_cpu_builds_gets_the_pytorch_cpu_index(self):
        lock = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        lock.write("numpy==2.4.3\ntorch==2.11.0+cpu\n")
        lock.close()
        out = _run("--python", BASE, "--nxmndr", WORKER_SRC, "--venv", os.path.join(tempfile.mkdtemp(), "env"),
                   "--lock", lock.name, "--dry-run")
        self.assertEqual(out.returncode, 0, out.stderr)
        step = [line for line in out.stdout.splitlines() if line.startswith("$ ")][1]
        self.assertIn("--extra-index-url https://download.pytorch.org/whl/cpu -r " + lock.name, step)

    @unittest.skipUnless(BASE, "needs a CPython that is not QGIS's")
    def test_a_pinned_source_only_package_is_built_the_rest_stays_wheels(self):
        lock = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        lock.write("antlr4-python3-runtime==4.9.3\nnumpy==2.4.3\n")
        lock.close()
        out = _run("--python", BASE, "--nxmndr", WORKER_SRC, "--venv", os.path.join(tempfile.mkdtemp(), "env"),
                   "--lock", lock.name, "--dry-run")
        self.assertEqual(out.returncode, 0, out.stderr)
        step = [line for line in out.stdout.splitlines() if line.startswith("$ ")][1]
        self.assertIn("--only-binary=:all: --no-binary=antlr4-python3-runtime -r " + lock.name, step)

    @unittest.skipUnless(BASE, "needs a CPython that is not QGIS's")
    def test_no_lock_installs_the_whole_manifest(self):
        out = _run("--python", BASE, "--nxmndr", WORKER_SRC, "--venv", os.path.join(tempfile.mkdtemp(), "env"),
                   "--no-lock", "--dry-run")
        self.assertEqual(out.returncode, 0, out.stderr)
        step = [line for line in out.stdout.splitlines() if line.startswith("$ ")][1]
        self.assertIn(WORKER_SRC + "[server,geo]", step)
        self.assertIn("opencv-python==", step)
        self.assertNotIn("ultralytics==", step)  # AGPL-3.0: only --with-yolo installs it
        self.assertNotIn(YOLO, out.stdout)
        self.assertNotIn("nxmndr[server,geo]==", step)  # nxmndr comes from the given path, never an index

    @unittest.skipUnless(BASE, "needs a CPython that is not QGIS's")
    def test_with_yolo_adds_its_pins_to_the_lock_step(self):
        lock = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        lock.write("numpy==2.4.3\n")
        lock.close()
        plan = ["--python", BASE, "--nxmndr", WORKER_SRC, "--venv", os.path.join(tempfile.mkdtemp(), "env"),
                "--lock", lock.name, "--dry-run"]
        out = _run(*plan, "--with-yolo")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = [line for line in out.stdout.splitlines() if line.startswith("$ ")]
        self.assertEqual(len(lines), 6)  # no step more: pip installs them together with the lock's pins
        self.assertTrue(lines[1].endswith("--only-binary=:all: -r " + lock.name + " -r " + YOLO), lines[1])
        self.assertEqual([line for line in lines if YOLO in line], [lines[1]])
        self.assertIn("AGPL-3.0", out.stdout)  # the plan names the license of what it adds
        without = _run(*plan)
        self.assertEqual(without.returncode, 0, without.stderr)
        self.assertNotIn(YOLO, without.stdout)
        self.assertNotIn("AGPL", without.stdout)

    @unittest.skipUnless(BASE, "needs a CPython that is not QGIS's")
    def test_with_yolo_adds_its_pins_to_the_manifest_step(self):
        out = _run("--python", BASE, "--nxmndr", WORKER_SRC, "--venv", os.path.join(tempfile.mkdtemp(), "env"),
                   "--no-lock", "--with-yolo", "--dry-run")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = [line for line in out.stdout.splitlines() if line.startswith("$ ")]
        self.assertTrue(lines[1].endswith(" -r " + YOLO), lines[1])
        self.assertIn("opencv-python==", lines[1])
        self.assertEqual([line for line in lines if YOLO in line], [lines[1]])

    @unittest.skipUnless(BASE, "needs a CPython that is not QGIS's")
    def test_missing_lock_is_explained(self):
        out = _run("--python", BASE, "--nxmndr", WORKER_SRC, "--lock", "/nonexistent/lock.txt", "--dry-run")
        self.assertEqual(out.returncode, 2)
        self.assertIn("freeze_lock.py", out.stderr)

    @unittest.skipUnless(sys.platform == "darwin" and importlib.util.find_spec("qgis") is not None,
                         "run with QGIS's macOS bundle Python (it cannot start in isolated mode)")
    def test_qgis_python_is_refused(self):
        for python in (sys.executable, os.path.join(os.path.dirname(sys.executable), "python")):
            if not os.path.isfile(python):
                continue
            out = _run("--python", python, "--nxmndr", WORKER_SRC, "--dry-run")
            self.assertEqual(out.returncode, 2, out.stdout)
            self.assertIn("QGIS's Python", out.stderr)

    def test_every_committed_lock_pins_every_line(self):
        self.assertTrue(LOCKS)
        for lock in LOCKS:
            with open(lock, encoding="utf-8") as handle:
                pins = [line.strip() for line in handle if line.strip() and not line.startswith("#")]
            self.assertTrue(pins, lock)
            self.assertTrue(all("==" in pin for pin in pins), (lock, pins))
            names = {pin.split("==")[0] for pin in pins}
            self.assertTrue({"numpy", "torch", "grpcio", "protobuf", "aiohttp"} <= names, lock)
            self.assertNotIn("nxmndr", names, lock)  # installed from source, never from an index
            # rasterio is allowed: torchgeo (the nxmndr[geo] extra) requires it, and it loads only in the
            # worker process; contracts.host forbids it in QGIS on the load path and after a tiled run.
            self.assertFalse(names & {"gdal", "pyqt5", "pyqt6", "qgis"}, lock)
            # Ultralytics is AGPL-3.0: no lock has it, and --with-yolo changes no pin of a lock.
            self.assertFalse({n for n in names if n.startswith("ultralytics")}, lock)
            self.assertFalse(names & set(self._yolo_pins()), lock)
            if os.path.basename(lock).startswith("linux-"):  # CPU-only torch; never CUDA runtime wheels
                cuda = {n for n in names if re.match(r"(nvidia-[a-z0-9-]+-cu\d+|triton)$", n)}
                self.assertFalse(cuda, lock)
                self.assertTrue(any(p.startswith("torch==") and p.endswith("+cpu") for p in pins), lock)

    @staticmethod
    def _yolo_pins():
        with open(YOLO, encoding="utf-8") as handle:
            lines = [line.split("#", 1)[0].strip() for line in handle]
        return dict(line.split("==", 1) for line in filter(None, lines))

    def test_what_with_yolo_adds_is_pinned_and_absent_from_the_manifest(self):
        with open(YOLO, encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip() and not line.startswith("#")]
        self.assertTrue(all(re.fullmatch(r"[a-z0-9-]+==[0-9.]+", line) for line in lines), lines)
        self.assertIn("ultralytics", self._yolo_pins())
        freeze = _load("_test_freeze_lock_yolo", os.path.join(WORKER_SRC, "freeze_lock.py"))
        self.assertFalse([root for root in freeze.manifest_roots() if "ultralytics" in root])

    def test_every_committed_lock_was_frozen_from_the_current_manifest(self):
        freeze = _load("_test_freeze_lock", os.path.join(WORKER_SRC, "freeze_lock.py"))
        for lock in LOCKS:
            self.assertEqual(freeze.check_lock(lock), "", lock)


class QgisBaseTest(unittest.TestCase):
    """The installer's decision for a base Python that can import qgis.

    Offline and platform-independent: the probes are replaced. The real case runs in the Linux CI
    lanes, whose worker base is the image's /usr/bin/python3 (QGIS's own Python, qgis in dist-packages).
    """

    def _main(self, *, base_sees_qgis, venv_sees_qgis):
        installer = _load("_test_install_worker_env", INSTALLER)
        facts = {"version": [3, 12, 3], "implementation": "cpython", "prefix": "/usr", "machine": "x86_64",
                 "platform": "linux", "qgis": base_sees_qgis}
        lock = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        lock.write("numpy==2.4.3\n")
        lock.close()
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(installer, "probe", return_value=facts), \
                mock.patch.object(installer, "venv_sees_qgis", return_value=venv_sees_qgis) as probed, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = installer.main(["--python", "/usr/bin/python3", "--nxmndr", WORKER_SRC, "--lock", lock.name,
                                   "--venv", os.path.join(tempfile.mkdtemp(), "env"), "--dry-run"])
        return code, out.getvalue(), err.getvalue(), probed.called

    def test_a_system_python_whose_venv_cannot_import_qgis_is_the_base(self):
        code, out, err, probed = self._main(base_sees_qgis=True, venv_sees_qgis=False)
        self.assertEqual(code, 0, err)
        self.assertTrue(probed)
        self.assertIn("a venv of it cannot", out)

    def test_a_python_whose_venv_still_imports_qgis_is_refused(self):
        code, out, err, _ = self._main(base_sees_qgis=True, venv_sees_qgis=True)
        self.assertEqual(code, 2, out)
        self.assertIn("QGIS's Python", err)

    def test_a_base_without_qgis_is_not_probed_again(self):
        code, _out, err, probed = self._main(base_sees_qgis=False, venv_sees_qgis=True)
        self.assertEqual(code, 0, err)
        self.assertFalse(probed)


class WarmUpTest(unittest.TestCase):
    """The warm-up step runs with the environment the plugin gives the worker (offline: steps are recorded)."""

    def test_the_warm_up_runs_last_with_the_plugins_worker_environment(self):
        from nxmndr_qgis.runtime.environment import build_worker_env

        installer = _load("_test_install_worker_env_warm_up", INSTALLER)
        facts = {"version": [3, 12, 3], "implementation": "cpython", "prefix": "/usr", "machine": "x86_64",
                 "platform": "linux", "qgis": False}
        lock = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        lock.write("numpy==2.4.3\n")
        lock.close()
        venv = os.path.join(tempfile.mkdtemp(), "env")
        calls = []

        def run(step, **kwargs):
            calls.append((step, kwargs))
            return subprocess.CompletedProcess(step, 0)

        parent = {"HOME": "/home/first-start", "XDG_CACHE_HOME": "/home/first-start/.cache", "PIP_NO_INPUT": "1"}
        with mock.patch.dict(os.environ, parent), mock.patch.object(installer, "probe", return_value=facts), \
                mock.patch.object(installer.subprocess, "run", side_effect=run), \
                contextlib.redirect_stdout(io.StringIO()):
            code = installer.main(["--python", "/usr/bin/python3", "--nxmndr", WORKER_SRC, "--lock", lock.name,
                                   "--venv", venv])
            plugin_worker_env = build_worker_env(os.environ).env
        self.assertEqual(code, 0)
        (warm_step, warm), (check_step, check) = calls[-1], calls[-2]
        self.assertEqual(warm_step[1:-2], ["-E", "-s", "-B", "-m", "nxmndr_worker", "--warm-up", "--contracts-dir",
                                           installer.CONTRACTS_DIR])
        # a scratch model cache, removed after the step, and a bound on the step
        self.assertEqual(warm_step[-2], "--model-cache-dir")
        self.assertFalse(os.path.exists(warm_step[-1]))
        self.assertEqual(warm["timeout"], installer.WARM_UP_TIMEOUT_S)
        self.assertIn("--check", check_step)
        self.assertEqual(warm["env"], plugin_worker_env)
        self.assertEqual(warm["env"]["HOME"], "/home/first-start")
        self.assertEqual(warm["env"]["XDG_CACHE_HOME"], "/home/first-start/.cache")
        self.assertNotIn("PIP_NO_INPUT", warm["env"])  # pip's settings are for the pip steps only
        self.assertEqual(calls[1][1]["env"]["PIP_NO_INPUT"], "1")
        self.assertEqual((warm["cwd"], check["cwd"]), (venv, venv))


    def test_a_warm_up_that_hangs_fails_the_install_at_its_bound(self):
        installer = _load("_test_install_worker_env_warm_up_hang", INSTALLER)
        facts = {"version": [3, 12, 3], "implementation": "cpython", "prefix": "/usr", "machine": "x86_64",
                 "platform": "linux", "qgis": False}
        lock = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        lock.write("numpy==2.4.3\n")
        lock.close()
        venv = os.path.join(tempfile.mkdtemp(), "env")

        def run(step, **kwargs):
            if "--warm-up" in step:
                raise subprocess.TimeoutExpired(step, kwargs["timeout"])
            return subprocess.CompletedProcess(step, 0)

        err = io.StringIO()
        with mock.patch.object(installer, "probe", return_value=facts), \
                mock.patch.object(installer.subprocess, "run", side_effect=run), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = installer.main(["--python", "/usr/bin/python3", "--nxmndr", WORKER_SRC, "--lock", lock.name,
                                   "--venv", venv])
        self.assertNotEqual(code, 0)
        self.assertIn("warm-up did not finish", err.getvalue())

if __name__ == "__main__":
    unittest.main()
