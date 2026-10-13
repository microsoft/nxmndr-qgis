# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Runtime setup replaces the old Settings > Library pip install into QGIS (plan chunk 8).

- Nothing under src/ runs pip, so nothing installs into QGIS's Python.
- install_worker_env.py plans against the installed plugin's own contracts when it
  runs from an unpacked plugin zip (dry run: offline, changes nothing).
- The worker service refuses an nxmndr without create_server/stop_server: the
  pre-create_server fallback is gone.
- Under QGIS's Python: Settings has a Runtime worker setup and no Library tab; a setup run
  (stand-in installer) fills Worker Python, and OK saves it and the nxmndr source.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import types
import zipfile
from unittest import mock

import pytest

from _harness_plugin import missing_prerequisite
from _release_support import REPO, run_script

PIP_INTO_PYTHON = re.compile(r"""["']-m["']\s*,\s*["']pip["']|["']pip["']\s*,\s*["']install["']|pip install -e""")


def _qt_support():
    """chunk 6's QGIS-Python locator (tst/unit/qt/_qt_support.py, standard library only), loaded by path:
    the macOS bundle's Python, or on Linux the image's python3 with QGIS's bindings path."""

    path = os.path.join(REPO, "tst", "unit", "qt", "_qt_support.py")
    spec = importlib.util.spec_from_file_location("_release_qt_support", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_plugin_code_runs_pip():
    hits = []
    for base, dirs, files in os.walk(os.path.join(REPO, "src")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in files:
            if name.endswith(".py"):
                with open(os.path.join(base, name), encoding="utf-8") as fh:
                    hits += [f"{name}:{n}" for n, line in enumerate(fh, 1) if PIP_INTO_PYTHON.search(line)]
    assert hits == []


def test_installer_plans_against_the_installed_plugin(tmp_path):
    if sys.implementation.name != "cpython":
        pytest.skip("the installer needs a CPython base; this is not one")
    built = run_script("build_plugin_zip.py", "--out", str(tmp_path / "dist"))
    assert built.returncode == 0, built.stderr
    with zipfile.ZipFile(built.stdout.strip().splitlines()[-1]) as zf:
        zf.extractall(tmp_path / "plugins")
    plugin = tmp_path / "plugins" / "nxmndr_qgis"
    venv = tmp_path / "env"
    result = subprocess.run([sys.executable, "-B", str(plugin / "worker" / "install_worker_env.py"),
                             "--python", sys.executable, "--nxmndr", str(tmp_path), "--venv", str(venv), "--dry-run"],
                            capture_output=True, text=True, timeout=120)
    if result.returncode == 2 and "no lock for this platform" in result.stderr:
        pytest.skip(result.stderr.strip())  # the lanes' locks: macos-arm64-cp312, linux-x86_64-cp312/cp313
    assert result.returncode == 0, result.stderr
    (lock,) = [line.split(": ", 1)[1] for line in result.stdout.splitlines() if line.startswith("lock        : ")]
    assert os.path.dirname(lock) == str(plugin / "worker" / "locks")  # the zip's own lock for this interpreter
    steps = [line for line in result.stdout.splitlines() if line.startswith("$ ")]
    assert steps[1].endswith(f"-r {lock}")
    assert steps[-1].endswith(f"--contracts-dir {plugin / 'contracts'}")
    assert not venv.exists()


def test_worker_refuses_a_backend_without_create_server():
    worker = os.path.join(REPO, "worker")
    sys.path.insert(0, worker)
    try:
        from nxmndr_worker.service import NxmndrService, ServiceStartError
    finally:
        sys.path.remove(worker)
    old_server = types.ModuleType("nxmndr.server.server")
    old_server.InferenceService = object  # what the pre-rebuild backend offers
    inference = types.ModuleType("nxmndr.inference")
    inference.inference_pb2 = types.ModuleType("nxmndr.inference.inference_pb2")
    inference.inference_pb2_grpc = types.ModuleType("nxmndr.inference.inference_pb2_grpc")
    server_pkg = types.ModuleType("nxmndr.server")
    server_pkg.server = old_server
    root = types.ModuleType("nxmndr")
    root.inference, root.server = inference, server_pkg
    modules = {"grpc": types.ModuleType("grpc"), "nxmndr": root, "nxmndr.inference": inference,
               "nxmndr.inference.inference_pb2": inference.inference_pb2,
               "nxmndr.inference.inference_pb2_grpc": inference.inference_pb2_grpc,
               "nxmndr.server": server_pkg, "nxmndr.server.server": old_server}
    with mock.patch.dict(sys.modules, modules):
        with pytest.raises(ServiceStartError, match="predates the rebuilt backend"):
            NxmndrService().start()


def test_settings_runtime_setup_in_qgis(request, tmp_path):
    qt = _qt_support()
    python = qt.qgis_python()
    if not python:
        missing_prerequisite(request.config, f"needs QGIS's Python ({qt.MACOS_QGIS_PYTHON} on macOS, a python3 "
                             "that imports qgis on Linux)")
    if sys.version_info[:2] != (3, 12):
        pytest.skip("the stand-in installer runs under this interpreter as the base Python")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "QT_"))}
    env.update(QT_QPA_PLATFORM="offscreen", QT_ENABLE_HIGHDPI_SCALING="0", PYTHONDONTWRITEBYTECODE="1",
               HOME=str(tmp_path))
    if qt.qgis_bindings_path():  # Linux: where the QGIS 4 Debian packages put the qgis package
        env["PYTHONPATH"] = os.pathsep.join(qt.qgis_bindings_path())
    case = os.path.join(os.path.dirname(__file__), "_release_dialog_case.py")
    result = subprocess.run(qt.qgis_python_command(python, case, str(tmp_path), sys.executable),
                            capture_output=True, text=True, timeout=180, env=env, cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["installer_in_checkout"] == os.path.join(REPO, "worker", "install_worker_env.py")
    assert out["installer_in_zip_layout"].endswith(os.path.join("plugins", "nxmndr_qgis", "worker",
                                                                "install_worker_env.py"))
    assert out["installer_absent"] == ""
    assert out["command"] == ["/b/python3.12", "-E", "-s", "-B", "/i/install_worker_env.py",
                              "--python", "/b/python3.12", "--nxmndr", "/s/nxmndr"]
    assert "Library" not in out["tabs"] and "Runtime" in out["tabs"]
    assert out["button_enabled"] is True
    assert out["worker_python"] == "/fake/worker-env/bin/python"
    assert "created" in out["status"]
    assert "creating the environment" in out["log"]
    assert out["installer_run"]["argv"][1:] == ["--python", sys.executable, "--nxmndr", str(tmp_path)]
    assert out["installer_run"]["pythonpath"] is None and out["installer_run"]["pythonhome"] is None
    assert out["saved_nxmndr_source"] == str(tmp_path)
    assert out["saved_worker_python"] == "/fake/worker-env/bin/python"
