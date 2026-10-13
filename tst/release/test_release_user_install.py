# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Opt-in: the release user-install simulation (tst/release/_release_install_sim.py).

It builds the plugin zip, installs it into an isolated QGIS profile, installs the host
packages and a worker environment from PyPI into a scratch directory and drives two
headless QGIS starts, so it needs network access, QGIS.app and several minutes. Run it
with NXMNDR_RELEASE_SIM=1 and --backend-root <matched backend checkout>/nxmndr.
Optional: NXMNDR_RELEASE_BASE_PYTHON (CPython 3.12 for the worker environment),
NXMNDR_RELEASE_EXPORT_PYTHON (a Python with torch and onnx; default: this one).
"""

import json
import os
import subprocess
import sys

import pytest

from _harness_plugin import missing_prerequisite

SIM = os.path.join(os.path.dirname(__file__), "_release_install_sim.py")
QGIS_BIN = "/Applications/QGIS.app/Contents/MacOS/QGIS"


@pytest.mark.skipif(os.environ.get("NXMNDR_RELEASE_SIM") != "1",
                    reason="opt-in: set NXMNDR_RELEASE_SIM=1 (network, QGIS.app, several minutes)")
def test_user_install_simulation(request, tmp_path):
    backend = request.config.getoption("--backend-root")
    if not backend:
        missing_prerequisite(request.config, "needs --backend-root (the matched backend checkout's nxmndr directory)")
    if sys.platform != "darwin" or not os.path.exists(QGIS_BIN):
        missing_prerequisite(request.config, f"the simulation drives {QGIS_BIN} (macOS)")
    scratch = tmp_path / "sim"
    cmd = [sys.executable, "-B", SIM, "--scratch", str(scratch), "--backend", backend]
    for flag, var in (("--base-python", "NXMNDR_RELEASE_BASE_PYTHON"), ("--export-python", "NXMNDR_RELEASE_EXPORT_PYTHON")):
        if os.environ.get(var):
            cmd += [flag, os.environ[var]]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    summary_path = scratch / "summary.json"
    assert summary_path.exists(), run.stdout[-3000:] + run.stderr[-3000:]
    summary = json.loads(summary_path.read_text())
    assert summary["ok"], json.dumps(summary["checks"], indent=1)
