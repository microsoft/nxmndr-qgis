# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run the selector tests under QGIS's own Python.

pytest runs in the dev venv, which has no ``qgis.PyQt``, so the widget and import
tests in ``tst/unit/selector`` skip there. This test runs that directory with QGIS's
Python in an offscreen QApplication, with ``NXMNDR_SELECTOR_REQUIRE_QT=1`` so nothing
Qt-related may skip. The widgets need ``nxmndr.session_protocol`` (``core/`` imports it
at load), so the nxmndr-wire wheel is built from ``--backend-root`` and installed with
QGIS's pip into a temporary host-deps directory (``--target``, ``--no-deps``,
``--only-binary=:all:``; CONTRACTS.md 1.3 and 1.5). Nothing is written into QGIS.app or
the shared host-deps directory. macOS only: on Linux the selector runs inside QGIS in the
model_browser scenario (``tst/integration/required``).
"""

import os
import platform
import re
import subprocess
import sys

import pytest

import _harness_hygiene as hygiene
from _harness_plugin import missing_prerequisite

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MACOS_QGIS_PYTHON = "/Applications/QGIS.app/Contents/MacOS/python"
# No test may skip under QGIS's Python (the torchvision list and its torchvision-only check
# were removed).
EXPECTED_SKIPS = set()


def _arch_prefix():
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return ["arch", "-arm64"]  # QGIS's binaries are universal; a shell may pick x86_64
    return []


def _run(cmd, env, timeout, cwd=None):
    proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        pytest.fail(f"{' '.join(cmd[:6])} ... exited {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}",
                    pytrace=False)
    return proc


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS lane only: locates QGIS's Python in the macOS bundle; "
                    "on Linux lanes the real selector runs inside QGIS in the model_browser scenario "
                    "(tst/integration/required)")
def test_selector_suite_under_qgis_python(request, tmp_path):
    config = request.config
    if not os.access(MACOS_QGIS_PYTHON, os.X_OK):
        missing_prerequisite(config, f"QGIS's Python not found at {MACOS_QGIS_PYTHON} (macOS lane only)")
    backend = config.getoption("--backend-root")
    builder = os.path.join(os.path.abspath(backend), "wire", "build_wire_dist.py") if backend else ""
    if not builder or not os.path.isfile(builder):
        missing_prerequisite(config, "pass --backend-root <nxmndr repo>/nxmndr (needs wire/build_wire_dist.py)")

    env = hygiene.subprocess_env()
    wheel_dir, host_deps = tmp_path / "wire", tmp_path / "host-deps"
    _run([sys.executable, "-B", builder, "--out", str(wheel_dir)], env, 300)
    wheels = sorted(wheel_dir.glob("nxmndr_wire-*.whl"))
    assert len(wheels) == 1, wheels
    _run(_arch_prefix() + [MACOS_QGIS_PYTHON, "-B", "-m", "pip", "install", "--no-index", "--no-cache-dir",
                           "--disable-pip-version-check", "--target", str(host_deps), "--no-deps",
                           "--only-binary=:all:", str(wheels[0])], env, 300)

    run_env = hygiene.subprocess_env({
        "QT_QPA_PLATFORM": "offscreen",
        "QT_ENABLE_HIGHDPI_SCALING": "0",
        "NXMNDR_HOST_DEPS_DIR": str(host_deps),
        "NXMNDR_SELECTOR_REQUIRE_QT": "1",
    })
    proc = _run(_arch_prefix() + [MACOS_QGIS_PYTHON, "-B", "-m", "unittest", "discover", "-v",
                                  "-s", os.path.join("tst", "unit", "selector"), "-p", "test_selector_*.py"],
                run_env, 600, cwd=REPO_ROOT)
    report = proc.stderr
    ran = re.search(r"^Ran (\d+) tests?", report, re.M)
    assert ran and int(ran.group(1)) > 0, report[-3000:]
    skipped = set(re.findall(r"^(test_\w+) \(.*\) \.\.\. skipped", report, re.M))
    assert skipped == EXPECTED_SKIPS, report[-3000:]
    assert re.search(r"^OK\b", report, re.M), report[-3000:]
