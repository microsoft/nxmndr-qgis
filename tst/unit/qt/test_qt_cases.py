# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run the plugin's Qt/QGIS unittest modules (``_qt_case_*.py``) in QGIS's own Python.

The dev venv that runs pytest has no qgis, so each module runs in a child QGIS Python
(offscreen, ``QgsApplication`` from ``qgis.testing.start_app``) and counts as one pytest
test here. The child's verbose unittest output is attached on failure.
"""

import glob
import os
import sys

import pytest

from _harness_plugin import missing_prerequisite
from _qt_support import HERE, describe, qgis_python, run_qgis_python

MODULES = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(HERE, "_qt_case_*.py")))


@pytest.fixture
def python(request):
    path = qgis_python()
    if not path:
        missing_prerequisite(request.config, "QGIS's Python not found (macOS bundle or a python3 that imports qgis)")
    return path


@pytest.mark.parametrize("module", MODULES)
def test_qt_case_module(python, module, tmp_path, record_property):
    env = {
        # A CPython that starts under -E -s (the stub worker in _qt_case_ui); QGIS's cannot.
        "NXMNDR_TEST_STUB_PYTHON": sys.executable,
        "NXMNDR_TEST_ARTIFACT_DIR": str(tmp_path),
    }
    proc, result = run_qgis_python(python, [os.path.join(HERE, "_qt_run_cases.py"), module], env=env, timeout=900)
    assert result is not None, describe(proc)
    record_property("qgis_python_tests_ran", result["ran"])
    assert result["ok"] and proc.returncode == 0, (
        f"{module}: failures={result['failures']} errors={result['errors']}\n{describe(proc)}"
    )
    assert result["ran"] > 0 and not result["skipped"], result
