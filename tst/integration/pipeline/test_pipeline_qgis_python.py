# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The pipeline unit tests under QGIS's own Python (host NumPy 1.x, GDAL, rasterio).

The dev venv has no osgeo, so ``tst/unit/pipeline/test_pipeline_gdal.py`` skips
there. This test runs the whole ``tst/unit/pipeline`` directory with QGIS's
interpreter (no pytest in QGIS: unittest discovery) and requires that nothing was
skipped: the native-grid fidelity tests, the rasterio comparison and the bounded
memory test all run against the host stack.
"""

import os
import re
import subprocess
import sys

import pytest

import _harness_hygiene as hygiene
import _harness_qgis
from _harness_plugin import missing_prerequisite

# macOS lane only. The run must be skip-free, and its rasterio comparison needs a host rasterio:
# the QGIS macOS bundle ships rasterio 1.5.0, the qgis/qgis Linux images ship none (ci-linux-smoke
# facts [2], [7]; interface [6]). There the pipeline tests run inside QGIS (test_pipeline_qgis_app).
pytestmark = [
    pytest.mark.qgis,
    pytest.mark.skipif(sys.platform != "darwin", reason="macOS lane only: needs the bundle's standalone Python "
                       "and its rasterio; the qgis/qgis Linux images ship no rasterio, so the skip-free "
                       "unittest run cannot pass there"),
]

UNIT_DIR = os.path.join(_harness_qgis.TST, "unit", "pipeline")


def _qgis_python(config, qgis_bin):
    if sys.platform == "darwin":
        path = os.path.join(os.path.dirname(qgis_bin), "python")
        resources = os.path.join(os.path.dirname(os.path.dirname(qgis_bin)), "Resources", "qgis")
        data = {name: os.path.join(resources, sub) for name, sub in (("PROJ_DATA", "proj"), ("GDAL_DATA", "gdal"))}
        return ["arch", "-arm64", path] if os.uname().machine == "arm64" else [path], data
    missing_prerequisite(config, "QGIS's standalone Python is located on macOS only in this test")


def test_pipeline_unit_tests_pass_under_qgis_python(request, qgis_bin):
    argv, data = _qgis_python(request.config, qgis_bin)
    env = hygiene.subprocess_env({k: v for k, v in data.items() if os.path.isdir(v)})
    proc = subprocess.run(argv + ["-B", "-m", "unittest", "discover", "-s", UNIT_DIR, "-p", "test_pipeline_*.py"],
                          capture_output=True, text=True, env=env, cwd=UNIT_DIR, timeout=900)
    tail = proc.stderr[-4000:]
    assert proc.returncode == 0, tail
    ran = re.search(r"Ran (\d+) tests?", proc.stderr)
    assert ran and int(ran.group(1)) >= 60, tail
    assert re.search(r"^OK$", proc.stderr, re.MULTILINE), f"expected a plain OK (no skips): {tail}"
    sys.stderr.write("\n" + "\n".join(line for line in proc.stderr.splitlines() if line.startswith("[bounded memory]")) + "\n")
