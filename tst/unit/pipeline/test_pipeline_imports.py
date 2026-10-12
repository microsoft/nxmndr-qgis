# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Pipeline modules import nothing heavy at load time (CONTRACTS.md 1.4, plan item 19).

The QGIS-free pipeline modules must import with the standard library alone (no
site-packages), and none of them may pull grpc, protobuf, nxmndr, numpy, osgeo,
rasterio, PIL or cv2 into ``sys.modules`` until a job runs.
"""

import json
import os
import subprocess
import sys
import unittest

import _pipeline_support as sup

MODULES = (
    "nxmndr_qgis.core",
    "nxmndr_qgis.core.protocol",
    "nxmndr_qgis.core.status",
    "nxmndr_qgis.core.adapters",
    "nxmndr_qgis.core.tiling",
    "nxmndr_qgis.core.decode",
    "nxmndr_qgis.inference",
    "nxmndr_qgis.inference.prompts",
    "nxmndr_qgis.inference.io",
    "nxmndr_qgis.inference.orchestrator",
    "nxmndr_qgis.inference.streaming",
    "nxmndr_qgis.inference.backends",
    "nxmndr_qgis.inference.session",
    "nxmndr_qgis.inference.session_client",
)
HEAVY = ("grpc", "google", "nxmndr", "numpy", "osgeo", "rasterio", "PIL", "cv2", "qgis", "PyQt5", "PyQt6", "torch")

PROBE = r"""
import json, sys, types
sys.path.insert(0, {src!r})
pkg = types.ModuleType("nxmndr_qgis"); pkg.__path__ = [{src!r}]; sys.modules["nxmndr_qgis"] = pkg
import importlib
for name in {modules!r}:
    importlib.import_module(name)
heavy = sorted(m for m in sys.modules if m.split(".")[0] in {heavy!r})
print(json.dumps(heavy))
"""


class ImportTest(unittest.TestCase):
    def test_pipeline_modules_import_with_the_standard_library_only(self):
        code = PROBE.format(src=sup.SRC, modules=MODULES, heavy=HEAVY)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run([sys.executable, "-S", "-B", "-c", code], capture_output=True, text=True, env=env,
                              timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertEqual(json.loads(proc.stdout.strip().splitlines()[-1]), [])

    def test_protocol_reexports_session_protocol_lazily(self):
        from nxmndr_qgis.core import protocol

        self.assertEqual(protocol.TileStatus.__args__, ("pending", "in_flight", "ok", "error", "cancelled"))
        with self.assertRaises(AttributeError):
            protocol.NotAName  # noqa: B018


if __name__ == "__main__":
    unittest.main()
