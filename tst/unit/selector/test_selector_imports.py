# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Chunk-4 modules import without ML packages (plan chunk 4 Done; bug 5).

Static: ``docs/rebuild/check_host_imports.py`` reports no forbidden import in a chunk-4
file. Runtime: a fresh interpreter imports the modules and ``sys.modules`` is inspected.
The Qt-free modules run in any Python; in the dev venv, where torchvision is
installed, that shows they do not import it. All chunk-4 modules run under QGIS's
Python, which has no torch or torchvision at all.
"""

import json
import os
import subprocess
import sys
import unittest

import _selector_support as support

QT_SKIP_REASON = support.qt_skip_reason()
HERE = os.path.dirname(os.path.abspath(__file__))
CHECKER = os.path.join(support.REPO_ROOT, "docs", "rebuild", "check_host_imports.py")

# Non-chunk-4 modules that chunk-4 modules import. Their imports are attributed to
# their owners (core/ reaches nxmndr.session_protocol and rasterio through
# qgis_logging: chunk 3 and 6), so the runtime check measures what chunk 4 adds.
SHARED_DEPENDENCIES = (
    "nxmndr_qgis.contracts",
    "nxmndr_qgis.style",
    "nxmndr_qgis.qgis_logging",
    "nxmndr_qgis.plugin_settings",
    "nxmndr_qgis.provider_registry",
    "nxmndr_qgis.widgets.azure.azure_login_dialog",
)

_PROBE = r"""
import importlib, json, sys
sys.path.insert(0, {here!r})
import _selector_support as support
from nxmndr_qgis.contracts import host
forbidden = tuple(host.LOAD_PATH_FORBIDDEN) + tuple(host.HOST_FORBIDDEN)
if support.IN_QGIS_PYTHON:
    from qgis.PyQt.QtCore import PYQT_VERSION_STR
    forbidden = host.runtime_load_forbidden(host.qt_binding_for(PYQT_VERSION_STR))
for name in {shared!r}:
    importlib.import_module(name)
before = set(host.forbidden_loaded(sys.modules, forbidden))
for name in {modules!r}:
    support.import_module(name, standalone={standalone!r})
after = host.forbidden_loaded(sys.modules, forbidden)
print(json.dumps({{
    "added_forbidden": sorted(set(after) - before),
    "never_in_host": host.forbidden_loaded(sys.modules, host.HOST_FORBIDDEN),
    "ml_top_level": sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "torchvision", "ultralytics", "huggingface_hub", "onnxruntime", "transformers")),
    "nxmndr": sorted(m for m in sys.modules if m == "nxmndr" or m.startswith("nxmndr.")),
}}))
"""


def _probe(shared, modules, standalone=False):
    code = _PROBE.format(here=HERE, shared=tuple(shared), modules=tuple(modules), standalone=standalone)
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=180,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if proc.returncode != 0:
        raise AssertionError(f"import probe failed ({proc.returncode}):\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class StaticImportTest(unittest.TestCase):
    def test_checker_reports_nothing_forbidden_in_chunk4_files(self):
        proc = subprocess.run([sys.executable, "-B", CHECKER, support.REPO_ROOT], capture_output=True, text=True,
                              timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertIn("never-in-host imports anywhere under src/", proc.stdout, proc.stderr)
        owned = support.chunk4_files()
        offending = [line for line in proc.stdout.splitlines()
                     if line.startswith("FORBIDDEN") and line.split()[1].split(":")[0] in owned]
        self.assertEqual(offending, [])


class RuntimeImportTest(unittest.TestCase):
    def test_qt_free_modules_load_no_forbidden_module(self):
        result = _probe((), support.PURE_MODULES, standalone=True)
        self.assertEqual(result["added_forbidden"], [])
        self.assertEqual(result["never_in_host"], [])
        self.assertEqual(result["ml_top_level"], [])
        self.assertEqual(result["nxmndr"], [])  # the wire client stays lazy

    @unittest.skipIf(QT_SKIP_REASON, QT_SKIP_REASON)
    def test_every_chunk4_module_imports_in_qgis_without_ml_packages(self):
        result = _probe(SHARED_DEPENDENCIES, support.CHUNK4_MODULES)
        self.assertEqual(result["added_forbidden"], [])
        self.assertEqual(result["never_in_host"], [])
        self.assertEqual(result["ml_top_level"], [])
        # No wire client, no models: at most nxmndr.session_protocol (and its package). core/
        # imports it lazily now, so nothing at all is the expected case.
        self.assertLessEqual(set(result["nxmndr"]), {"nxmndr", "nxmndr.session_protocol"}, result["nxmndr"])

    def test_module_lists_cover_every_chunk4_file(self):
        def to_file(module):
            rel = module.split(".", 1)[1].replace(".", "/")
            path = os.path.join("src", rel)
            return f"{path}/__init__.py" if os.path.isdir(os.path.join(support.REPO_ROOT, path)) else f"{path}.py"

        self.assertEqual({to_file(m) for m in support.CHUNK4_MODULES}, support.chunk4_files())


if __name__ == "__main__":
    unittest.main()
