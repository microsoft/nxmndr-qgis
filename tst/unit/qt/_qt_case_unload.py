# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Plugin unload through QGIS's loader leaves none of the plugin's modules in ``sys.modules``.

wave4-chunk-8.md interface request [5]: ``qgis.utils.unloadPlugin`` forgets only the
modules its import hook recorded, so modules loaded through ``importlib`` (the lazy
``widgets`` exports, ``core`` and ``inference`` submodules) and parent packages stayed,
and a reinstall without a QGIS restart would reuse their old code. ``NxmndrPlugin.unload``
now purges them. Runs in QGIS's own Python through test_qt_cases.py, with qgis.utils'
real ``updateAvailablePlugins``/``loadPlugin``/``startPlugin``/``unloadPlugin`` on a staged
copy of ``src/`` plus ``metadata.txt`` (the layout of the plugin zip).
"""

import importlib
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from _qt_support import REPO_ROOT, SRC

from qgis.testing import start_app  # noqa: E402

APP = start_app()

import qgis.utils  # noqa: E402
from qgis.gui import QgisInterface, QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402

PKG = "nxmndr_qgis"
# Modules the plugin imports through importlib when a feature is used (not at load).
LAZY_MODULES = ("core.status", "core.adapters", "inference.orchestrator")
LAZY_WIDGET_EXPORT = "SearchResultWidget"  # widgets/__init__.py __getattr__ -> importlib


def _plugin_modules():
    return sorted(name for name in sys.modules if name == PKG or name.startswith(PKG + "."))


class UnloadPurgesModulesTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="c6-unload-")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.plugin_dir = os.path.join(self.root, PKG)
        shutil.copytree(SRC, self.plugin_dir, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(os.path.join(REPO_ROOT, "metadata.txt"), self.plugin_dir)
        main_window = QMainWindow()
        iface = mock.Mock(spec=QgisInterface)
        iface.mainWindow.return_value = main_window
        iface.mapCanvas.return_value = QgsMapCanvas(main_window)
        self._keep = (main_window, iface)
        self.exceptions = []
        patches = [
            mock.patch.object(qgis.utils, "iface", iface),
            mock.patch.object(qgis.utils, "plugin_paths", [self.root]),
            mock.patch.object(qgis.utils, "showException",
                              side_effect=lambda *args, **kwargs: self.exceptions.append(repr(args[1]))),
            mock.patch.object(sys, "path", [self.root] + sys.path),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        qgis.utils.updateAvailablePlugins()
        self.assertIn(PKG, qgis.utils.available_plugins)
        self.assertEqual(_plugin_modules(), [], "the plugin package was imported before the test")

    def start(self):
        sys.path_importer_cache.clear()
        importlib.invalidate_caches()
        self.assertTrue(qgis.utils.loadPlugin(PKG), self.exceptions)
        self.assertTrue(qgis.utils.startPlugin(PKG), self.exceptions)
        for name in LAZY_MODULES:
            importlib.import_module(f"{PKG}.{name}")
        getattr(importlib.import_module(f"{PKG}.widgets"), LAZY_WIDGET_EXPORT)
        return importlib.import_module(f"{PKG}.core.status")

    def test_unload_leaves_no_plugin_module(self):
        self.start()
        loaded = _plugin_modules()
        for name in ("", ".ui", ".core", ".core.status", ".inference", ".inference.orchestrator",
                     ".widgets", ".widgets.search_result", ".widgets.azure"):
            self.assertIn(PKG + name, loaded)
        self.assertTrue(qgis.utils.unloadPlugin(PKG), self.exceptions)
        self.assertEqual(_plugin_modules(), [])
        self.assertEqual(self.exceptions, [])

    def test_reinstall_without_restart_runs_the_new_code(self):
        old_status = self.start()
        self.assertFalse(hasattr(old_status, "REINSTALL_MARKER"))
        self.assertTrue(qgis.utils.unloadPlugin(PKG), self.exceptions)
        # The reinstalled version differs in a module that only lazy imports reach.
        with open(os.path.join(self.plugin_dir, "core", "status.py"), "a", encoding="utf-8") as fh:
            fh.write('\nREINSTALL_MARKER = "v2"\n')
        new_status = self.start()
        self.assertIsNot(new_status, old_status)
        self.assertEqual(getattr(new_status, "REINSTALL_MARKER", None), "v2")
        self.assertTrue(qgis.utils.unloadPlugin(PKG), self.exceptions)
        self.assertEqual(_plugin_modules(), [])


if __name__ == "__main__":
    unittest.main()
