# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""docs/rebuild/check_host_imports.py follows the real plugin-load path (wave2-chunk-6 [8]).

The plugin imports its UI inside ``classFactory``, so a checker that followed module-level
imports only would stop at ``src/__init__.py`` and ``src/host_deps.py`` and report 0
forbidden imports by construction. These tests run the checker (standard library only) on
this repository and on a synthetic plugin whose forbidden import sits behind classFactory.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from _contracts_support import SRC

REPO = os.path.dirname(SRC)
CHECKER = os.path.join(REPO, "docs", "rebuild", "check_host_imports.py")


def _check(repo_root):
    proc = subprocess.run([sys.executable, "-B", CHECKER, repo_root], capture_output=True, text=True, timeout=120,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    reached = int(proc.stdout.split("load path: ", 1)[1].split(" ", 1)[0])
    return proc, reached


class LoadPathCheckerTest(unittest.TestCase):
    def test_the_repository_load_path_reaches_the_ui_and_settings(self):
        proc, reached = _check(REPO)
        self.assertGreater(reached, 2, proc.stdout)
        for line in ("src/ui.py:", "src/widgets/plugin_settings_dialog.py:"):
            self.assertIn(line, proc.stdout)
        self.assertIn("0 forbidden import(s) on the load path", proc.stdout)

    def test_a_forbidden_import_behind_class_factory_is_reported(self):
        root = tempfile.mkdtemp(prefix="nxmndr-checker-")
        self.addCleanup(shutil.rmtree, root, True)
        src = os.path.join(root, "src")
        shutil.copytree(os.path.join(SRC, "contracts"), os.path.join(src, "contracts"))
        with open(os.path.join(src, "__init__.py"), "w") as fh:
            fh.write("def classFactory(iface):\n    from .ui import Plugin\n    return Plugin(iface)\n")
        with open(os.path.join(src, "ui.py"), "w") as fh:
            fh.write("import PIL\n\n\nclass Plugin:\n    def initGui(self):\n        from .panel import Panel\n")
        with open(os.path.join(src, "panel.py"), "w") as fh:
            fh.write("import cv2\n\n\ndef later():\n    import rasterio\n")
        proc, reached = _check(root)
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertIn("FORBIDDEN src/ui.py:1 PIL", proc.stdout)
        self.assertIn("FORBIDDEN src/panel.py:1 cv2", proc.stdout)  # reached through initGui
        self.assertNotIn("rasterio", proc.stdout)  # other function bodies are not the load path
        self.assertEqual(reached, 3)


if __name__ == "__main__":
    unittest.main()
