# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Import boundaries: the plugin-side runtime is load-path safe; the worker never imports Qt/QGIS."""

import ast
import os
import subprocess
import sys
import unittest

from _runtime_support import REPO_ROOT, SRC, WORKER_SRC

RUNTIME_DIR = os.path.join(SRC, "runtime")
STDLIB = set(sys.stdlib_module_names) | {"__future__"}


def _module_level_and_all_imports(path):
    """(module-level absolute imports, all absolute imports) as top-level names."""

    with open(path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), path)

    def names(node):
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom) and not node.level:
            return [node.module or ""]
        return []

    top = [n for node in tree.body for n in names(node)]
    every = [n for node in ast.walk(tree) for n in names(node)]
    return top, every


def _sources(root):
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in files:
            if name.endswith(".py"):
                yield os.path.join(base, name)


class ImportBoundaryTest(unittest.TestCase):
    def test_runtime_is_stdlib_plus_contracts(self):
        offenders = []
        for path in _sources(RUNTIME_DIR):
            _top, every = _module_level_and_all_imports(path)
            allowed = STDLIB | ({"qgis"} if os.path.basename(path) == "qt.py" else set())
            offenders += [f"{os.path.relpath(path, SRC)}: {n}" for n in every if n.split(".")[0] not in allowed]
        self.assertEqual(offenders, [])

    def test_qt_binding_uses_only_qgis_pyqt(self):
        _top, every = _module_level_and_all_imports(os.path.join(RUNTIME_DIR, "qt.py"))
        qt = [n for n in every if n.startswith("qgis")]
        self.assertTrue(qt)
        self.assertTrue(all(n.startswith("qgis.PyQt") for n in qt), qt)

    def test_host_deps_is_stdlib_only(self):
        _top, every = _module_level_and_all_imports(os.path.join(SRC, "host_deps.py"))
        self.assertEqual([n for n in every if n.split(".")[0] not in STDLIB], [])

    def test_worker_never_imports_qt_or_qgis_and_loads_ml_lazily(self):
        banned = {"qgis", "PyQt5", "PyQt6", "sip"}
        lazy_only = {"nxmndr", "grpc", "numpy", "torch"}
        offenders = []
        for path in _sources(WORKER_SRC):
            top, every = _module_level_and_all_imports(path)
            rel = os.path.relpath(path, REPO_ROOT)
            offenders += [f"{rel}: {n}" for n in every if n.split(".")[0] in banned]
            if os.path.basename(path) not in ("freeze_lock.py",):  # runs only inside a worker env
                offenders += [f"{rel}: module-level {n}" for n in top if n.split(".")[0] in lazy_only]
        self.assertEqual(offenders, [])

    def test_runtime_imports_without_site_packages(self):
        # -S: no site-packages, so only the standard library is reachable.
        code = (
            "import sys, types; sys.path.insert(0, %r); pkg = types.ModuleType('nxmndr_qgis'); "
            "pkg.__path__ = [%r]; sys.modules['nxmndr_qgis'] = pkg; "
            "import nxmndr_qgis.runtime, host_deps; "
            "print(','.join(sorted({m.split('.')[0] for m in sys.modules})))" % (SRC, SRC)
        )
        proc = subprocess.run([sys.executable, "-S", "-B", "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        loaded = set(proc.stdout.strip().split(","))
        banned = {"numpy", "qgis", "PyQt5", "PyQt6", "sip", "osgeo", "nxmndr", "grpc", "google", "PIL"}
        self.assertEqual(sorted(loaded & banned), [])


if __name__ == "__main__":
    unittest.main()
