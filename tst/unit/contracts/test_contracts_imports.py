# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The contracts package must need nothing beyond the standard library."""

import ast
import os
import subprocess
import sys
import unittest

from _contracts_support import SRC

CONTRACTS_DIR = os.path.join(SRC, "contracts")
NOT_ALLOWED = {"numpy", "qgis", "PyQt5", "PyQt6", "sip", "osgeo", "nxmndr", "grpc", "google", "rasterio", "PIL"}


def _contract_sources():
    for root, _dirs, files in os.walk(CONTRACTS_DIR):
        for name in files:
            if name.endswith(".py"):
                yield os.path.join(root, name)


class ImportIsolationTest(unittest.TestCase):
    def test_every_import_is_stdlib_or_relative(self):
        stdlib = set(sys.stdlib_module_names) | {"__future__"}
        offenders = []
        for path in _contract_sources():
            with open(path, "r", encoding="utf-8") as handle:
                tree = ast.parse(handle.read(), path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    if name.split(".")[0] not in stdlib:
                        offenders.append(f"{os.path.relpath(path, SRC)}: {name}")
        self.assertEqual(offenders, [])

    def test_imports_without_site_packages(self):
        # -S: no site-packages at all, so only the standard library is reachable.
        code = (
            "import sys; sys.path.insert(0, %r); "
            "import contracts, contracts.host, contracts.fixtures; "
            "print(','.join(sorted({m.split('.')[0] for m in sys.modules})))" % SRC
        )
        proc = subprocess.run(
            [sys.executable, "-S", "-B", "-c", code], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        loaded = set(proc.stdout.strip().split(","))
        self.assertEqual(sorted(loaded & NOT_ALLOWED), [])


if __name__ == "__main__":
    unittest.main()
