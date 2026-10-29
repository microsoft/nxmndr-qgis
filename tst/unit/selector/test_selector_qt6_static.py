# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Static Qt6 audit of the selector files (the ``src/`` files OWNERSHIP.md assigns to the selector area).

PyQt6 (QGIS 4) has no unscoped enum members (``Qt.AlignLeft``) and no ``exec_()``.
The scoped forms (``Qt.AlignmentFlag.AlignLeft``, ``exec()``) also work in PyQt5
5.15, so the files use them in both generations. The selector widget tests run under
QGIS's Python on macOS (PyQt5) only; on QGIS 4 the selector runs inside QGIS in the
model_browser scenario (``tst/integration/required``), and this audit checks the Qt6 forms
statically.
"""

import ast
import os
import unittest

import _selector_support as support

# Qt classes whose enum members the selector widgets use.
QT_ENUM_OWNERS = {
    "Qt", "QSizePolicy", "QComboBox", "QMessageBox", "QScrollArea", "QFrame", "QEvent", "QPainter",
    "QDialog", "QDialogButtonBox", "QAbstractItemView", "QHeaderView", "QLineEdit", "QProgressBar",
}


def _violations(path):
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), path)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "exec_":
            found.append(f"{node.lineno}: exec_()")
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in QT_ENUM_OWNERS and node.attr[:1].isupper()):
            parent = parents.get(node)
            scoped = isinstance(parent, ast.Attribute) and parent.value is node
            if not scoped:
                found.append(f"{node.lineno}: {node.value.id}.{node.attr}")
    return found


class Qt6StaticTest(unittest.TestCase):
    def test_no_unscoped_enums_or_exec_underscore(self):
        report = {}
        for rel in sorted(support.selector_files()):
            found = _violations(os.path.join(support.REPO_ROOT, rel))
            if found:
                report[rel] = found
        self.assertEqual(report, {})


if __name__ == "__main__":
    unittest.main()
