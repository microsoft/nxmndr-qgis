# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Qt5/Qt6 static audit of every file chunk 6 owns (plan chunk 6 Done: no direct PyQt import).

Runs in QGIS's own Python (test_qt_cases.py), because the audit resolves names against
the installed bindings. The owned-file list is read from docs/rebuild/OWNERSHIP.md, so
a new chunk-6 file is audited as soon as its row exists.
"""

import os
import re
import unittest

from _qt_audit import audit_file, audit_source
from _qt_support import REPO_ROOT

OWNERSHIP = os.path.join(REPO_ROOT, "docs", "rebuild", "OWNERSHIP.md")
ROW = re.compile(r"^\|\s*`(?P<path>src/[^`]+\.py)`\s*\|\s*(?P<owner>[^|\s]+)\s*\|")


def owned_files(owner="6"):
    paths = []
    with open(OWNERSHIP, encoding="utf-8") as fh:
        for line in fh:
            match = ROW.match(line.strip())
            if match and match.group("owner") == owner:
                paths.append(match.group("path"))
    return paths


class OwnedFilesAuditTest(unittest.TestCase):
    def test_owned_files_are_listed(self):
        files = owned_files()
        self.assertIn("src/ui.py", files)
        self.assertIn("src/widgets/tiling.py", files)
        self.assertGreaterEqual(len(files), 14)  # 18 until rebuild/ui-readiness deleted 4 (UI_SURFACE.md)

    def test_owned_files_have_no_qt5_only_constructs(self):
        report = {}
        for path in owned_files():
            findings = audit_file(os.path.join(REPO_ROOT, path))
            if findings:
                report[path] = findings
        self.assertEqual(report, {})


class AuditToolTest(unittest.TestCase):
    """The audit is not vacuous: it finds each construct it claims to find."""

    SOURCE = (
        "from PyQt5.QtCore import QTimer\n"
        "from qgis.PyQt.QtCore import Qt, QVariant\n"
        "from qgis.PyQt.QtWidgets import QDialog\n"
        "from qgis.core import QgsWkbTypes, Qgis\n"
        "a = Qt.AlignTop\n"
        "b = Qt.AlignmentFlag.AlignTop\n"
        "c = QDialog.Accepted\n"
        "d = QDialog.DialogCode.Accepted\n"
        "e = QgsWkbTypes.LineGeometry\n"
        "f = Qgis.GeometryType.Line\n"
        "g = QVariant.Int\n"
        "h = dialog.exec_()\n"
        "i = dialog.exec()\n"
        "j = Qt.NoSuchThing\n"
        "k = Qgis.QGIS_VERSION\n"
        "m = Qt.AlignmentFlag.AlignTopp\n"
    )

    def test_finds_each_construct(self):
        found = audit_source(self.SOURCE)
        self.assertEqual(
            found,
            [
                (1, "direct-binding", "PyQt5.QtCore"),
                (5, "unscoped-enum", "Qt.AlignTop"),
                (7, "unscoped-enum", "QDialog.Accepted"),
                (9, "unscoped-enum", "QgsWkbTypes.LineGeometry"),
                (11, "qvariant-type", "QVariant.Int"),
                (12, "exec_", "exec_()"),
                (14, "unknown-attribute", "Qt.NoSuchThing"),
                (16, "unknown-attribute", "Qt.AlignmentFlag.AlignTopp"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
