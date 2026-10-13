# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Static Qt5/Qt6 audit of plugin source files (chunk 6; recipe in docs/rebuild/QT_MIGRATION.md).

Run it with QGIS's own Python, because it resolves names against the installed Qt and
QGIS bindings::

    arch -arm64 /Applications/QGIS.app/Contents/MacOS/python -B tst/unit/qt/_qt_audit.py src/ui.py ...

It reports, per file and line:

- ``direct-binding``: an import of ``PyQt5`` or ``PyQt6`` (use ``qgis.PyQt``);
- ``exec_``: a call of ``exec_`` (use ``exec``, available in PyQt5 5.15 and PyQt6);
- ``unscoped-enum``: ``Class.MEMBER`` where ``Class`` is imported from ``qgis.PyQt``,
  ``qgis.core`` or ``qgis.gui`` and ``MEMBER`` is an enum value written without its enum
  type (PyQt6 needs ``Class.EnumType.MEMBER``): either ``Class.MEMBER`` resolves to an enum
  value (PyQt5, and QGIS's own compatibility aliases), or it does not exist but one of
  ``Class``'s nested enum types has ``MEMBER`` (PyQt6 has no unscoped name);
- ``unknown-attribute``: ``Class.NAME`` or ``Class.EnumType.MEMBER`` that does not exist in
  this host at all, in neither form;
- ``qvariant-type``: ``QVariant.<Type>`` (field types are ``QMetaType.Type`` in Qt6).

Mouse-event positions (``event.pos()``) and QAction's module cannot be decided
statically in every case; the recipe covers them. Exit status 1 when anything is found.

The labels do not depend on the binding (ci-linux-smoke.md interface request [3]): the
same source gives the same findings under PyQt5 (QGIS 3) and PyQt6 (QGIS 4). For the
examples in ``_qt_case_audit.AuditToolTest``: ``Qt.AlignTop`` and ``QDialog.Accepted`` are
``unscoped-enum`` (PyQt5 resolves them; in PyQt6 only ``Qt.AlignmentFlag.AlignTop`` and
``QDialog.DialogCode.Accepted`` exist); ``QgsWkbTypes.LineGeometry`` is ``unscoped-enum``
(an alias of ``Qgis.GeometryType.Line`` in both); ``Qt.NoSuchThing`` and
``Qt.AlignmentFlag.AlignTopp`` are ``unknown-attribute``; the scoped forms give nothing.
"""

from __future__ import annotations

import ast
import enum
import importlib
import json
import sys

QT_MODULE_PREFIXES = ("qgis.PyQt", "qgis.core", "qgis.gui")


def _imported_classes(tree):
    """Local name -> (module, attribute) for ``from qgis.PyQt.X / qgis.core / qgis.gui import ...``."""

    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(QT_MODULE_PREFIXES):
            for alias in node.names:
                names[alias.asname or alias.name] = (node.module, alias.name)
    return names


def _is_enum_value(value) -> bool:
    if isinstance(value, type) or callable(value):
        return False
    if isinstance(value, enum.Enum):
        return True
    # sip enums of PyQt5/QGIS 3: int subclasses whose type is not int itself.
    return isinstance(value, int) and type(value) is not int and type(value) is not bool


def _scoped_enum_group(owner, member: str):
    """Name of the nested enum type of ``owner`` that has ``member``, or None."""

    for group_name in dir(owner):
        if group_name.startswith("_"):
            continue
        try:
            group = getattr(owner, group_name)
        except Exception:  # noqa: BLE001 - an attribute that cannot be read is not an enum type
            continue
        if isinstance(group, type) and _is_enum_value(getattr(group, member, None)):
            return group_name
    return None


def audit_source(source: str, path: str = "<source>"):
    tree = ast.parse(source, filename=path)
    findings = []
    classes = _imported_classes(tree)
    resolved = {}
    for local, (module, attr) in classes.items():
        try:
            resolved[local] = getattr(importlib.import_module(module), attr)
        except Exception:  # noqa: BLE001 - a missing name is itself a finding below
            resolved[local] = None

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for mod in mods:
                if mod.split(".")[0] in ("PyQt5", "PyQt6"):
                    findings.append((node.lineno, "direct-binding", mod))
        elif isinstance(node, ast.Attribute):
            if node.attr == "exec_":
                findings.append((node.lineno, "exec_", "exec_()"))
                continue
            inner = node.value
            if isinstance(inner, ast.Attribute) and isinstance(inner.value, ast.Name) and inner.value.id in resolved:
                # Class.EnumType.MEMBER: the scoped member must exist too.
                owner = resolved[inner.value.id]
                group = getattr(owner, inner.attr, None) if isinstance(owner, type) else None
                if isinstance(group, type) and not hasattr(group, node.attr):
                    findings.append((node.lineno, "unknown-attribute", f"{inner.value.id}.{inner.attr}.{node.attr}"))
                continue
            if not isinstance(node.value, ast.Name) or node.value.id not in resolved:
                continue
            owner_name = node.value.id
            owner = resolved[owner_name]
            label = f"{owner_name}.{node.attr}"
            if owner_name == "QVariant":
                findings.append((node.lineno, "qvariant-type", label))
                continue
            if owner is None or not isinstance(owner, type):
                continue
            if not hasattr(owner, node.attr):
                kind = "unscoped-enum" if _scoped_enum_group(owner, node.attr) else "unknown-attribute"
                findings.append((node.lineno, kind, label))
            elif _is_enum_value(getattr(owner, node.attr)):
                findings.append((node.lineno, "unscoped-enum", label))
    return sorted(set(findings))


def audit_file(path: str):
    with open(path, encoding="utf-8") as fh:
        return audit_source(fh.read(), path)


def main(argv=None) -> int:
    paths = list(argv if argv is not None else sys.argv[1:])
    report = {path: [list(f) for f in audit_file(path)] for path in paths}
    print(json.dumps(report, indent=1))
    return 1 if any(report.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
