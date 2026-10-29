# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Qt5/Qt6 helpers for the plugin's widgets.

Only what cannot be written once for both generations through ``qgis.PyQt``. Scoped
enums (``Qt.AlignmentFlag.AlignTop``), ``exec()`` and ``from qgis.PyQt.QtGui import
QAction`` work unchanged on PyQt5 5.15 and PyQt6 and need no helper;
``tst/unit/qt/_qt_audit.py`` finds the Qt5-only forms in the source.
"""

from __future__ import annotations

from qgis.PyQt import sip
from qgis.PyQt.QtCore import QT_VERSION_STR, QCoreApplication, QPoint, QThread

QT_MAJOR = int(QT_VERSION_STR.split(".", 1)[0])


def mouse_event_point(event) -> QPoint:
    """Widget-relative position of a QMouseEvent.

    Qt6 has ``position()`` (QPointF) and deprecates ``pos()``; Qt 5.15 has only ``pos()``.
    Map tools should use ``QgsMapMouseEvent.originalMapPoint()`` instead.
    """

    position = getattr(event, "position", None)
    if callable(position):
        return position().toPoint()
    return event.pos()


def is_main_thread() -> bool:
    """True on the thread that owns the QCoreApplication (QGIS's GUI thread)."""

    app = QCoreApplication.instance()
    return app is not None and QThread.currentThread() == app.thread()


def is_deleted(obj) -> bool:
    """True for None or a wrapper whose C++ object is gone (for example after unload)."""

    return obj is None or sip.isdeleted(obj)


__all__ = ["QT_MAJOR", "is_deleted", "is_main_thread", "mouse_event_point"]
