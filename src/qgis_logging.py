# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import logging

from .core.logging import get_logger

try:
    from qgis.core import QgsMessageLog
except ImportError:  # pragma: no cover - used for headless/unit test runs
    QgsMessageLog = None


class QGISLogHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        if QgsMessageLog:
            level = record.levelno
            if level >= logging.ERROR:
                QgsMessageLog.logMessage(msg, "nxmndr", level=2)
            elif level >= logging.WARNING:
                QgsMessageLog.logMessage(msg, "nxmndr", level=1)
            else:
                QgsMessageLog.logMessage(msg, "nxmndr", level=0)


_QGIS_HANDLER = QGISLogHandler()


def setup_qgis_logging():
    handler = _QGIS_HANDLER
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root = logging.getLogger()
    if not any(isinstance(h, QGISLogHandler) for h in root.handlers):
        root.addHandler(handler)
    root.setLevel(logging.DEBUG)


def get_qgis_logger(name):
    setup_qgis_logging()
    return get_logger(name, handler=_QGIS_HANDLER)
