# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import logging

try:
    from qgis.core import Qgis, QgsMessageLog
except ImportError:  # pragma: no cover - used for headless/unit test runs
    Qgis = QgsMessageLog = None


class QGISLogHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        if QgsMessageLog:
            level = record.levelno
            # Scoped Qgis.MessageLevel: PyQt6 does not accept a bare int for an enum argument.
            if level >= logging.ERROR:
                QgsMessageLog.logMessage(msg, "nxmndr", level=Qgis.MessageLevel.Critical)
            elif level >= logging.WARNING:
                QgsMessageLog.logMessage(msg, "nxmndr", level=Qgis.MessageLevel.Warning)
            else:
                QgsMessageLog.logMessage(msg, "nxmndr", level=Qgis.MessageLevel.Info)


_QGIS_HANDLER = QGISLogHandler()


def setup_qgis_logging():
    handler = _QGIS_HANDLER
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root = logging.getLogger()
    if not any(isinstance(h, QGISLogHandler) for h in root.handlers):
        root.addHandler(handler)
    root.setLevel(logging.DEBUG)


class _NullHandler(logging.Handler):
    def emit(self, record):  # pragma: no cover - noop
        return None


def get_logger(name, *, handler=None):
    """Same behaviour as ``core.logging.get_logger`` without importing the ``core`` package.

    This module is on the plugin-load path, and importing ``core.logging`` runs
    ``core/__init__.py``, which imports ``nxmndr`` and ``rasterio`` at module scope
    (CONTRACTS.md 1.4).
    """
    logger = logging.getLogger(name)
    logger.addHandler(_NullHandler())
    if handler and handler not in logger.handlers:
        logger.addHandler(handler)
    return logger


def get_qgis_logger(name):
    setup_qgis_logging()
    return get_logger(name, handler=_QGIS_HANDLER)
