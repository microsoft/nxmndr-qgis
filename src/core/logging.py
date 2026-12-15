# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Core logging helpers decoupled from QGIS.

Provides a thin wrapper around the standard library logger so core code can
accept an injected logger without importing QGIS. The QGIS adapter can attach
its own handler when needed.
"""

from __future__ import annotations

import logging
from typing import Optional


class _NullHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - noop
        return None


def get_logger(
    name: str, *, handler: Optional[logging.Handler] = None
) -> logging.Logger:
    """Return a logger configured with an optional handler.

    A null handler is added by default to avoid "No handlers" warnings in
    headless contexts. Callers can attach additional handlers (e.g., QGIS UI).
    """

    logger = logging.getLogger(name)
    logger.addHandler(_NullHandler())
    if handler and handler not in logger.handlers:
        logger.addHandler(handler)
    return logger


__all__ = ["get_logger"]
