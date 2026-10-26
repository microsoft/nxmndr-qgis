# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helper operation handlers and their registry.

A handler is ``handler(ctx: HelperContext) -> dict``: it returns the JSON result
of a ``helper_result`` event, raises :class:`HelperCancelled` after observing
``ctx.cancel_event``, or raises any other exception for ``helper_error`` (the
message is sent to the host with secret values masked; an ``error_code``
attribute on the exception is forwarded). Handlers run on their own thread, so
the control loop keeps answering cancel and shutdown while they work.

Registry keys are the JobRequest operation (``model_catalog``,
``cloud_image_edit``), ``model_catalog:cloud`` for a catalog of a cloud provider
(kept apart from a model catalog of the ML runtime), or
``processing_helper:<options["helper"]>``.

Modules in this package are discovered at worker start: each module that defines
``register(registry)`` is imported and called. New handlers add their module here
(for example ``cloud_image_edit.py``); a module that fails to import is logged
and skipped, so one missing optional dependency cannot stop the worker.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import shutil
import tempfile
import threading
from typing import Callable, Dict, List, Optional

log = logging.getLogger("nxmndr_worker.handlers")


class HelperCancelled(Exception):
    """Raised by a handler that stopped because the host cancelled it."""


class HelperContext:
    def __init__(self, request_id: str, job, secrets: Dict[str, str],
                 emit_progress: Callable[[str, float, str], None]) -> None:
        self.request_id = request_id
        self.job = job
        self.secrets = secrets
        self.cancel_event = threading.Event()
        self._emit_progress = emit_progress
        self._temp_dirs: List[str] = []

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise HelperCancelled("cancelled by the host")

    def progress(self, fraction: float, message: str = "") -> None:
        self._emit_progress(self.request_id, min(1.0, max(0.0, float(fraction))), message)

    def temp_dir(self) -> str:
        """A scratch directory removed after this request's terminal event."""

        path = tempfile.mkdtemp(prefix=f"nxmndr-helper-{self.request_id[:8]}-")
        self._temp_dirs.append(path)
        return path

    def cleanup(self) -> None:
        for path in self._temp_dirs:
            shutil.rmtree(path, ignore_errors=True)
        self._temp_dirs = []


Handler = Callable[[HelperContext], Optional[dict]]


def helper_key(job) -> str:
    if job.operation == "processing_helper":
        return f"processing_helper:{job.options['helper']}"
    if job.operation == "model_catalog" and job.provider is not None and job.provider.compute_kind == "cloud":
        return "model_catalog:cloud"
    return job.operation


class HandlerRegistry:
    def __init__(self) -> None:
        self._handlers: Dict[str, Handler] = {}

    def register(self, key: str, handler: Handler) -> None:
        if not key or not callable(handler):
            raise ValueError("a handler needs a non-empty key and a callable")
        self._handlers[key] = handler

    def get(self, key: str) -> Optional[Handler]:
        return self._handlers.get(key)

    def keys(self) -> List[str]:
        return sorted(self._handlers)

    def discover(self) -> None:
        for info in pkgutil.iter_modules(__path__):
            name = f"{__name__}.{info.name}"
            try:
                module = importlib.import_module(name)
            except Exception as exc:  # optional dependency missing, broken module
                log.warning("helper module %s not loaded: %s: %s", name, type(exc).__name__, exc)
                continue
            register = getattr(module, "register", None)
            if callable(register):
                register(self)


__all__ = ["Handler", "HandlerRegistry", "HelperCancelled", "HelperContext", "helper_key"]
