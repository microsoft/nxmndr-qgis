# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Worker process-control loop (Qt-free, standard library only).

Order of events on stdout: exactly one ``ready`` (or ``fatal`` if the service cannot
start), then helper events, ``cancel_ack`` and ``shutdown_ack`` as commands arrive.
A reader thread feeds command lines into a queue; the main thread dispatches them,
so cancel and shutdown are handled while helpers run on their own threads.

Guarantees:
- every accepted ``start_helper`` gets exactly one terminal event, unless the process
  exits first (the host then synthesizes it);
- ``cancel_ack`` for a running request is written before that request's terminal;
- ``shutdown_ack`` is written as soon as the command arrives; then running helpers
  are cancelled and joined for up to ``SHUTDOWN_GRACE_S``, the gRPC service is
  stopped with the same grace, and multiprocessing children are terminated;
- stdin EOF (host gone) and SIGTERM take the same shutdown path without an ack;
- secret values from ``WorkerCommand.secrets`` are masked in messages sent back and in
  the helper failure log.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import queue
import threading
import time
import traceback
from typing import Dict, Optional, Tuple

from . import __version__
from .handlers import HandlerRegistry, HelperCancelled, HelperContext, helper_key

log = logging.getLogger("nxmndr_worker.control")

# Below the host's default shutdown bound (runtime Timeouts.shutdown_s = 10 s), so a
# clean shutdown finishes before the host escalates to terminate.
SHUTDOWN_GRACE_S = 5.0
_EOF = object()


class ControlLoop:
    def __init__(self, contracts, channel, service, registry: HandlerRegistry, *,
                 diagnostics: Optional[dict] = None) -> None:
        self._c = contracts
        self._channel = channel
        self._service = service
        self._registry = registry
        self._diagnostics = diagnostics or {}
        self._queue: "queue.Queue[object]" = queue.Queue()
        self._lock = threading.Lock()
        self._running: Dict[str, Tuple[HelperContext, threading.Thread]] = {}
        self._stopping = threading.Event()

    # ---- entry point ----
    def run(self) -> int:
        try:
            endpoint = self._service.start()
        except Exception as exc:
            log.exception("service failed to start")
            self._emit("fatal", message=str(exc) or type(exc).__name__)
            return 3
        try:
            if self._stopping.is_set():
                return 0  # stopped (SIGTERM) while the service was starting: no ready line
            if not self._emit("ready", ready=self._ready(endpoint)):
                return 0  # host already gone
            threading.Thread(target=self._read_commands, name="commands", daemon=True).start()
            while not self._stopping.is_set():
                try:
                    item = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is _EOF:
                    log.info("command channel closed by the host; shutting down")
                    break
                self._dispatch(item)
        finally:
            self._shutdown()
        return 0

    def request_stop(self, reason: str) -> None:
        """Thread- and signal-safe stop request (SIGTERM handler)."""

        log.info("stop requested: %s", reason)
        self._stopping.set()

    # ---- commands ----
    def _read_commands(self) -> None:
        for line in self._channel.lines():
            if line.strip():
                self._queue.put(line)
        self._queue.put(_EOF)

    def _dispatch(self, line: str) -> None:
        try:
            command = self._c.decode_line(line)
            if not isinstance(command, self._c.WorkerCommand):
                raise self._c.ContractError("an event, not a command")
        except self._c.ContractError as exc:
            log.error("invalid command line ignored: %s", exc)
            return
        log.info("command %s %s", command.command, command.request_id)
        if command.command == "shutdown":
            self._emit("shutdown_ack", request_id=command.request_id)
            self._stopping.set()
        elif command.command == "cancel":
            self._cancel(command.target_request_id)
        else:
            self._start_helper(command)

    def _start_helper(self, command) -> None:
        request_id, job = command.request_id, command.job
        with self._lock:
            if request_id in self._running:
                log.error("duplicate request_id %s ignored", request_id)
                return
            key = helper_key(job)
            handler = self._registry.get(key)
            if self._stopping.is_set() or handler is None:
                reason = ("the worker is shutting down" if handler is not None
                          else f"helper operation {key!r} is not available in this worker")
                code = "shutting_down" if handler is not None else "unsupported_operation"
                self._emit("helper_error", request_id=request_id, message=reason, error_code=code)
                return
            ctx = HelperContext(request_id, job, dict(command.secrets), self._progress)
            thread = threading.Thread(target=self._run_helper, args=(handler, ctx),
                                      name=f"helper-{request_id[:8]}", daemon=True)
            self._running[request_id] = (ctx, thread)
        thread.start()

    def _cancel(self, target: str) -> None:
        with self._lock:
            entry = self._running.get(target)
            if entry is None:
                log.info("cancel for unknown or finished request %s", target)
                return
            entry[0].cancel_event.set()
            self._emit("cancel_ack", request_id=target)

    # ---- helpers ----
    def _run_helper(self, handler, ctx: HelperContext) -> None:
        kind, fields = "helper_error", {}
        try:
            result = handler(ctx)
            kind, fields = "helper_result", {"result": result or {}}
        except HelperCancelled as exc:
            kind, fields = "helper_cancelled", {"message": str(exc) or "cancelled"}
        except Exception as exc:
            trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            log.error("helper %s failed:\n%s", ctx.request_id, _mask(trace, ctx.secrets))
            fields = {"message": _mask(f"{type(exc).__name__}: {exc}", ctx.secrets),
                      "error_code": str(getattr(exc, "error_code", "") or "helper_failed")}
        finally:
            ctx.cleanup()
        with self._lock:
            self._running.pop(ctx.request_id, None)
            if not self._emit(kind, request_id=ctx.request_id, **fields):
                self._emit("helper_error", request_id=ctx.request_id, error_code="invalid_result",
                           message="the helper returned a result that is not plain JSON data")

    def _progress(self, request_id: str, fraction: float, message: str) -> None:
        with self._lock:
            if request_id in self._running:
                self._emit("helper_progress", request_id=request_id, progress=fraction, message=message)

    # ---- output ----
    def _ready(self, endpoint: str):
        diag = self._diagnostics
        caps = dict(self._service.capabilities())
        caps.update({
            "worker.python_executable": str(diag.get("python_executable", "")),
            "worker.sys_prefix": str(diag.get("sys_prefix", "")),
            "worker.sys_path": json.dumps(diag.get("sys_path", [])),
            "worker.numpy_path": str(diag.get("numpy_path", "")),
            "worker.platform": str(diag.get("platform", "")),
            "worker.helper_operations": ",".join(self._registry.keys()),
        })
        for dist, info in diag.get("packages", {}).items():
            caps[f"worker.version.{dist}"] = info.get("version", "")
        return self._c.WorkerReady(
            worker_version=__version__,
            contracts_version=self._c.CONTRACTS_VERSION,
            python_version=str(diag.get("python_version", "")) or "unknown",
            numpy_version=str(diag.get("numpy_version", "")),
            grpc_endpoint=endpoint,
            pid=os.getpid(),
            capabilities=caps,
        )

    def _emit(self, event: str, **fields) -> bool:
        """Write one event line. False if it is invalid or the host is gone."""

        try:
            line = self._c.encode_line(self._c.WorkerEvent(event, **fields))
        except (self._c.ContractError, ValueError, TypeError) as exc:
            log.error("could not encode %s event: %s", event, exc)
            return False
        if not self._channel.send_line(line):
            self._stopping.set()
            return False
        return True

    # ---- shutdown ----
    def _shutdown(self) -> None:
        self._stopping.set()
        with self._lock:
            running = list(self._running.values())
        for ctx, _thread in running:
            ctx.cancel_event.set()
        deadline = time.monotonic() + SHUTDOWN_GRACE_S
        for _ctx, thread in running:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        try:
            self._service.stop(SHUTDOWN_GRACE_S)
        except Exception:
            log.exception("service stop failed")
        children = multiprocessing.active_children()
        for child in children:
            child.terminate()
        for child in children:
            child.join(timeout=2.0)
        self._channel.close()


def _mask(text: str, secrets: Dict[str, str]) -> str:
    for value in secrets.values():
        if value and len(value) >= 4:
            text = text.replace(value, "***")
    return text


__all__ = ["ControlLoop", "SHUTDOWN_GRACE_S"]
