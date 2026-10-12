# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Worker entry point: ``python -E -s -u -m nxmndr_worker --contracts-dir <dir>``.

Startup order matters:

1. Take over stdio before anything can print. The protocol gets private duplicates
   of fd 0 and fd 1 (not inherited by child processes); fd 1 is then pointed at
   stderr, so ``print`` and native library output land in the log, never in the
   protocol; fd 0 is pointed at the null device, so children cannot read commands.
2. On POSIX become a session and process-group leader, so the host can clean up
   every process the worker starts, and none of QGIS's.
3. Load the plugin's contracts package from ``--contracts-dir`` by file location,
   without putting the plugin directory on ``sys.path``.
4. Check the environment, start the nxmndr gRPC service, announce ``ready``.

``--check`` prints the environment report as one JSON line and exits (0 = usable);
the host runs it as a fast probe before a real start.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import logging
import os
import signal
import sys
import threading
from typing import Callable, Iterator, Optional

from . import checks
from .control import ControlLoop
from .handlers import HandlerRegistry


class ProtocolChannel:
    """Line-oriented NDJSON channel over the worker's private stdio duplicates."""

    def __init__(self, reader, writer) -> None:
        self._reader = reader
        self._writer = writer
        self._lock = threading.Lock()

    @classmethod
    def take_over(cls) -> "ProtocolChannel":
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        out_fd = os.dup(1)
        in_fd = os.dup(0)
        os.dup2(2, 1)
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
        writer = open(out_fd, "w", encoding="utf-8", newline="\n")
        reader = open(in_fd, "r", encoding="utf-8", errors="replace", newline="\n")
        return cls(reader, writer)

    def send_line(self, line: str) -> bool:
        with self._lock:
            try:
                self._writer.write(line)
                self._writer.flush()
                return True
            except (OSError, ValueError):
                return False

    def lines(self) -> Iterator[str]:
        try:
            for line in self._reader:
                yield line.rstrip("\r\n")
        except (OSError, ValueError):
            return

    def close(self) -> None:
        with self._lock:
            try:
                self._writer.close()
            except (OSError, ValueError):
                pass


def raw_fatal_line(message: str) -> str:
    """A contracts-v1 fatal event built by hand, for when the contracts cannot load."""

    payload = {"contract": "worker_event", "version": 1, "event": "fatal", "request_id": "", "ready": None,
               "progress": None, "message": message, "error_code": "", "result": {}}
    return json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"


def load_contracts(contracts_dir: str):
    """Import the plugin's ``contracts`` package from its directory, by file location."""

    init = os.path.join(contracts_dir, "__init__.py")
    if not os.path.isfile(init):
        raise ImportError(f"no contracts package at {contracts_dir}")
    loaded = sys.modules.get("contracts")
    if loaded is not None and os.path.dirname(getattr(loaded, "__file__", "")) == os.path.dirname(init):
        return loaded
    spec = importlib.util.spec_from_file_location("contracts", init, submodule_search_locations=[contracts_dir])
    module = importlib.util.module_from_spec(spec)
    sys.modules["contracts"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("contracts", None)
        raise
    return module


def become_group_leader() -> None:
    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except OSError:
            pass  # already a process-group leader


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="nxmndr_worker", description=__doc__.splitlines()[0])
    parser.add_argument("--contracts-dir", required=True, help="the plugin's contracts package directory")
    parser.add_argument("--model-cache-dir", default="", help="nxmndr model cache directory")
    parser.add_argument("--max-cores", type=int, default=0, help="nxmndr worker slots (0: service default)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--check", action="store_true", help="print the environment report and exit")
    return parser.parse_args(argv)


def main(argv=None, *, service=None, register_handlers: Optional[Callable[[HandlerRegistry], None]] = None) -> int:
    """Run the worker. ``service`` and ``register_handlers`` exist for explicit test
    bootstraps (a stub service, fake helpers); production passes neither."""

    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.check:
        try:
            load_contracts(args.contracts_dir)
            floors = importlib.import_module("contracts.host").HOST_REQUIREMENT_FLOORS
            report = checks.report(floors)
        except Exception as exc:
            report = checks.report()
            report["problems"].append(f"contracts not loadable from {args.contracts_dir}: {exc}")
            report["ok"] = False
        print(json.dumps(report, sort_keys=True))
        return 0 if report["ok"] else 1

    channel = ProtocolChannel.take_over()
    become_group_leader()
    logging.basicConfig(stream=sys.stderr, level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("nxmndr_worker")
    try:
        contracts = load_contracts(args.contracts_dir)
    except Exception as exc:
        log.exception("contracts not loadable")
        channel.send_line(raw_fatal_line(f"The worker cannot load the plugin's contracts from "
                                         f"{args.contracts_dir}: {type(exc).__name__}: {exc}"))
        return 2

    floors = importlib.import_module("contracts.host").HOST_REQUIREMENT_FLOORS
    diagnostics = checks.report(floors if service is None else ())
    for warning in diagnostics["warnings"]:
        log.warning("%s", warning)
    if service is None and diagnostics["problems"]:
        message = "; ".join(diagnostics["problems"])
        channel.send_line(contracts.encode_line(contracts.WorkerEvent(
            "fatal", message=f"The worker environment is incomplete: {message}. Repair it with "
                             "worker/install_worker_env.py.")))
        return 2

    registry = HandlerRegistry()
    registry.discover()
    if register_handlers is not None:
        register_handlers(registry)
    if service is None:
        from .service import NxmndrService

        service = NxmndrService(model_cache_dir=args.model_cache_dir, max_cores=args.max_cores)

    loop = ControlLoop(contracts, channel, service, registry, diagnostics=diagnostics)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda _sig, _frame: loop.request_stop("SIGTERM"))
    log.info("nxmndr worker starting (pid %d, python %s)", os.getpid(), diagnostics["python_version"])
    return loop.run()


__all__ = ["ProtocolChannel", "load_contracts", "main", "raw_fatal_line"]
