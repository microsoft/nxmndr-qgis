# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Explicit test bootstrap for the worker (run BY the worker interpreter, as a script).

    <python> -E -s -u _runtime_worker_boot.py --worker-src <repo>/worker (--stub|--real) -- <worker args>

Registers deterministic fake helpers under ``processing_helper:test.*`` and runs the
production ``nxmndr_worker.main``. ``--stub`` replaces the nxmndr gRPC service with a
plain loopback listening socket, so the protocol can be tested with any Python 3.9+
(including QGIS's) without nxmndr, grpc or numpy. ``--real`` starts the real nxmndr
gRPC service (worker environment interpreter required). Nothing here is reachable
from production code paths.
"""

import argparse
import os
import socket
import subprocess
import sys
import time


class StubService:
    """Stands in for the gRPC service: a loopback socket with a real ephemeral port."""

    def __init__(self):
        self._sock = None

    def start(self):
        if os.environ.get("NXMNDR_TEST_STUB_FAIL"):
            raise RuntimeError("stub service asked to fail")
        delay = float(os.environ.get("NXMNDR_TEST_STUB_DELAY", "0") or 0)
        if delay:
            time.sleep(delay)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        return "127.0.0.1:%d" % self._sock.getsockname()[1]

    def capabilities(self):
        return {"stub": "true"}

    def stop(self, grace):
        if self._sock is not None:
            self._sock.close()


def register(registry):
    from nxmndr_worker.handlers import HelperCancelled

    def echo(ctx):
        ctx.progress(0.5, "halfway")
        return {"echo": dict(ctx.job.options)}

    def block(ctx):
        ctx.progress(0.0, "blocked")
        if ctx.job.options.get("ignore_cancel") == "true":
            while True:  # a helper stuck where it cannot observe cancellation
                time.sleep(3600)
        ctx.cancel_event.wait()
        raise HelperCancelled("stopped after cancel")

    def crash(ctx):
        os._exit(int(ctx.job.options.get("code", "17")))

    def spawn(ctx):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        spawn.children.append(child)
        return {"child_pid": child.pid}

    spawn.children = []

    def leak_secret(ctx):
        raise RuntimeError("upstream rejected key %s" % list(ctx.secrets.values())[0])

    def print_stdout(ctx):
        print("stray print from a helper")  # must land in stderr, not the protocol
        os.write(1, b"stray native write\n")
        return {"printed": True}

    for name, fn in (("echo", echo), ("block", block), ("crash", crash), ("spawn", spawn),
                     ("print", print_stdout)):
        registry.register("processing_helper:test." + name, fn)
    registry.register("cloud_image_edit", leak_secret)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-src", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stub", action="store_true")
    mode.add_argument("--real", action="store_true")
    argv = sys.argv[1:]
    split = argv.index("--")
    args = parser.parse_args(argv[:split])
    sys.path.insert(0, args.worker_src)
    from nxmndr_worker.main import main as worker_main

    return worker_main(argv[split + 1:], service=StubService() if args.stub else None, register_handlers=register)


if __name__ == "__main__":
    sys.exit(main())
