# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Test bootstrap: the production worker with a stub service and discovered handlers only.

    <python> -E -s -u _cloud_worker_boot.py --worker-src <repo>/worker -- <worker args>

Unlike tst/unit/runtime/_runtime_worker_boot.py it registers no fake helpers, so the
handlers the worker discovers in nxmndr_worker/handlers/ (chunk 5's cloud_image_edit
among them) are the ones that answer. The stub service is a loopback listening socket
in place of the nxmndr gRPC service, so no model stack is started.
"""

import argparse
import socket
import sys


class StubService:
    def __init__(self):
        self._sock = None

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        return "127.0.0.1:%d" % self._sock.getsockname()[1]

    def capabilities(self):
        return {"stub": "true"}

    def stop(self, grace):
        if self._sock is not None:
            self._sock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-src", required=True)
    argv = sys.argv[1:]
    split = argv.index("--")
    args = parser.parse_args(argv[:split])
    sys.path.insert(0, args.worker_src)
    from nxmndr_worker.main import main as worker_main

    return worker_main(argv[split + 1:], service=StubService())


if __name__ == "__main__":
    sys.exit(main())
