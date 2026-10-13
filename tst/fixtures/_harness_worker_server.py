# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A real nxmndr gRPC server in the MATCHED worker environment, for plugin integration tests.

Run BY the matched worker interpreter (never imported by pytest or QGIS):

    <worker python> -E -s -B _harness_worker_server.py --backend-src <export>/nxmndr \\
        --cache-dir <tmp> --stats <file> [--doubles] [--faults <file>] [--gate-dir <dir>]

It starts ``nxmndr.server.server.create_server`` on ``127.0.0.1:0`` (the backend's own
factory, the same the plugin's worker uses) and prints one JSON line
``{"endpoint": "127.0.0.1:<port>", "pid": <pid>}`` on stdout; logs go to stderr. Commands on
stdin, one per line: ``stats`` (write the stats file, answer ``ok``), ``stop``. EOF stops too.

Test bootstrap (doubles, RPC counters, gates, injected tile errors) is explicit and lives in
``_harness_worker_hooks.py``. The environment gives ``NXMNDR_CACHE_DIR`` (a test temporary
directory), so the server never writes the user's registry (wave2-backend-followup [5]).
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend-src", required=True, help="backend package directory (holds tst/support)")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--doubles", action="store_true")
    parser.add_argument("--faults", default="")
    parser.add_argument("--gate-dir", default="")
    parser.add_argument("--max-cores", type=int, default=4,
                        help="create_server's max_cores (sizes the device plan and the inference calls that run at once)")
    parser.add_argument("--handler-threads", type=int, default=0,
                        help="exactly this many gRPC handler threads (0: the backend's own pool size)")
    args = parser.parse_args(argv)
    if args.handler_threads < 0 or (args.handler_threads and args.max_cores > args.handler_threads):
        parser.error("--handler-threads must be 0 or at least --max-cores")

    sys.stdout.flush()
    announce = os.dup(1)
    os.dup2(2, 1)  # nxmndr's loggers write to stdout; keep the announce line clean
    sys.path.insert(0, HERE)
    import _harness_worker_hooks as worker_hooks

    faults = {}
    if args.faults:
        with open(args.faults) as fh:
            faults = json.load(fh)
    hooks = worker_hooks.install(backend_src=args.backend_src, doubles=args.doubles, faults=faults,
                                 gate_dir=args.gate_dir)
    from nxmndr.server import server as srv

    atexit.register(hooks.write_stats, args.stats)
    if args.handler_threads:
        # The backend's pool is max(GRPC_HANDLER_THREADS, inference slots + GRPC_CONTROL_THREADS),
        # read when create_server runs, and the slots are at most max_cores: with max_cores <= n
        # these two values give exactly n threads. An older backend has neither constant and
        # sizes the pool by max_cores.
        srv.GRPC_HANDLER_THREADS, srv.GRPC_CONTROL_THREADS = args.handler_threads, 0
    server, port, service = srv.create_server("127.0.0.1", 0, model_cache_dir=args.cache_dir,
                                              max_cores=args.max_cores)
    os.write(announce, (json.dumps({"endpoint": f"127.0.0.1:{port}", "pid": os.getpid()}) + "\n").encode())
    reply = os.fdopen(announce, "w", buffering=1)
    try:
        for line in sys.stdin:
            command = line.strip()
            if command == "stats":
                hooks.write_stats(args.stats)
                reply.write("ok\n")
            elif command == "stop":
                break
    finally:
        srv.stop_server(server, service, grace=2.0)
        hooks.write_stats(args.stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
