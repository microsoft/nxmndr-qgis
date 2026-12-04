# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Explicit test bootstrap for the plugin's supervised local worker (run BY the matched worker Python).

The case-study tests copy this file as ``run_worker.py`` into a launcher directory with a
``harness_config.json`` beside it and set Settings > Runtime > Worker source directory to that
directory, so the plugin's own supervisor starts
``<matched worker python> -E -s -B -u <launcher>/run_worker.py --contracts-dir ...`` over QProcess
(the runtime's documented developer option, ``runtime.launch.worker_entry_args``). Before the
production ``nxmndr_worker.main`` runs, ``_harness_worker_hooks.install`` puts the backend's
model doubles below the production load path and adds RPC counters, gates and injected tile
errors. The installed ``nxmndr_worker`` package and nxmndr are the matched environment's own.
Each worker process writes ``<stats_dir>/worker-<pid>.json`` when it exits normally.
"""

import atexit
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _boot():
    with open(os.path.join(HERE, "harness_config.json")) as fh:
        config = json.load(fh)
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)  # installation logs must not reach the worker's protocol channel (stdout)
    try:
        sys.path.insert(0, config["hooks_dir"])
        import _harness_worker_hooks as worker_hooks

        hooks = worker_hooks.install(backend_src=config["backend_src"], doubles=bool(config.get("doubles", True)),
                                     faults=config.get("faults"), gate_dir=config.get("gate_dir", ""))
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
    stats_dir = config.get("stats_dir")
    if stats_dir:
        atexit.register(hooks.write_stats, os.path.join(stats_dir, f"worker-{os.getpid()}.json"))


if __name__ == "__main__":
    _boot()
    from nxmndr_worker.main import main

    sys.exit(main())
