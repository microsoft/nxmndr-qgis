# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Explicit test bootstrap for a process in the MATCHED worker environment (never imported by QGIS).

Used by ``_harness_worker_server.py`` (a standalone server) and by the case-study local worker
launcher (the plugin's supervised worker). ``install()`` must run before the nxmndr server is
created:

- ``doubles``: the backend's model doubles (``tst.support.worker_doubles.install``) enter below
  the production load path: SAM 3 double under Hugging Face repo ``nxmndr-test/sam3-double``,
  counting SAM variant loader, ``ultralytics`` = the YOLO double.
- RPC counters: every ``InferenceService`` RPC method is wrapped at class level, so the stats
  show exactly which RPCs clients made (``Predict`` stays 0 for streamed jobs).
- ``gate_dir``: before running tile ``T``, when ``gate_dir/hold-T`` exists the server writes
  ``gate_dir/entered-T`` and waits until ``gate_dir/release-T`` exists: a barrier the test
  controls (no sleeps). Tiles without a hold file run at once.
- ``faults`` (``{"error": [tile_id, ...]}``): those tiles fail with the server's own tile-scope
  error response (``inference_failed``) instead of running; the stream continues.
"""

from __future__ import annotations

import collections
import functools
import json
import os
import sys
import threading
import time

GATE_POLL_S = 0.01  # barrier polling interval, not a delay
GATE_LIMIT_S = 300.0  # bound on how long a held tile waits for its release file
RPC_METHODS = ("LoadModel", "UnloadModel", "Predict", "StreamPredict", "OpenSession", "CloseSession",
               "CancelSession", "ListModels", "Capabilities", "Health")


class Hooks:
    def __init__(self):
        self.calls = collections.Counter()
        self.tiles = []
        self.lock = threading.Lock()
        self.doubles = None

    def stats(self) -> dict:
        with self.lock:
            data = {"pid": os.getpid(), "rpc_calls": dict(self.calls), "tiles": list(self.tiles)}
        if self.doubles is not None:
            data["doubles"] = self.doubles.stats()
        return data

    def write_stats(self, path: str) -> None:
        tmp = path + ".part"
        with open(tmp, "w") as fh:
            json.dump(self.stats(), fh, indent=2, sort_keys=True)
        os.replace(tmp, path)


def install(*, backend_src: str, doubles: bool = False, faults: dict | None = None, gate_dir: str = "") -> Hooks:
    hooks = Hooks()
    if backend_src not in sys.path:
        sys.path.insert(0, backend_src)  # tst.support (namespace packages) for the doubles
    if doubles:
        from tst.support import worker_doubles

        hooks.doubles = worker_doubles.install()

    from nxmndr.server import server as srv

    def count(name, method):
        @functools.wraps(method)
        def wrapper(self, *a, **k):
            with hooks.lock:
                hooks.calls[name] += 1
            return method(self, *a, **k)

        return wrapper

    for name in RPC_METHODS:
        method = getattr(srv.InferenceService, name, None)
        if method is not None:
            setattr(srv.InferenceService, name, count(name, method))

    error_tiles = set((faults or {}).get("error", []))
    # _run_tile(self, lease, book, session_id, tile, corr_id), and on newer backends also a before_run=
    # keyword (a check run once the tile holds an inference slot): the hook passes on any further
    # arguments, so it fits both.
    run_tile = srv.InferenceService._run_tile

    def hooked_run_tile(self, lease, book, session_id, tile, corr_id, *args, **kwargs):
        tile_id = tile.tile_id
        if gate_dir and os.path.exists(os.path.join(gate_dir, f"hold-{tile_id}")):
            open(os.path.join(gate_dir, f"entered-{tile_id}"), "w").close()
            deadline = time.monotonic() + GATE_LIMIT_S
            release = os.path.join(gate_dir, f"release-{tile_id}")
            while not os.path.exists(release) and time.monotonic() < deadline:
                time.sleep(GATE_POLL_S)
        if tile_id in error_tiles:
            with hooks.lock:
                hooks.tiles.append({"session_id": session_id, "tile_id": tile_id, "outcome": "injected_error"})
            return self._tile_error(book, session_id, corr_id, tile_id, "inference_failed",
                                    f"harness injected an inference failure for tile {tile_id}")
        response = run_tile(self, lease, book, session_id, tile, corr_id, *args, **kwargs)
        failed = "error" in dict(response.metadata)
        with hooks.lock:
            hooks.tiles.append({"session_id": session_id, "tile_id": tile_id, "outcome": "error" if failed else "ok"})
        return response

    srv.InferenceService._run_tile = hooked_run_tile
    return hooks


__all__ = ["GATE_LIMIT_S", "GATE_POLL_S", "Hooks", "install"]
