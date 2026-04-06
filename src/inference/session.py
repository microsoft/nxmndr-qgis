# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Client-side session tiling primitives.

Defines the per-tile status wiring and worker-pool helpers used by session-style
flows (RPC or legacy)."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

from ..core.protocol import (
    ClientSessionInfo,
    ClientSessionStart,
    TileEnvelope,
    TileProgress,
    TileStatus,
)

# Mapping from status -> overlay color expectation (documented for UI hookup)
TILE_STATUS_COLORS = {
    "pending": "white",
    "in_flight": "yellow",
    "ok": "green",
    "error": "red",
    "cancelled": "gray",
}


class ClientTilePool:
    """Client-side worker pool to send tiles to the server in parallel.

    Emits status updates (pending -> in_flight -> ok/error) via ``on_status`` and
    returns a ``Future`` per submission for optional result inspection.
    """

    def __init__(
        self,
        max_workers: int,
        on_status: Callable[[TileProgress], None],
        predict_fn: Callable[[TileEnvelope], TileProgress],
        *,
        logger=None,
    ):
        self.max_workers = max(1, int(max_workers))
        self.on_status = on_status
        self._predict_fn = predict_fn
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self._shutdown = threading.Event()
        self._log = logger

    def _emit(self, progress: TileProgress) -> None:
        try:
            self.on_status(progress)
        except Exception as exc:
            if self._log:
                self._log.error("on_status failed for %s: %s", progress.tile_id, exc)
            raise

    def submit(self, tile: TileEnvelope) -> Future:
        if self._shutdown.is_set():
            raise RuntimeError("ClientTilePool is shut down")

        # Notify pending immediately
        self._emit(TileProgress(tile_id=tile.tile_id, status="pending"))

        def _run() -> TileProgress:
            self._emit(TileProgress(tile_id=tile.tile_id, status="in_flight"))
            try:
                result = self._predict_fn(tile)
                if not isinstance(result, TileProgress):
                    raise RuntimeError("predict_fn must return TileProgress")
            except Exception as exc:  # pragma: no cover - defensive
                result = TileProgress(
                    tile_id=tile.tile_id,
                    status="error",
                    error=str(exc),
                )
            self._emit(result)
            return result

        return self._executor.submit(_run)

    def shutdown(self, *, wait: bool = True, cancel_pending: bool = True) -> None:
        if self._shutdown.is_set():
            return
        self._shutdown.set()
        self._executor.shutdown(wait=wait, cancel_futures=cancel_pending)


__all__ = [
    "ClientSessionInfo",
    "ClientSessionStart",
    "ClientTilePool",
    "TileEnvelope",
    "TileProgress",
    "TileStatus",
    "TILE_STATUS_COLORS",
]
