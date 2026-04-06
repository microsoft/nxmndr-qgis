# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Deterministic tile status emission with transition validation."""

from __future__ import annotations

from typing import Dict

from .protocol import TileStatus


class TileStatusGuard:
    """Validates and deduplicates tile status transitions."""

    _allowed = {
        "pending": {"pending", "in_flight", "cancelled", "error", "ok"},
        "in_flight": {"in_flight", "ok", "error", "cancelled"},
        "ok": {"ok"},
        "error": {"error"},
        "cancelled": {"cancelled"},
    }

    def __init__(self, emit):
        self._emit = emit
        self._state: Dict[int, TileStatus] = {}

    def _transition_ok(self, tile_idx: int, status: TileStatus) -> bool:
        prev = self._state.get(tile_idx, "pending")
        return status in self._allowed.get(prev, {status})

    def emit(self, tile_idx: int, status: TileStatus) -> None:
        if self._emit is None:
            return
        if not self._transition_ok(tile_idx, status):
            return
        self._state[tile_idx] = status
        self._emit(tile_idx, status)


__all__ = ["TileStatusGuard"]
