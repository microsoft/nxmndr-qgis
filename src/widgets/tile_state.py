# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tile status palette and the per-job tile state shown by the overlay and legend (chunk 6).

Standard library and ``contracts`` only, so it is testable without Qt. The palette is
defined here once; ``widgets/tiling.py`` draws both the map outlines and the legend
swatches from it (plan chunk 6, tile coloring requirement). It is separate from the
SAM instance/class raster palettes.

A ``TileStateBoard`` is the consumer side of one job (CONTRACTS.md 2.7): the ordered
tile IDs with their map geometry from the submitted ``TileManifest``, and the current
state of every tile. Every event goes through ``contracts.JobEventGuard``, so another
job's events, repeated or out-of-sequence events, events after the terminal one and
illegal transitions change nothing. The board outlives canvas objects: the overlay can
be hidden, rebuilt or recreated and repaint from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ..contracts import TILE_STATES, JobEvent, JobEventGuard, TileManifest

# Outline alpha kept from the pre-rebuild overlay (plan: "Retain the current alpha of 220").
TILE_OUTLINE_ALPHA = 220

Point = Tuple[float, float]


@dataclass(frozen=True)
class TileStyle:
    state: str
    label: str
    color: str  # "#RRGGBB"
    dashed: bool
    meaning: str

    @property
    def rgba(self) -> Tuple[int, int, int, int]:
        value = self.color.lstrip("#")
        return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), TILE_OUTLINE_ALPHA)


# The five states in contract order (plan chunk 6 palette table).
TILE_PALETTE: Mapping[str, TileStyle] = MappingProxyType(
    {
        "pending": TileStyle("pending", "Pending", "#FFFFFF", False, "Planned, not submitted"),
        "in_flight": TileStyle("in_flight", "In flight", "#FFD700", False, "Submission started; awaiting accepted output"),
        "ok": TileStyle("ok", "OK", "#00C853", False, "Output decoded, validated and written"),
        "error": TileStyle("error", "Error", "#DC143C", False, "Inference, transport, decoding or output failure"),
        "cancelled": TileStyle("cancelled", "Cancelled", "#9E9E9E", True, "Unfinished tile cancelled or skipped, with reason"),
    }
)
assert tuple(TILE_PALETTE) == TILE_STATES


def tile_style(state: str) -> TileStyle:
    return TILE_PALETTE[state]


@dataclass(frozen=True)
class TileChange:
    """One accepted tile transition (kept in ``TileStateBoard.transitions``)."""

    job_id: str
    seq: int
    tile_id: str
    previous: str
    state: str
    message: str = ""
    error_code: str = ""


class TileStateBoard:
    """Tile identity, geometry and current state for one job."""

    def __init__(self, job_id: str, tiles: Sequence[Tuple[str, Sequence[Point]]], crs: str, manifest: Optional[TileManifest] = None):
        self._guard = JobEventGuard(job_id)
        self.job_id = self._guard.job_id
        self.crs = crs
        self.manifest = manifest
        self._order: List[str] = []
        self._geometry: Dict[str, Tuple[Point, ...]] = {}
        for tile_id, polygon in tiles:
            if tile_id in self._geometry:
                raise ValueError(f"duplicate tile id {tile_id!r}")
            self._order.append(tile_id)
            self._geometry[tile_id] = tuple((float(x), float(y)) for x, y in polygon)
        self._states: Dict[str, str] = {tile_id: "pending" for tile_id in self._order}
        self._reasons: Dict[str, str] = {}
        self.transitions: List[TileChange] = []
        self.dropped = 0
        self.terminal_event: Optional[JobEvent] = None

    @classmethod
    def from_manifest(cls, manifest: TileManifest) -> "TileStateBoard":
        """Geometry from the submitted manifest: ``TileSpec.geometry`` in ``manifest.crs``."""

        return cls(manifest.job_id, [(t.tile_id, t.geometry) for t in manifest.tiles], manifest.crs, manifest)

    # ---- queries
    @property
    def tile_ids(self) -> Tuple[str, ...]:
        return tuple(self._order)

    @property
    def terminal(self) -> Optional[str]:
        return self._guard.terminal

    def geometry(self, tile_id: str) -> Tuple[Point, ...]:
        return self._geometry[tile_id]

    def state(self, tile_id: str) -> str:
        return self._states[tile_id]

    def states(self) -> Dict[str, str]:
        return {tile_id: self._states[tile_id] for tile_id in self._order}

    def reason(self, tile_id: str) -> str:
        return self._reasons.get(tile_id, "")

    def counts(self) -> Dict[str, int]:
        out = {state: 0 for state in TILE_STATES}
        for state in self._states.values():
            out[state] += 1
        return out

    # ---- updates
    def apply(self, event: JobEvent) -> bool:
        """Apply one event; False (and no change) when the guard or the manifest rejects it."""

        if event.kind == "tile_state" and event.tile_id not in self._states:
            self.dropped += 1  # not a tile of this job's manifest
            return False
        if not self._guard.accept(event):
            self.dropped += 1
            return False
        if event.kind == "tile_state":
            previous = self._states[event.tile_id]
            self._states[event.tile_id] = event.tile_state
            if event.message:
                self._reasons[event.tile_id] = event.message
            self.transitions.append(
                TileChange(self.job_id, event.seq, event.tile_id, previous, event.tile_state, event.message, event.error_code)
            )
        if event.is_terminal:
            self.terminal_event = event
        return True


__all__ = ["TILE_OUTLINE_ALPHA", "TILE_PALETTE", "TileChange", "TileStateBoard", "TileStyle", "tile_style"]
