# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared protocol types for tiling and session flows (standard library only).

This module is on the plugin-load path, so it must not import ``nxmndr`` at
module scope (CONTRACTS.md 1.4). Tile states come from the frozen contracts.
The ``nxmndr.session_protocol`` names (``TileEnvelope``, ``TileProgress`` and
the others below) stay reachable as attributes of this module, but they are
imported only on first access, when the host runtime is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..contracts import TILE_STATES

# Same states as contracts.TILE_STATES and nxmndr.session_protocol.TileStatus.
TileStatus = Literal["pending", "in_flight", "ok", "error", "cancelled"]
assert tuple(TileStatus.__args__) == TILE_STATES  # type: ignore[attr-defined]

_SESSION_PROTOCOL_NAMES = (
    "SCHEMA_VERSION",
    "ClientSessionInfo",
    "ClientSessionStart",
    "TileEnvelope",
    "TileProgress",
    "validate_tile_envelope",
)


def __getattr__(name: str):
    """Lazy re-export of ``nxmndr.session_protocol`` names (PEP 562)."""

    if name in _SESSION_PROTOCOL_NAMES:
        from nxmndr import session_protocol

        return getattr(session_protocol, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class RasterSource:
    """Minimal raster description kept for callers of the pre-rebuild API.

    The rebuilt pipeline describes its input with ``contracts.InputDescriptor``
    and reads it through ``core.adapters.RasterSourceAdapter``.
    """

    path: str
    transform: object | None = None
    crs: object | None = None
    nodata: object | None = None
    provider_transform: object | None = None


__all__ = [
    "RasterSource",
    "TileStatus",
    *_SESSION_PROTOCOL_NAMES,
]
