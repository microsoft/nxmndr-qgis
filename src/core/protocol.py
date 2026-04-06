# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared protocol/dataclasses for tiling and session flows.

This module now delegates to the canonical definitions in ``nxmndr`` so the
QGIS plugin stays thin and avoids duplicating protocol shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

from nxmndr.session_protocol import (
    SCHEMA_VERSION,
    ClientSessionInfo,
    ClientSessionStart,
    TileEnvelope,
    TileProgress,
    TileStatus,
    validate_tile_envelope,
)


@dataclass
class RasterSource:
    """Minimal raster description used by core tiling.

    Consumers supply a filesystem path plus optional overrides for transform
    and CRS if the provider offers more precise metadata than the file header.
    """

    path: str
    transform: object | None = None
    crs: object | None = None
    nodata: object | None = None
    provider_transform: object | None = None


__all__ = [
    "SCHEMA_VERSION",
    "ClientSessionInfo",
    "ClientSessionStart",
    "RasterSource",
    "TileEnvelope",
    "TileProgress",
    "TileStatus",
    "validate_tile_envelope",
]
