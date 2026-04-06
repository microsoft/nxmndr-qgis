# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Core, QGIS-free utilities shared by inference components."""

from .logging import get_logger
from .protocol import (
    ClientSessionInfo,
    ClientSessionStart,
    RasterSource,
    SCHEMA_VERSION,
    TileEnvelope,
    TileProgress,
    TileStatus,
    validate_tile_envelope,
)
from .tiling import run_tiled_inference_core, TilingValidationError
from .adapters import layer_to_raster_source
from .status import TileStatusGuard

__all__ = [
    "get_logger",
    "ClientSessionInfo",
    "ClientSessionStart",
    "RasterSource",
    "SCHEMA_VERSION",
    "TileEnvelope",
    "TileProgress",
    "TileStatus",
    "validate_tile_envelope",
    "run_tiled_inference_core",
    "TilingValidationError",
    "layer_to_raster_source",
    "TileStatusGuard",
]
