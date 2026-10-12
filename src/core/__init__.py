# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Core, QGIS-free pieces of the host pipeline.

``core.logging`` is imported on the plugin-load path (through ``qgis_logging``), so
this package imports nothing else at load time. Import the submodules directly:
``core.adapters`` (raster-source adapters), ``core.tiling`` (placement and
incremental writers), ``core.decode`` (response decoding), ``core.status`` (tile
states and job events), ``core.protocol`` (shared protocol types).
"""

from .logging import get_logger

__all__ = ["get_logger"]
