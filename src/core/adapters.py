# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Adapter helpers for bridging QGIS objects to core types."""

from __future__ import annotations

from typing import Any

from .protocol import RasterSource


def layer_to_raster_source(layer: Any) -> RasterSource:
    provider = layer.dataProvider() if hasattr(layer, "dataProvider") else None
    uri = None
    if provider and hasattr(provider, "dataSourceUri"):
        uri = provider.dataSourceUri()
    if not uri and hasattr(layer, "source"):
        uri = layer.source()
    if not uri:
        raise RuntimeError("Layer has no source URI.")
    path = uri.split("|", 1)[0]

    provider_transform = None
    try:
        provider_transform = provider.geoTransform() if provider else None
    except Exception:
        provider_transform = None

    return RasterSource(
        path=path,
        provider_transform=provider_transform,
    )


__all__ = ["layer_to_raster_source"]
