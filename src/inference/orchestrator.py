# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared tiled inference orchestrator for local and remote backends."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..core.adapters import layer_to_raster_source
from ..core.logging import get_logger
from ..core.tiling import TilingValidationError, run_tiled_inference_core
from ..core.protocol import TileStatus
from ..core.status import TileStatusGuard


def run_tiled_inference(
    layer,
    chip_h: int,
    chip_w: int,
    stride_h: int,
    stride_w: int,
    window_h: int,
    window_w: int,
    predict_tile: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    *,
    num_workers: int = 1,
    progress_callback=None,
    cancel_fn=None,
    status_callback=None,
    logger=None,
):
    """Adapter that converts a QGIS layer into a core RasterSource.

    predict_tile signature: (tile_idx, chip_np, valid_mask, seed) -> np.ndarray
    matching chip size.
    """

    log = logger or get_logger(__name__)
    raster_source = layer_to_raster_source(layer)

    guard = TileStatusGuard(status_callback) if callable(status_callback) else None

    def _status(tile_idx: int, status: TileStatus) -> None:
        if guard:
            guard.emit(tile_idx, status)

    try:
        # If predict_tile expects tile_idx first, include it
        def _predict(
            tile_idx: int, chip_np: np.ndarray, valid_mask: np.ndarray, seed: int
        ):
            return predict_tile(tile_idx, chip_np, valid_mask, seed)

        return run_tiled_inference_core(
            raster_source,
            chip_h=chip_h,
            chip_w=chip_w,
            stride_h=stride_h,
            stride_w=stride_w,
            window_h=window_h,
            window_w=window_w,
            predict_tile=_predict,
            num_workers=num_workers,
            progress_callback=progress_callback,
            cancel_fn=cancel_fn,
            status_callback=_status,
            logger=log,
        )
    except TilingValidationError as exc:
        raise RuntimeError(f"Invalid tiling parameters: {exc}") from exc


__all__ = ["run_tiled_inference"]
