# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Headless tiling + inference orchestration.

This module avoids QGIS imports; callers supply a ``RasterSource`` and an
inference callable. UI adapters can decorate the status/progress callbacks.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION
from typing import Callable

import numpy as np
import rasterio
from rasterio import Affine

from .logging import get_logger
from .protocol import RasterSource, TileStatus

PredictFn = Callable[[int, np.ndarray, np.ndarray, int], np.ndarray]
StatusCallback = Callable[[int, TileStatus], None]
ProgressCallback = Callable[[int], None]
CancelPredicate = Callable[[], bool]


class TilingValidationError(ValueError):
    pass


def _coerce_transform(src, provider_transform) -> Affine:
    if provider_transform is None:
        return src.transform
    try:
        px = provider_transform
        provider_aff = Affine(px[1], px[2], px[0], px[4], px[5], px[3])
    except Exception as exc:  # pragma: no cover - defensive
        raise TilingValidationError(f"Invalid provider transform: {exc}") from exc

    origin_dx = abs(provider_aff.c - src.transform.c)
    origin_dy = abs(provider_aff.f - src.transform.f)
    same_dims = src.width == getattr(src, "width", src.width) and src.height == getattr(
        src, "height", src.height
    )
    if same_dims and (
        origin_dx < abs(src.transform.a) * 0.1
        and origin_dy < abs(src.transform.e) * 0.1
    ):
        return provider_aff
    return src.transform


def _validate_positive(name: str, value: int) -> int:
    try:
        iv = int(value)
    except Exception as exc:
        raise TilingValidationError(f"{name} must be an integer: {exc}") from exc
    if iv <= 0:
        raise TilingValidationError(f"{name} must be > 0 (got {iv})")
    return iv


def run_tiled_inference_core(
    raster: RasterSource,
    *,
    chip_h: int,
    chip_w: int,
    stride_h: int,
    stride_w: int,
    window_h: int,
    window_w: int,
    predict_tile: PredictFn,
    num_workers: int = 1,
    progress_callback: ProgressCallback | None = None,
    cancel_fn: CancelPredicate | None = None,
    status_callback: StatusCallback | None = None,
    logger=None,
):
    """Tile a raster, run prediction per tile, and assemble class map.

    predict_tile signature: (tile_idx, chip_np, valid_mask, seed) -> np.ndarray.
    """

    log = logger or get_logger(__name__)

    chip_h = _validate_positive("chip_h", chip_h)
    chip_w = _validate_positive("chip_w", chip_w)
    stride_h = _validate_positive("stride_h", stride_h)
    stride_w = _validate_positive("stride_w", stride_w)
    window_h = _validate_positive("window_h", window_h)
    window_w = _validate_positive("window_w", window_w)
    num_workers = max(1, int(num_workers))

    if stride_h <= 0 or stride_w <= 0:
        raise TilingValidationError("stride must be positive")
    if window_h > chip_h or window_w > chip_w:
        raise TilingValidationError("window size cannot exceed chip size")

    if cancel_fn and cancel_fn():
        raise RuntimeError("cancelled before start")

    with rasterio.open(raster.path) as src:
        width, height = src.width, src.height
        count = src.count
        chosen_transform = (
            _coerce_transform(src, raster.provider_transform)
            if raster.provider_transform
            else src.transform
        )
        class_map = np.zeros((height, width), dtype=np.uint16)
        total_x = len(range(0, width, stride_w))
        total_y = len(range(0, height, stride_h))
        total_tiles = total_x * total_y
        last_progress = -1
        status = status_callback or (lambda *_: None)

        def emit_progress(phase_pct: float) -> None:
            nonlocal last_progress
            if not progress_callback:
                return
            pct = int(min(100, phase_pct))
            if pct == last_progress:
                return
            progress_callback(pct)
            last_progress = pct

        futures = []
        executor = ThreadPoolExecutor(max_workers=num_workers)
        seed_local = threading.local()
        try:
            tile_idx = 0
            for y in range(0, height, stride_h):
                if cancel_fn and cancel_fn():
                    raise RuntimeError("cancelled")
                for x in range(0, width, stride_w):
                    if cancel_fn and cancel_fn():
                        raise RuntimeError("cancelled")
                    chip_h_eff = min(chip_h, height - y)
                    chip_w_eff = min(chip_w, width - x)
                    read_window = rasterio.windows.Window(x, y, chip_w_eff, chip_h_eff)
                    data = src.read(window=read_window)
                    if data.shape[0] != count:
                        log.warning(
                            "Unexpected band count in window read (%s != %s)",
                            data.shape[0],
                            count,
                        )
                    chip_np = np.transpose(data, (1, 2, 0))
                    if chip_h_eff != chip_h or chip_w_eff != chip_w:
                        pad = np.zeros(
                            (chip_h, chip_w, chip_np.shape[2]), dtype=chip_np.dtype
                        )
                        pad[:chip_h_eff, :chip_w_eff] = chip_np
                        chip_for_model = pad
                    else:
                        chip_for_model = chip_np

                    valid_mask = np.zeros((chip_h, chip_w), dtype=bool)
                    valid_mask[:chip_h_eff, :chip_w_eff] = True
                    if src.nodata is not None:
                        eff_region = chip_for_model[:chip_h_eff, :chip_w_eff]
                        nd_mask = (
                            np.all(eff_region == src.nodata, axis=2)
                            if eff_region.ndim == 3
                            else eff_region == src.nodata
                        )
                        valid_mask[:chip_h_eff, :chip_w_eff][nd_mask] = False

                    seed_val = getattr(seed_local, "seed", 42)
                    seed_local.seed = seed_val + 1

                    status(tile_idx, "pending")

                    def _submit(
                        idx: int, chip: np.ndarray, vmask: np.ndarray, seed_arg: int
                    ):
                        status(idx, "in_flight")
                        return predict_tile(idx, chip, vmask, seed_arg)

                    fut = executor.submit(
                        _submit, tile_idx, chip_for_model, valid_mask, seed_val
                    )
                    futures.append((fut, x, y, chip_h_eff, chip_w_eff, tile_idx))
                    tile_idx += 1
                    if total_tiles:
                        emit_progress((len(futures) / total_tiles) * 20.0)

            # Wait for completion with cancellation support
            pending = [f for f, *_ in futures]
            while pending:
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_EXCEPTION)
                if cancel_fn and cancel_fn():
                    for fut in pending:
                        fut.cancel()
                    raise RuntimeError("cancelled")

            for fut, x, y, chip_h_eff, chip_w_eff, idx in futures:
                try:
                    pred_full = fut.result()
                    status(idx, "ok")
                except Exception as exc:
                    status(idx, "error")
                    log.error("Tile inference failed at (%s,%s): %s", x, y, exc)
                    pred_full = np.zeros((chip_h, chip_w), dtype=np.uint16)
                if pred_full.shape[0] != chip_h or pred_full.shape[1] != chip_w:
                    ph, pw = pred_full.shape[:2]
                    tmp = np.zeros((chip_h, chip_w), dtype=pred_full.dtype)
                    tmp[: min(ph, chip_h), : min(pw, chip_w)] = pred_full[
                        : min(ph, chip_h), : min(pw, chip_w)
                    ]
                    pred_full = tmp
                eff_win_h = min(window_h, chip_h_eff)
                eff_win_w = min(window_w, chip_w_eff)
                start_y = (chip_h_eff - eff_win_h) // 2
                start_x = (chip_w_eff - eff_win_w) // 2
                out_win = pred_full[
                    start_y : start_y + eff_win_h, start_x : start_x + eff_win_w
                ]
                dest_h = min(eff_win_h, height - y)
                dest_w = min(eff_win_w, width - x)
                class_map[y : y + dest_h, x : x + dest_w] = out_win[:dest_h, :dest_w]
                emit_progress(
                    20.0 + ((idx + 1) / total_tiles) * 80.0 if total_tiles else 100.0
                )

            emit_progress(100.0)
        finally:
            executor.shutdown(cancel_futures=True)

        return class_map, chosen_transform, src.crs, src.nodata


__all__ = ["run_tiled_inference_core", "TilingValidationError"]
