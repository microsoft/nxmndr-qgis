# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Synthetic imagery and expected values for the case-study tests (pytest side, NumPy only).

Replaces the original harness's Bing capture (``fetch_bing_capture`` of backend 09d33bb
``examples/case_study_harness.py``, later moved out of the backend repository: a
1024 x 1024 EPSG:3857 image at ``DEFAULT_EXTENT``) with a seeded raster of recognizable
agricultural-style parcels: band 1 holds the parcel ID (1..N, 0 on the 2-pixel boundaries
between parcels), band 2 the column and band 3 the row (coordinate bands, modulo 256). The
backend's YOLO double makes one instance per distinct non-zero value of band 1 in a chip, so
the expected DelineateAnything output is exact.
"""

from __future__ import annotations

import numpy as np

# Researcher dials, fixed for determinism (any values work; the assertions derive from them):
CASE_STUDY_SEED = 20260927  # parcel layout
PARCEL_MAX_SIDE = 220  # parcels are split until no side exceeds this (about 30-60 parcels)
TINY_SEED = 7  # the tiny ONNX model's float input
SIZE = 1024
CHIP = 512


def field_raster(seed: int = CASE_STUDY_SEED, size: int = SIZE) -> np.ndarray:
    """(size, size, 3) uint8: parcel IDs, column code, row code."""

    rng = np.random.default_rng(seed)
    pending, parcels = [(0, 0, size, size)], []
    while pending:
        r0, c0, r1, c1 = pending.pop()
        h, w = r1 - r0, c1 - c0
        if max(h, w) <= PARCEL_MAX_SIDE:
            parcels.append((r0, c0, r1, c1))
            continue
        if h >= w:
            cut = r0 + int(h * rng.uniform(0.3, 0.7))
            pending += [(r0, c0, cut, c1), (cut, c0, r1, c1)]
        else:
            cut = c0 + int(w * rng.uniform(0.3, 0.7))
            pending += [(r0, c0, r1, cut), (r0, cut, r1, c1)]
    if len(parcels) > 255:
        raise ValueError("too many parcels for uint8 IDs")
    ids = rng.permutation(np.arange(1, len(parcels) + 1))
    band0 = np.zeros((size, size), np.uint8)
    for (r0, c0, r1, c1), pid in zip(parcels, ids):
        band0[r0 + 1:r1 - 1, c0 + 1:c1 - 1] = pid  # 1-pixel inset: 2-pixel zero boundaries
    rows, cols = np.mgrid[0:size, 0:size]
    return np.stack([band0, (cols % 256).astype(np.uint8), (rows % 256).astype(np.uint8)], axis=-1)


def tiny_raster(seed: int = TINY_SEED, height: int = 64, width: int = 96) -> np.ndarray:
    """(64, 96, 3) float32: six 32 x 32 chips for the ExampleModel classifier."""

    return np.random.default_rng(seed).standard_normal((height, width, 3)).astype(np.float32)


def catalog_raster(bands: int, seed: int, size: int = 128, chip: int = 64, scale: float = 255.0,
                   tint: bool = False) -> np.ndarray:
    """(size, size, bands) float32 for the catalog models: seeded uniform values, the k-th chip
    (row-major) scaled by ``scale * (k + 1) / n_chips``, so the chips differ in brightness as
    well as content (the backend's catalog test builds its chips the same way). With ``tint``
    each chip's bands are also scaled by a seeded random color, so the chips differ for a model
    that normalizes brightness away (a ViT's LayerNorm)."""

    rng = np.random.default_rng(seed)
    out = np.zeros((size, size, bands), np.float32)
    windows = tile_windows(size, size, chip)
    for k, (_tile_id, rs, cs) in enumerate(windows):
        color = rng.random(bands) if tint else 1.0
        out[rs, cs] = rng.random((chip, chip, bands)) * scale * (k + 1) / len(windows) * color
    return out


def tile_windows(height: int, width: int, chip: int):
    """Row-major ``(tile_id, row slice, col slice)`` of a stride == window == chip grid."""

    out = []
    for r in range(0, height, chip):
        for c in range(0, width, chip):
            out.append((f"r{r // chip}_c{c // chip}", slice(r, min(r + chip, height)), slice(c, min(c + chip, width))))
    return out


def rank_relabeling(output: np.ndarray, rank: np.ndarray):
    """Is ``output`` equal to ``base + rank`` where ``rank > 0`` and 0 elsewhere, for one ``base``?

    ``rank`` numbers a tile's instance masks in the order the host writes them (1, 2, ...;
    a later mask wins where masks overlap). Returns ``(ok, base, ids)``.
    """

    on = rank > 0
    if not np.all(output[~on] == 0):
        return False, None, []
    if not on.any():
        return True, None, []
    bases = np.unique(output[on].astype(np.int64) - rank[on])
    ok = len(bases) == 1
    return ok, (int(bases[0]) if ok else None), sorted(int(v) for v in np.unique(output[on]))


def masks_to_rank(masks) -> np.ndarray:
    """Rank map of an ordered list of boolean masks; later masks win (the host's assignment rule)."""

    rank = np.zeros(masks[0].shape, np.int64)
    for i, mask in enumerate(masks, start=1):
        rank[mask] = i
    return rank


def sam_unprompted_masks(h: int, w: int):
    """The backend SAM 3 double's unprompted stack (stream_doubles.FakeHFSamModel.predict)."""

    top, bottom, left = (np.zeros((h, w), bool) for _ in range(3))
    top[: h // 2] = True
    bottom[h // 2:] = True
    left[:, : w // 3] = True
    return [top, bottom, left]


def sam_text_field_masks(h: int, w: int):
    """The double's 'field' text answer (FakeSam3Model): left and right halves; the whole-chip
    group mask it also returns is dropped by the server's group-mask filter."""

    left, right = np.zeros((h, w), bool), np.zeros((h, w), bool)
    left[:, : w // 2] = True
    right[:, w // 2:] = True
    return [left, right]


def sam_tracker_mask(h: int, w: int, box, points):
    """The double's geometry answer (FakeSamTrackerModel): the box, then 5 x 5 squares set to each
    point's label in order."""

    mask = np.zeros((h, w), bool)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = True
    for x, y, label in points:
        mask[max(0, y - 2): y + 3, max(0, x - 2): x + 3] = bool(label)
    return mask


def instance_relabeling(output: np.ndarray, source_ids: np.ndarray, *, background: int = 0):
    """Check one tile of an instance map against the parcel IDs the chip showed.

    The YOLO double returns one mask per distinct non-zero parcel ID in ascending order; the
    host numbers a tile's masks consecutively from the next free job ID. So the tile's output
    must be ``base + rank(parcel ID)`` on parcels and ``background`` elsewhere. Returns
    ``(ok, base, ids)`` with the IDs the tile used.
    """

    values = np.unique(source_ids[source_ids != 0])
    rank = np.zeros(256, np.int64)
    rank[values] = np.arange(1, len(values) + 1)
    on = source_ids != 0
    if not np.all(output[~on] == background):
        return False, None, []
    if not on.any():
        return True, None, []
    bases = np.unique(output[on].astype(np.int64) - rank[source_ids[on]])
    ok = len(bases) == 1
    return ok, (int(bases[0]) if ok else None), sorted(int(v) for v in np.unique(output[on]))
