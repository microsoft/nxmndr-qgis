# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Map one SAM object prompt into each tile's chip pixels (standard library only).

Encoding on the wire: CONTRACTS.md 2.5 (``contracts.encode_sam_prompt_options``):
chip pixels, ``x`` = column, ``y`` = row, origin at the top-left corner of the
chip's top-left pixel; all points and the box form one object prompt.

Mapping, applied exactly once per coordinate:

1. ``PromptSet.coordinate_space == "map"``: input-CRS coordinates go to input-grid
   pixels through the input geotransform (``contracts.map_to_pixel``, exact for
   rotated and skewed grids). ``"pixel"`` coordinates are already input-grid pixels.
   A map-space box becomes the pixel-space box that encloses its four corners.
2. Input-grid pixels go to chip pixels by subtracting ``tile.chip_origin``, which
   accounts for halo and edge padding. Any resize to the model's input size is the
   server's (its processor maps chip pixels to model pixels).

Per-tile selection policy:

- A point belongs to a tile when it lies inside the tile's read window (the part of
  the chip that holds raster data; padding is not image content). Points keep their
  labels; positive and negative points are selected together.
- The box is clipped to the read window. A box with no area left is not sent.
- A tile has a geometric prompt when it holds at least one positive point or a
  clipped box. Negative points alone do not make a prompt (they only say what not
  to segment), so such a tile is treated as having no geometric prompt.
- A tile without a geometric prompt, in a job whose prompt set has geometry, follows
  ``PromptSet.empty_tile_policy``: ``skip`` leaves the tile out of the stream and
  ends it ``cancelled`` with a reason; ``unprompted`` sends it with no geometric
  prompt, so it runs on the text prompt when there is one and otherwise in the
  model's unprompted mode. The mode is always chosen explicitly, never by accident.
- A text prompt is request-wide: it is a session option and applies to every
  tile. Where a tile also has geometry, the server lets geometry win.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..contracts import PromptSet, TileManifest, TileSpec, encode_sam_prompt_options, map_to_pixel
from ..contracts.tiles import SAM_OPTION_TEXT

SKIP_REASON = "no geometric prompt in this tile (empty_tile_policy=skip)"


@dataclass(frozen=True)
class TilePrompt:
    options: Dict[str, str] = field(default_factory=dict)
    skip_reason: str = ""

    @property
    def skipped(self) -> bool:
        return bool(self.skip_reason)


def has_geometry(prompts: Optional[PromptSet]) -> bool:
    return bool(prompts and (prompts.points or prompts.box is not None))


def session_prompt_options(prompts: Optional[PromptSet]) -> Dict[str, str]:
    """Request-wide prompt options (the text prompt)."""

    if prompts and prompts.text:
        return {SAM_OPTION_TEXT: prompts.text}
    return {}


def prompt_pixels(
    prompts: PromptSet, geotransform: Sequence[float]
) -> Tuple[List[Tuple[float, float, int]], Optional[Tuple[float, float, float, float]]]:
    """Points ``(col, row, label)`` and box ``(col0, row0, col1, row1)`` in input-grid pixels."""

    if prompts.coordinate_space == "pixel":
        points = [(p.x, p.y, p.label) for p in prompts.points]
        return points, (tuple(prompts.box) if prompts.box is not None else None)
    points = []
    for p in prompts.points:
        col, row = map_to_pixel(geotransform, p.x, p.y)
        points.append((col, row, p.label))
    box = None
    if prompts.box is not None:
        x0, y0, x1, y1 = prompts.box
        corners = [map_to_pixel(geotransform, x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        cols = [c for c, _ in corners]
        rows = [r for _, r in corners]
        box = (min(cols), min(rows), max(cols), max(rows))
    return points, box


def tile_prompt(
    tile: TileSpec,
    points: Sequence[Tuple[float, float, int]],
    box: Optional[Tuple[float, float, float, float]],
    *,
    empty_tile_policy: str,
) -> TilePrompt:
    rw = tile.read_window
    c0, r0 = rw.col_off, rw.row_off
    c1, r1 = c0 + rw.width, r0 + rw.height
    ox, oy = tile.chip_origin
    chip_points, labels = [], []
    for col, row, label in points:
        if c0 <= col < c1 and r0 <= row < r1:
            chip_points.append((col - ox, row - oy))
            labels.append(label)
    chip_box = None
    if box is not None:
        bx0, by0 = max(box[0], c0), max(box[1], r0)
        bx1, by1 = min(box[2], c1), min(box[3], r1)
        if bx1 > bx0 and by1 > by0:
            chip_box = (bx0 - ox, by0 - oy, bx1 - ox, by1 - oy)
    if any(label == 1 for label in labels) or chip_box is not None:
        return TilePrompt(options=encode_sam_prompt_options(points=chip_points, labels=labels, box=chip_box))
    if empty_tile_policy == "skip":
        return TilePrompt(skip_reason=SKIP_REASON)
    return TilePrompt()


def plan_tile_prompts(prompts: Optional[PromptSet], manifest: TileManifest) -> Dict[str, TilePrompt]:
    """Per-tile geometric prompt options (or skip reasons) for every manifest tile."""

    if not has_geometry(prompts):
        return {tile.tile_id: TilePrompt() for tile in manifest.tiles}
    points, box = prompt_pixels(prompts, manifest.geotransform)
    return {
        tile.tile_id: tile_prompt(tile, points, box, empty_tile_policy=prompts.empty_tile_policy)
        for tile in manifest.tiles
    }


__all__ = [
    "SKIP_REASON",
    "TilePrompt",
    "has_geometry",
    "plan_tile_prompts",
    "prompt_pixels",
    "session_prompt_options",
    "tile_prompt",
]
