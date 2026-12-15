# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tile identity contract v1: host-side manifest, tile states, stream context keys.

The wire ``TileManifest`` (inference.proto) only describes a uniform grid and the
server reads only ``total_tiles`` from it. The authoritative manifest is the
host-side :class:`TileManifest` below. Tile identity crosses the wire only as the
reserved ``StreamPredictRequest.context`` keys ``session_id`` and ``tile_id``;
per-tile inference options use the ``opt.`` prefix so they cannot collide.

Pixel convention used everywhere in this module: ``x`` is the column, ``y`` is the
row, coordinates are continuous with the origin at the top-left corner of the
top-left pixel, so pixel ``(row, col)`` covers ``[col, col + 1) x [row, row + 1)``.
Geotransforms use GDAL order ``(x0, px_w, rot_x, y0, rot_y, px_h)``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .common import (
    ContractError,
    as_mapping,
    check_fields,
    check_header,
    float_tuple,
    header,
    req_float,
    req_int,
    req_str,
)

# --------------------------------------------------------------------------- states

TILE_STATES = ("pending", "in_flight", "ok", "error", "cancelled")
TERMINAL_TILE_STATES = frozenset({"ok", "error", "cancelled"})

# core/status.py TileStateTracker._allowed holds the same table and asserts that the two
# are equal. Same-state entries are legal but carry no new information.
# pending -> ok is legal, but the producer still passes through in_flight.
TILE_TRANSITIONS: Mapping[str, frozenset] = {
    "pending": frozenset({"pending", "in_flight", "cancelled", "error", "ok"}),
    "in_flight": frozenset({"in_flight", "ok", "error", "cancelled"}),
    "ok": frozenset({"ok"}),
    "error": frozenset({"error"}),
    "cancelled": frozenset({"cancelled"}),
}


def tile_transition_allowed(previous: Optional[str], new: str) -> bool:
    """True if ``previous -> new`` is legal. ``None`` means the tile is still pending."""

    prev = previous or "pending"
    return new in TILE_TRANSITIONS.get(prev, frozenset())


# ------------------------------------------------------------------- stream context

STREAM_PROTOCOL_VERSION = 1
# Capabilities key a server sets to STREAM_CONTEXT_VERSION when it implements this
# context layout. Hosts refuse to open a tiled session on a server without it.
STREAM_CONTEXT_CAPABILITY = "stream_context_version"
STREAM_CONTEXT_VERSION = "1"

CONTEXT_SESSION_ID = "session_id"
CONTEXT_TILE_ID = "tile_id"
# Read by earlier nxmndr servers from the first message; reserved, v1 hosts never send it.
CONTEXT_BATCH_SIZE = "batch_size"
RESERVED_CONTEXT_KEYS = (CONTEXT_SESSION_ID, CONTEXT_TILE_ID, CONTEXT_BATCH_SIZE)
TILE_OPTION_PREFIX = "opt."

# Keys in OpenSessionRequest.options that configure the session itself and are
# never passed to inference as options.
SESSION_CONTROL_OPTION_KEYS = ("max_tile_bytes", "batch_size")

_OPTION_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def validate_option_name(name: Any, where: str = "option") -> str:
    req_str(name, where, non_empty=True)
    if not _OPTION_NAME.match(name):
        raise ContractError(f"{where}: {name!r} must match {_OPTION_NAME.pattern}")
    if name in RESERVED_CONTEXT_KEYS:
        raise ContractError(f"{where}: {name!r} is a reserved context key")
    return name


def encode_tile_context(
    *,
    tile_id: str,
    session_id: str = "",
    options: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Build ``StreamPredictRequest.context`` for one message of a tile.

    Every message of a tile (data chunks and the end-of-sequence message) carries
    ``tile_id`` and, for session streams, ``session_id``. Per-tile ``options`` go on
    the FIRST message of the tile only.
    """

    req_str(tile_id, "context.tile_id", non_empty=True)
    req_str(session_id, "context.session_id")
    ctx: Dict[str, str] = {CONTEXT_TILE_ID: tile_id}
    if session_id:
        ctx[CONTEXT_SESSION_ID] = session_id
    for name, value in (options or {}).items():
        validate_option_name(name, "context option")
        req_str(value, f"context option {name!r}")
        ctx[TILE_OPTION_PREFIX + name] = value
    return ctx


class DecodedContext(NamedTuple):
    session_id: str
    tile_id: str
    options: Dict[str, str]
    unknown_keys: Tuple[str, ...]


def decode_tile_context(context: Mapping[str, str]) -> DecodedContext:
    """Server-side reference decoding of one message's context.

    ``unknown_keys`` lists unprefixed keys that are not reserved. A v1 server must
    never interpret them as inference options.
    """

    options: Dict[str, str] = {}
    unknown: List[str] = []
    for key, value in context.items():
        if key.startswith(TILE_OPTION_PREFIX):
            options[validate_option_name(key[len(TILE_OPTION_PREFIX):], f"context key {key!r}")] = value
        elif key not in RESERVED_CONTEXT_KEYS:
            unknown.append(key)
    return DecodedContext(
        session_id=context.get(CONTEXT_SESSION_ID, ""),
        tile_id=context.get(CONTEXT_TILE_ID, ""),
        options=options,
        unknown_keys=tuple(sorted(unknown)),
    )


def effective_tile_options(
    session_options: Mapping[str, str], tile_options: Mapping[str, str]
) -> Dict[str, str]:
    """Options one tile runs with: session options, then that tile's own options.

    Nothing carries over from a previous tile.
    """

    merged = {k: v for k, v in session_options.items() if k not in SESSION_CONTROL_OPTION_KEYS}
    merged.update(tile_options)
    return merged


# ------------------------------------------------------------- SAM prompt options

SAM_OPTION_TEXT = "sam_text_prompt"
SAM_OPTION_POINTS = "sam_input_points"
SAM_OPTION_LABELS = "sam_input_labels"
SAM_OPTION_BOX = "sam_input_bbox"
SAM_OPTION_CONF = "sam_conf_threshold"
SAM_OPTION_MASK = "sam_mask_threshold"


def encode_sam_prompt_options(
    *,
    text: str = "",
    points: Sequence[Tuple[float, float]] = (),
    labels: Sequence[int] = (),
    box: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, str]:
    """Wire encoding of one object prompt in CHIP pixel coordinates.

    ``sam_input_points`` is a JSON list of ``[x, y]``; ``sam_input_labels`` is a JSON
    list of 1 (positive) / 0 (negative), same length; ``sam_input_bbox`` is one JSON
    ``[x_min, y_min, x_max, y_max]``. All points and the box belong to one object.
    """

    out: Dict[str, str] = {}
    if text:
        out[SAM_OPTION_TEXT] = req_str(text, SAM_OPTION_TEXT)
    if len(points) != len(labels):
        raise ContractError("sam prompt: points and labels must have the same length")
    if points:
        pts = [[req_float(p[0], "point.x"), req_float(p[1], "point.y")] for p in points]
        labs = []
        for lab in labels:
            if isinstance(lab, bool) or lab not in (0, 1):
                raise ContractError(f"sam prompt: label {lab!r} must be 0 or 1")
            labs.append(int(lab))
        out[SAM_OPTION_POINTS] = json.dumps(pts, separators=(",", ":"))
        out[SAM_OPTION_LABELS] = json.dumps(labs, separators=(",", ":"))
    if box is not None:
        out[SAM_OPTION_BOX] = json.dumps(list(_check_box(box, SAM_OPTION_BOX)), separators=(",", ":"))
    return out


class SamPrompt(NamedTuple):
    text: str
    points: Tuple[Tuple[float, float], ...]
    labels: Tuple[int, ...]
    box: Optional[Tuple[float, float, float, float]]


def decode_sam_prompt_options(options: Mapping[str, str]) -> SamPrompt:
    """Parse SAM prompt options; malformed values raise ContractError, never ignored."""

    text = options.get(SAM_OPTION_TEXT, "").strip()
    raw_points = options.get(SAM_OPTION_POINTS)
    raw_labels = options.get(SAM_OPTION_LABELS)
    points: Tuple[Tuple[float, float], ...] = ()
    labels: Tuple[int, ...] = ()
    if (raw_points is None) != (raw_labels is None):
        raise ContractError("sam prompt: sam_input_points and sam_input_labels must be sent together")
    if raw_points is not None:
        parsed_points = _loads(raw_points, SAM_OPTION_POINTS)
        parsed_labels = _loads(raw_labels, SAM_OPTION_LABELS)
        if not isinstance(parsed_points, list) or not isinstance(parsed_labels, list):
            raise ContractError("sam prompt: points and labels must be JSON lists")
        if len(parsed_points) != len(parsed_labels):
            raise ContractError("sam prompt: points and labels must have the same length")
        pts = []
        for idx, pt in enumerate(parsed_points):
            if not isinstance(pt, list) or len(pt) != 2:
                raise ContractError(f"sam prompt: point {idx} must be [x, y]")
            pts.append((req_float(pt[0], f"point {idx}.x"), req_float(pt[1], f"point {idx}.y")))
        labs = []
        for idx, lab in enumerate(parsed_labels):
            if isinstance(lab, bool) or lab not in (0, 1):
                raise ContractError(f"sam prompt: label {idx} must be 0 or 1")
            labs.append(int(lab))
        points, labels = tuple(pts), tuple(labs)
    box = None
    if SAM_OPTION_BOX in options:
        parsed_box = _loads(options[SAM_OPTION_BOX], SAM_OPTION_BOX)
        box = _check_box(parsed_box, SAM_OPTION_BOX)
    for key in (SAM_OPTION_CONF, SAM_OPTION_MASK):
        if key in options:
            try:
                value = float(options[key])
            except ValueError as exc:
                raise ContractError(f"sam prompt: {key} must be a number") from exc
            req_float(value, key, minimum=0.0, maximum=1.0)
    return SamPrompt(text=text, points=points, labels=labels, box=box)


def _loads(raw: Any, where: str) -> Any:
    if not isinstance(raw, str):
        raise ContractError(f"{where}: expected a JSON string")
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise ContractError(f"{where}: not valid JSON ({exc})") from exc


def _check_box(box: Any, where: str) -> Tuple[float, float, float, float]:
    vals = float_tuple(box, where, length=4)
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ContractError(f"{where}: needs x_min < x_max and y_min < y_max")
    return vals  # type: ignore[return-value]


# ------------------------------------------------------------ response metadata

META_SESSION_ID = "session_id"
META_TILE_ID = "tile_id"
META_ERROR = "error"
META_ERROR_CODE = "error_code"
META_ERROR_SCOPE = "error_scope"
META_PAYLOAD_FORMAT = "payload_format"
META_BUNDLE_KEYS = "bundle_keys"
META_RESULT_TYPE = "result_type"

ERROR_SCOPES = ("tile", "stream")
PAYLOAD_FORMATS = ("raw", "npz")
RESULT_TYPES = ("segmentation_mask", "bounding_boxes", "embeddings", "raw")
# The v1 server never sends backpressure or resource_exhausted: the host's max_inflight
# window bounds the stream. Both stay in the vocabulary; a host handles them like any other code.
ERROR_CODES = (
    "missing_tile_id",
    "duplicate_tile_id",
    "unknown_session",
    "session_not_open",
    "malformed_payload",
    "malformed_options",
    "chunk_too_large",
    "tile_too_large",
    "backpressure",
    "resource_exhausted",
    "inference_failed",
    "cancelled",
    "internal",
)


# ---------------------------------------------------------------- geometry helpers


def tile_id_for(row: int, col: int) -> str:
    """Canonical tile ID. Receivers must treat tile IDs as opaque strings."""

    return f"r{req_int(row, 'row', minimum=0)}_c{req_int(col, 'col', minimum=0)}"


def pixel_to_map(geotransform: Sequence[float], col: float, row: float) -> Tuple[float, float]:
    gt = geotransform
    return (gt[0] + col * gt[1] + row * gt[2], gt[3] + col * gt[4] + row * gt[5])


def map_to_pixel(geotransform: Sequence[float], x: float, y: float) -> Tuple[float, float]:
    """Inverse of :func:`pixel_to_map`; handles rotated and skewed transforms."""

    gt = geotransform
    det = gt[1] * gt[5] - gt[2] * gt[4]
    if det == 0:
        raise ContractError("geotransform is not invertible")
    dx, dy = x - gt[0], y - gt[3]
    col = (gt[5] * dx - gt[2] * dy) / det
    row = (-gt[4] * dx + gt[1] * dy) / det
    return col, row


@dataclass(frozen=True)
class PixelWindow:
    col_off: int
    row_off: int
    width: int
    height: int

    def __post_init__(self) -> None:
        req_int(self.col_off, "window.col_off", minimum=0)
        req_int(self.row_off, "window.row_off", minimum=0)
        req_int(self.width, "window.width", minimum=1)
        req_int(self.height, "window.height", minimum=1)

    def to_list(self) -> List[int]:
        return [self.col_off, self.row_off, self.width, self.height]

    @classmethod
    def from_list(cls, value: Any, where: str = "window") -> "PixelWindow":
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ContractError(f"{where}: expected [col_off, row_off, width, height]")
        return cls(*value)


def window_polygon(geotransform: Sequence[float], window: PixelWindow) -> Tuple[Tuple[float, float], ...]:
    """Map-space corners of ``window``: upper-left, upper-right, lower-right, lower-left."""

    c0, r0 = window.col_off, window.row_off
    c1, r1 = c0 + window.width, r0 + window.height
    return tuple(pixel_to_map(geotransform, c, r) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1)))


@dataclass(frozen=True)
class TilingSpec:
    """Chip (model input) size, written window and grid step, in input pixels.

    v1 requires ``stride == window`` on both axes so the written windows partition
    the raster exactly; the halo is the chip area around the window, split so the
    extra pixel of an odd difference goes right/bottom.
    """

    chip_width: int
    chip_height: int
    window_width: int
    window_height: int
    stride_x: int
    stride_y: int

    def __post_init__(self) -> None:
        for name in ("chip_width", "chip_height", "window_width", "window_height", "stride_x", "stride_y"):
            req_int(getattr(self, name), f"tiling.{name}", minimum=1)
        if self.window_width > self.chip_width or self.window_height > self.chip_height:
            raise ContractError("tiling: window must not exceed chip")
        if self.stride_x != self.window_width or self.stride_y != self.window_height:
            raise ContractError(
                "tiling: v1 requires stride == window on both axes "
                f"(got stride {self.stride_x}x{self.stride_y}, window {self.window_width}x{self.window_height})"
            )

    @property
    def halo_left(self) -> int:
        return (self.chip_width - self.window_width) // 2

    @property
    def halo_top(self) -> int:
        return (self.chip_height - self.window_height) // 2

    @property
    def halo_right(self) -> int:
        return self.chip_width - self.window_width - self.halo_left

    @property
    def halo_bottom(self) -> int:
        return self.chip_height - self.window_height - self.halo_top

    def to_dict(self) -> Dict[str, int]:
        return {
            "chip_width": self.chip_width,
            "chip_height": self.chip_height,
            "window_width": self.window_width,
            "window_height": self.window_height,
            "stride_x": self.stride_x,
            "stride_y": self.stride_y,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "TilingSpec":
        data = as_mapping(data, "tiling")
        names = ("chip_width", "chip_height", "window_width", "window_height", "stride_x", "stride_y")
        check_fields(data, "tiling", required=names, headered=False)
        return cls(**{name: data[name] for name in names})


@dataclass(frozen=True)
class TileSpec:
    """One manifest entry.

    ``chip_origin`` is the input-grid pixel ``(col, row)`` of the chip's top-left
    pixel and may be negative at the raster edge. ``read_window`` is the part of the
    chip inside the raster (the rest is padding, marked invalid). ``dest_window`` is
    the part of the output grid this tile writes. Prediction pixel ``(r, c)`` maps to
    input pixel ``(chip_origin_row + r, chip_origin_col + c)``.
    """

    tile_id: str
    index: int
    row: int
    col: int
    chip_origin: Tuple[int, int]
    read_window: PixelWindow
    dest_window: PixelWindow
    geometry: Tuple[Tuple[float, float], ...]

    def __post_init__(self) -> None:
        req_str(self.tile_id, "tile.tile_id", non_empty=True)
        req_int(self.index, "tile.index", minimum=0)
        req_int(self.row, "tile.row", minimum=0)
        req_int(self.col, "tile.col", minimum=0)
        if not isinstance(self.chip_origin, tuple) or len(self.chip_origin) != 2:
            raise ContractError("tile.chip_origin: expected (col, row)")
        for v in self.chip_origin:
            req_int(v, "tile.chip_origin")
        if not isinstance(self.read_window, PixelWindow) or not isinstance(self.dest_window, PixelWindow):
            raise ContractError("tile: read_window and dest_window must be PixelWindow")
        if not isinstance(self.geometry, tuple) or len(self.geometry) != 4:
            raise ContractError("tile.geometry: expected 4 corner points")

    @property
    def crop_offset(self) -> Tuple[int, int]:
        """``(col, row)`` inside the prediction where ``dest_window`` starts."""

        return (
            self.dest_window.col_off - self.chip_origin[0],
            self.dest_window.row_off - self.chip_origin[1],
        )

    @property
    def read_offset(self) -> Tuple[int, int]:
        """``(col, row)`` inside the chip where ``read_window`` data is placed."""

        return (
            self.read_window.col_off - self.chip_origin[0],
            self.read_window.row_off - self.chip_origin[1],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tile_id": self.tile_id,
            "index": self.index,
            "row": self.row,
            "col": self.col,
            "chip_origin": list(self.chip_origin),
            "read_window": self.read_window.to_list(),
            "dest_window": self.dest_window.to_list(),
            "geometry": [list(p) for p in self.geometry],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "TileSpec":
        data = as_mapping(data, "tile")
        names = ("tile_id", "index", "row", "col", "chip_origin", "read_window", "dest_window", "geometry")
        check_fields(data, "tile", required=names, headered=False)
        origin = data["chip_origin"]
        if not isinstance(origin, list) or len(origin) != 2:
            raise ContractError("tile.chip_origin: expected [col, row]")
        geometry = data["geometry"]
        if not isinstance(geometry, list):
            raise ContractError("tile.geometry: expected a list of [x, y]")
        return cls(
            tile_id=data["tile_id"],
            index=data["index"],
            row=data["row"],
            col=data["col"],
            chip_origin=(origin[0], origin[1]),
            read_window=PixelWindow.from_list(data["read_window"], "tile.read_window"),
            dest_window=PixelWindow.from_list(data["dest_window"], "tile.dest_window"),
            geometry=tuple(float_tuple(p, "tile.geometry point", length=2) for p in geometry),
        )


def plan_tiles(
    width: int, height: int, tiling: TilingSpec, geotransform: Sequence[float]
) -> Tuple[TileSpec, ...]:
    """Reference tile plan: row-major grid whose written windows partition the raster."""

    req_int(width, "width", minimum=1)
    req_int(height, "height", minimum=1)
    n_cols = math.ceil(width / tiling.stride_x)
    n_rows = math.ceil(height / tiling.stride_y)
    tiles = []
    for row in range(n_rows):
        for col in range(n_cols):
            dx, dy = col * tiling.stride_x, row * tiling.stride_y
            dest = PixelWindow(dx, dy, min(tiling.window_width, width - dx), min(tiling.window_height, height - dy))
            ox, oy = dx - tiling.halo_left, dy - tiling.halo_top
            rx0, ry0 = max(ox, 0), max(oy, 0)
            rx1, ry1 = min(ox + tiling.chip_width, width), min(oy + tiling.chip_height, height)
            tiles.append(
                TileSpec(
                    tile_id=tile_id_for(row, col),
                    index=len(tiles),
                    row=row,
                    col=col,
                    chip_origin=(ox, oy),
                    read_window=PixelWindow(rx0, ry0, rx1 - rx0, ry1 - ry0),
                    dest_window=dest,
                    geometry=window_polygon(geotransform, dest),
                )
            )
    return tuple(tiles)


@dataclass(frozen=True)
class TileManifest:
    """Authoritative host-side tile manifest for one job (immutable for the run)."""

    CONTRACT: ClassVar[str] = "tile_manifest"
    VERSION: ClassVar[int] = 1

    job_id: str
    session_id: str
    crs: str
    geotransform: Tuple[float, float, float, float, float, float]
    width: int
    height: int
    tiling: TilingSpec
    tiles: Tuple[TileSpec, ...]

    def __post_init__(self) -> None:
        where = self.CONTRACT
        req_str(self.job_id, f"{where}.job_id", non_empty=True)
        req_str(self.session_id, f"{where}.session_id", non_empty=True)
        req_str(self.crs, f"{where}.crs")
        object.__setattr__(self, "geotransform", float_tuple(self.geotransform, f"{where}.geotransform", length=6))
        req_int(self.width, f"{where}.width", minimum=1)
        req_int(self.height, f"{where}.height", minimum=1)
        if not isinstance(self.tiling, TilingSpec):
            raise ContractError(f"{where}.tiling: expected TilingSpec")
        object.__setattr__(self, "tiles", tuple(self.tiles))
        expected = plan_tiles(self.width, self.height, self.tiling, self.geotransform)
        if self.tiles != expected:
            raise ContractError(f"{where}.tiles: does not match the v1 tile plan for this grid")

    @classmethod
    def build(
        cls,
        *,
        job_id: str,
        session_id: str,
        crs: str,
        geotransform: Sequence[float],
        width: int,
        height: int,
        tiling: TilingSpec,
    ) -> "TileManifest":
        gt = float_tuple(geotransform, "geotransform", length=6)
        return cls(job_id, session_id, crs, gt, width, height, tiling, plan_tiles(width, height, tiling, gt))

    def tile(self, tile_id: str) -> TileSpec:
        for spec in self.tiles:
            if spec.tile_id == tile_id:
                return spec
        raise KeyError(tile_id)

    def to_wire_manifest(self) -> Dict[str, Any]:
        """Field values for ``inference_pb2.TileManifest`` in OpenSessionRequest."""

        return {
            "total_tiles": len(self.tiles),
            "tile_h": self.tiling.chip_height,
            "tile_w": self.tiling.chip_width,
            "stride_h": self.tiling.stride_y,
            "stride_w": self.tiling.stride_x,
            "window_h": self.tiling.window_height,
            "window_w": self.tiling.window_width,
            "geotransform": list(self.geotransform),
            "crs": self.crs,
        }

    def to_dict(self) -> Dict[str, Any]:
        out = header(self.CONTRACT, self.VERSION)
        out.update(
            job_id=self.job_id,
            session_id=self.session_id,
            crs=self.crs,
            geotransform=list(self.geotransform),
            width=self.width,
            height=self.height,
            tiling=self.tiling.to_dict(),
            tiles=[t.to_dict() for t in self.tiles],
        )
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TileManifest":
        check_header(data, cls.CONTRACT, cls.VERSION)
        names = ("job_id", "session_id", "crs", "geotransform", "width", "height", "tiling", "tiles")
        check_fields(data, cls.CONTRACT, required=names)
        if not isinstance(data["tiles"], list):
            raise ContractError(f"{cls.CONTRACT}.tiles: expected a list")
        return cls(
            job_id=data["job_id"],
            session_id=data["session_id"],
            crs=data["crs"],
            geotransform=data["geotransform"],
            width=data["width"],
            height=data["height"],
            tiling=TilingSpec.from_dict(data["tiling"]),
            tiles=tuple(TileSpec.from_dict(t) for t in data["tiles"]),
        )


__all__ = [
    "CONTEXT_BATCH_SIZE",
    "CONTEXT_SESSION_ID",
    "CONTEXT_TILE_ID",
    "DecodedContext",
    "ERROR_CODES",
    "ERROR_SCOPES",
    "META_BUNDLE_KEYS",
    "META_ERROR",
    "META_ERROR_CODE",
    "META_ERROR_SCOPE",
    "META_PAYLOAD_FORMAT",
    "META_RESULT_TYPE",
    "META_SESSION_ID",
    "META_TILE_ID",
    "PAYLOAD_FORMATS",
    "PixelWindow",
    "RESERVED_CONTEXT_KEYS",
    "RESULT_TYPES",
    "SAM_OPTION_BOX",
    "SAM_OPTION_CONF",
    "SAM_OPTION_LABELS",
    "SAM_OPTION_MASK",
    "SAM_OPTION_POINTS",
    "SAM_OPTION_TEXT",
    "SESSION_CONTROL_OPTION_KEYS",
    "STREAM_CONTEXT_CAPABILITY",
    "STREAM_CONTEXT_VERSION",
    "STREAM_PROTOCOL_VERSION",
    "SamPrompt",
    "TERMINAL_TILE_STATES",
    "TILE_OPTION_PREFIX",
    "TILE_STATES",
    "TILE_TRANSITIONS",
    "TileManifest",
    "TileSpec",
    "TilingSpec",
    "decode_sam_prompt_options",
    "decode_tile_context",
    "effective_tile_options",
    "encode_sam_prompt_options",
    "encode_tile_context",
    "map_to_pixel",
    "pixel_to_map",
    "plan_tiles",
    "tile_id_for",
    "tile_transition_allowed",
    "validate_option_name",
    "window_polygon",
]
