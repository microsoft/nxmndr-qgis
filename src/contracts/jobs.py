# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""JobRequest v1, JobEvent v1 and the job event state machine.

A job is owned by QGIS. ``tiled_inference`` jobs never cross the process-control
channel: QGIS turns them into one canonical gRPC session. Only the helper
operations (model catalog, cloud image edit, processing helper) are sent to the
worker, inside a WorkerCommand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Mapping, Optional, Tuple

from .common import (
    ContractError,
    as_mapping,
    check_fields,
    check_header,
    decode_float,
    encode_float,
    float_tuple,
    header,
    req_bool,
    req_float,
    req_int,
    req_str,
    str_map,
)
from .selection import ModelSelection, ProviderConfig
from .tiles import (
    RESERVED_CONTEXT_KEYS,
    STREAM_PROTOCOL_VERSION,
    TILE_OPTION_PREFIX,
    TILE_STATES,
    TilingSpec,
    tile_transition_allowed,
)

INPUT_MODES = ("native", "rendered")
SAMPLE_DTYPES = (
    "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64", "float32", "float64",
)
OPERATIONS = ("tiled_inference", "model_catalog", "cloud_image_edit", "processing_helper")
HELPER_OPERATIONS = ("model_catalog", "cloud_image_edit", "processing_helper")
COORDINATE_SPACES = ("map", "pixel")
EMPTY_TILE_POLICIES = ("skip", "unprompted")
OUTPUT_ROLES = ("prediction", "confidence", "embedding", "instances", "vector", "quick_labels")
OUTPUT_METADATA_KEYS = (
    "job_id", "provider_id", "model_locator", "model_format", "task", "input_mode", "created_utc",
)
# JobEvent is produced and read only inside the plugin, so output_progress joined v1
# without a version bump.
JOB_EVENT_KINDS = ("started", "progress", "tile_state", "output_progress", "result", "error", "cancelled")
TERMINAL_JOB_EVENT_KINDS = frozenset({"result", "error", "cancelled"})
# output_progress: the raster output a written tile went to,
# keyed by the output's role; ``message`` is a JSON object whose ``kind`` follows the role.
OUTPUT_PROGRESS_KINDS = {"prediction": ("labels", "values"), "instances": ("instances",), "confidence": ("confidence",)}
# Bound on ``label_values`` in an output_progress message, so the event stays small; the
# producer lists at most inference.io.PALETTE_MAX_CLASSES (256) values and null beyond.
OUTPUT_PROGRESS_MAX_LABEL_VALUES = 512


@dataclass(frozen=True)
class InputDescriptor:
    """The raster grid and sample semantics a job reads.

    ``native``: model input is the source's own samples (requested bands, dtype,
    grid, nodata; scale/offset only if ``apply_scale_offset``). ``rendered``: model
    input is the rendered map image on the declared grid; samples are uint8.
    ``dtype`` is the dtype of the chip handed to the model. ``nodata`` may be NaN
    (encoded as the string "nan").
    """

    mode: str
    source_uri: str
    provider_key: str
    crs: str
    geotransform: Tuple[float, float, float, float, float, float]
    width: int
    height: int
    bands: Tuple[int, ...]
    dtype: str
    nodata: Optional[float] = None
    apply_scale_offset: bool = False

    def __post_init__(self) -> None:
        where = "input"
        req_str(self.mode, f"{where}.mode", choices=INPUT_MODES)
        req_str(self.source_uri, f"{where}.source_uri", non_empty=True)
        req_str(self.provider_key, f"{where}.provider_key", non_empty=True)
        req_str(self.crs, f"{where}.crs")
        object.__setattr__(self, "geotransform", float_tuple(self.geotransform, f"{where}.geotransform", length=6))
        req_int(self.width, f"{where}.width", minimum=1)
        req_int(self.height, f"{where}.height", minimum=1)
        bands = tuple(self.bands) if isinstance(self.bands, (list, tuple)) else None
        if not bands:
            raise ContractError(f"{where}.bands: expected a non-empty list of 1-based band numbers")
        for b in bands:
            req_int(b, f"{where}.bands", minimum=1)
        object.__setattr__(self, "bands", bands)
        req_str(self.dtype, f"{where}.dtype", choices=SAMPLE_DTYPES)
        if self.nodata is not None:
            if isinstance(self.nodata, bool) or not isinstance(self.nodata, (int, float)):
                raise ContractError(f"{where}.nodata: expected a number or None")
            object.__setattr__(self, "nodata", float(self.nodata))
        req_bool(self.apply_scale_offset, f"{where}.apply_scale_offset")
        if self.mode == "rendered" and self.dtype != "uint8":
            raise ContractError(f"{where}: rendered input must be uint8")
        if self.apply_scale_offset and self.dtype not in ("float32", "float64"):
            raise ContractError(f"{where}: apply_scale_offset needs a float32/float64 chip dtype")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "source_uri": self.source_uri,
            "provider_key": self.provider_key,
            "crs": self.crs,
            "geotransform": list(self.geotransform),
            "width": self.width,
            "height": self.height,
            "bands": list(self.bands),
            "dtype": self.dtype,
            "nodata": encode_float(self.nodata),
            "apply_scale_offset": self.apply_scale_offset,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "InputDescriptor":
        data = as_mapping(data, "input")
        required = ("mode", "source_uri", "provider_key", "crs", "geotransform", "width", "height", "bands", "dtype")
        check_fields(data, "input", required=required, optional=("nodata", "apply_scale_offset"), headered=False)
        kwargs = {name: data[name] for name in required}
        kwargs["nodata"] = decode_float(data.get("nodata"), "input.nodata")
        kwargs["apply_scale_offset"] = data.get("apply_scale_offset", False)
        return cls(**kwargs)


@dataclass(frozen=True)
class PromptPoint:
    x: float
    y: float
    label: int  # 1 positive, 0 negative

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", req_float(self.x, "prompt.point.x"))
        object.__setattr__(self, "y", req_float(self.y, "prompt.point.y"))
        if isinstance(self.label, bool) or self.label not in (0, 1):
            raise ContractError(f"prompt.point.label: {self.label!r} must be 0 or 1")


@dataclass(frozen=True)
class PromptSet:
    """One object prompt. ``coordinate_space`` "map" = input CRS units; "pixel" =
    input-grid pixel coordinates (x = column, y = row, origin at the top-left
    corner). ``empty_tile_policy`` says what a tile with no relevant geometric
    prompt does: "skip" (tile ends cancelled with a reason) or "unprompted"."""

    text: str = ""
    points: Tuple[PromptPoint, ...] = ()
    box: Optional[Tuple[float, float, float, float]] = None
    coordinate_space: str = "map"
    empty_tile_policy: str = "skip"

    def __post_init__(self) -> None:
        req_str(self.text, "prompt.text")
        pts = tuple(self.points)
        for p in pts:
            if not isinstance(p, PromptPoint):
                raise ContractError("prompt.points: expected PromptPoint items")
        object.__setattr__(self, "points", pts)
        if self.box is not None:
            box = float_tuple(self.box, "prompt.box", length=4)
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ContractError("prompt.box: needs x_min < x_max and y_min < y_max")
            object.__setattr__(self, "box", box)
        req_str(self.coordinate_space, "prompt.coordinate_space", choices=COORDINATE_SPACES)
        req_str(self.empty_tile_policy, "prompt.empty_tile_policy", choices=EMPTY_TILE_POLICIES)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "points": [[p.x, p.y, p.label] for p in self.points],
            "box": list(self.box) if self.box is not None else None,
            "coordinate_space": self.coordinate_space,
            "empty_tile_policy": self.empty_tile_policy,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "PromptSet":
        data = as_mapping(data, "prompt")
        check_fields(
            data, "prompt",
            optional=("text", "points", "box", "coordinate_space", "empty_tile_policy"),
            headered=False,
        )
        raw_points = data.get("points", [])
        if not isinstance(raw_points, list):
            raise ContractError("prompt.points: expected a list of [x, y, label]")
        points = []
        for idx, item in enumerate(raw_points):
            if not isinstance(item, list) or len(item) != 3:
                raise ContractError(f"prompt.points[{idx}]: expected [x, y, label]")
            points.append(PromptPoint(item[0], item[1], item[2]))
        return cls(
            text=data.get("text", ""),
            points=tuple(points),
            box=data.get("box"),
            coordinate_space=data.get("coordinate_space", "map"),
            empty_tile_policy=data.get("empty_tile_policy", "skip"),
        )


@dataclass(frozen=True)
class OutputRef:
    """An output file produced by the QGIS assembler or a helper: finalized on a ``result``
    event, still being written on an ``output_progress`` event."""

    path: str
    role: str
    metadata: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        req_str(self.path, "output.path", non_empty=True)
        req_str(self.role, "output.role", choices=OUTPUT_ROLES)
        meta = str_map(self.metadata, "output.metadata")
        unknown = sorted(set(meta) - set(OUTPUT_METADATA_KEYS))
        if unknown:
            raise ContractError(f"output.metadata: unknown key(s) {unknown}")
        object.__setattr__(self, "metadata", meta)

    def to_dict(self) -> Dict[str, Any]:
        return {"path": self.path, "role": self.role, "metadata": dict(self.metadata)}

    @classmethod
    def from_dict(cls, data: Any) -> "OutputRef":
        data = as_mapping(data, "output")
        check_fields(data, "output", required=("path", "role"), optional=("metadata",), headered=False)
        return cls(path=data["path"], role=data["role"], metadata=data.get("metadata", {}))


def _check_request_options(options: Mapping[str, str], where: str) -> Dict[str, str]:
    out = str_map(options, where)
    for key in out:
        if key in RESERVED_CONTEXT_KEYS or key.startswith(TILE_OPTION_PREFIX):
            raise ContractError(f"{where}: {key!r} is reserved for the stream context")
    return out


@dataclass(frozen=True)
class JobRequest:
    """QGIS-owned job configuration.

    ``options`` are request-wide inference options with the same names as
    ``PredictRequest.options`` (unprefixed). ``protocol_version`` is the tile stream
    contract version the job needs from the server.
    """

    CONTRACT: ClassVar[str] = "job_request"
    VERSION: ClassVar[int] = 1

    job_id: str
    operation: str
    output_dir: str = ""
    model: Optional[ModelSelection] = None
    provider: Optional[ProviderConfig] = None
    input: Optional[InputDescriptor] = None
    tiling: Optional[TilingSpec] = None
    prompts: Optional[PromptSet] = None
    options: Dict[str, str] = field(default_factory=dict)
    protocol_version: int = STREAM_PROTOCOL_VERSION

    def __post_init__(self) -> None:
        where = self.CONTRACT
        req_str(self.job_id, f"{where}.job_id", non_empty=True)
        req_str(self.operation, f"{where}.operation", choices=OPERATIONS)
        req_str(self.output_dir, f"{where}.output_dir")
        if req_int(self.protocol_version, f"{where}.protocol_version") != STREAM_PROTOCOL_VERSION:
            raise ContractError(f"{where}.protocol_version: this reader supports {STREAM_PROTOCOL_VERSION}")
        for name, typ in (("model", ModelSelection), ("provider", ProviderConfig), ("input", InputDescriptor),
                          ("tiling", TilingSpec), ("prompts", PromptSet)):
            value = getattr(self, name)
            if value is not None and not isinstance(value, typ):
                raise ContractError(f"{where}.{name}: expected {typ.__name__}")
        object.__setattr__(self, "options", _check_request_options(self.options, f"{where}.options"))

        op = self.operation
        if op == "tiled_inference":
            self._require(("model", "provider", "input", "tiling"))
            req_str(self.output_dir, f"{where}.output_dir", non_empty=True)
            if self.provider.compute_kind == "cloud":
                raise ContractError(f"{where}: tiled_inference runs on a local or remote provider, not cloud")
        elif op == "cloud_image_edit":
            self._require(("provider", "input"))
            req_str(self.output_dir, f"{where}.output_dir", non_empty=True)
            if self.provider.compute_kind != "cloud":
                raise ContractError(f"{where}: cloud_image_edit needs a cloud provider")
            if self.input.mode != "rendered":
                raise ContractError(f"{where}: cloud_image_edit input must be rendered")
            self._forbid(("tiling", "model"))
        elif op == "processing_helper":
            self._require(("input",))
            req_str(self.output_dir, f"{where}.output_dir", non_empty=True)
            req_str(self.options.get("helper", ""), f"{where}.options['helper']", non_empty=True)
            self._forbid(("tiling", "model", "provider", "prompts"))
        elif op == "model_catalog":
            self._forbid(("input", "tiling", "prompts", "model"))

    def _require(self, names) -> None:
        for name in names:
            if getattr(self, name) is None:
                raise ContractError(f"{self.CONTRACT}: {self.operation} requires {name}")

    def _forbid(self, names) -> None:
        for name in names:
            if getattr(self, name) is not None:
                raise ContractError(f"{self.CONTRACT}: {self.operation} does not take {name}")

    def to_dict(self) -> Dict[str, Any]:
        out = header(self.CONTRACT, self.VERSION)
        out.update(
            job_id=self.job_id,
            operation=self.operation,
            protocol_version=self.protocol_version,
            output_dir=self.output_dir,
            model=self.model.to_dict() if self.model else None,
            provider=self.provider.to_dict() if self.provider else None,
            input=self.input.to_dict() if self.input else None,
            tiling=self.tiling.to_dict() if self.tiling else None,
            prompts=self.prompts.to_dict() if self.prompts else None,
            options=dict(self.options),
        )
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "JobRequest":
        check_header(data, cls.CONTRACT, cls.VERSION)
        check_fields(
            data, cls.CONTRACT,
            required=("job_id", "operation"),
            optional=("protocol_version", "output_dir", "model", "provider", "input", "tiling", "prompts", "options"),
        )

        def sub(name, parser):
            value = data.get(name)
            return None if value is None else parser(value)

        return cls(
            job_id=data["job_id"],
            operation=data["operation"],
            protocol_version=data.get("protocol_version", STREAM_PROTOCOL_VERSION),
            output_dir=data.get("output_dir", ""),
            model=sub("model", ModelSelection.from_dict),
            provider=sub("provider", ProviderConfig.from_dict),
            input=sub("input", InputDescriptor.from_dict),
            tiling=sub("tiling", TilingSpec.from_dict),
            prompts=sub("prompts", PromptSet.from_dict),
            options=data.get("options", {}),
        )


@dataclass(frozen=True)
class JobEvent:
    """Normalized QGIS-side job event. ``seq`` increases strictly within a job."""

    CONTRACT: ClassVar[str] = "job_event"
    VERSION: ClassVar[int] = 1

    job_id: str
    seq: int
    kind: str
    session_id: str = ""
    tile_id: str = ""
    tile_state: str = ""
    progress: Optional[float] = None
    message: str = ""
    error_code: str = ""
    outputs: Tuple[OutputRef, ...] = ()

    def __post_init__(self) -> None:
        where = self.CONTRACT
        req_str(self.job_id, f"{where}.job_id", non_empty=True)
        req_int(self.seq, f"{where}.seq", minimum=0)
        req_str(self.kind, f"{where}.kind", choices=JOB_EVENT_KINDS)
        for name in ("session_id", "tile_id", "tile_state", "message", "error_code"):
            req_str(getattr(self, name), f"{where}.{name}")
        outs = tuple(self.outputs)
        for o in outs:
            if not isinstance(o, OutputRef):
                raise ContractError(f"{where}.outputs: expected OutputRef items")
        object.__setattr__(self, "outputs", outs)
        if self.progress is not None:
            object.__setattr__(
                self, "progress", req_float(self.progress, f"{where}.progress", minimum=0.0, maximum=1.0)
            )

        kind = self.kind
        if kind == "tile_state":
            req_str(self.tile_id, f"{where}.tile_id", non_empty=True)
            req_str(self.tile_state, f"{where}.tile_state", choices=TILE_STATES)
        elif self.tile_id or self.tile_state:
            raise ContractError(f"{where}: tile_id/tile_state only on tile_state events")
        if kind == "progress" and self.progress is None:
            raise ContractError(f"{where}: progress event needs progress")
        if kind != "progress" and self.progress is not None:
            raise ContractError(f"{where}: progress only on progress events")
        if kind == "error":
            req_str(self.message, f"{where}.message", non_empty=True)
        if kind == "output_progress":
            _check_output_progress(outs, self.message, where)
        elif kind != "result" and outs:
            raise ContractError(f"{where}: outputs only on result and output_progress events")

    @property
    def is_terminal(self) -> bool:
        return self.kind in TERMINAL_JOB_EVENT_KINDS

    def to_dict(self) -> Dict[str, Any]:
        out = header(self.CONTRACT, self.VERSION)
        out.update(
            job_id=self.job_id,
            seq=self.seq,
            kind=self.kind,
            session_id=self.session_id,
            tile_id=self.tile_id,
            tile_state=self.tile_state,
            progress=self.progress,
            message=self.message,
            error_code=self.error_code,
            outputs=[o.to_dict() for o in self.outputs],
        )
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "JobEvent":
        check_header(data, cls.CONTRACT, cls.VERSION)
        optional = ("session_id", "tile_id", "tile_state", "progress", "message", "error_code", "outputs")
        check_fields(data, cls.CONTRACT, required=("job_id", "seq", "kind"), optional=optional)
        outputs = data.get("outputs", [])
        if not isinstance(outputs, list):
            raise ContractError(f"{cls.CONTRACT}.outputs: expected a list")
        return cls(
            job_id=data["job_id"],
            seq=data["seq"],
            kind=data["kind"],
            session_id=data.get("session_id", ""),
            tile_id=data.get("tile_id", ""),
            tile_state=data.get("tile_state", ""),
            progress=data.get("progress"),
            message=data.get("message", ""),
            error_code=data.get("error_code", ""),
            outputs=tuple(OutputRef.from_dict(o) for o in outputs),
        )


def _check_output_progress(outputs: Tuple[OutputRef, ...], message: str, where: str) -> None:
    """One raster OutputRef and a JSON message ``{"kind", "tiles_written", ...}``."""

    if len(outputs) != 1 or outputs[0].role not in OUTPUT_PROGRESS_KINDS:
        raise ContractError(f"{where}: output_progress carries one prediction, instances or confidence output")
    try:
        info = json.loads(message)
    except ValueError as exc:
        raise ContractError(f"{where}.message: output_progress needs a JSON object ({exc})") from exc
    if not isinstance(info, dict):
        raise ContractError(f"{where}.message: output_progress needs a JSON object")
    kind = info.get("kind")
    extra = {"labels": ("label_values",), "instances": ("instance_count",)}.get(kind, ())
    check_fields(info, f"{where}.message", required=("kind", "tiles_written") + extra, headered=False)
    req_str(kind, f"{where}.message.kind", choices=OUTPUT_PROGRESS_KINDS[outputs[0].role])
    req_int(info["tiles_written"], f"{where}.message.tiles_written", minimum=1)
    if kind == "instances":
        req_int(info["instance_count"], f"{where}.message.instance_count", minimum=0)
    if kind == "labels" and info["label_values"] is not None:
        values = info["label_values"]
        if not isinstance(values, list) or len(values) > OUTPUT_PROGRESS_MAX_LABEL_VALUES:
            raise ContractError(f"{where}.message.label_values: a list of at most "
                                f"{OUTPUT_PROGRESS_MAX_LABEL_VALUES} values, or null")
        for value in values:
            req_int(value, f"{where}.message.label_values", minimum=0)
        if values != sorted(set(values)):
            raise ContractError(f"{where}.message.label_values: sorted distinct values")


class JobEventGuard:
    """Consumer-side filter for one job's events.

    ``accept`` returns False (and changes nothing) for: another job's event, a seq
    not greater than the last accepted one, anything after the terminal event, an
    illegal tile transition, or a repeat of a tile's current state.
    """

    def __init__(self, job_id: str) -> None:
        self.job_id = req_str(job_id, "job_id", non_empty=True)
        self._last_seq = -1
        self._terminal: Optional[str] = None
        self._tiles: Dict[str, str] = {}

    @property
    def terminal(self) -> Optional[str]:
        return self._terminal

    def tile_state(self, tile_id: str) -> str:
        return self._tiles.get(tile_id, "pending")

    def tile_states(self) -> Dict[str, str]:
        return dict(self._tiles)

    def accept(self, event: JobEvent) -> bool:
        if event.job_id != self.job_id or self._terminal is not None or event.seq <= self._last_seq:
            return False
        if event.kind == "tile_state":
            previous = self._tiles.get(event.tile_id, "pending")
            if event.tile_state == previous or not tile_transition_allowed(previous, event.tile_state):
                return False
            self._tiles[event.tile_id] = event.tile_state
        if event.is_terminal:
            self._terminal = event.kind
        self._last_seq = event.seq
        return True


__all__ = [
    "COORDINATE_SPACES",
    "EMPTY_TILE_POLICIES",
    "HELPER_OPERATIONS",
    "INPUT_MODES",
    "InputDescriptor",
    "JOB_EVENT_KINDS",
    "JobEvent",
    "JobEventGuard",
    "JobRequest",
    "OPERATIONS",
    "OUTPUT_METADATA_KEYS",
    "OUTPUT_PROGRESS_KINDS",
    "OUTPUT_PROGRESS_MAX_LABEL_VALUES",
    "OUTPUT_ROLES",
    "OutputRef",
    "PromptPoint",
    "PromptSet",
    "SAMPLE_DTYPES",
    "TERMINAL_JOB_EVENT_KINDS",
]
