# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Decode one ``StreamPredictResponse`` into arrays on the chip grid (host NumPy only).

Response layout: the backend dispatcher ``shape_result``; metadata keys in ``contracts.tiles``.
``payload_format=raw`` carries one little-endian array described by ``shape`` and
``dtype``; ``payload_format=npz`` carries an NPZ tensor bundle whose names are
``bundle_keys`` (``mask``, ``confidence``, ``embeddings``, ``detections``), unpacked
with the PIL-free ``nxmndr.tensor_bundle`` codec passed in by the caller.

Result families and what the host writes (explicit rules; anything else is a
decode error for that tile, never silently resized or reinterpreted):

- ``segmentation_mask`` ``[H, W]``: a class map (``labels``). When the model is an
  instance model (a SAM 3 response, marked by ``sam_prompt``, or an Ultralytics
  YOLO selection) a ``[H, W]`` mask is one binary instance (``instances``).
- ``segmentation_mask`` ``[N, H, W]``: ``N`` instance masks (``instances``). ``N``
  may be 0: a valid empty result.
- ``raw`` with ``C`` values (``[C]`` or ``[1, C]``): classification; the class with
  the highest score fills the chip (``labels``).
- ``raw`` ``[H, W]``: integer values are ``labels``, float values are ``values``.
- ``raw`` ``[C, H, W]`` or ``[1, C, H, W]`` float: per-pixel argmax (``labels``).
- ``bounding_boxes`` ``[K, 6]``: ``batch_index, class_id, x_min, y_min, x_max, y_max``
  in chip pixels, inclusive pixel indices (``boxes``).
- ``embeddings`` (bundle key ``embeddings``): kept per tile (``embeddings``).

Spatial outputs must have the chip's height and width (placement invariant,
``core.tiling.crop_to_dest``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional

KIND_LABELS = "labels"          # uint16 class or value map
KIND_INSTANCES = "instances"    # instance masks; the job assigns unique IDs
KIND_VALUES = "values"          # float32 per-pixel values
KIND_BOXES = "boxes"
KIND_EMBEDDINGS = "embeddings"


class DecodeError(ValueError):
    """The response cannot be turned into a result for its tile."""


@dataclass
class DecodedTile:
    kind: str
    # labels / values: [H, W]; instances: [N, H, W] bool
    array: Any = None
    confidence: Any = None      # [H, W] float32 or None
    embeddings: Any = None
    boxes: Any = None           # [K, 6] float32
    metadata: Dict[str, str] = field(default_factory=dict)


def _np():
    import numpy

    return numpy


def raw_array(output: bytes, shape, dtype: str):
    """The wire array (little-endian, C order) as a host NumPy array."""

    np = _np()
    try:
        dt = np.dtype(dtype).newbyteorder("<")
    except TypeError as exc:
        raise DecodeError(f"unknown dtype {dtype!r}") from exc
    dims = tuple(int(d) for d in shape)
    expected = int(np.prod(dims, dtype=np.int64)) * dt.itemsize
    if len(output) != expected:
        raise DecodeError(f"payload has {len(output)} bytes, shape {list(dims)} {dt.name} needs {expected}")
    return np.frombuffer(output, dtype=dt).reshape(dims).astype(dt.newbyteorder("="), copy=False)


class ResultDecoder:
    """Stateless per-tile decoding for one job's chip size."""

    def __init__(
        self,
        *,
        chip_height: int,
        chip_width: int,
        instance_model: bool = False,
        unpack_bundle: Optional[Callable[[bytes], Mapping[str, Any]]] = None,
    ) -> None:
        self.chip = (int(chip_height), int(chip_width))
        self.instance_model = bool(instance_model)
        self._unpack = unpack_bundle

    def decode(self, *, output: bytes, shape, dtype: str, metadata: Mapping[str, str]) -> DecodedTile:
        meta = dict(metadata)
        result_type = meta.get("result_type", "raw")
        payload = meta.get("payload_format", "raw")
        instance = self.instance_model or "sam_prompt" in meta
        if payload == "npz":
            if self._unpack is None:
                raise DecodeError("npz payload but no tensor bundle codec")
            bundle = dict(self._unpack(bytes(output)))
            expected = [k for k in meta.get("bundle_keys", "").split(",") if k]
            missing = [k for k in expected if k not in bundle]
            if missing:
                raise DecodeError(f"npz bundle is missing {missing}")
            decoded = self._from_bundle(bundle, result_type, instance)
        elif payload == "raw":
            arr = raw_array(output, shape, dtype)
            decoded = self._from_array(arr, result_type, instance)
        else:
            raise DecodeError(f"unknown payload_format {payload!r}")
        decoded.metadata = meta
        return decoded

    # ------------------------------------------------------------------ families

    def _from_bundle(self, bundle, result_type, instance) -> DecodedTile:
        if "mask" in bundle:
            decoded = self._segmentation(bundle["mask"], instance)
            if "confidence" in bundle:
                decoded.confidence = self._confidence(bundle["confidence"])
        elif "detections" in bundle:
            decoded = self._boxes(bundle["detections"])
        elif "embeddings" in bundle:
            decoded = DecodedTile(KIND_EMBEDDINGS)
        else:
            raise DecodeError(f"npz bundle has no known array ({sorted(bundle)})")
        if "embeddings" in bundle:
            decoded.embeddings = _np().ascontiguousarray(bundle["embeddings"])
        return decoded

    def _from_array(self, arr, result_type, instance) -> DecodedTile:
        np = _np()
        if result_type == "segmentation_mask":
            return self._segmentation(arr, instance)
        if result_type == "bounding_boxes":
            return self._boxes(arr)
        if result_type == "embeddings":
            return DecodedTile(KIND_EMBEDDINGS, embeddings=np.ascontiguousarray(arr))
        # raw: drop leading batch dimensions of size 1, then try the spatial forms first
        h, w = self.chip
        core = arr
        while core.ndim > 2 and core.shape[0] == 1:
            core = core[0]
        if core.ndim == 2 and core.shape == (h, w):
            if core.dtype.kind in "iub":
                return DecodedTile(KIND_LABELS, array=self._as_labels(core))
            return DecodedTile(KIND_VALUES, array=core.astype(np.float32))
        if core.ndim == 3 and core.shape[1:] == (h, w) and core.dtype.kind == "f":
            return DecodedTile(KIND_LABELS, array=np.argmax(core, axis=0).astype(np.uint16))
        if core.ndim == 1 or (core.ndim == 2 and core.shape[0] == 1):
            scores = core.reshape(-1)
            if scores.size == 0:
                raise DecodeError("empty classification output")
            label = int(np.argmax(scores))
            return DecodedTile(KIND_LABELS, array=np.full((h, w), label, dtype=np.uint16))
        if core.ndim >= 2:
            self._check_hw(core.shape[-2:])
        raise DecodeError(f"unsupported raw output shape {list(arr.shape)} {arr.dtype}")

    def _segmentation(self, mask, instance) -> DecodedTile:
        np = _np()
        mask = np.asarray(mask)
        if mask.ndim == 2:
            self._check_hw(mask.shape)
            if instance:
                return DecodedTile(KIND_INSTANCES, array=self._binary(mask)[None, :, :])
            return DecodedTile(KIND_LABELS, array=self._as_labels(mask))
        if mask.ndim == 3:
            if mask.shape[0] == 0:
                return DecodedTile(KIND_INSTANCES, array=np.zeros((0,) + self.chip, dtype=bool))
            self._check_hw(mask.shape[1:])
            return DecodedTile(KIND_INSTANCES, array=self._binary(mask))
        raise DecodeError(f"unsupported segmentation mask shape {list(mask.shape)}")

    def _boxes(self, boxes) -> DecodedTile:
        np = _np()
        arr = np.asarray(boxes, dtype=np.float32)
        if arr.size == 0:
            arr = arr.reshape(0, 6)
        if arr.ndim != 2 or arr.shape[1] != 6:
            raise DecodeError(f"bounding boxes must be [K, 6], got {list(arr.shape)}")
        return DecodedTile(KIND_BOXES, boxes=arr)

    def _confidence(self, conf):
        np = _np()
        conf = np.asarray(conf, dtype=np.float32)
        if conf.ndim == 3:
            conf = conf.max(axis=0) if conf.shape[0] else np.zeros(self.chip, dtype=np.float32)
        self._check_hw(conf.shape)
        return conf

    # ------------------------------------------------------------------ helpers

    def _check_hw(self, hw) -> None:
        if tuple(int(v) for v in hw) != self.chip:
            raise DecodeError(
                f"spatial output {list(hw)} does not match the {self.chip[0]}x{self.chip[1]} chip; "
                "only chip-sized spatial outputs can be placed"
            )

    @staticmethod
    def _binary(mask):
        return mask > 0.5 if mask.dtype.kind == "f" else mask != 0

    @staticmethod
    def _as_labels(arr):
        np = _np()
        if arr.dtype.kind == "f":
            arr = np.rint(arr)
        if arr.size and (arr.min() < 0 or arr.max() > 65535):
            raise DecodeError("class labels outside 0..65535")
        return arr.astype(np.uint16)


def assign_instance_ids(instances, valid, next_id: int):
    """Label map (uint32) for a cropped ``[N, h, w]`` instance stack; later masks win overlaps.

    Only instances with at least one valid pixel in the crop get an ID, taken in
    order from ``next_id``. Returns ``(labels, next_id)``.
    """

    np = _np()
    labels = np.zeros(instances.shape[1:], dtype=np.uint32)
    for mask in instances:
        sel = mask & valid
        if sel.any():
            labels[sel] = next_id
            next_id += 1
    return labels, next_id


__all__ = [
    "DecodeError",
    "DecodedTile",
    "KIND_BOXES",
    "KIND_EMBEDDINGS",
    "KIND_INSTANCES",
    "KIND_LABELS",
    "KIND_VALUES",
    "ResultDecoder",
    "assign_instance_ids",
    "raw_array",
]
