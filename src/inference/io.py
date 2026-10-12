# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Job outputs: written incrementally by the job thread, attached as layers on the main thread.

``OutputSet`` is used by the job's background task. It owns its writers, knows
nothing about QGIS layers or the project, and returns finished file paths as
``contracts.OutputRef`` values. Only the main-thread functions below change
``QgsProject``, and they refuse to run off the main thread (plan item 4, CONTRACTS.md
7): ``attach_job_outputs`` after a terminal result, and, while the job runs,
``attach_provisional_output`` / ``style_provisional_layer`` for a raster output its
``output_progress`` events name, ``detach_provisional_outputs`` when the job is
cancelled or fails (decision 51).

Output rules:

- Label maps (class values) are ``uint16``; instance maps are ``uint32`` with IDs
  unique within the job, assigned in the order tiles are written; per-pixel values
  are ``float32``. All are GeoTIFFs on the input grid (same CRS and affine
  transform, including rotation) with an internal mask: a pixel is valid only when
  its tile succeeded and its input pixel was valid.
- Confidence (``return_confidence``) is a second ``float32`` GeoTIFF with the same mask.
- Detections become a GeoPackage polygon layer in the input CRS. A box belongs to
  the tile whose dest window contains its centre, so a box seen by two chips is
  written once. Box coordinates are inclusive pixel indices (the server derives
  them from masks), so a box covers ``[x_min, x_max + 1) x [y_min, y_max + 1)``.
- Embeddings are stored per tile (``<tile_id>.npy``) with a ``manifest.json``.
- A tile is written to all of its outputs or to none (CONTRACTS.md decision 40):
  when one writer fails after others took the tile, every output the tile touched
  invalidates it again, so no output keeps valid pixels, detections or embeddings
  of a tile shown as ``error``. When that invalidation fails, ``write`` raises
  ``OutputInvalidationError`` and the job must fail.
- GeoTIFFs are written at their final path, marked partial (``NXMNDR_PARTIAL=1``)
  until ``finalize`` and flushed after every tile, so a layer can show them while the
  job runs (decision 51); the GeoPackage and the embeddings directory are written
  under a temporary name and renamed on ``finalize``. ``abort`` deletes everything
  (cancelled and failed jobs leave no output).
"""

from __future__ import annotations

import datetime
import os
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..contracts import JobRequest, OutputRef, TileManifest, TileSpec, pixel_to_map
from ..core.decode import (
    DecodeError,
    DecodedTile,
    KIND_BOXES,
    KIND_INSTANCES,
    KIND_LABELS,
    KIND_VALUES,
    assign_instance_ids,
)
from ..core.tiling import EmbeddingWriter, GdalRasterWriter, OgrPolygonWriter, aligned_block_size, crop_to_dest

RASTER_DTYPES = {KIND_LABELS: "uint16", KIND_INSTANCES: "uint32", KIND_VALUES: "float32"}
RASTER_ROLES = {KIND_LABELS: "prediction", KIND_INSTANCES: "instances", KIND_VALUES: "prediction"}
LABEL_VALUES_KEY = "NXMNDR_LABEL_VALUES"
# Number of instance IDs a job assigned (1..N) in its instance map, for the instance palette.
INSTANCE_COUNT_KEY = "NXMNDR_INSTANCE_COUNT"
# The word that names an output role in its layer's name, where it differs from the role.
LAYER_ROLE_WORDS = {"vector": "detections"}
# The paletted renderer is used up to this many distinct values (the pre-rebuild
# writer's cap); beyond it the layer keeps QGIS's default renderer.
PALETTE_MAX_CLASSES = 256


class OutputInvalidationError(RuntimeError):
    """A tile's write failed and its partial output could not be invalidated: the outputs are inconsistent."""

    def __init__(self, tile_id: str, cause: BaseException, failures: Sequence[str]) -> None:
        super().__init__(
            f"tile {tile_id}: result not written ({type(cause).__name__}: {cause}) and its partial output "
            f"could not be invalidated ({'; '.join(failures)})"
        )
        self.tile_id = tile_id
        self.failures = tuple(failures)


def safe_name(value: str, fallback: str = "model") -> str:
    stem = os.path.splitext(os.path.basename(str(value or "").rstrip("/\\")))[0]
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:80].strip("._")
    return cleaned or fallback


class OutputSet:
    """The outputs of one tiled job; created lazily by the first tile that needs each."""

    def __init__(
        self,
        request: JobRequest,
        manifest: TileManifest,
        *,
        raster_writer: Callable[..., Any] = GdalRasterWriter,
        vector_writer: Callable[..., Any] = OgrPolygonWriter,
        embedding_writer: Callable[..., Any] = EmbeddingWriter,
        now: Optional[datetime.datetime] = None,
    ) -> None:
        self.request = request
        self.manifest = manifest
        self._raster_writer = raster_writer
        self._vector_writer = vector_writer
        self._embedding_writer = embedding_writer
        created = (now or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
        model = request.model
        self.metadata = {
            "job_id": request.job_id,
            "provider_id": request.provider.provider_id if request.provider else "",
            "model_locator": model.locator if model else "",
            "model_format": model.format if model else "",
            "task": (request.options.get("task_type") or (model.task if model else "")),
            "input_mode": request.input.mode if request.input else "",
            "created_utc": created,
        }
        self.base = os.path.join(request.output_dir, f"{safe_name(model.locator if model else '')}_{request.job_id[:8]}")
        self.kind: Optional[str] = None
        self._writers: Dict[str, Any] = {}
        self._roles: Dict[str, str] = {}
        self._next_instance = 1
        self._label_values: Optional[set] = set()
        self.tiles_written = 0

    # ------------------------------------------------------------------ writing

    def write(self, tile: TileSpec, decoded: DecodedTile, valid_dest) -> None:
        """Write one decoded tile to every output it has, or to none (CONTRACTS.md decision 40).

        ``valid_dest`` is the tile's input-valid mask on its dest window. Everything is
        prepared first, so a result that does not fit (``DecodeError``, ``TilingError``)
        writes nothing. The writers then take the tile in order: prediction, confidence,
        detections, embeddings. If one of them fails, every writer the tile touched,
        the failing one included, invalidates the tile and the writer's error is raised
        (the tile is ``error``, ``write_failed``; the job goes on). If an invalidation
        fails as well, ``OutputInvalidationError`` is raised: the job must fail. Instance
        IDs and class values count only from tiles that were written.
        """

        import numpy as np

        tiling = self.manifest.tiling
        steps: List[Tuple[str, Callable[[], Any], Callable[[Any], None]]] = []  # (output, writer, commit)
        next_instance = self._next_instance
        label_values: Optional[set] = None
        if decoded.kind in RASTER_DTYPES:
            if self.kind is not None and decoded.kind != self.kind:
                raise DecodeError(f"tile {tile.tile_id} returned {decoded.kind}, earlier tiles returned {self.kind}")
            if decoded.kind == KIND_INSTANCES:
                cc, cr = tile.crop_offset
                dw = tile.dest_window
                if decoded.array.shape[1:] != (tiling.chip_height, tiling.chip_width):
                    raise DecodeError(f"instance masks {decoded.array.shape} do not match the chip")
                stack = decoded.array[:, cr:cr + dw.height, cc:cc + dw.width]
                data, next_instance = assign_instance_ids(stack, valid_dest, next_instance)
            else:
                data = crop_to_dest(tile, tiling, decoded.array).astype(RASTER_DTYPES[decoded.kind])
                if decoded.kind == KIND_LABELS:
                    label_values = {int(v) for v in np.unique(data[valid_dest])}
            kind = decoded.kind

            def prediction_writer():
                writer = self._raster("prediction", RASTER_DTYPES[kind], RASTER_ROLES[kind])
                self.kind = kind  # the writer's dtype is fixed from here on
                return writer

            steps.append(("prediction", prediction_writer, lambda w: w.write(tile, data, valid_dest)))
        if decoded.confidence is not None:
            conf = crop_to_dest(tile, tiling, decoded.confidence).astype("float32")
            steps.append(("confidence", lambda: self._raster("confidence", "float32", "confidence"),
                          lambda w: w.write(tile, conf, valid_dest)))
        if decoded.kind == KIND_BOXES:
            owned = self._owned_boxes(tile, decoded.boxes)
            steps.append(("detections", self._vector, lambda w: w.add(tile.tile_id, owned)))
        if decoded.embeddings is not None:
            steps.append(("embeddings", self._embeddings, lambda w: w.add(tile, decoded.embeddings)))
        if not steps:
            raise DecodeError(f"tile {tile.tile_id}: the response holds nothing this job can write")

        touched: List[str] = []
        try:
            for name, writer, commit in steps:
                touched.append(name)
                commit(writer())
        except Exception as exc:
            self._invalidate(tile, touched, exc)
            raise
        self._next_instance = next_instance
        if label_values is not None and self._label_values is not None:
            self._label_values.update(label_values)
            if len(self._label_values) > PALETTE_MAX_CLASSES:
                self._label_values = None
        self.tiles_written += 1

    def _invalidate(self, tile: TileSpec, names: Sequence[str], cause: BaseException) -> None:
        """Invalidate ``tile`` in the outputs ``names``; ``OutputInvalidationError`` if any of them fails."""

        failures = []
        for name in names:
            writer = self._writers.get(name)
            if writer is None:
                continue  # the writer was never created: nothing of this tile is in it
            try:
                writer.invalidate(tile)
            except Exception as exc:  # noqa: BLE001 - collected; the job fails on any of them
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
        if failures:
            raise OutputInvalidationError(tile.tile_id, cause, failures) from cause

    def _owned_boxes(self, tile: TileSpec, boxes) -> List[Tuple[list, int, int]]:
        ox, oy = tile.chip_origin
        dw = tile.dest_window
        gt = self.manifest.geotransform
        out = []
        for batch, class_id, x0, y0, x1, y1 in boxes.tolist():
            c0, r0 = x0 + ox, y0 + oy
            c1, r1 = x1 + 1 + ox, y1 + 1 + oy
            cx, cy = (c0 + c1) / 2.0, (r0 + r1) / 2.0
            if not (dw.col_off <= cx < dw.col_off + dw.width and dw.row_off <= cy < dw.row_off + dw.height):
                continue
            ring = [pixel_to_map(gt, c, r) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1), (c0, r0))]
            out.append((ring, int(class_id), int(batch)))
        return out

    def _raster(self, name: str, dtype: str, role: str):
        writer = self._writers.get(name)
        if writer is None:
            m = self.manifest
            writer = self._raster_writer(
                f"{self.base}_{name}.tif",
                width=m.width,
                height=m.height,
                geotransform=m.geotransform,
                crs=m.crs,
                dtype=dtype,
                band_names=(name,),
                metadata={f"nxmndr_{k}": v for k, v in self.metadata.items()},
                block_size=aligned_block_size(m.tiling),
            )
            self._writers[name] = writer
            self._roles[name] = role
        return writer

    def _vector(self):
        writer = self._writers.get("detections")
        if writer is None:
            writer = self._vector_writer(f"{self.base}_detections.gpkg", crs=self.manifest.crs)
            self._writers["detections"] = writer
            self._roles["detections"] = "vector"
        return writer

    def _embeddings(self):
        writer = self._writers.get("embeddings")
        if writer is None:
            m = self.manifest
            writer = self._embedding_writer(
                f"{self.base}_embeddings",
                manifest={
                    "job_id": m.job_id,
                    "crs": m.crs,
                    "geotransform": list(m.geotransform),
                    "tiling": m.tiling.to_dict(),
                    "metadata": dict(self.metadata),
                },
            )
            self._writers["embeddings"] = writer
            self._roles["embeddings"] = "embedding"
        return writer

    def progress(self) -> List[Tuple[OutputRef, Dict[str, Any]]]:
        """Each raster output written so far, with its ``output_progress`` message (CONTRACTS.md decision 51).

        The message: ``kind`` (``labels``, ``instances``, ``values`` or ``confidence``),
        ``tiles_written``, and the class values seen so far for a label map (null once there
        are more than ``PALETTE_MAX_CLASSES``) or the instance IDs assigned for an instance map.
        """

        out = []
        for name in ("prediction", "confidence"):
            writer = self._writers.get(name)
            if writer is None:
                continue
            if name == "confidence":
                info: Dict[str, Any] = {"kind": "confidence"}
            elif self.kind == KIND_LABELS:
                values = self._label_values
                info = {"kind": "labels", "label_values": sorted(values) if values is not None else None}
            elif self.kind == KIND_INSTANCES:
                info = {"kind": "instances", "instance_count": self._next_instance - 1}
            else:
                info = {"kind": "values"}
            info["tiles_written"] = self.tiles_written
            out.append((OutputRef(path=writer.path, role=self._roles[name], metadata=dict(self.metadata)), info))
        return out

    # ------------------------------------------------------------------ lifecycle

    def finalize(self) -> Tuple[OutputRef, ...]:
        prediction = self._writers.get("prediction")
        if prediction is not None and self.kind == KIND_LABELS and self._label_values is not None:
            setter = getattr(prediction, "set_metadata_item", None)
            if setter is not None:
                setter(LABEL_VALUES_KEY, ",".join(str(v) for v in sorted(self._label_values)))
        if prediction is not None and self.kind == KIND_INSTANCES:
            setter = getattr(prediction, "set_metadata_item", None)
            if setter is not None:
                setter(INSTANCE_COUNT_KEY, str(self._next_instance - 1))
        refs = []
        for name in ("prediction", "confidence", "detections", "embeddings"):
            writer = self._writers.get(name)
            if writer is not None:
                refs.append(OutputRef(path=writer.finalize(), role=self._roles[name], metadata=dict(self.metadata)))
        self._writers.clear()
        return tuple(refs)

    def abort(self) -> None:
        for writer in self._writers.values():
            try:
                writer.abort()
            except Exception:  # noqa: BLE001 - best effort cleanup of temporary files
                pass
        self._writers.clear()


# ---------------------------------------------------------------------- main thread


def _require_main_thread() -> None:
    from qgis.core import QgsApplication
    from qgis.PyQt.QtCore import QThread

    app = QgsApplication.instance()
    if app is not None and QThread.currentThread() is not app.thread():
        raise RuntimeError("layers may only be attached on the main thread (plan item 4)")


def _layer_name(name_prefix: str, role: str) -> str:
    return f"{name_prefix or 'nxmndr'} {LAYER_ROLE_WORDS.get(role, role)}"


def attach_job_outputs(
    outputs: Sequence[OutputRef],
    *,
    project=None,
    name_prefix: str = "",
    provisional: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    """Add the raster and vector outputs of a finished job to the project (main thread only).

    Each layer is named ``<name_prefix> <role word>``: the role, or ``detections`` for the
    GeoPackage of a detection job. The inference view's prefix is ``<input layer name> <model
    basename>`` (CONTRACTS.md decision 49). Embedding outputs have no layer. ``provisional``
    maps an output path to the layer ``attach_provisional_output`` already put in the project
    for it while the job ran: that layer is kept, pointed at the finished file and styled like
    a new one (decision 51). Returns the layers in output order.
    """

    from qgis.core import QgsProject, QgsRasterLayer, QgsVectorLayer

    _require_main_thread()
    project = project or QgsProject.instance()
    layers = []
    for ref in outputs:
        name = _layer_name(name_prefix, ref.role)
        kept = (provisional or {}).get(ref.path) if ref.role in ("prediction", "instances", "confidence") else None
        if kept is not None:
            layer = kept
            layer.setName(name)
            _reload_finished_raster(layer, ref.path)
        elif ref.role in ("prediction", "instances", "confidence"):
            layer = QgsRasterLayer(ref.path, name)
        elif ref.role == "vector":
            layer = QgsVectorLayer(f"{ref.path}|layername=detections", name, "ogr")
        else:
            continue
        if not layer.isValid():
            raise RuntimeError(f"output {ref.path} did not load as a layer")
        for key, value in ref.metadata.items():
            layer.setCustomProperty(f"nxmndr_{key}", value)
        if ref.role == "prediction":
            style_label_layer(layer, ref.path)
        elif ref.role == "instances":
            style_instance_layer(layer, ref.path, ref.metadata.get("job_id", ""))
        if kept is None:
            project.addMapLayer(layer)
        else:
            layer.triggerRepaint()
        layers.append(layer)
    return layers


def attach_provisional_output(output: OutputRef, info: Dict[str, Any], *, project=None, name_prefix: str = ""):
    """Add the raster that a running job's ``output_progress`` event names (main thread only; decision 51).

    The layer gets the name and custom properties ``attach_job_outputs`` gives the finished
    output, and the provisional renderer of ``style_provisional_layer``. Returns the layer.
    """

    from qgis.core import QgsProject, QgsRasterLayer

    _require_main_thread()
    project = project or QgsProject.instance()
    layer = QgsRasterLayer(output.path, _layer_name(name_prefix, output.role))
    if not layer.isValid():
        raise RuntimeError(f"output {output.path} did not load as a layer")
    for key, value in output.metadata.items():
        layer.setCustomProperty(f"nxmndr_{key}", value)
    style_provisional_layer(layer, output.role, info, output.metadata.get("job_id", ""))
    project.addMapLayer(layer)
    return layer


def style_provisional_layer(layer, role: str, info: Dict[str, Any], seed: str) -> None:
    """The renderer of a raster while its job runs, from its latest ``output_progress`` message.

    A label map gets ``style_label_layer``'s palette over the class values written so far (it
    keeps its renderer while the message lists none, or null beyond ``PALETTE_MAX_CLASSES``);
    an instance map ``style_instance_layer``'s palette for the IDs assigned so far, seeded with
    ``seed`` (the job ID); confidence and value maps keep QGIS's default renderer.
    """

    if role == "prediction" and info.get("kind") == "labels" and info.get("label_values"):
        _set_label_palette(layer, [int(v) for v in info["label_values"]])
    elif role == "instances":
        _set_instance_palette(layer, seed, int(info.get("instance_count") or 0))


def detach_provisional_outputs(layers: Dict[str, str], *, project=None) -> None:
    """Remove a cancelled or failed job's provisional layers (main thread only; decision 51).

    ``layers`` maps an output path to its layer ID. The job's thread deletes the files
    (``OutputSet.abort``) before or after this runs; closing a layer may save GDAL statistics
    beside a raster that is already gone, and that file is removed too.
    """

    from qgis.core import QgsProject

    _require_main_thread()
    project = project or QgsProject.instance()
    for path, layer_id in layers.items():
        if project.mapLayer(layer_id) is not None:
            project.removeMapLayer(layer_id)
        if not os.path.exists(path):
            _remove_file(path + ".aux.xml")


def _reload_finished_raster(layer, path: str) -> None:
    """Point a provisional layer at its finished file, with nothing kept from the partial file.

    GDAL saves the statistics QGIS computed on the partial file in ``<path>.aux.xml`` when the
    layer's handle closes, and later handles and new layers would read them (a confidence map
    stretched over its first tile). So: reload (the old handle closes and saves), remove that
    file, take a new data provider (QGIS caches statistics per provider), and give the layer the
    renderer a layer created now on the finished file gets.
    """

    from qgis.core import QgsDataProvider, QgsRasterLayer

    layer.dataProvider().reloadData()
    _remove_file(path + ".aux.xml")
    layer.setDataSource(path, layer.name(), "gdal", QgsDataProvider.ProviderOptions())
    fresh = QgsRasterLayer(path, layer.name())
    if fresh.isValid() and fresh.renderer() is not None:
        layer.setRenderer(fresh.renderer().clone())


def _remove_file(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def style_label_layer(layer, path: str) -> bool:
    """Paletted renderer with a transparent background (0) when the class values are known."""

    from osgeo import gdal

    ds = gdal.Open(path)
    raw = ds.GetMetadataItem(LABEL_VALUES_KEY) if ds is not None else None
    ds = None
    if not raw:
        return False
    _set_label_palette(layer, [int(v) for v in raw.split(",")])
    return True


def _set_label_palette(layer, values: Sequence[int]) -> None:
    from qgis.core import QgsPalettedRasterRenderer
    from qgis.PyQt.QtGui import QColor

    classes = []
    for index, value in enumerate(values):
        if value == 0:
            classes.append(QgsPalettedRasterRenderer.Class(0, QColor(0, 0, 0, 0), "Background"))
            continue
        color = QColor.fromHsv((index * 137) % 360, 166, 242)
        classes.append(QgsPalettedRasterRenderer.Class(value, color, f"Class {value}"))
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes))
    layer.triggerRepaint()


def instance_hues(seed: str, count: int) -> List[int]:
    """Hues (0-359) of instance IDs 1..``count``, drawn from a generator seeded with ``seed`` (the job ID).

    The same job always gets the same colours, and an ID's hue does not depend on ``count``.
    """

    rng = random.Random(str(seed))
    return [rng.randrange(360) for _ in range(max(0, int(count)))]


def style_instance_layer(layer, path: str, seed: str) -> bool:
    """Paletted renderer for an instance map: 0 transparent, each ID a random hue seeded with the job ID.

    Saturation and value are the label maps' (``style_label_layer``). False, with QGIS's default
    renderer kept, when the map does not record its instance count.
    """

    from osgeo import gdal

    ds = gdal.Open(path)
    raw = ds.GetMetadataItem(INSTANCE_COUNT_KEY) if ds is not None else None
    ds = None
    try:
        count = int(raw)
    except (TypeError, ValueError):
        return False
    _set_instance_palette(layer, seed, count)
    return True


def _set_instance_palette(layer, seed: str, count: int) -> None:
    from qgis.core import QgsPalettedRasterRenderer
    from qgis.PyQt.QtGui import QColor

    classes = [QgsPalettedRasterRenderer.Class(0, QColor(0, 0, 0, 0), "Background")]
    for value, hue in enumerate(instance_hues(seed, count), start=1):
        classes.append(QgsPalettedRasterRenderer.Class(value, QColor.fromHsv(hue, 166, 242), f"Instance {value}"))
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes))
    layer.triggerRepaint()


__all__ = [
    "INSTANCE_COUNT_KEY",
    "LABEL_VALUES_KEY",
    "LAYER_ROLE_WORDS",
    "OutputInvalidationError",
    "OutputSet",
    "attach_job_outputs",
    "attach_provisional_output",
    "detach_provisional_outputs",
    "instance_hues",
    "safe_name",
    "style_instance_layer",
    "style_label_layer",
    "style_provisional_layer",
]
