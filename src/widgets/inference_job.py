# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Inference job logic split out of ``inference_widget.py`` (owner: chunk 3).

``InferenceWidget`` inherits ``InferenceJobMixin``: tiling values, capture, run
settings and the request builder. ``build_job_request`` turns the view's state
into one ``contracts.JobRequest``; ``preview_manifest`` gives the overlay the same
tile manifest the job will submit.

Input rules (plan: native versus rendered input):

- A layer that GDAL can read is read natively (``mode=native``): its own samples,
  bands and grid. ``layer_full`` reads the whole raster; ``viewport_full`` reads the
  raster pixels under the canvas view and ``center_1024`` a 1024 x 1024 pixel window
  around the canvas centre, both clipped to the raster. Nothing is resampled.
- A layer GDAL cannot read (XYZ, WMS and other services), and a SAM prompt job that
  cannot read three 8-bit bands from the file, is rendered: QGIS renders the canvas onto
  a declared grid (``widgets/canvas.render_capture``), and the job reads that GeoTIFF
  (``mode=rendered``, 3 bands, uint8). Its bands are the ones the layer's symbology
  draws, so a rendered job takes no band mapping, and the view disables the band
  selectors with the reason when no band choice could make the input native.
- Tiling (CONTRACTS.md 2.2): the chip is the chip size; the written window is the
  stride, clamped to the chip (v1 cannot leave gaps between windows); Ultralytics
  YOLO models write their full chip.
"""

import dataclasses
import datetime
import tempfile
import uuid
from pathlib import Path
from typing import Optional, Tuple

from qgis.PyQt.QtWidgets import QMessageBox

from qgis.core import Qgis, QgsProject, QgsRasterBandStats

from ..contracts import (
    ContractError,
    InputDescriptor,
    JobRequest,
    ModelSelection,
    PromptPoint,
    PromptSet,
    ProviderConfig,
    TileManifest,
    TilingSpec,
    map_to_pixel,
)
from ..inference.tiling import (
    parse_band_mapping,
    parse_int_pair,
    parse_int_single,
    resolve_chip_stride,
)
from ..model_selection import ULTRALYTICS_YOLO, normalize_selection
from .inference_worker import DEFAULT_TASK, normalize_task
from . import canvas

# Pre-rebuild default for remote calls (inference/backends.py DEFAULT_REMOTE_TIMEOUT_SECONDS),
# kept as ProviderConfig.timeout_s: provider_config() takes the caller's (CONTRACTS decision 19)
# and no setting holds one for tiled inference.
DEFAULT_PROVIDER_TIMEOUT_S = 120.0
CENTER_WINDOW_PX = 1024  # the "center_1024" capture mode's size
# Detection options of every ultralytics_yolo job, the defaults of the backend's YOLO adapter
# (nxmndr.models.ultralytics_yolo): conf 0.1 is the paper's DelineateAnything run; iou 0.7
# and max_det 300 are Ultralytics' own predict defaults, which that run left unchanged.
YOLO_DETECTION_OPTIONS = (("conf", "0.1"), ("iou", "0.7"), ("max_det", "300"))

# Why the band selectors are disabled: a rendered input is the map as QGIS draws it, so its three bands are
# the ones the layer's symbology draws, and no band choice can reach the job.
RENDERED_LAYER_NOTE = (
    "This layer is not a file GDAL can read (a web map, for example), so the job runs on the map as drawn: "
    "the bands come from the layer's symbology, and band choices do not apply."
)
RENDERED_SAM_NOTE = (
    "A SAM-style model runs on a raster that is not 8-bit as the map draws it: the bands come from the "
    "layer's symbology, and band choices do not apply."
)
# Why a SAM job renders while the band selectors stay enabled: a choice gives three bands to read from the file.
SAM_DEFAULT_BANDS_NOTE = (
    "With every band at its default, a SAM-style model runs on this {count}-band raster as the map draws it "
    "(the bands come from the layer's symbology). Choose bands to read three of its bands from the file."
)

_TASK_TO_CONTRACT = {
    "segmentation": "segmentation",
    "semantic-segmentation": "segmentation",
    "instance-segmentation": "segmentation",
    "object_detection": "object_detection",
    "object-detection": "object_detection",
    "detection": "object_detection",
    "embedding": "embedding",
    "classification": "classification",
}


class JobBuildError(RuntimeError):
    """The view's state does not describe a runnable job; the message says why."""


class InferenceJobMixin:
    """Tiling, capture and request-building methods of ``InferenceWidget``."""

    @staticmethod
    def _normalize_task_value(task_value: Optional[str]) -> Optional[str]:
        return normalize_task(task_value)

    @staticmethod
    def _coerce_bool(value) -> bool:
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @staticmethod
    def _parse_band_mapping(value) -> Optional[dict]:
        return parse_band_mapping(value)

    @staticmethod
    def _parse_int_pair(value) -> Optional[Tuple[int, int]]:
        return parse_int_pair(value)

    @staticmethod
    def _parse_int_single(value) -> Optional[int]:
        return parse_int_single(value)

    def _default_bands(self) -> dict:
        """Each channel's default band, the one its combo's default entry names: the band mapping
        the model or Saved entry carries, else red 1, green 2, blue 3."""

        defaults = {"red": 1, "green": 2, "blue": 3}
        if isinstance(self._band_mapping_default, dict):
            defaults.update(self._band_mapping_default)
        return defaults

    def _band_mapping(self) -> Optional[dict]:
        """The band mapping the band selectors give now, or None when every channel is at its default
        (the job then reads the layer's own bands). The run stores it and the preview reads it, so both
        follow the selectors as they are, not a mapping a previous Run stored."""

        comboboxes = getattr(self, "_band_comboboxes", None) or ()
        # A chosen band always holds; a channel left at its default reads its own default band.
        chosen = {}
        for name, combo in comboboxes:
            value = combo.currentData() if combo is not None else None
            if value is not None:
                chosen[name] = int(value)
        if not chosen:
            return None
        defaults = self._default_bands()
        return {name: chosen.get(name, defaults[name]) for name, _ in comboboxes}

    def _collect_tiling_settings(self, layer=None) -> dict:
        config: dict = {}
        mapping = self._band_mapping()
        # A rendered input holds the bands the layer's symbology draws: no band mapping goes with it, and
        # the run stores none (the selectors keep their values for a layer read from its file).
        if mapping and not self._layer_needs_rendered_input(layer):
            config["band_mapping"] = mapping

        # Get resolved pixel values (includes defaults when spinbox is at 0)
        chip_pair, stride_pair = self._get_tiling_pixels()

        if chip_pair and chip_pair[0] > 0:
            config["chip_size"] = [chip_pair[0], chip_pair[1]]
            self.logger.debug(
                f"Collecting tiling settings: chip_size={config['chip_size']}"
            )

        if stride_pair and stride_pair[0] > 0:
            config["stride"] = [stride_pair[0], stride_pair[1]]

        return config

    def _get_tiling_pixels(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        chip_default = self._chip_size_default if self._chip_size_default else None
        stride_default = self._stride_default if self._stride_default else None

        chip_input = None
        if self.chip_spin is not None:
            try:
                chip_input = int(self.chip_spin.value())
            except Exception:
                chip_input = None
        if chip_input is None or chip_input <= 0:
            chip_input = chip_default or 512

        stride_input = None
        if self.stride_spin is not None:
            try:
                stride_input = int(self.stride_spin.value())
            except Exception:
                stride_input = None
        if stride_input is None or stride_input <= 0:
            stride_input = stride_default or chip_input

        return resolve_chip_stride(chip_input, stride_input, chip_fallback=512)

    def _get_selected_layer(self):
        layer_id = None
        if hasattr(self, "layer_combo") and self.layer_combo:
            layer_id = self.layer_combo.currentData()
        if layer_id:
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer and layer.isValid():
                return layer
        if self.iface and hasattr(self.iface, "activeLayer"):
            try:
                layer = self.iface.activeLayer()
                if layer and layer.isValid():
                    return layer
            except Exception:
                pass
        return None

    def _apply_tiling_config(self, layer=None) -> None:
        config = self._collect_tiling_settings(self._get_selected_layer() if layer is None else layer)
        targets = [self.inference_settings, self.model_info]
        keys = ("tiling", "band_mapping", "stride", "chip_size")
        if config:
            for target in targets:
                if not isinstance(target, dict):
                    continue
                target["tiling"] = config
                if "band_mapping" in config:
                    target["band_mapping"] = config["band_mapping"]
                else:
                    target.pop("band_mapping", None)
                if "stride" in config:
                    target["stride"] = config["stride"]
                else:
                    target.pop("stride", None)
                if "chip_size" in config:
                    target["chip_size"] = config["chip_size"]
                else:
                    target.pop("chip_size", None)
        else:
            for target in targets:
                if not isinstance(target, dict):
                    continue
                for key in keys:
                    target.pop(key, None)

    def _prepare_run_settings(self, *, layer, layer_id, layer_name):
        band_stats = self._gather_layer_band_statistics(layer)
        if band_stats:
            self.inference_settings["band_statistics"] = band_stats
        else:
            self.inference_settings.pop("band_statistics", None)

        # Capture UI values into inference_settings (leave model_info unchanged)
        self.inference_settings.pop("num_workers", None)
        self.inference_settings.pop("output_window_size", None)
        if hasattr(self, "capture_mode_combo") and self.capture_mode_combo:
            try:
                capture_value = self.capture_mode_combo.currentData()
            except Exception:
                capture_value = None
            if capture_value:
                self.inference_settings["capture_mode"] = capture_value

        capture_mode = str(self.inference_settings.get("capture_mode") or "center_1024")
        self.inference_settings["capture_mode"] = capture_mode
        self._clear_capture_settings()

        if hasattr(self, "task_combo") and self.task_combo:
            task_index = self.task_combo.currentIndex()
            if task_index >= 0:
                self._on_task_changed(task_index)

        provider_id = None
        provider_details = None
        if hasattr(self, "provider_combo") and self.provider_combo:
            idx = self.provider_combo.currentIndex()
            if idx >= 0:
                provider_id = self.provider_combo.itemData(idx)
                provider_details = self.provider_map.get(provider_id)
        if provider_id:
            self.inference_settings["provider"] = provider_id
            if provider_details and provider_details.get("endpoint"):
                self.inference_settings["provider_endpoint"] = provider_details[
                    "endpoint"
                ]
                if provider_details.get("provider_name"):
                    self.inference_settings["provider_name"] = provider_details[
                        "provider_name"
                    ]
            else:
                self.inference_settings.pop("provider_endpoint", None)
                self.inference_settings.pop("provider_name", None)
        else:
            self.inference_settings.pop("provider", None)
            self.inference_settings.pop("provider_endpoint", None)
            self.inference_settings.pop("provider_name", None)

        if self.return_embeddings_checkbox is not None:
            self._apply_return_embeddings_setting(
                self.return_embeddings_checkbox.isChecked(),
                mark_user=self._return_embeddings_user_set,
            )

        self._apply_tiling_config(layer)

        # Capture SAM prompt settings if SAM-style model is enabled
        if self.sam_style_checkbox and self.sam_style_checkbox.isChecked():
            if self.sam_toolbar_widget:
                prompts = self.sam_toolbar_widget.get_prompts()
                self.inference_settings.update(prompts)
        else:
            self.inference_settings.pop("sam_text_prompt", None)
            self.inference_settings.pop("sam_input_points", None)
            self.inference_settings.pop("sam_input_labels", None)
            self.inference_settings.pop("sam_input_bbox", None)

        layer_needs_capture = self._layer_needs_rendered_input(layer)
        if layer_needs_capture:
            # XYZ/WMS/tile input layers (e.g. a Bing Maps basemap) have no
            # readable raster file on disk, and SAM prompts need 8-bit RGB, so
            # render the canvas onto a declared grid and run inference on that
            # GeoTIFF. "Full layer extent" is meaningless for an unbounded tile
            # layer, so fall back to capturing the viewport in that case. The
            # same rule applies to local and remote providers.
            effective_mode = (
                capture_mode
                if capture_mode in {"center_1024", "viewport_full"}
                else "viewport_full"
            )
            try:
                capture_info = self._capture_canvas_for_remote(layer, effective_mode)
                self._apply_capture_settings(capture_info)
            except Exception as exc:
                message = str(exc)
                if hasattr(self, "logger"):
                    try:
                        self.logger.error(
                            "Failed to capture canvas for inference: %s", message
                        )
                    except Exception:
                        pass
                self._set_status_message(f"Capture failed: {message}")
                QMessageBox.critical(
                    self,
                    "Capture Failed",
                    "Unable to capture the map canvas for inference input.\n\n"
                    f"Details: {message}",
                )
                return
        # Any other GDAL-readable raster is read natively (build_job_request).

        self.inference_settings["layer_id"] = layer_id
        self.inference_settings["layer_name"] = layer_name
        provider_label = None
        if provider_details:
            provider_label = provider_details.get("label") or provider_id
        elif provider_id:
            provider_label = provider_id
        normalized_provider_id = provider_id or "local"
        registry_label = provider_label
        if not registry_label:
            registry_label = (
                "Local (this machine)"
                if normalized_provider_id == "local"
                else normalized_provider_id
            )
        return (
            capture_mode,
            provider_id,
            provider_label,
            normalized_provider_id,
            registry_label,
        )

    def _build_inference_request(
        self, *, capture_mode, layer_id, layer_name, provider_id
    ) -> JobRequest:
        normalized_task = (
            normalize_task(self.inference_settings.get("task_type") or DEFAULT_TASK)
            or DEFAULT_TASK
        )
        self.inference_settings["task_type"] = normalized_task
        self.inference_settings["pipeline"] = normalized_task
        layer = QgsProject.instance().mapLayer(layer_id) if layer_id else None
        if layer is None:
            raise JobBuildError(f"layer {layer_name or layer_id!r} is not in the project")
        return self.build_job_request(layer=layer, capture_mode=capture_mode, provider_id=provider_id)

    # ------------------------------------------------------------------ JobRequest v1

    def build_job_request(self, *, layer, capture_mode: str, provider_id: Optional[str]) -> JobRequest:
        """The JobRequest for the view's current state (main thread; call after
        ``_prepare_run_settings``, which renders the capture when one is needed)."""

        model = self._model_selection()
        input_desc = self._input_descriptor(layer, capture_mode)
        return JobRequest(
            job_id=uuid.uuid4().hex,
            operation="tiled_inference",
            output_dir=str(self._job_output_dir(layer.name() or "layer")),
            model=model,
            provider=self._provider_config(provider_id),
            input=input_desc,
            tiling=self._tiling_spec(model),
            prompts=self._prompt_set(input_desc),
            options=self._request_options(model),
        )

    def preview_manifest(self, layer, capture_mode: str, *, max_tiles: Optional[int] = None) -> Optional[TileManifest]:
        """The tile manifest a job on ``layer`` would submit now (for the overlay).

        None when the view cannot describe a job, or when the grid has more than
        ``max_tiles`` tiles (checked before the manifest is built).
        """

        try:
            crs, gt, width, height = self._input_grid(layer, capture_mode)
            tiling = self._tiling_spec(self._model_selection())
            if max_tiles is not None:
                count = -(-width // tiling.stride_x) * -(-height // tiling.stride_y)
                if count > max_tiles:
                    return None
            return TileManifest.build(
                job_id="preview", session_id="preview", crs=crs, geotransform=gt,
                width=width, height=height, tiling=tiling,
            )
        except Exception as exc:  # noqa: BLE001 - no preview for an unusable state
            self.logger.debug("No tile preview: %s", exc)
            return None

    def _model_selection(self) -> ModelSelection:
        """ModelSelection v1 of the selected model, with the task the view selects.

        The selector's payload carries it under ``model_selection.SELECTION_KEY``;
        ``normalize_selection`` (chunk 4, the one normalizer) returns that, or normalizes
        the legacy keys of a payload without it.
        """

        try:
            selection = normalize_selection(self.model_info or {})
        except ContractError as exc:
            raise JobBuildError(f"the selected model cannot be run: {exc}") from exc
        task = _TASK_TO_CONTRACT.get(normalize_task(self.inference_settings.get("task_type") or "") or "", "")
        if task and task != selection.task:
            selection = dataclasses.replace(selection, task=task)
        return selection

    def _provider_config(self, provider_id: Optional[str]) -> ProviderConfig:
        """ProviderConfig v1 from the provider registry (chunk 5), the source the combo lists."""

        from ..provider_registry import get_provider_registry_or_default

        registry = get_provider_registry_or_default(getattr(self, "settings", None))
        try:
            return registry.provider_config(provider_id or "local", timeout_s=DEFAULT_PROVIDER_TIMEOUT_S)
        except KeyError:
            raise JobBuildError(f"provider {provider_id!r} is not configured; check Settings > Inference") from None
        except ContractError as exc:
            raise JobBuildError(f"provider {provider_id!r} cannot run tiled inference: {exc}") from exc

    def _rendered_input_reason(self, layer) -> Optional[str]:
        """Why a job on ``layer`` runs on the map as drawn whatever the band choice, or None.

        The view disables the band selectors and shows this text under them: a rendered input holds the
        three bands the layer's symbology draws, so no band choice can reach the job.
        """

        if layer is None:
            return None
        if self._layer_needs_canvas_capture(layer):
            return RENDERED_LAYER_NOTE
        if getattr(self, "sam_style_checkbox", None) and self.sam_style_checkbox.isChecked():
            from ..core.adapters import describe_gdal_source

            try:
                dtype = describe_gdal_source(layer.dataProvider().dataSourceUri()).dtype
            except Exception:  # noqa: BLE001 - unreadable natively means rendered
                dtype = None
            if dtype != "uint8":
                return RENDERED_SAM_NOTE
        return None

    def _layer_needs_rendered_input(self, layer) -> bool:
        if layer is None:
            return False
        if self._rendered_input_reason(layer):
            return True
        if not (getattr(self, "sam_style_checkbox", None) and self.sam_style_checkbox.isChecked()):
            return False
        # A SAM-style model on an 8-bit raster reads the file when the job reads three bands: the chosen
        # ones (a channel at its default reads its default band), or the layer's own with every channel
        # at its default. A chosen band the layer lacks reads the file too, where the run stops with the
        # reason: an explicit choice is never dropped for the rendered map.
        try:
            bands = self._requested_bands(layer)
        except JobBuildError:
            return False
        return (len(bands) if bands else layer.bandCount()) != 3

    def _requested_bands(self, layer) -> Optional[Tuple[int, ...]]:
        mapping = self._band_mapping()
        if mapping:
            bands = tuple(int(mapping[k]) for k in ("red", "green", "blue"))
            # A default band can be one the layer lacks (green 2 on a one-band layer).
            count = layer.bandCount()
            missing = [f"{name} band {band}" for name, band in zip(("red", "green", "blue"), bands) if band > count]
            if missing:
                raise JobBuildError(f"the band mapping reads {' and '.join(missing)}, but the layer has {count} "
                                    f"band(s); choose bands it has under Band mapping")
            return bands
        return None

    def _input_descriptor(self, layer, capture_mode: str) -> InputDescriptor:
        from ..core.adapters import describe_gdal_source

        captured = self.inference_settings.get("capture_layer_source")
        if captured:
            return describe_gdal_source(str(captured), mode="rendered", bands=(1, 2, 3), dtype="uint8")
        return self._native_input_descriptor(layer, capture_mode)

    def _native_input_descriptor(self, layer, capture_mode: str) -> InputDescriptor:
        from ..core.adapters import describe_gdal_source

        uri = layer.dataProvider().dataSourceUri()
        window = self._native_window(layer, capture_mode, uri)
        return describe_gdal_source(uri, bands=self._requested_bands(layer), window=window)

    def _input_grid(self, layer, capture_mode: str):
        """``(crs, geotransform, width, height)`` of the input a job would read now."""

        if self._layer_needs_rendered_input(layer):
            map_canvas = self.iface.mapCanvas()
            mode = capture_mode if capture_mode in ("center_1024", "viewport_full") else "viewport_full"
            gt, width, height = canvas.canvas_grid(canvas.capture_settings(map_canvas), mode, CENTER_WINDOW_PX)
            crs = map_canvas.mapSettings().destinationCrs().authid()
            return crs, gt, width, height
        # The layer's file, never the capture a previous rendered Run left in inference_settings
        # (the next Run clears that before it builds its request).
        desc = self._native_input_descriptor(layer, capture_mode)
        return desc.crs, desc.geotransform, desc.width, desc.height

    def _native_window(self, layer, capture_mode: str, uri: str):
        """Source-pixel window ``(col, row, width, height)`` for the capture mode, or None."""

        from ..core.adapters import describe_gdal_source
        from qgis.core import QgsCoordinateTransform, QgsPointXY

        if capture_mode not in ("viewport_full", "center_1024"):
            return None
        map_canvas = self.iface.mapCanvas() if self.iface is not None else None
        if map_canvas is None:
            return None
        full = describe_gdal_source(uri, bands=(1,))
        gt, width, height = full.geotransform, full.width, full.height
        xform = QgsCoordinateTransform(map_canvas.mapSettings().destinationCrs(), layer.crs(), QgsProject.instance())
        if capture_mode == "center_1024":
            center = xform.transform(QgsPointXY(map_canvas.extent().center()))
            col, row = map_to_pixel(gt, center.x(), center.y())
            half = CENTER_WINDOW_PX // 2
            c0, r0 = int(round(col)) - half, int(round(row)) - half
            c1, r1 = c0 + CENTER_WINDOW_PX, r0 + CENTER_WINDOW_PX
        else:
            box = xform.transformBoundingBox(map_canvas.extent())
            corners = [map_to_pixel(gt, x, y) for x, y in (
                (box.xMinimum(), box.yMinimum()), (box.xMaximum(), box.yMinimum()),
                (box.xMaximum(), box.yMaximum()), (box.xMinimum(), box.yMaximum()))]
            import math

            c0 = math.floor(min(c for c, _ in corners))
            r0 = math.floor(min(r for _, r in corners))
            c1 = math.ceil(max(c for c, _ in corners))
            r1 = math.ceil(max(r for _, r in corners))
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, width), min(r1, height)
        if c1 <= c0 or r1 <= r0:
            raise JobBuildError("the map view does not overlap the selected raster")
        return c0, r0, c1 - c0, r1 - r0

    def _tiling_spec(self, model: ModelSelection) -> TilingSpec:
        (chip_h, chip_w), (stride_h, stride_w) = self._get_tiling_pixels()
        if model.model_class == "ultralytics_yolo":
            win_h, win_w = chip_h, chip_w
        else:
            win_h, win_w = min(stride_h, chip_h), min(stride_w, chip_w)
        return TilingSpec(chip_width=chip_w, chip_height=chip_h, window_width=win_w,
                          window_height=win_h, stride_x=win_w, stride_y=win_h)

    def _prompt_set(self, input_desc: InputDescriptor) -> Optional[PromptSet]:
        """The SAM toolbar's prompt in the input CRS, or None when SAM prompting is off."""

        if not (getattr(self, "sam_style_checkbox", None) and self.sam_style_checkbox.isChecked()):
            return None
        toolbar = getattr(self, "sam_toolbar_widget", None)
        if toolbar is None:
            return None
        from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsPointXY, QgsRectangle as _Rect

        text = ""
        if getattr(toolbar, "text_input", None) is not None:
            text = toolbar.text_input.text().strip()
        dest = QgsCoordinateReferenceSystem.fromWkt(input_desc.crs) if input_desc.crs else QgsCoordinateReferenceSystem()
        xform = QgsCoordinateTransform(self.iface.mapCanvas().mapSettings().destinationCrs(), dest,
                                       QgsProject.instance())
        points = []
        storage = getattr(toolbar, "point_storage", None)
        if storage is not None:
            coords, labels = storage.get_points_and_labels()
            if coords is not None:
                for (x, y), label in zip(coords.tolist(), labels.tolist()):
                    p = xform.transform(QgsPointXY(float(x), float(y)))
                    points.append(PromptPoint(p.x(), p.y(), int(label)))
        box = None
        bbox_storage = getattr(toolbar, "bbox_storage", None)
        raw_box = bbox_storage.get_bbox() if bbox_storage is not None else None
        if raw_box:
            r = xform.transformBoundingBox(_Rect(*raw_box))
            box = (r.xMinimum(), r.yMinimum(), r.xMaximum(), r.yMaximum())
        if not text and not points and box is None:
            return None
        return PromptSet(text=text, points=tuple(points), box=box, coordinate_space="map", empty_tile_policy="skip")

    def _request_options(self, model: Optional[ModelSelection] = None) -> dict:
        task = _TASK_TO_CONTRACT.get(normalize_task(self.inference_settings.get("task_type") or DEFAULT_TASK) or "")
        options = {}
        if task:
            options["task_type"] = task
        if self._coerce_bool(self.inference_settings.get("return_embeddings")):
            options["return_embeddings"] = "true"
        for key in ("sam_conf_threshold", "sam_mask_threshold"):
            value = self.inference_settings.get(key)
            if value is not None and getattr(self, "sam_style_checkbox", None) and self.sam_style_checkbox.isChecked():
                options[key] = str(value)
        if model is not None and model.model_class == ULTRALYTICS_YOLO:
            options.update(YOLO_DETECTION_OPTIONS)
        return options

    def _job_output_dir(self, layer_name: str) -> Path:
        timestamp = self.inference_settings.get("run_timestamp") or datetime.datetime.now(
            datetime.timezone.utc
        ).strftime("%Y%m%d_%H%M%S")
        project_dir = self._get_project_directory()
        if project_dir is not None:
            try:
                project_name = QgsProject.instance().baseName() or project_dir.name
            except Exception:  # noqa: BLE001
                project_name = project_dir.name
            out = (project_dir / "nxmndr_outputs" / (canvas.sanitize_directory_name(project_name) or "project")
                   / timestamp / "outputs" / canvas.sanitize_directory_name(layer_name))
            out.mkdir(parents=True, exist_ok=True)
            return out
        return Path(tempfile.mkdtemp(prefix="nxmndr_outputs_"))

    def _is_layer_extent_supported(self, layer) -> bool:
        if layer is None:
            return True
        if not layer.isValid():
            return False
        if layer.type() != Qgis.LayerType.Raster:
            return False

        provider_key = ""
        try:
            if hasattr(layer, "providerType"):
                provider_key = (layer.providerType() or "").lower()
        except Exception:
            provider_key = ""

        if not provider_key:
            try:
                provider = (
                    layer.dataProvider() if hasattr(layer, "dataProvider") else None
                )
                if provider and hasattr(provider, "name"):
                    provider_key = (provider.name() or "").lower()
            except Exception:
                provider_key = ""

        if provider_key == "xyz":
            return False

        try:
            source = (layer.source() or "").lower()
        except Exception:
            source = ""
        if "type=xyz" in source:
            return False

        try:
            extent = layer.extent()
            if hasattr(extent, "isEmpty") and extent.isEmpty():
                return False
        except Exception:
            pass

        return True

    def _layer_needs_canvas_capture(self, layer) -> bool:
        """Return True when the layer has no readable local raster file and must
        be rendered from the map canvas (e.g. XYZ/WMS/WMTS/WCS tile layers).

        The GDAL provider is backed by a file/VRT that GDAL can open directly;
        any other raster provider exposes a connection string (``type=xyz&...``)
        rather than a path, which is what previously leaked into ``gdal.Open``.
        """
        if layer is None:
            return False

        provider_key = ""
        try:
            if hasattr(layer, "providerType"):
                provider_key = (layer.providerType() or "").lower()
        except Exception:
            provider_key = ""
        if not provider_key:
            try:
                provider = (
                    layer.dataProvider() if hasattr(layer, "dataProvider") else None
                )
                if provider and hasattr(provider, "name"):
                    provider_key = (provider.name() or "").lower()
            except Exception:
                provider_key = ""
        if provider_key and provider_key != "gdal":
            return True

        try:
            source = (layer.source() or "").lower()
        except Exception:
            source = ""
        if "type=xyz" in source or source.startswith(("http://", "https://")):
            return True
        return False

    def _clear_capture_settings(self) -> None:
        for key in (
            "capture_layer_source",
            "capture_width",
            "capture_height",
            "capture_extent",
            "capture_method",
            "capture_temp_dir",
            "capture_temp_dirs",
            "capture_output_dir",
            "layer_source_override",
            "capture_format",
            "capture_timestamp",
            "run_timestamp",  # set by this run's capture; a later run without one takes a new timestamp
        ):
            self.inference_settings.pop(key, None)

    def _get_project_directory(self) -> Optional[Path]:
        try:
            project = QgsProject.instance()
        except Exception:
            project = None

        project_path = ""
        if project is not None:
            try:
                project_path = project.fileName() or ""
            except Exception as exc:
                self.logger.debug("Failed to read project filename: %s", exc)
                project_path = ""

        if project_path:
            try:
                project_file = Path(project_path).expanduser().resolve()
                if project_file.is_dir():
                    return project_file
                return project_file.parent
            except Exception as exc:
                self.logger.debug(
                    "Unable to resolve project file path '%s': %s",
                    project_path,
                    exc,
                )

        home_path = ""
        if project is not None:
            try:
                home_path = project.homePath() or ""
            except Exception as exc:
                self.logger.debug("Failed to read project homePath: %s", exc)
                home_path = ""

        if home_path:
            try:
                home_dir = Path(home_path).expanduser()
                if not home_dir.is_absolute():
                    home_dir = home_dir.resolve()
                return home_dir
            except Exception as exc:
                self.logger.debug(
                    "Unable to resolve project homePath '%s': %s", home_path, exc
                )

        return None

    def _prepare_inference_run_directory(
        self, layer_name: str, timestamp: str
    ) -> Tuple[Path, bool]:
        project_dir = self._get_project_directory()
        layer_dir = canvas.sanitize_directory_name(layer_name) or "layer"

        if project_dir is not None:
            try:
                project = QgsProject.instance()
                project_name = project.baseName()
            except Exception:
                project_name = None

            if not project_name:
                project_name = project_dir.name

            project_dir_name = canvas.sanitize_directory_name(project_name) or "project"
            if project_dir_name == "layer":
                project_dir_name = "project"

            # Use same base directory as worker: nxmndr_outputs with inputs subdirectory
            run_dir = (
                project_dir
                / "nxmndr_outputs"
                / project_dir_name
                / timestamp
                / "inputs"
                / layer_dir
            )
            run_dir.mkdir(parents=True, exist_ok=True)
            return run_dir, False

        fallback_dir = Path(tempfile.mkdtemp(prefix="nxmndr_inference_capture_"))
        self.logger.debug(
            "Using temporary directory for inference capture: %s", fallback_dir
        )
        return fallback_dir, True

    def _apply_capture_settings(self, capture_info: dict) -> None:
        path = str(capture_info.get("path", ""))
        if path:
            self.inference_settings["capture_layer_source"] = path
            self.inference_settings["layer_source_override"] = path
            self.inference_settings["layer_source"] = path
        if not path:
            layer_source_path = capture_info.get("layer_source_path")
            if layer_source_path:
                layer_source_path = str(layer_source_path)
                self.inference_settings["capture_layer_source"] = layer_source_path
                self.inference_settings["layer_source_override"] = layer_source_path
                self.inference_settings["layer_source"] = layer_source_path
        width = capture_info.get("width")
        height = capture_info.get("height")
        if width is not None:
            self.inference_settings["capture_width"] = int(width)
        if height is not None:
            self.inference_settings["capture_height"] = int(height)
        extent = capture_info.get("extent")
        if extent is not None:
            self.inference_settings["capture_extent"] = extent
        method = capture_info.get("capture_method")
        if method:
            self.inference_settings["capture_method"] = method
        output_dir = capture_info.get("output_dir")
        if output_dir:
            self.inference_settings["capture_output_dir"] = output_dir
        temp_dir = capture_info.get("temp_dir")
        if temp_dir:
            self.inference_settings["capture_temp_dir"] = temp_dir
        timestamp = capture_info.get("timestamp")
        if timestamp:
            self.inference_settings["capture_timestamp"] = timestamp
        self.inference_settings["capture_format"] = capture_info.get(
            "format", "geotiff"
        )
        band_stats = capture_info.get("band_statistics")
        if band_stats:
            self.inference_settings["band_statistics"] = band_stats
        else:
            self.inference_settings.pop("band_statistics", None)

    def _gather_layer_band_statistics(self, layer) -> Optional[list]:
        if layer is None or not layer.isValid():
            return None
        try:
            band_count = layer.bandCount()
        except Exception:
            band_count = 0
        if band_count <= 0:
            return None

        try:
            renderer = layer.renderer()
        except Exception:
            renderer = None

        used_bands = None
        if renderer is not None:
            try:
                used = renderer.usesBands()
                if used:
                    used_bands = [
                        int(band) for band in used if isinstance(band, (int, float))
                    ]
            except Exception:
                used_bands = None

        if not used_bands:
            used_bands = list(range(1, band_count + 1))

        band_stats = []
        provider = None
        for band in used_bands:
            min_val = None
            max_val = None
            contrast_fn = None
            if renderer is not None:
                contrast_fn = getattr(renderer, "contrastEnhancement", None)
            contrast = None
            if callable(contrast_fn):
                try:
                    contrast = contrast_fn(band)
                except TypeError:
                    try:
                        contrast = contrast_fn()
                    except Exception:
                        contrast = None
            if contrast is not None:
                try:
                    min_val = float(contrast.minimumValue())
                except Exception:
                    pass
                try:
                    max_val = float(contrast.maximumValue())
                except Exception:
                    pass

            if (min_val is None or max_val is None) and renderer is not None:
                minmax_fn = getattr(renderer, "minMaxValues", None)
                if callable(minmax_fn):
                    try:
                        try:
                            minmax = minmax_fn(band)
                        except TypeError:
                            minmax = minmax_fn()
                        if isinstance(minmax, dict):
                            band_key = band if band in minmax else str(band)
                            band_info = minmax.get(band_key)
                            if isinstance(band_info, dict):
                                if min_val is None and band_info.get("min") is not None:
                                    min_val = float(band_info["min"])
                                if max_val is None and band_info.get("max") is not None:
                                    max_val = float(band_info["max"])
                        elif isinstance(minmax, (list, tuple)) and len(minmax) >= 2:
                            if min_val is None and minmax[0] is not None:
                                min_val = float(minmax[0])
                            if max_val is None and minmax[1] is not None:
                                max_val = float(minmax[1])
                    except Exception:
                        pass

            if min_val is None or max_val is None:
                if provider is None:
                    try:
                        provider = layer.dataProvider()
                    except Exception:
                        provider = None
                if provider is not None:
                    try:
                        stats = layer.bandStatistics(
                            band,
                            QgsRasterBandStats.Stats.Min | QgsRasterBandStats.Stats.Max,
                        )
                        if (
                            min_val is None
                            and getattr(stats, "minimumValue", None) is not None
                        ):
                            min_val = float(stats.minimumValue)
                        if (
                            max_val is None
                            and getattr(stats, "maximumValue", None) is not None
                        ):
                            max_val = float(stats.maximumValue)
                    except Exception:
                        pass

            if min_val is None and max_val is None:
                continue
            band_stats.append({"band": int(band), "min": min_val, "max": max_val})

        return band_stats or None

    def _capture_canvas_for_remote(self, layer, capture_mode: str) -> dict:
        """Render the canvas onto the declared grid for a ``rendered`` input (main thread).

        The render excludes canvas items (tile outlines, SAM prompt markers), so
        nothing has to be hidden first, and its GeoTIFF is georeferenced from the
        map settings rather than from a widget grab (plan item 20).
        """

        if not self.iface or not hasattr(self.iface, "mapCanvas"):
            raise RuntimeError("QGIS interface is unavailable for capture.")

        map_canvas = self.iface.mapCanvas()
        if map_canvas is None:
            raise RuntimeError("No active map canvas to capture.")

        sanitized_name = canvas.sanitize_directory_name(layer.name())
        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.inference_settings["run_timestamp"] = timestamp
        run_dir, run_dir_is_temp = self._prepare_inference_run_directory(
            layer.name() or sanitized_name, timestamp
        )
        geotiff_path = run_dir / f"{sanitized_name}_{timestamp}_{capture_mode}.tif"
        capture = canvas.render_capture(
            map_canvas, str(geotiff_path), capture_mode, size=CENTER_WINDOW_PX, logger=self.logger
        )
        return {
            "path": capture["path"],
            "layer_source_path": capture["path"],
            "run_dir": str(run_dir),
            "run_dir_is_temp": run_dir_is_temp,
            "capture_timestamp": timestamp,
            "capture_extent": capture["extent"],
            "capture_method": "render_job",
            "width": capture["width"],
            "height": capture["height"],
            "output_dir": str(run_dir),
        }
