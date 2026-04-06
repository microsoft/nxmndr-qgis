# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import base64
import contextlib
import json
import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from urllib.parse import urljoin

import numpy as np
import requests
from PIL import Image
from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtGui import QColor
from qgis.core import (
    QgsApplication,
    QgsContrastEnhancement,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsMapLayer,
    QgsCoordinateReferenceSystem,
    QgsPalettedRasterRenderer,
    QgsPointXY,
    QgsProject,
    QgsRasterLayer,
    QgsRasterTransparency,
    QgsRectangle,
    QgsTask,
    QgsVectorFileWriter,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QVariant

from osgeo import gdal  # type: ignore

from ..inference import get_inference_backend
from ..qgis_logging import get_qgis_logger
from ..inference.io import (
    build_output_path,
    capture_temp_dirs,
    get_intermediate_dir,
    get_prompt_output_dir,
    load_raster_array,
    numpy_to_gdal_dtype,
    parse_geotransform,
)
from .huggingface import apply_hf_token, normalize_hf_source
from ..inference.tiling import parse_band_mapping, parse_int_pair
from nxmndr import client as nx_client
from nxmndr.inference.image_utils import boxes_to_polygons, unpack_tensor_bundle


TASK_ALIASES = {
    "embedding_visualization": "embedding",
    "embedding_generation": "embedding",
    "features": "embedding",
    "feature": "embedding",
}

DEFAULT_TASK = "segmentation"


def normalize_task(task_value: Optional[str]) -> Optional[str]:
    if not task_value:
        return task_value
    lowered = task_value.lower()
    return TASK_ALIASES.get(lowered, lowered)


@dataclass
class RemoteEndpointConfig:
    endpoint: str
    model_id: Optional[str] = None
    timeout: float = 120.0


class InferenceTask(QgsTask):
    def __init__(
        self,
        model_info,
        inference_settings,
        iface,
        debug_mode=False,
        description="Inference Task",
    ):
        super().__init__(description, QgsTask.CanCancel)
        self.logger = get_qgis_logger("nxmndr.InferenceTask")
        # Keep original reference separate; merge settings for runtime use
        self.base_model_info = model_info
        merged = dict(model_info)
        if inference_settings:
            merged.update(inference_settings)
        self.model_info = merged
        self.inference_settings = inference_settings or {}
        self.iface = iface
        self.debug_mode = debug_mode
        self.result = None
        self.error_msg = None
        self._cancelled = False
        self.progress_callback = None
        self._http_session = requests.Session()
        self._capture_temp_ctx = capture_temp_dirs(
            self.inference_settings, self.model_info, logger=self.logger
        )
        self._capture_temp_dirs = self._capture_temp_ctx.__enter__()
        # Use timestamp from settings if available (shared with capture), otherwise create new
        self._run_timestamp = self.inference_settings.get(
            "run_timestamp", datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        self._tile_status_callback = None

    def run(self):
        try:
            self.logger.debug(
                f"[InferenceTask] Starting run with model_info: {self.model_info}"
            )
            try:
                self.logger.info(
                    "[InferenceTask] Executing inference (model=%s, provider=%s, layer=%s)",
                    self.model_info.get("model_id")
                    or self.model_info.get("name")
                    or self.model_info.get("path")
                    or "<unknown>",
                    self.model_info.get("provider") or "local",
                    self.model_info.get("layer_name")
                    or self.model_info.get("layer_id")
                    or "<active layer>",
                )
            except Exception:
                pass
            self._ensure_local_cache_dir()
            layer = None
            layer_id = self.model_info.get("layer_id")
            if layer_id:
                layer = QgsProject.instance().mapLayer(layer_id)
            if layer is None and self.iface:
                layer = self.iface.activeLayer()
            if layer is None or layer.type() != QgsMapLayer.RasterLayer:
                self.logger.error(
                    "[InferenceTask] No raster layer selected for inference."
                )
                self.error_msg = "No raster layer selected for inference."
                return False
            try:
                self.model_info["layer_name"] = layer.name()
            except Exception:
                pass
            if hasattr(layer, "source"):
                try:
                    self.model_info["layer_source"] = layer.source()
                except Exception:
                    pass
            model_id = (
                self.model_info.get("path")
                or self.model_info.get("model_id")
                or self.model_info.get("name")
            )
            self.logger.debug(f"[InferenceTask] Selected model_id: {model_id}")
            provider_id = self.model_info.get("provider")
            self.logger.info(
                f"[InferenceTask] Provider: {provider_id}, model_info keys: {list(self.model_info.keys())}"
            )
            backend = get_inference_backend(
                self.model_info,
                model_id,
                self.iface,
                model_info=self.model_info,
                provider=provider_id,
            )
            self.logger.info(f"[InferenceTask] Backend type: {type(backend).__name__}")
            backend.layer = layer
            try:
                backend.load_model()
            except NotImplementedError:
                pass
            except Exception as e:
                self.logger.error(f"[InferenceTask] load_model error: {e}")
            task_type = (
                self.model_info.get("task_type")
                or self.model_info.get("pipeline")
                or self.model_info.get("task")
                or "classification"
            )
            self.model_info["task_type"] = task_type
            self.model_info["pipeline"] = task_type
            debug_mode = bool(self.debug_mode or self.model_info.get("debug_mode"))
            unrectified = bool(self.model_info.get("unrectified", False))
            try:
                self.logger.debug(
                    "[InferenceTask] Dispatching run_inference with capture=%s, debug=%s",
                    self.model_info.get("capture_layer_source")
                    or self.model_info.get("layer_source"),
                    debug_mode,
                )
            except Exception:
                pass
            inference_result = backend.run_inference(
                task_type,
                debug_mode=debug_mode,
                unrectified=unrectified,
                progress_callback=self.progress_callback,
                tile_status_callback=self._tile_status_callback,
                cancel_fn=lambda: self._cancelled or self.isCanceled(),
            )
            if (
                isinstance(inference_result, dict)
                and inference_result.get("provider") == "remote"
            ):
                transport = (
                    self.inference_settings.get("remote_transport")
                    or inference_result.get("transport")
                    or "grpc"
                ).lower()
                try:
                    if transport == "http":
                        self.result = self._run_remote_endpoint_http(inference_result)
                    else:
                        self.result = self._run_remote_endpoint_grpc(inference_result)
                    return True
                except Exception as exc:
                    self.logger.error(f"[InferenceTask] Remote inference failed: {exc}")
                    self.error_msg = str(exc)
                    return False

            self.result = inference_result
            try:
                self.logger.info(
                    "[InferenceTask] Inference finished (result_type=%s)",
                    type(inference_result).__name__,
                )
            except Exception:
                pass
            return True
        except Exception as e:
            self.logger.error(f"[InferenceTask] Exception in run: {e}")
            self.error_msg = str(e)
            return False

    def finished(self, result):
        if result:
            if isinstance(self.result, QgsRasterLayer):
                self.logger.info("Inference finished; remote raster layer added.")
            elif isinstance(self.result, np.ndarray):
                self.logger.info("Inference finished; prediction raster layer added.")
            else:
                self.logger.info("Inference finished (non-array result).")
        self._close_capture_temp_ctx()
        self._http_session.close()

    def cancel(self):
        self._cancelled = True
        self._close_capture_temp_ctx()
        super().cancel()

    def set_progress_callback(self, cb):
        self.progress_callback = cb

    def set_tile_status_callback(self, cb):
        self._tile_status_callback = cb

    def _close_capture_temp_ctx(self) -> None:
        try:
            ctx = getattr(self, "_capture_temp_ctx", None)
            if ctx:
                ctx.__exit__(None, None, None)
        except Exception:
            pass
        self._capture_temp_ctx = None

    def _ensure_local_cache_dir(self) -> None:
        cache_candidate = None
        if isinstance(self.model_info, dict):
            cache_candidate = self.model_info.get("local_cache_dir")
        if cache_candidate is None and isinstance(self.inference_settings, dict):
            cache_candidate = self.inference_settings.get("local_cache_dir")
        if not cache_candidate:
            return
        try:
            expanded = os.path.expandvars(str(cache_candidate))
            resolved = Path(expanded).expanduser()
        except Exception:
            return
        try:
            resolved.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        resolved_path = str(resolved)
        if isinstance(self.model_info, dict):
            self.model_info["local_cache_dir"] = resolved_path
        if isinstance(self.inference_settings, dict):
            self.inference_settings["local_cache_dir"] = resolved_path
        for env_var in ("TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE"):
            if not os.environ.get(env_var):
                os.environ[env_var] = resolved_path

    # ------------------------------------------------------------------
    # Remote endpoint helpers

    def _resolve_layer_source(self, payload: Dict[str, Any]) -> Optional[str]:
        """Get the layer source path (captured screenshot or original raster)."""
        # Check for captured screenshot path first
        source = (
            self.inference_settings.get("layer_source")
            or self.inference_settings.get("capture_layer_source")
            or self.inference_settings.get("layer_source_override")
            or payload.get("layer_source")
            or self.model_info.get("layer_source")
        )
        if not source:
            return None

        if isinstance(source, str):
            cleaned = source.strip()
            lowered = cleaned.lower()
            # Skip XYZ/remote tile provider URIs which GDAL cannot open
            if "type=xyz" in lowered or lowered.startswith("crs="):
                return None
            return cleaned

        return None

    def _load_raster_array(self, file_path: str):
        """Load a raster file as numpy array with geospatial metadata."""
        # Load the image
        with Image.open(file_path) as img:
            if img.mode == "RGBA":
                img = img.convert("RGB")
            array = np.array(img)

        # For captured screenshots, we don't have real geotransform/projection
        # Return placeholder values - the server will handle the actual inference
        geotransform = None
        projection = None

        return array, geotransform, projection

    def _run_tiled_inference(
        self,
        grpc_client: nx_client.InferenceGrpcClient,
        model_id: str,
        array: np.ndarray,
        chip_h: int,
        chip_w: int,
        options: Dict[str, str],
    ):
        """Run tiled inference by splitting array into chips client-side and calling predict for each.

        Args:
            grpc_client: gRPC client for making predict calls
            model_id: Server-assigned model ID
            array: Input array with shape (H, W, C) or (H, W)
            chip_h: Tile height in pixels
            chip_w: Tile width in pixels
            options: Additional options to pass to predict

        Returns:
            PredictResult with reconstructed output
        """
        # Determine array dimensions
        if array.ndim == 2:
            h, w = array.shape
            channels = None
        elif array.ndim == 3:
            h, w, channels = array.shape
        else:
            raise ValueError(f"Expected 2D or 3D array, got shape {array.shape}")

        # Calculate number of tiles needed (no overlap/stride for now)
        rows = (h + chip_h - 1) // chip_h  # Ceiling division
        cols = (w + chip_w - 1) // chip_w
        total_tiles = rows * cols

        self.logger.info(
            "[InferenceTask] Client-side tiling: splitting %s into %d tiles (%dx%d chips of size %dx%d)",
            array.shape,
            total_tiles,
            rows,
            cols,
            chip_h,
            chip_w,
        )

        # Store tile results for reconstruction
        tile_results = []
        output_shape = None
        output_dtype = None

        # Process each tile
        for row_idx in range(rows):
            for col_idx in range(cols):
                tile_num = row_idx * cols + col_idx + 1

                # Calculate tile bounds
                y_start = row_idx * chip_h
                y_end = min(y_start + chip_h, h)
                x_start = col_idx * chip_w
                x_end = min(x_start + chip_w, w)

                # Extract tile (may be smaller than chip_size at edges)
                if channels is not None:
                    tile = array[y_start:y_end, x_start:x_end, :]
                else:
                    tile = array[y_start:y_end, x_start:x_end]

                # Pad edge tiles to chip_size if needed
                tile_h_actual, tile_w_actual = tile.shape[:2]
                if tile_h_actual < chip_h or tile_w_actual < chip_w:
                    if channels is not None:
                        pad_h = chip_h - tile_h_actual
                        pad_w = chip_w - tile_w_actual
                        tile = np.pad(
                            tile,
                            ((0, pad_h), (0, pad_w), (0, 0)),
                            mode="constant",
                            constant_values=0,
                        )
                    else:
                        pad_h = chip_h - tile_h_actual
                        pad_w = chip_w - tile_w_actual
                        tile = np.pad(
                            tile,
                            ((0, pad_h), (0, pad_w)),
                            mode="constant",
                            constant_values=0,
                        )

                # Update progress
                if self.progress_callback:
                    progress = 30 + int((tile_num / total_tiles) * 50)  # 30-80% range
                    self.progress_callback(
                        progress, f"Processing tile {tile_num}/{total_tiles}..."
                    )

                # Run prediction on this tile
                self.logger.debug(
                    "[InferenceTask] Processing tile %d/%d (row=%d, col=%d, shape=%s)",
                    tile_num,
                    total_tiles,
                    row_idx,
                    col_idx,
                    tile.shape,
                )

                result = grpc_client.predict(
                    model_id=str(model_id), tensor=tile, options=options
                )

                # Deserialize output
                tile_output = np.frombuffer(result.output, dtype=result.dtype).reshape(
                    result.shape
                )

                # Unpad if we padded the input
                if tile_h_actual < chip_h or tile_w_actual < chip_w:
                    tile_output = tile_output[:tile_h_actual, :tile_w_actual]

                # Store result with position info
                tile_results.append(
                    {
                        "output": tile_output,
                        "row": row_idx,
                        "col": col_idx,
                        "y_start": y_start,
                        "y_end": y_end,
                        "x_start": x_start,
                        "x_end": x_end,
                        "metadata": dict(
                            result.metadata
                        ),  # Capture metadata from each tile
                    }
                )

                # Capture output shape/dtype from first tile
                if output_shape is None:
                    output_shape = tile_output.shape
                    output_dtype = tile_output.dtype

        # Reconstruct full output from tiles
        self.logger.info(
            "[InferenceTask] Reconstructing output from %d tiles", len(tile_results)
        )

        # Determine output dimensions based on first tile
        if len(output_shape) == 2:
            # Output is 2D (h, w)
            full_output = np.zeros((h, w), dtype=output_dtype)

            # Place each tile in the correct position
            for tile_info in tile_results:
                y_start = tile_info["y_start"]
                y_end = tile_info["y_end"]
                x_start = tile_info["x_start"]
                x_end = tile_info["x_end"]
                tile_out = tile_info["output"]
                full_output[y_start:y_end, x_start:x_end] = tile_out

        elif len(output_shape) == 3:
            # Check if this is segmentation masks (num_masks, h, w) or standard (h, w, c)
            # If first dimension is much smaller than others, likely masks first
            if output_shape[0] < output_shape[1] and output_shape[0] < output_shape[2]:
                # Segmentation masks: (num_masks, h, w) - each tile has variable number of masks
                # We need to collect all masks from all tiles and place them in full image space
                all_masks = []

                for tile_info in tile_results:
                    y_start = tile_info["y_start"]
                    y_end = tile_info["y_end"]
                    x_start = tile_info["x_start"]
                    x_end = tile_info["x_end"]
                    tile_out = tile_info[
                        "output"
                    ]  # Shape: (num_masks_in_tile, tile_h, tile_w)

                    # Create full-size masks for each mask in this tile
                    for mask_idx in range(tile_out.shape[0]):
                        full_mask = np.zeros((h, w), dtype=output_dtype)
                        full_mask[y_start:y_end, x_start:x_end] = tile_out[mask_idx]
                        all_masks.append(full_mask)

                # Stack all masks: (total_num_masks, h, w)
                if all_masks:
                    full_output = np.stack(all_masks, axis=0)
                else:
                    # No masks found
                    full_output = np.zeros((0, h, w), dtype=output_dtype)
            else:
                # Standard image: (h, w, c)
                full_output = np.zeros((h, w, output_shape[2]), dtype=output_dtype)

                # Place each tile in the correct position
                for tile_info in tile_results:
                    y_start = tile_info["y_start"]
                    y_end = tile_info["y_end"]
                    x_start = tile_info["x_start"]
                    x_end = tile_info["x_end"]
                    tile_out = tile_info["output"]
                    full_output[y_start:y_end, x_start:x_end] = tile_out
        else:
            raise ValueError(f"Unexpected output shape from tile: {output_shape}")

        # Merge metadata from all tiles (use first tile's metadata as base)
        merged_metadata = {}
        if tile_results:
            merged_metadata = tile_results[0].get("metadata", {}).copy()

        # Create a PredictResult-like object to return
        class TiledResult:
            def __init__(self, output_array, metadata):
                self.output = output_array.tobytes()
                self.shape = list(output_array.shape)
                self.dtype = str(output_array.dtype)
                self.metadata = metadata

        return TiledResult(full_output, merged_metadata)

    def _build_remote_config(self, payload: Dict[str, Any]) -> RemoteEndpointConfig:
        endpoint = str(payload.get("endpoint") or "").strip()
        if not endpoint:
            raise RuntimeError("Remote provider missing endpoint URL.")

        timeout = self.inference_settings.get("remote_timeout")
        if timeout is None:
            timeout = payload.get("timeout")
        try:
            timeout_val = float(timeout) if timeout is not None else 120.0
        except (TypeError, ValueError):
            timeout_val = 120.0

        model_id = payload.get("model_id") or self.model_info.get("model_id")

        return RemoteEndpointConfig(
            endpoint=endpoint, model_id=model_id, timeout=timeout_val
        )

    def _run_remote_endpoint_grpc(self, payload: Dict[str, Any]):
        config = self._build_remote_config(payload)
        metadata = self._build_remote_metadata(payload)
        source_path = self._resolve_layer_source(payload)

        model_id = config.model_id or metadata.get("model_id")
        if not model_id:
            raise RuntimeError("Remote gRPC inference requires a model identifier.")

        metadata["model_id"] = model_id

        if not source_path:
            raise RuntimeError(
                "Remote gRPC inference requires a raster path to stream."
            )

        self.logger.info(
            "[InferenceTask] gRPC inference request for %s to %s",
            model_id,
            config.endpoint,
        )

        array, geotransform, projection = load_raster_array(source_path)
        options = self._build_predict_options(metadata, geotransform, projection)

        self.logger.info(
            "[InferenceTask] Predict options being sent: task_type=%s, all_options=%s",
            options.get("task_type"),
            {k: v for k, v in options.items() if k != "geotransform"},
        )

        # Get chip size from settings
        chip_size = self.inference_settings.get("chip_size")
        self.logger.info(
            "[InferenceTask] chip_size from settings: %s",
            chip_size,
        )
        if chip_size and isinstance(chip_size, (list, tuple)) and len(chip_size) >= 2:
            chip_h, chip_w = int(chip_size[0]), int(chip_size[1])
            self.logger.info(
                "[InferenceTask] Tiling %s image into %dx%d chips",
                array.shape,
                chip_h,
                chip_w,
            )
        else:
            # No tiling, send full array
            chip_h, chip_w = None, None

        grpc_client = nx_client.InferenceGrpcClient(
            config.endpoint, timeout=config.timeout
        )

        # Determine if this is a HuggingFace model that may need downloading
        is_huggingface = metadata.get("format", "").lower() == "huggingface"
        model_name = metadata.get("name") or model_id

        # Load model on server (may involve downloading weights)
        if self.progress_callback:
            if is_huggingface:
                self.progress_callback(5, f"Preparing {model_name}...")
            else:
                self.progress_callback(10, "Loading model on remote server...")

        try:
            self.logger.info(
                "[InferenceTask] Loading model %s on remote server (format: %s)",
                model_id,
                metadata.get("format", "unknown"),
            )

            if self.progress_callback and is_huggingface:
                self.progress_callback(
                    10, f"Downloading model weights for {model_name}..."
                )

            server_model_id = grpc_client.load_model(
                model_id=str(model_id), spec=metadata
            )

            if self.progress_callback and is_huggingface:
                self.progress_callback(25, f"Model {model_name} loaded from cache")

            self.logger.info(
                "[InferenceTask] Model loaded successfully: %s (server_id: %s)",
                model_id,
                server_model_id,
            )
        except nx_client.InferenceGrpcError as err:
            self.logger.error("[InferenceTask] LoadModel failed: %s", err)
            raise RuntimeError(f"Failed to load model on remote server: {err}") from err

        if self.progress_callback:
            self.progress_callback(30, "Running inference...")

        try:
            if chip_h and chip_w:
                # Tile the array and process each chip
                result = self._run_tiled_inference(
                    grpc_client, server_model_id, array, chip_h, chip_w, options
                )
            else:
                # Send full array
                result = grpc_client.predict(
                    model_id=str(server_model_id), tensor=array, options=options
                )
        except nx_client.InferenceGrpcError as err:
            raise RuntimeError(f"Remote gRPC predict failed: {err}") from err

        if self.progress_callback:
            self.progress_callback(90, "Processing results...")

        if not result.output:
            raise RuntimeError("Remote gRPC response missing output buffer.")

        self.logger.info(
            "[InferenceTask] gRPC result: output_bytes=%d, dtype=%s, shape=%s",
            len(result.output),
            result.dtype,
            result.shape,
        )

        try:
            response_dtype = np.dtype(result.dtype) if result.dtype else array.dtype
        except (TypeError, ValueError):
            response_dtype = array.dtype

        output = np.frombuffer(result.output, dtype=response_dtype)

        self.logger.info(
            "[InferenceTask] Deserialized output: size=%d, min=%s, max=%s, mean=%s",
            output.size,
            output.min(),
            output.max(),
            output.mean(),
        )

        target_shape = tuple(result.shape) if result.shape else array.shape
        try:
            output = output.reshape(target_shape)
        except ValueError as exc:
            raise RuntimeError(
                f"Remote gRPC response shape mismatch: {target_shape}"
            ) from exc

        self.logger.info(
            "[InferenceTask] Reshaped output: shape=%s, min=%s, max=%s",
            output.shape,
            output.min(),
            output.max(),
        )

        response_metadata = dict(result.metadata)
        self.logger.info(
            "[InferenceTask] Response metadata keys: %s, result_type=%r",
            list(response_metadata.keys()),
            response_metadata.get("result_type"),
        )
        payload_format = (response_metadata.get("payload_format") or "").lower()
        transform_override = parse_geotransform(
            response_metadata.get("geotransform"), logger=self.logger
        )
        projection_override = (
            response_metadata.get("projection")
            or response_metadata.get("crs_wkt")
            or response_metadata.get("crs")
        )
        geotransform = transform_override or geotransform
        projection = projection_override or projection

        if payload_format == "npz":
            bundle = unpack_tensor_bundle(output.tobytes())
            return self._handle_hybrid_bundle(
                bundle, geotransform, projection, payload, response_metadata
            )

        return self._materialize_array_raster(
            output, geotransform, projection, payload, response_metadata
        )

    def _run_remote_endpoint_http(self, payload: Dict[str, Any]):
        config = self._build_remote_config(payload)
        metadata = self._build_remote_metadata(payload)
        source_path = self._resolve_layer_source(payload)

        model_id = config.model_id or metadata.get("model_id")
        if model_id:
            metadata["model_id"] = model_id

        self.logger.info(
            "[InferenceTask] Sending inference request for %s to %s",
            metadata.get("model_id", "<unknown>"),
            config.endpoint,
        )

        with contextlib.ExitStack() as stack:
            files = None
            if source_path:
                try:
                    file_handle = stack.enter_context(open(source_path, "rb"))
                    files = {
                        "raster": (
                            os.path.basename(source_path),
                            file_handle,
                            "application/octet-stream",
                        )
                    }
                except FileNotFoundError:
                    self.logger.warning(
                        "[InferenceTask] Raster source %s not accessible; proceeding without binary upload.",
                        source_path,
                    )

            response = self._http_session.post(
                config.endpoint,
                data={"payload": json.dumps(metadata)},
                files=files,
                timeout=config.timeout,
            )

        return self._process_remote_response(response, payload, config.endpoint)

    def _build_predict_options(
        self,
        metadata: Dict[str, Any],
        transform: Sequence[float],
        projection: Optional[str],
    ) -> Dict[str, str]:
        """Create the options map for a gRPC Predict request."""

        extras = metadata.get("extras") or {}
        raw_options: Dict[str, Any] = dict(extras)

        for key in (
            "layer_name",
            "layer_source",
            "provider_name",
            "task_type",
            "return_embeddings",
            "band_statistics",
            "chip_size",
            "stride",
            "band_mapping",
        ):
            value = metadata.get(key)
            if value is not None:
                raw_options[key] = value

        if transform and len(transform) == 6:
            try:
                raw_options["geotransform"] = [float(v) for v in transform]
            except Exception:
                pass

        if projection:
            raw_options["projection"] = projection

        # Transform SAM prompts from map coordinates to pixel coordinates
        if transform and len(transform) == 6 and "sam_input_points" in raw_options:
            try:
                points = raw_options["sam_input_points"]
                if isinstance(points, str):
                    points = json.loads(points)

                # Transform each point from map coords to pixel coords
                # Geotransform: [x_origin, pixel_width, 0, y_origin, 0, -pixel_height]
                x_origin, pixel_width, _, y_origin, _, pixel_height = transform

                transformed_points = []
                for image_points in points:  # Image level
                    for obj_points in image_points:  # Object level
                        for point_group in obj_points:  # Point level
                            for coord in point_group:  # Coordinates
                                map_x, map_y = coord
                                # Convert map coordinates to pixel coordinates
                                pixel_x = int((map_x - x_origin) / pixel_width)
                                pixel_y = int((map_y - y_origin) / pixel_height)
                                transformed_points.append([[[[pixel_x, pixel_y]]]])

                raw_options["sam_input_points"] = transformed_points
                self.logger.info(
                    f"[InferenceTask] Transformed {len(transformed_points)} SAM points from map to pixel coordinates"
                )
            except Exception as e:
                self.logger.warning(
                    f"[InferenceTask] Failed to transform SAM points: {e}"
                )

        def _stringify(value: Any) -> Optional[str]:
            if value is None:
                return None
            if isinstance(value, (dict, list, tuple)):
                try:
                    return json.dumps(value)
                except TypeError:
                    return str(value)
            if isinstance(value, (str, int, float, bool)):
                return str(value)
            try:
                return json.dumps(value)
            except TypeError:
                return str(value)

        encoded: Dict[str, str] = {}
        for key, value in raw_options.items():
            stringified = _stringify(value)
            if stringified is not None:
                encoded[str(key)] = stringified

        return encoded

    def _apply_segmentation_styling(self, layer: QgsRasterLayer, num_bands: int):
        """Apply appropriate styling for segmentation mask layers with transparency."""
        try:
            # Set transparency for 0 values (background)
            transparency = QgsRasterTransparency()
            transparent_pixel_value_list = []

            # Make 0 (background) transparent for all bands
            for band in range(1, num_bands + 1):
                transparent_single_value_pixel = (
                    QgsRasterTransparency.TransparentSingleValuePixel()
                )
                transparent_single_value_pixel.min = 0
                transparent_single_value_pixel.max = 0
                transparent_single_value_pixel.percentTransparent = 100
                transparent_pixel_value_list.append(transparent_single_value_pixel)

            transparency.setTransparentSingleValuePixelList(
                transparent_pixel_value_list
            )

            # Apply transparency to renderer
            renderer = layer.renderer()
            if renderer:
                renderer.setRasterTransparency(transparency)

                # Also apply contrast enhancement to make masks visible
                for band in range(1, min(num_bands + 1, 4)):
                    enhancement = QgsContrastEnhancement()
                    enhancement.setContrastEnhancementAlgorithm(
                        QgsContrastEnhancement.StretchToMinimumMaximum
                    )
                    renderer.setContrastEnhancement(enhancement)

                layer.setRenderer(renderer)

            # Refresh layer
            layer.triggerRepaint()

            self.logger.info(
                f"[InferenceTask] Applied segmentation styling with transparency to layer with {num_bands} bands"
            )
        except Exception as e:
            self.logger.warning(
                f"[InferenceTask] Failed to apply segmentation styling: {e}"
            )

    def _materialize_array_raster(
        self,
        array: np.ndarray,
        geotransform: Sequence[float],
        projection: Optional[str],
        payload: Dict[str, Any],
        metadata: Optional[Dict[str, str]] = None,
    ):
        self.logger.info(
            "[InferenceTask] Materializing array raster: shape=%s, dtype=%s, min=%s, max=%s",
            array.shape,
            array.dtype,
            array.min(),
            array.max(),
        )

        result_type = (metadata or {}).get("result_type", "")
        self.logger.info(
            "[InferenceTask] Result type from metadata: %r, full metadata keys: %s",
            result_type,
            list((metadata or {}).keys()),
        )

        if array.ndim == 2:
            band_data = [np.ascontiguousarray(array)]
        elif array.ndim == 3:
            # Detect segmentation masks: either by metadata or by shape heuristic
            # If first dimension is much smaller than spatial dimensions, it's likely (num_masks, h, w)
            is_masks_first = result_type == "segmentation_mask" or (
                array.shape[0] < array.shape[1] // 2
                and array.shape[0] < array.shape[2] // 2
            )

            if is_masks_first:
                # Each mask becomes a separate band: (num_masks, height, width)
                band_data = [
                    np.ascontiguousarray(array[idx, :, :])
                    for idx in range(array.shape[0])
                ]
                self.logger.info(
                    "[InferenceTask] Segmentation mask format detected: created %d bands from shape %s",
                    len(band_data),
                    array.shape,
                )
            else:
                # Standard image format: (height, width, channels)
                band_data = [
                    np.ascontiguousarray(array[:, :, idx])
                    for idx in range(array.shape[2])
                ]
                self.logger.info(
                    "[InferenceTask] Standard image format: created %d bands from shape %s",
                    len(band_data),
                    array.shape,
                )
        else:
            raise RuntimeError(
                f"Unsupported raster array shape {array.shape} from remote response."
            )

        gdal_dtype = numpy_to_gdal_dtype(band_data[0].dtype)
        if gdal_dtype == gdal.GDT_Unknown:
            band_data = [band.astype(np.float32) for band in band_data]
            gdal_dtype = gdal.GDT_Float32

        rows, cols = band_data[0].shape

        self.logger.info(
            "[InferenceTask] Creating GDAL dataset: cols=%d, rows=%d, bands=%d, dtype=%s",
            cols,
            rows,
            len(band_data),
            gdal_dtype,
        )

        model_id = payload.get("model_id") or self.model_info.get("name") or "model"
        provider_name = (
            self.model_info.get("provider_name")
            or payload.get("provider_name")
            or (payload.get("extras") or {}).get("provider_name")
        )
        path = str(
            build_output_path(
                model_id,
                "outputs/remote",
                self._run_timestamp,
                capture_output_dir=self.inference_settings.get("capture_output_dir"),
                logger=self.logger,
            )
        )

        driver = gdal.GetDriverByName("GTiff")
        dataset = driver.Create(path, cols, rows, len(band_data), gdal_dtype)
        if dataset is None:
            raise RuntimeError("Failed to allocate GeoTIFF for remote raster output.")

        if geotransform and len(geotransform) == 6:
            try:
                dataset.SetGeoTransform(tuple(float(v) for v in geotransform))
            except Exception:
                pass

        if projection:
            try:
                dataset.SetProjection(projection)
            except Exception:
                pass

        for index, band in enumerate(band_data, start=1):
            raster_band = dataset.GetRasterBand(index)
            self.logger.debug(
                "[InferenceTask] Writing band %d/%d: shape=%s, dtype=%s",
                index,
                len(band_data),
                band.shape,
                band.dtype,
            )
            raster_band.WriteArray(band)
            raster_band.FlushCache()

        dataset.FlushCache()
        dataset = None

        # Create descriptive layer name based on task type
        task_description = "prediction"
        if result_type == "segmentation_mask":
            task_description = "segmentation"
        elif result_type == "bounding_boxes":
            task_description = "detected objects"
        elif (
            result_type == "embeddings"
            or (metadata or {}).get("payload_format") == "npz"
        ):
            task_description = "embeddings"

        base_layer_name = f"{model_id} {task_description}"
        layer_name = base_layer_name

        # For segmentation masks with multiple bands, combine into single colored layer
        num_masks = len(band_data)
        if result_type == "segmentation_mask" and num_masks > 1:
            combined_path = self._create_combined_colored_masks(
                band_data, geotransform, projection, model_id
            )
            if combined_path:
                path = combined_path

        layer = QgsRasterLayer(path, layer_name)
        if not layer.isValid():
            raise RuntimeError(
                "Remote provider returned an invalid raster. Verify the response payload."
            )

        # Apply pseudocolor styling for segmentation masks
        if result_type == "segmentation_mask" and num_masks > 1:
            self._apply_pseudocolor_styling(layer, num_masks)

        # Store provider name as metadata
        if provider_name:
            layer.setCustomProperty("nxmndr_provider_name", str(provider_name))

        # Store model_id as metadata
        layer.setCustomProperty("nxmndr_model_id", str(model_id))

        # Store all inference settings as metadata
        for key, value in self.inference_settings.items():
            try:
                layer.setCustomProperty(f"nxmndr_setting_{key}", str(value))
            except Exception:
                pass

        # Store additional metadata from response
        if metadata:
            for key, value in metadata.items():
                try:
                    layer.setCustomProperty(f"nxmndr_metadata_{key}", str(value))
                except Exception:
                    pass

        # Handle SAM prompts - save as vector layers and create layer group
        sam_text_prompt = (metadata or {}).get(
            "sam_text_prompt"
        ) or self.inference_settings.get("sam_text_prompt")
        sam_input_points = self.inference_settings.get("sam_input_points")
        sam_input_bbox = self.inference_settings.get("sam_input_bbox")

        # Store text prompt as metadata
        if sam_text_prompt:
            layer.setCustomProperty("nxmndr_sam_text_prompt", str(sam_text_prompt))

        # Create vector layers for geometric prompts and group if present
        if sam_input_points or sam_input_bbox:
            prompt_layers = []

            # Create points layer
            if sam_input_points:
                points_layer = self._create_sam_points_layer(
                    sam_input_points,
                    geotransform,
                    projection,
                    f"{model_id} SAM points",
                    sam_text_prompt,
                )
                if points_layer:
                    prompt_layers.append(points_layer)

            # Create bbox layer
            if sam_input_bbox:
                bbox_layer = self._create_sam_bbox_layer(
                    sam_input_bbox,
                    geotransform,
                    projection,
                    f"{model_id} SAM bbox",
                    sam_text_prompt,
                )
                if bbox_layer:
                    prompt_layers.append(bbox_layer)

            # Create layer group if we have prompts
            if prompt_layers:
                group_name = self._build_group_name(base_layer_name, sam_text_prompt)
                self._create_layer_group_with_prompts(layer, prompt_layers, group_name)
                return layer

        QgsProject.instance().addMapLayer(layer)
        return layer

    def _create_combined_colored_masks(
        self,
        band_data: list,
        geotransform: Optional[Sequence[float]],
        projection: Optional[str],
        model_id: str,
    ) -> Optional[str]:
        """Combine multiple segmentation masks into single layer with unique IDs per mask."""
        try:
            rows, cols = band_data[0].shape
            # Create combined array where each mask gets a unique ID (1, 2, 3, ...)
            combined = np.zeros((rows, cols), dtype=np.uint8)

            for mask_id, mask in enumerate(band_data, start=1):
                # Apply this mask with its unique ID
                # Where mask > 0.5, set pixel to mask_id
                combined[mask > 0.5] = mask_id

            # Save as single-band GeoTIFF
            path = str(
                build_output_path(
                    f"{model_id}_colored",
                    "outputs/remote",
                    self._run_timestamp,
                    capture_output_dir=self.inference_settings.get(
                        "capture_output_dir"
                    ),
                    logger=self.logger,
                )
            )

            driver = gdal.GetDriverByName("GTiff")
            dataset = driver.Create(path, cols, rows, 1, gdal.GDT_Byte)

            if geotransform:
                dataset.SetGeoTransform(tuple(float(v) for v in geotransform))
            if projection:
                dataset.SetProjection(projection)

            band = dataset.GetRasterBand(1)
            band.WriteArray(combined)
            band.FlushCache()
            dataset.FlushCache()
            dataset = None

            self.logger.info(
                f"Combined {len(band_data)} masks into single colored layer with IDs 1-{len(band_data)}"
            )
            return path

        except Exception as e:
            self.logger.error(f"Failed to create combined colored masks: {e}")
            return None

    def _apply_pseudocolor_styling(self, layer, num_masks: int):
        """Apply pseudocolor renderer with distinct colors for each mask ID."""
        try:
            # Generate distinct colors for each mask
            classes = []

            # Background (0) is transparent
            classes.append(
                QgsPalettedRasterRenderer.Class(0, QColor(0, 0, 0, 0), "Background")
            )

            # Generate colors for each mask ID
            random.seed(42)  # Consistent colors across runs
            for mask_id in range(1, num_masks + 1):
                # Generate random bright colors
                hue = (mask_id * 137.5) % 360  # Golden angle for good distribution
                saturation = random.randint(70, 100)
                value = random.randint(70, 100)
                color = QColor.fromHsv(
                    int(hue), int(saturation * 2.55), int(value * 2.55)
                )
                color.setAlpha(200)  # Semi-transparent
                classes.append(
                    QgsPalettedRasterRenderer.Class(mask_id, color, f"Mask {mask_id}")
                )

            # Create paletted renderer
            renderer = QgsPalettedRasterRenderer(
                layer.dataProvider(),
                1,  # Band 1
                classes,
            )

            layer.setRenderer(renderer)
            layer.triggerRepaint()

            self.logger.info(
                f"Applied pseudocolor styling with {num_masks} distinct colors"
            )

        except Exception as e:
            self.logger.error(f"Failed to apply pseudocolor styling: {e}")

    def _create_separate_mask_layers(
        self,
        multi_band_path: str,
        model_id: str,
        task_description: str,
        num_masks: int,
        provider_name: Optional[str],
        metadata: Optional[dict],
        geotransform: Optional[Sequence[float]],
        projection: Optional[str],
    ):
        """Create separate raster layers for each segmentation mask."""
        try:
            # Open the multi-band raster
            src_ds = gdal.Open(multi_band_path, gdal.GA_ReadOnly)
            if not src_ds:
                raise RuntimeError("Failed to open multi-band raster")

            mask_layers = []

            # Handle SAM prompts
            sam_text_prompt = (metadata or {}).get(
                "sam_text_prompt"
            ) or self.inference_settings.get("sam_text_prompt")
            sam_input_points = self.inference_settings.get("sam_input_points")
            sam_input_bbox = self.inference_settings.get("sam_input_bbox")

            # Create individual mask layers
            for band_idx in range(1, num_masks + 1):
                # Read band
                band = src_ds.GetRasterBand(band_idx)
                band_array = band.ReadAsArray()

                # Create single-band file
                mask_path = str(
                    build_output_path(
                        f"{model_id}_mask_{band_idx}",
                        "outputs/masks",
                        self._run_timestamp,
                        capture_output_dir=self.inference_settings.get(
                            "capture_output_dir"
                        ),
                        logger=self.logger,
                    )
                )

                driver = gdal.GetDriverByName("GTiff")
                mask_ds = driver.Create(
                    mask_path,
                    src_ds.RasterXSize,
                    src_ds.RasterYSize,
                    1,
                    band.DataType,
                )

                if geotransform:
                    mask_ds.SetGeoTransform(geotransform)
                if projection:
                    mask_ds.SetProjection(projection)

                mask_band = mask_ds.GetRasterBand(1)
                mask_band.WriteArray(band_array)
                mask_band.FlushCache()
                mask_ds.FlushCache()
                mask_ds = None

                # Create layer
                mask_layer_name = f"{model_id} {task_description} - mask {band_idx}"
                mask_layer = QgsRasterLayer(mask_path, mask_layer_name)

                if mask_layer.isValid():
                    # Store metadata
                    if provider_name:
                        mask_layer.setCustomProperty(
                            "nxmndr_provider_name", str(provider_name)
                        )
                    mask_layer.setCustomProperty("nxmndr_model_id", str(model_id))
                    mask_layer.setCustomProperty("nxmndr_mask_index", band_idx)

                    # Store SAM text prompt as metadata
                    if sam_text_prompt:
                        mask_layer.setCustomProperty(
                            "nxmndr_sam_text_prompt", str(sam_text_prompt)
                        )

                    # Apply transparency styling
                    self._apply_segmentation_styling(mask_layer)

                    mask_layers.append(mask_layer)

            src_ds = None

            # Create prompt layers if geometric prompts exist
            prompt_layers = []
            if sam_input_points or sam_input_bbox:
                if sam_input_points:
                    points_layer = self._create_sam_points_layer(
                        sam_input_points,
                        geotransform,
                        projection,
                        f"{model_id} SAM points",
                        sam_text_prompt,
                    )
                    if points_layer:
                        prompt_layers.append(points_layer)

                if sam_input_bbox:
                    bbox_layer = self._create_sam_bbox_layer(
                        sam_input_bbox,
                        geotransform,
                        projection,
                        f"{model_id} SAM bbox",
                        sam_text_prompt,
                    )
                    if bbox_layer:
                        prompt_layers.append(bbox_layer)

            # Create layer group with all masks and prompts
            if mask_layers or prompt_layers:
                all_layers = prompt_layers + mask_layers
                group_name = self._build_group_name(
                    f"{model_id} {task_description}", sam_text_prompt
                )
                root = QgsProject.instance().layerTreeRoot()
                group = root.insertGroup(0, group_name)

                for lyr in all_layers:
                    QgsProject.instance().addMapLayer(lyr, False)
                    group.addLayer(lyr)

                self.logger.info(
                    f"Created {len(mask_layers)} separate mask layers in group '{group_name}'"
                )
                return mask_layers[0] if mask_layers else None

            return None

        except Exception as e:
            self.logger.error(f"Failed to create separate mask layers: {e}")
            # Fallback: return single multi-band layer
            layer = QgsRasterLayer(multi_band_path, f"{model_id} {task_description}")
            QgsProject.instance().addMapLayer(layer)
            return layer

    def _get_prompt_crs(
        self, projection: Optional[str]
    ) -> QgsCoordinateReferenceSystem:
        """Resolve a CRS for prompt layers using projection string or project default."""
        crs = QgsCoordinateReferenceSystem()

        if projection:
            if isinstance(projection, str) and projection.upper().startswith("EPSG:"):
                crs = QgsCoordinateReferenceSystem(projection)
            else:
                try:
                    crs.createFromWkt(projection)
                except Exception:
                    pass

        if not crs.isValid():
            try:
                crs = QgsProject.instance().crs()
            except Exception:
                crs = QgsCoordinateReferenceSystem()

        if not crs.isValid():
            crs = QgsCoordinateReferenceSystem("EPSG:4326")

        return crs

    def _get_prompt_output_dir(self) -> Path:
        """Get the directory to store prompt GeoJSON alongside captured inputs."""
        return get_prompt_output_dir(
            self.inference_settings.get("capture_output_dir"),
            self._run_timestamp,
            logger=self.logger,
        )

    def _create_sam_points_layer(
        self,
        points_data,
        geotransform: Sequence[float],
        projection: Optional[str],
        layer_name: str,
        sam_text_prompt: Optional[str] = None,
    ):
        """Create a vector layer for SAM point prompts."""
        try:
            # Parse points if string
            if isinstance(points_data, str):
                points_data = json.loads(points_data)

            if not geotransform:
                self.logger.warning(
                    "Cannot create SAM points layer without geotransform"
                )
                return None

            crs = self._get_prompt_crs(projection)

            # Create memory layer
            layer = QgsVectorLayer("Point", layer_name, "memory")
            layer.setCrs(crs)
            provider = layer.dataProvider()

            # Add label field (positive/negative)
            provider.addAttributes([QgsField("label", QVariant.String)])
            layer.updateFields()

            # Get labels if available
            labels = self.inference_settings.get("sam_input_labels", [])

            # Transform: [x_origin, pixel_width, 0, y_origin, 0, pixel_height]
            x_origin, pixel_width, _, y_origin, _, pixel_height = geotransform

            # Add features for each point
            features = []
            for idx, image_points in enumerate(points_data):
                for obj_points in image_points:
                    for point_group in obj_points:
                        for coord in point_group:
                            # Convert pixel to map coordinates
                            pixel_x, pixel_y = coord
                            map_x = x_origin + pixel_x * pixel_width
                            map_y = y_origin + pixel_y * pixel_height

                            feat = QgsFeature()
                            feat.setGeometry(
                                QgsGeometry.fromPointXY(QgsPointXY(map_x, map_y))
                            )

                            # Set label
                            label_val = labels[idx] if idx < len(labels) else 1
                            feat.setAttributes(
                                ["positive" if label_val == 1 else "negative"]
                            )
                            features.append(feat)

            provider.addFeatures(features)
            layer.updateExtents()

            if sam_text_prompt:
                layer.setCustomProperty("nxmndr_sam_text_prompt", str(sam_text_prompt))

            # Save to GeoJSON in the same input directory as the capture
            prompt_dir = self._get_prompt_output_dir()
            safe_name = layer_name.replace("/", "_").replace("\\", "_")
            output_path = prompt_dir / f"{safe_name}.geojson"

            error = QgsVectorFileWriter.writeAsVectorFormat(
                layer, str(output_path), "UTF-8", layer.crs(), "GeoJSON"
            )

            if error[0] == QgsVectorFileWriter.NoError:
                saved_layer = QgsVectorLayer(str(output_path), layer_name, "ogr")
                return saved_layer

            return None
        except Exception as e:
            self.logger.warning(f"Failed to create SAM points layer: {e}")
            return None

    def _create_sam_bbox_layer(
        self,
        bbox_data,
        geotransform: Sequence[float],
        projection: Optional[str],
        layer_name: str,
        sam_text_prompt: Optional[str] = None,
    ):
        """Create a vector layer for SAM bbox prompt."""
        try:
            # Parse bbox if string
            if isinstance(bbox_data, str):
                bbox_data = json.loads(bbox_data)

            if not geotransform:
                self.logger.warning("Cannot create SAM bbox layer without geotransform")
                return None

            crs = self._get_prompt_crs(projection)

            x_min, y_min, x_max, y_max = bbox_data

            # Create memory layer
            layer = QgsVectorLayer("Polygon", layer_name, "memory")
            layer.setCrs(crs)
            provider = layer.dataProvider()

            # Transform: [x_origin, pixel_width, 0, y_origin, 0, pixel_height]
            x_origin, pixel_width, _, y_origin, _, pixel_height = geotransform

            # Convert pixel to map coordinates
            map_x_min = x_origin + x_min * pixel_width
            map_y_min = y_origin + y_min * pixel_height
            map_x_max = x_origin + x_max * pixel_width
            map_y_max = y_origin + y_max * pixel_height

            # Create rectangle
            rect = QgsRectangle(map_x_min, map_y_min, map_x_max, map_y_max)
            feat = QgsFeature()
            feat.setGeometry(QgsGeometry.fromRect(rect))

            provider.addFeatures([feat])
            layer.updateExtents()

            if sam_text_prompt:
                layer.setCustomProperty("nxmndr_sam_text_prompt", str(sam_text_prompt))

            # Save to GeoJSON in the same input directory as the capture
            prompt_dir = self._get_prompt_output_dir()
            safe_name = layer_name.replace("/", "_").replace("\\", "_")
            output_path = prompt_dir / f"{safe_name}.geojson"

            error = QgsVectorFileWriter.writeAsVectorFormat(
                layer, str(output_path), "UTF-8", layer.crs(), "GeoJSON"
            )

            if error[0] == QgsVectorFileWriter.NoError:
                saved_layer = QgsVectorLayer(str(output_path), layer_name, "ogr")
                return saved_layer

            return None
        except Exception as e:
            self.logger.warning(f"Failed to create SAM bbox layer: {e}")
            return None

    def _create_layer_group_with_prompts(
        self,
        output_layer,
        prompt_layers: list,
        group_name: str,
    ):
        """Create a layer group containing output and prompt layers."""
        try:
            root = QgsProject.instance().layerTreeRoot()

            # Create group
            group = root.insertGroup(0, group_name)

            # Add output layer to group
            QgsProject.instance().addMapLayer(output_layer, False)
            group.addLayer(output_layer)

            # Add prompt layers to group
            for prompt_layer in prompt_layers:
                QgsProject.instance().addMapLayer(prompt_layer, False)
                group.addLayer(prompt_layer)

            self.logger.info(
                f"Created layer group '{group_name}' with {len(prompt_layers)} prompt layers"
            )
            return group
        except Exception as e:
            self.logger.warning(f"Failed to create layer group: {e}")
            # Fallback: add layers without grouping
            QgsProject.instance().addMapLayer(output_layer)
            for prompt_layer in prompt_layers:
                QgsProject.instance().addMapLayer(prompt_layer)
            return None

    def _build_group_name(self, base_name: str, sam_text_prompt: Optional[str]) -> str:
        if sam_text_prompt:
            return f"{base_name} (text prompt: {sam_text_prompt})"
        return base_name

    def _handle_hybrid_bundle(
        self,
        bundle: Dict[str, np.ndarray],
        geotransform: Sequence[float],
        projection: Optional[str],
        payload: Dict[str, Any],
        metadata: Dict[str, str],
    ):
        mask = bundle.get("mask") or bundle.get("segmentation_mask")
        detections = bundle.get("detections") or bundle.get("bounding_boxes")
        embeddings = bundle.get("embeddings")

        primary_layer = None
        if mask is not None:
            primary_layer = self._materialize_array_raster(
                mask, geotransform, projection, payload, metadata
            )

        if detections is not None and detections.size:
            detection_layer = self._materialize_detections(
                detections, geotransform, projection, payload, metadata
            )
            if primary_layer is None:
                primary_layer = detection_layer

        if embeddings is not None:
            try:
                embeddings_path = self._save_remote_embeddings(
                    embeddings, geotransform, projection, payload, metadata
                )
                metadata["embeddings_path"] = embeddings_path
                self.logger.info(
                    "[InferenceTask] Embeddings bundle persisted to %s", embeddings_path
                )
            except Exception as exc:
                self.logger.warning(
                    "[InferenceTask] Failed to persist embeddings bundle: %s", exc
                )

        if primary_layer is not None:
            return primary_layer
        if embeddings is not None:
            return metadata.get("embeddings_path") or bundle
        return bundle

    def _materialize_detections(
        self,
        detections: np.ndarray,
        geotransform: Optional[Sequence[float]],
        projection: Optional[str],
        payload: Dict[str, Any],
        metadata: Dict[str, str],
    ) -> Optional[QgsVectorLayer]:
        if detections.size == 0:
            return None

        transform = tuple(geotransform) if geotransform else None
        polygons = list(boxes_to_polygons(detections, transform))
        if not polygons:
            return None

        model_id = payload.get("model_id") or self.model_info.get("name") or "model"
        layer_name = f"{model_id} detections"

        crs_spec = projection or metadata.get("projection") or metadata.get("crs")
        if crs_spec:
            layer = QgsVectorLayer(f"Polygon?crs={crs_spec}", layer_name, "memory")
        else:
            layer = QgsVectorLayer("Polygon", layer_name, "memory")

        provider = layer.dataProvider()
        fields = QgsFields()
        fields.append(QgsField("class_id", QVariant.Double))
        fields.append(QgsField("batch_index", QVariant.Double))
        provider.addAttributes(fields)
        layer.updateFields()

        features = []
        for index, (coords, attrs) in enumerate(polygons):
            points = [QgsPointXY(float(x), float(y)) for x, y in coords]
            geometry = QgsGeometry.fromPolygonXY([points])
            feature = QgsFeature()
            feature.setFields(fields)
            feature.setGeometry(geometry)
            feature.setAttribute("class_id", attrs.get("class_id", 0.0))
            feature.setAttribute(
                "batch_index", detections[index][0] if detections.ndim > 1 else 0.0
            )
            features.append(feature)

        if features:
            provider.addFeatures(features)
            layer.updateExtents()
            QgsProject.instance().addMapLayer(layer)
            if metadata:
                for key, value in metadata.items():
                    try:
                        layer.setCustomProperty(f"remote_{key}", str(value))
                    except Exception:
                        pass
        return layer

    def _save_remote_embeddings(
        self,
        embeddings: np.ndarray,
        geotransform: Optional[Sequence[float]],
        projection: Optional[str],
        payload: Dict[str, Any],
        metadata: Dict[str, str],
    ) -> str:
        model_id = payload.get("model_id") or self.model_info.get("name") or "model"
        path = str(
            build_output_path(
                model_id,
                "outputs/embeddings",
                self._run_timestamp,
                extension=".npz",
                capture_output_dir=self.inference_settings.get("capture_output_dir"),
                logger=self.logger,
            )
        )
        np.savez_compressed(path, embeddings=np.ascontiguousarray(embeddings))

        manifest = {
            "model_id": model_id,
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "geotransform": list(geotransform) if geotransform else None,
            "projection": projection or metadata.get("projection"),
            "metadata": metadata,
        }
        manifest_path = path + ".json"
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

        self.logger.info(
            "[InferenceTask] Remote embeddings saved to %s (manifest %s)",
            path,
            manifest_path,
        )
        return path

    def _build_remote_metadata(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        extras_raw = payload.get("extras") or {}
        extras = extras_raw if isinstance(extras_raw, dict) else {}

        # Get task_type from inference_settings first, then fallback to payload/model_info
        task_type = (
            self.inference_settings.get("task_type")
            or payload.get("task_type")
            or self.model_info.get("task")
            or self.model_info.get("task_type")
            or self.model_info.get("pipeline")
        )

        self.logger.info(
            "[InferenceTask] Building remote metadata: task_type=%s (from inference_settings=%s, payload=%s, model_info.task=%s)",
            task_type,
            self.inference_settings.get("task_type"),
            payload.get("task_type"),
            self.model_info.get("task"),
        )

        metadata: Dict[str, Any] = {
            "model_id": payload.get("model_id"),
            "task_type": task_type,
            "provider": payload.get("endpoint"),
        }

        # Add format and source from model_info for proper LoadModel spec
        format_val = self.model_info.get("format")
        if format_val:
            metadata["format"] = format_val

        # For HuggingFace, prioritize repo_id over source (source is "hf" provider type)
        # For other formats, use source (file path)
        source_val = normalize_hf_source(self.model_info)
        if source_val and source_val != "hf":  # Don't use "hf" as source
            metadata["source"] = source_val

        # Add HuggingFace token if available
        hf_token = self.model_info.get("token") or self.inference_settings.get(
            "huggingface_token"
        )
        apply_hf_token(metadata, hf_token, logger=self.logger)

        def _json_safe(value: Any) -> bool:
            if isinstance(value, (str, int, float, bool)) or value is None:
                return True
            if isinstance(value, (list, tuple)):
                return all(_json_safe(item) for item in value)
            if isinstance(value, dict):
                return all(
                    isinstance(key, (str, int, float, bool)) for key in value.keys()
                ) and all(_json_safe(val) for val in value.values())
            return False

        safe_extras = {key: value for key, value in extras.items() if _json_safe(value)}
        metadata_extras: Dict[str, Any] = dict(safe_extras)

        provider_name = self.model_info.get("provider_name") or safe_extras.get(
            "provider_name"
        )
        if provider_name:
            metadata["provider_name"] = provider_name

        layer_name = self.model_info.get("layer_name") or safe_extras.get("layer_name")
        if layer_name:
            metadata["layer_name"] = layer_name

        layer_source = payload.get("layer_source") or safe_extras.get("layer_source")
        if layer_source:
            metadata["layer_source"] = layer_source

        timeout = safe_extras.get("timeout")
        if timeout is None and isinstance(self.inference_settings, dict):
            timeout = self.inference_settings.get("remote_timeout")
        if timeout:
            try:
                metadata["timeout"] = float(timeout)
            except (TypeError, ValueError):
                pass

        return_embeddings = (
            payload.get("return_embeddings")
            or safe_extras.get("return_embeddings")
            or self.model_info.get("return_embeddings")
        )
        if return_embeddings is not None:
            if isinstance(return_embeddings, str):
                metadata["return_embeddings"] = return_embeddings.strip().lower() in {
                    "1",
                    "true",
                    "yes",
                    "on",
                }
            else:
                metadata["return_embeddings"] = bool(return_embeddings)

        metadata["extras"] = metadata_extras

        band_stats = (
            safe_extras.get("band_statistics")
            or payload.get("band_statistics")
            or self.model_info.get("band_statistics")
        )
        if band_stats:
            metadata["band_statistics"] = band_stats
            metadata_extras["band_statistics"] = band_stats

        def _collect_candidates(key: str) -> list[Any]:
            sources = [payload, extras, safe_extras]
            if isinstance(self.model_info, dict):
                sources.append(self.model_info)
            if isinstance(self.inference_settings, dict):
                sources.append(self.inference_settings)

            candidates: list[Any] = []
            for source in sources:
                if not isinstance(source, dict):
                    continue
                if key in source:
                    candidates.append(source.get(key))
                tiling_cfg = source.get("tiling")
                if isinstance(tiling_cfg, dict) and key in tiling_cfg:
                    candidates.append(tiling_cfg.get(key))
            return candidates

        tiling_config: Dict[str, Any] = {}

        for candidate in _collect_candidates("band_mapping"):
            band_mapping = parse_band_mapping(candidate)
            if band_mapping is not None:
                tiling_config["band_mapping"] = band_mapping
                metadata["band_mapping"] = band_mapping
                metadata_extras["band_mapping"] = band_mapping
                break

        for candidate in _collect_candidates("stride"):
            stride_value = parse_int_pair(candidate)
            if stride_value is not None:
                tiling_config["stride"] = stride_value
                metadata["stride"] = stride_value
                metadata_extras["stride"] = stride_value
                break

        for candidate in _collect_candidates("chip_size"):
            chip_size = parse_int_pair(candidate)
            if chip_size is not None:
                tiling_config["chip_size"] = chip_size
                metadata["chip_size"] = chip_size
                metadata_extras["chip_size"] = chip_size
                break

        if tiling_config:
            metadata["tiling"] = tiling_config
            metadata_extras["tiling"] = tiling_config

        provider_cache_dir = (
            payload.get("provider_cache_dir")
            or safe_extras.get("provider_cache_dir")
            or self.model_info.get("provider_cache_dir")
        )
        if provider_cache_dir:
            cache_str = str(provider_cache_dir)
            metadata["provider_cache_dir"] = cache_str
            metadata_extras["provider_cache_dir"] = cache_str

        return metadata

    def _resolve_layer_source(self, payload: Dict[str, Any]) -> str:
        layer_source = payload.get("layer_source") or self.model_info.get(
            "layer_source"
        )
        if not layer_source:
            layer_id = self.model_info.get("layer_id")
            if layer_id:
                layer = QgsProject.instance().mapLayer(layer_id)
                if layer and hasattr(layer, "source"):
                    layer_source = layer.source()
        if not layer_source:
            return ""
        return str(layer_source).split("|", 1)[0]

    def _process_remote_response(
        self, response: requests.Response, payload: Dict[str, Any], endpoint: str
    ):
        response.raise_for_status()
        content_type = (response.headers.get("content-type") or "").lower()

        if "application/json" in content_type:
            data = response.json()
            if "geotiff" in data:
                return self._materialize_raster(
                    base64.b64decode(data["geotiff"]), payload
                )
            if "download_url" in data:
                url = data["download_url"]
                if not url.lower().startswith("http"):
                    url = urljoin(endpoint, url)
                download = self._http_session.get(url, timeout=120)
                download.raise_for_status()
                return self._materialize_raster(download.content, payload)
            return data

        # Assume binary GeoTIFF payload
        return self._materialize_raster(response.content, payload)

    def _materialize_raster(self, content: bytes, payload: Dict[str, Any]):
        if not content:
            raise RuntimeError("Remote provider returned empty raster content.")

        model_id = payload.get("model_id") or self.model_info.get("name") or "model"
        provider_name = self.model_info.get("provider_name") or payload.get(
            "provider_name"
        )
        path = str(
            build_output_path(
                model_id,
                "outputs/remote",
                self._run_timestamp,
                capture_output_dir=self.inference_settings.get("capture_output_dir"),
                logger=self.logger,
            )
        )
        with open(path, "wb") as fh:
            fh.write(content)

        # Get metadata from payload to determine task type
        extras = payload.get("extras") or {}
        task_type = extras.get("task_type", "")

        # Create descriptive layer name based on task type
        task_description = "prediction"
        if task_type in (
            "segmentation",
            "semantic-segmentation",
            "instance-segmentation",
        ):
            task_description = "segmentation"
        elif task_type in ("object_detection", "object-detection", "detection"):
            task_description = "detected objects"

        layer_name = f"{model_id} {task_description}"

        layer = QgsRasterLayer(path, layer_name)
        if not layer.isValid():
            raise RuntimeError(
                "Remote provider returned an invalid raster. Verify the response payload."
            )

        # Store provider name as metadata
        if provider_name:
            layer.setCustomProperty("nxmndr_provider_name", str(provider_name))

        # Store model_id as metadata
        layer.setCustomProperty("nxmndr_model_id", str(model_id))

        # Store all inference settings as metadata
        for key, value in self.inference_settings.items():
            try:
                layer.setCustomProperty(f"nxmndr_setting_{key}", str(value))
            except Exception:
                pass

        QgsProject.instance().addMapLayer(layer)
        return layer


class InferenceWorker(QObject):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)
    tile_status = pyqtSignal(int, str)

    def __init__(self, model_info, inference_settings, iface, debug_mode=False):
        super().__init__()
        self.model_info = model_info
        self.inference_settings = inference_settings
        self.iface = iface
        self.debug_mode = debug_mode
        self.task = None
        self.logger = get_qgis_logger("nxmndr.InferenceWorker")

    def run(self):
        if self.logger:
            try:
                self.logger.info(
                    "Queueing inference task (model=%s, provider=%s, capture_mode=%s)",
                    self.model_info.get("model_id")
                    or self.model_info.get("name")
                    or self.model_info.get("path")
                    or "<unknown>",
                    self.inference_settings.get("provider")
                    or self.model_info.get("provider")
                    or "local",
                    self.inference_settings.get("capture_mode")
                    or self.model_info.get("capture_mode")
                    or "<unspecified>",
                )
            except Exception:
                pass
        self.task = InferenceTask(
            self.model_info, self.inference_settings, self.iface, self.debug_mode
        )
        self.task.set_progress_callback(self.progress_callback)
        self.task.set_tile_status_callback(self._emit_tile_status)
        self.task.taskCompleted.connect(self._handle_task_completed)
        self.task.taskTerminated.connect(self._handle_task_terminated)
        if not QgsApplication.taskManager().addTask(self.task):
            if self.logger:
                try:
                    self.logger.error("Failed to add inference task to task manager.")
                except Exception:
                    pass
            # Propagate initialization failure to the UI thread
            self.error.emit("Failed to queue inference task.")
            self.task = None
        elif self.logger:
            try:
                self.logger.debug("Inference task successfully queued.")
            except Exception:
                pass

    def progress_callback(self, value, message=None):
        if self.logger:
            try:
                if message:
                    self.logger.debug(
                        "Inference progress update: %s%% - %s", value, message
                    )
                else:
                    self.logger.debug("Inference progress update: %s%%", value)
            except Exception:
                pass
        self.progress.emit(value)

    def cancel(self):
        if self.task:
            if self.logger:
                try:
                    self.logger.info("Cancellation requested for inference task.")
                except Exception:
                    pass
            self.task.cancel()

    def _emit_tile_status(self, tile_idx: int, status: str):
        try:
            self.tile_status.emit(int(tile_idx), str(status))
        except Exception:
            pass

    def _handle_task_completed(self):
        self._finalize_task(success=True)

    def _handle_task_terminated(self):
        self._finalize_task(success=False)

    def _finalize_task(self, success: bool):
        task = self.task
        if not task:
            return
        error_msg = getattr(task, "error_msg", None)
        if success and not error_msg:
            if self.logger:
                try:
                    self.logger.info("Inference task completed successfully.")
                except Exception:
                    pass
            self.finished.emit(getattr(task, "result", None))
        else:
            message = error_msg or (
                "Inference cancelled."
                if getattr(task, "_cancelled", False)
                else "Inference task terminated."
            )
            if self.logger:
                try:
                    self.logger.warning("Inference task failed: %s", message)
                except Exception:
                    pass
            self.error.emit(message)
        self.task = None
