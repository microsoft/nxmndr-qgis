# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import colorsys
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import rasterio
from contextlib import contextmanager
from osgeo import gdal  # type: ignore
from qgis.core import QgsPalettedRasterRenderer, QgsProject, QgsRasterLayer
from qgis.PyQt.QtGui import QColor


def parse_geotransform(
    value: Optional[str], logger=None
) -> Optional[Tuple[float, float, float, float, float, float]]:
    """Parse a GDAL geotransform string/JSON into a 6-tuple."""
    if not value:
        return None
    try:
        raw = value.strip()
        if not raw:
            return None
        if raw[0] in "[{":
            parsed = json.loads(raw)
        else:
            cleaned = raw.strip("()[]")
            parsed = [float(part) for part in cleaned.split(",") if part.strip()]
        if len(parsed) != 6:
            return None
        return tuple(float(v) for v in parsed[:6])
    except Exception as exc:  # pragma: no cover - defensive
        if logger:
            try:
                logger.debug("Failed to parse geotransform '%s': %s", value, exc)
            except Exception:
                pass
        return None


def numpy_to_gdal_dtype(dtype: np.dtype):
    dtype = np.dtype(dtype)
    mapping = {
        np.dtype("uint8"): gdal.GDT_Byte,
        np.dtype("int8"): gdal.GDT_Byte,
        np.dtype("uint16"): gdal.GDT_UInt16,
        np.dtype("int16"): gdal.GDT_Int16,
        np.dtype("uint32"): gdal.GDT_UInt32,
        np.dtype("int32"): gdal.GDT_Int32,
        np.dtype("float32"): gdal.GDT_Float32,
        np.dtype("float64"): gdal.GDT_Float64,
        np.dtype("bool"): gdal.GDT_Byte,
    }
    return mapping.get(dtype, gdal.GDT_Unknown)


def load_raster_array(
    source_path: str,
) -> Tuple[np.ndarray, Tuple[float, float, float, float, float, float], Optional[str]]:
    """Read a raster into a contiguous numpy array with geotransform/projection."""
    dataset = gdal.Open(source_path, gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"Unable to open raster source: {source_path}")

    geotransform = dataset.GetGeoTransform() or (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
    projection = dataset.GetProjection() or None

    band_arrays = []
    band_count = max(int(dataset.RasterCount or 0), 1)
    for idx in range(1, band_count + 1):
        band = dataset.GetRasterBand(idx)
        if band is None:
            continue
        data = band.ReadAsArray()
        if data is None:
            raise RuntimeError(
                f"Failed to read band {idx} from raster source: {source_path}"
            )
        band_arrays.append(np.asarray(data))

    dataset = None  # ensure file handles released

    if not band_arrays:
        raise RuntimeError("Raster source produced no data for remote inference.")

    if len(band_arrays) == 1:
        array = band_arrays[0]
    else:
        array = np.stack(band_arrays, axis=-1)

    array = np.ascontiguousarray(array)
    transform_tuple = tuple(float(v) for v in geotransform[:6])

    return array, transform_tuple, projection


def write_prediction_raster(
    class_map: np.ndarray,
    transform,
    crs,
    *,
    model_id,
    input_layer_name: str | None = None,
    nodata=None,
    logger=None,
):
    """Write a prediction raster and load it into QGIS with a palette if feasible."""
    tmp_dir = os.path.join(tempfile.gettempdir(), "nxmndr")
    os.makedirs(tmp_dir, exist_ok=True)
    model_name = (
        os.path.splitext(os.path.basename(model_id))[0] if model_id else "model"
    )
    safe_input = (
        "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in input_layer_name)[
            :80
        ]
        if input_layer_name
        else "input"
    )
    out_path = os.path.join(tmp_dir, f"{model_name}_on_{safe_input}_prediction.tif")
    if os.path.exists(out_path):
        base, ext = os.path.splitext(out_path)
        i = 1
        while os.path.exists(out_path) and i < 1000:
            out_path = f"{base}_{i}{ext}"
            i += 1

    height, width = class_map.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint16",
        "transform": transform,
        "crs": crs,
        "compress": "lzw",
    }
    if nodata is not None:
        try:
            profile["nodata"] = int(nodata)
        except Exception:
            pass
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(class_map.astype(np.uint16), 1)
        dst.set_band_description(1, "prediction")

    display_name = (
        f"{model_name}_on_{input_layer_name}_prediction"
        if input_layer_name
        else f"{model_name}_prediction"
    )
    rl = QgsRasterLayer(out_path, display_name)
    if rl.isValid():
        if logger:
            try:
                logger.info(f"Loading prediction layer from file: {out_path}")
            except Exception:
                pass
        try:
            rl.setCustomProperty("nxmndr_prediction_path", out_path)
        except Exception:
            pass
        QgsProject.instance().addMapLayer(rl)
        try:
            unique_vals = np.unique(class_map)
            if unique_vals.size <= 256:
                classes = []
                for i, v in enumerate(unique_vals):
                    hue = (i * 137) % 360
                    r, g, b = [
                        int(c * 255)
                        for c in colorsys.hsv_to_rgb(hue / 360.0, 0.65, 0.95)
                    ]
                    classes.append(
                        QgsPalettedRasterRenderer.Class(
                            int(v), QColor(r, g, b), f"Class {int(v)}"
                        )
                    )
                renderer = QgsPalettedRasterRenderer(rl.dataProvider(), 1, classes)
                rl.setRenderer(renderer)
                rl.triggerRepaint()
                if logger:
                    try:
                        logger.info(
                            f"Applied unique-value palette with {len(classes)} classes to prediction layer."
                        )
                    except Exception:
                        pass
            elif logger:
                try:
                    logger.info(
                        f"Skipping palette application; {unique_vals.size} unique values exceeds cap."
                    )
                except Exception:
                    pass
        except Exception as exc:
            if logger:
                try:
                    logger.warning(f"Failed to set palette renderer: {exc}")
                except Exception:
                    pass
    else:
        if logger:
            try:
                logger.error(f"Created prediction raster invalid: {out_path}")
            except Exception:
                pass
    return rl, out_path


def get_project_temp_dir(subdir: str, run_timestamp: str) -> str:
    """Project-relative temp dir with fallback to system temp."""
    try:
        project = QgsProject.instance()
        project_file = project.fileName()
        if project_file:
            project_dir = os.path.abspath(os.path.join(project_file, os.pardir))
            project_name = (
                project.baseName()
                or os.path.splitext(os.path.basename(project_file))[0]
            )
            safe_project_name = project_name.replace("/", "_").replace("\\", "_")
            path = os.path.join(
                project_dir,
                "nxmndr_outputs",
                safe_project_name,
                run_timestamp,
                subdir,
            )
            os.makedirs(path, exist_ok=True)
            return path
    except Exception:
        pass

    fallback_dir = os.path.join(tempfile.gettempdir(), "nxmndr", subdir)
    os.makedirs(fallback_dir, exist_ok=True)
    return fallback_dir


def get_intermediate_dir(
    subdir: str,
    run_timestamp: str,
    logger=None,
    *,
    fallback_root: Optional[Path] = None,
) -> Path:
    """Project-scoped temp dir with optional logger and custom fallback."""
    try:
        return Path(get_project_temp_dir(subdir, run_timestamp))
    except Exception as exc:  # pragma: no cover - defensive
        if logger:
            try:
                logger.warning(
                    "Failed to create project-relative intermediate directory: %s",
                    exc,
                )
            except Exception:
                pass

    root = fallback_root or Path(tempfile.gettempdir())
    fallback_dir = root / "nxmndr" / subdir
    fallback_dir.mkdir(parents=True, exist_ok=True)
    return fallback_dir


@contextmanager
def capture_temp_dirs(inference_settings, model_info, logger=None):
    """Collect capture temp dirs from settings and clean them up on exit."""
    dirs = []
    candidates = []
    sources = (
        getattr(inference_settings, "get", lambda *_: None),
        getattr(model_info, "get", lambda *_: None),
    )
    keys = ("capture_temp_dir", "capture_temp_dirs")

    for getter in sources:
        for key in keys:
            try:
                value = getter(key)
            except Exception:
                value = None
            if not value:
                continue
            if isinstance(value, (list, tuple, set)):
                candidates.extend(value)
            else:
                candidates.append(value)

    for candidate in candidates:
        try:
            path = Path(str(candidate))
        except Exception:
            continue
        if path and path not in dirs:
            dirs.append(path)

    try:
        yield dirs
    finally:
        for temp_dir in list(dirs):
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception as exc:  # pragma: no cover - defensive
                if logger:
                    try:
                        logger.debug(
                            "Failed to remove capture temp dir %s: %s", temp_dir, exc
                        )
                    except Exception:
                        pass
        dirs.clear()


def get_prompt_output_dir(
    capture_output_dir: Optional[str], run_timestamp: str, logger=None
) -> Path:
    """Prompt GeoJSON directory near captures, with project-based fallback."""
    if capture_output_dir:
        try:
            path = Path(capture_output_dir)
            path.mkdir(parents=True, exist_ok=True)
            return path
        except Exception as exc:  # pragma: no cover - defensive
            if logger:
                try:
                    logger.debug(
                        "Failed to use capture_output_dir '%s' for prompts: %s",
                        capture_output_dir,
                        exc,
                    )
                except Exception:
                    pass

    return Path(get_project_temp_dir("inputs/sam_prompts", run_timestamp))


def build_output_path(
    model_id: str,
    subdir: str,
    run_timestamp: str,
    *,
    extension: str = ".tif",
    capture_output_dir: Optional[str] = None,
    logger=None,
) -> Path:
    """Consistent output path rooted at capture_output_dir when provided.

    Names use the run timestamp for reproducibility; falls back to a short counter
    if a collision occurs in the target directory.
    """
    base_dir: Path
    if capture_output_dir:
        try:
            base_dir = Path(capture_output_dir) / run_timestamp / subdir
            base_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # pragma: no cover - defensive
            if logger:
                try:
                    logger.debug(
                        "Failed to use capture_output_dir '%s': %s",
                        capture_output_dir,
                        exc,
                    )
                except Exception:
                    pass
            base_dir = get_intermediate_dir(subdir, run_timestamp, logger=logger)
    else:
        base_dir = get_intermediate_dir(subdir, run_timestamp, logger=logger)

    safe_model_id = str(model_id or "model").replace("/", "_").replace("\\", "_")
    suffix = extension if extension.startswith(".") else f".{extension}"
    stem = f"{safe_model_id}_{run_timestamp}"

    candidate = base_dir / f"{stem}{suffix}"
    if not candidate.exists():
        return candidate

    for idx in range(1, 1000):  # pragma: no cover - defensive
        candidate = base_dir / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate

    # As a last resort, return the last candidate even if it exists
    return candidate
