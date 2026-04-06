# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import rasterio
from PIL import Image
from qgis.core import QgsRectangle

from ..qgis_logging import get_qgis_logger

_logger = get_qgis_logger("nxmndr.CanvasCapture")


def sanitize_directory_name(name: Optional[str]) -> str:
    """Return a filesystem-friendly version of the provided name."""

    if not name:
        return "layer"
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", name.strip())
    return sanitized or "layer"


def capture_canvas_image(canvas, file_path: str, logger=None):
    """Capture the QGIS map canvas to disk, with fallbacks."""

    log = logger or _logger
    log.info("Starting canvas image capture...")

    try:
        log.info("Attempting canvas.saveAsImage() to: %s", file_path)
        success = canvas.saveAsImage(file_path)
        if success:
            log.info("canvas.saveAsImage() successful")
            return True, "saveAsImage"
        log.warning("canvas.saveAsImage() returned False")
    except Exception as save_error:  # pragma: no cover - defensive
        log.warning("canvas.saveAsImage() failed: %s", save_error)

    try:
        log.info("Attempting fallback method: QPixmap.grab()")
        pixmap = canvas.grab()
        if not pixmap.isNull():
            success_alt = pixmap.save(file_path, "PNG")
            if success_alt:
                log.info("QPixmap.grab() method successful")
                return True, "QPixmap.grab()"
            log.error("QPixmap.grab(): save returned False")
        else:
            log.error("QPixmap.grab(): returned null pixmap")
    except Exception as grab_error:  # pragma: no cover - defensive
        log.error("QPixmap.grab() method failed: %s", grab_error)

    log.error("All canvas capture methods failed")
    return False, "failed"


def calculate_cropped_extent(
    map_canvas, original_image_size, crop_size: int, logger=None
):
    """Calculate the geographic extent represented by a centered crop."""

    log = logger or _logger
    try:
        full_extent = map_canvas.extent()
        original_width, original_height = original_image_size

        log.info("Original canvas image size: %sx%s", original_width, original_height)
        log.info("Crop size: %sx%s", crop_size, crop_size)
        log.info("Full canvas extent: %s", full_extent.toString())

        full_extent_width = full_extent.xMaximum() - full_extent.xMinimum()
        full_extent_height = full_extent.yMaximum() - full_extent.yMinimum()

        pixel_width_geo = full_extent_width / original_width
        pixel_height_geo = full_extent_height / original_height

        log.info("Geographic pixel size: %s x %s", pixel_width_geo, pixel_height_geo)

        pixels_cropped_x = (original_width - crop_size) // 2
        pixels_cropped_y = (original_height - crop_size) // 2

        log.info(
            "Pixels cropped from each side: x=%s, y=%s",
            pixels_cropped_x,
            pixels_cropped_y,
        )

        geo_offset_x = pixels_cropped_x * pixel_width_geo
        geo_offset_y = pixels_cropped_y * pixel_height_geo

        cropped_xmin = full_extent.xMinimum() + geo_offset_x
        cropped_xmax = full_extent.xMaximum() - geo_offset_x
        cropped_ymin = full_extent.yMinimum() + geo_offset_y
        cropped_ymax = full_extent.yMaximum() - geo_offset_y

        cropped_extent = QgsRectangle(
            cropped_xmin, cropped_ymin, cropped_xmax, cropped_ymax
        )

        log.info("Calculated cropped extent: %s", cropped_extent.toString())
        log.info(
            "Cropped extent size: %s x %s",
            cropped_extent.width(),
            cropped_extent.height(),
        )

        return cropped_extent

    except Exception as exc:  # pragma: no cover - defensive
        log.error("Error calculating cropped extent: %s", exc)
        log.warning("Falling back to full canvas extent")
        return map_canvas.extent()


def center_crop(
    image: Image.Image,
    target_size: int = 1024,
    method_prefix: str = "",
    logger=None,
) -> Image.Image:
    """Extract a center crop of ``target_size`` pixels, scaling up if needed."""

    log = logger or _logger
    original_size = image.size
    prefix = f"{method_prefix}: " if method_prefix else ""

    width, height = original_size
    if width >= target_size and height >= target_size:
        left = (width - target_size) // 2
        top = (height - target_size) // 2
        right = left + target_size
        bottom = top + target_size
        cropped_image = image.crop((left, top, right, bottom))
        log.info(
            "%sCenter cropped %s to %s (crop box: %s,%s,%s,%s)",
            prefix,
            original_size,
            cropped_image.size,
            left,
            top,
            right,
            bottom,
        )
    else:
        if width < target_size or height < target_size:
            scale = max(target_size / max(width, 1), target_size / max(height, 1))
            new_width = max(int(round(width * scale)), target_size)
            new_height = max(int(round(height * scale)), target_size)
            scaled_image = image.resize(
                (new_width, new_height), Image.Resampling.LANCZOS
            )
            log.info(
                "%sScaled up %s to %s (scale: %.2f)",
                prefix,
                original_size,
                scaled_image.size,
                scale,
            )

            width, height = scaled_image.size
            left = (width - target_size) // 2
            top = (height - target_size) // 2
            right = left + target_size
            bottom = top + target_size
            cropped_image = scaled_image.crop((left, top, right, bottom))
            log.info("%sCenter cropped scaled image to %s", prefix, cropped_image.size)
        else:
            cropped_image = image.copy()

    temp_buffer = io.BytesIO()
    cropped_image.save(temp_buffer, format="PNG")
    cropped_file_size = temp_buffer.tell()
    log.info(
        "%sCropped image details: mode=%s, size=%s (from %s), estimated_file_size=%s bytes",
        prefix,
        cropped_image.mode,
        cropped_image.size,
        original_size,
        cropped_file_size,
    )

    return cropped_image


def save_georeferenced_result(
    result_image: Image.Image,
    output_path,
    map_canvas,
    layer_name: str,
    *,
    extent=None,
    is_aligned: bool = False,
    metadata: Optional[Dict[str, str]] = None,
    vector_layer_name: Optional[str] = None,
    vectorize: bool = True,
    color_map=None,
    vectorize_fn: Optional[Callable[..., None]] = None,
    logger=None,
) -> None:
    """Persist an image as a GeoTIFF with optional vectorization."""

    log = logger or _logger
    try:
        metadata = metadata or {}
        extent_obj = extent or map_canvas.extent()
        if extent is None:
            log.info("Using full canvas extent for georeferencing")
        else:
            log.info("Using provided cropped extent for georeferencing")

        crs = map_canvas.mapSettings().destinationCrs()

        log.info("Georeferencing result image to extent: %s", extent_obj.toString())
        log.info("Using CRS: %s", crs.authid())
        if is_aligned:
            log.info("Setting nodata value to 0 (RGB: 0,0,0) for aligned layer")

        img_array = np.array(result_image)
        palette_entries = None
        palette_applied = False

        if color_map and isinstance(color_map, list) and result_image.mode == "RGB":
            palette_entries = [
                entry
                for entry in color_map
                if isinstance(entry, dict) and entry.get("rgb") is not None
            ]

            if palette_entries:
                max_id = max(int(entry.get("id", 0)) for entry in palette_entries)
                dtype_np = np.uint8 if max_id <= 255 else np.uint16

                palette_colors = []
                palette_ids = []
                for entry in palette_entries:
                    rgb = entry.get("rgb")
                    if not rgb:
                        continue
                    palette_colors.append([int(rgb[0]), int(rgb[1]), int(rgb[2])])
                    palette_ids.append(int(entry.get("id", 0)))

                if not palette_colors:
                    log.warning(
                        "Palette entries missing RGB values; skipping palette remapping"
                    )
                    bands = [img_array[:, :, i] for i in range(3)]
                else:
                    palette_colors_np = np.array(palette_colors, dtype=np.int16)
                    palette_ids_np = np.array(palette_ids, dtype=dtype_np)

                    pixels = img_array.reshape(-1, 3).astype(np.int16, copy=False)
                    diff = pixels[:, None, :] - palette_colors_np[None, :, :]
                    diff = diff.astype(np.int32, copy=False)
                    dist2 = np.sum(diff * diff, axis=2, dtype=np.int32)
                    nearest_idx = np.argmin(dist2, axis=1)
                    nearest_dist = dist2[np.arange(dist2.shape[0]), nearest_idx]

                    mismatched = np.flatnonzero(nearest_dist > 0)
                    if mismatched.size > 0:
                        sample_indices = mismatched[:5]
                        samples = []
                        for idx in sample_indices:
                            original = tuple(int(v) for v in pixels[idx])
                            mapped = tuple(
                                int(v) for v in palette_colors_np[nearest_idx[idx]]
                            )
                            samples.append(
                                f"{original}->{mapped} (dist={int(nearest_dist[idx])})"
                            )
                        log.warning(
                            "Adjusted off-palette colors to nearest palette entries. Samples: %s",
                            ", ".join(samples),
                        )

                    class_array = (
                        palette_ids_np[nearest_idx]
                        .reshape(img_array.shape[0], img_array.shape[1])
                        .astype(dtype_np, copy=False)
                    )

                    img_array = class_array
                    bands = [class_array]
                    palette_applied = True
            else:
                bands = [img_array[:, :, i] for i in range(3)]

        elif result_image.mode == "RGB":
            bands = [img_array[:, :, i] for i in range(3)]
        elif result_image.mode == "L":
            bands = [img_array]
        else:
            result_image = result_image.convert("RGB")
            img_array = np.array(result_image)
            bands = [img_array[:, :, i] for i in range(3)]

        if palette_applied:
            metadata.setdefault("quick_labels_palette_mode", "indexed")

        height, width = img_array.shape[:2]
        pixel_width = (extent_obj.xMaximum() - extent_obj.xMinimum()) / width
        pixel_height = (extent_obj.yMaximum() - extent_obj.yMinimum()) / height

        geotransform = [
            extent_obj.xMinimum(),
            pixel_width,
            0,
            extent_obj.yMaximum(),
            0,
            -pixel_height,
        ]

        log.info("Image dimensions: %sx%s", width, height)
        log.info("Pixel size: %s x %s", pixel_width, pixel_height)
        log.info("Geotransform: %s", geotransform)

        output_path = Path(output_path)

        log.info("Using rasterio to save georeferenced GeoTIFF")

        crs_string = crs.authid()
        first_band_dtype = bands[0].dtype if bands else np.uint8
        if first_band_dtype == np.uint8:
            raster_dtype = rasterio.uint8
        elif first_band_dtype == np.uint16:
            raster_dtype = rasterio.uint16
        else:
            raster_dtype = raster_io_uint32()

        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=len(bands),
            dtype=raster_dtype,
            crs=crs_string,
            transform=rasterio.transform.from_bounds(
                extent_obj.xMinimum(),
                extent_obj.yMinimum(),
                extent_obj.xMaximum(),
                extent_obj.yMaximum(),
                width,
                height,
            ),
        ) as dst:
            for index, band in enumerate(bands, 1):
                dst.write(band, index)

            if palette_entries and len(bands) == 1:
                colormap = {}
                for entry in palette_entries:
                    rgb = entry.get("rgb")
                    if not rgb:
                        continue
                    class_id = int(entry.get("id", 0))
                    alpha = 0 if class_id == 0 else 255
                    colormap[class_id] = (rgb[0], rgb[1], rgb[2], alpha)
                if colormap:
                    dst.write_colormap(1, colormap)

        log.info("Successfully saved georeferenced GeoTIFF using rasterio")

        if vectorize and vector_layer_name and vectorize_fn:
            vector_output_path = output_path.with_name(
                f"{output_path.stem}_polygons.gpkg"
            )
            vector_metadata = dict(metadata or {})
            vector_metadata.setdefault("quick_labels_raster_source", str(output_path))
            vector_metadata.setdefault(
                "quick_labels_vector_source", str(vector_output_path)
            )
            vectorize_fn(
                img_array,
                len(bands),
                geotransform,
                crs,
                vector_output_path,
                vector_layer_name,
                vector_metadata,
            )

    except Exception as exc:  # pragma: no cover - defensive
        log.error("Error georeferencing result: %s", exc)
        log.info("Falling back to saving as regular image")
        output_path = Path(output_path)
        result_image.save(str(output_path), "TIFF")
    else:
        log.info("Segmentation result saved to: %s", output_path)


def raster_io_uint32():
    """Return rasterio.uint32 when available, else numpy.uint32."""

    return getattr(rasterio, "uint32", np.uint32)
