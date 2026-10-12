# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Canvas capture and georeferencing.

Captures come from a map render job on the canvas's map settings, never from a
widget grab, so the image covers exactly the canvas extent and the extent divided
by the image size is the true pixel size (plan item 20: ``saveAsImage`` returns
None and the old ``QPixmap.grab()`` fallback included the widget frame, 1994 px
grabbed for 1990 px of map in the measured case, so every capture was
georeferenced slightly small). Rendered inference inputs use a device pixel ratio
of 1, so their declared grid is the map output size; Quick Labels captures keep
the screen's pixel ratio, as the grab did. Canvas items (tile outlines, SAM
prompt markers) are not part of a render, so they never leak into the image.

Quick Labels images are NumPy arrays (``[H, W, 3]`` RGB or ``[H, W]`` grayscale
``uint8``) read and written with QImage (``load_image``, ``save_image``); the
georeferenced results and the inference capture are GeoTIFFs written with the host
GDAL. Neither Pillow nor rasterio is used: QGIS ships no Pillow, and rasterio must stay
out of the QGIS process (CONTRACTS.md 1.4; wave4-chunk-8.md interface request [0]).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from qgis.core import QgsRectangle

from ..qgis_logging import get_qgis_logger

_logger = get_qgis_logger("nxmndr.CanvasCapture")


def sanitize_directory_name(name: Optional[str]) -> str:
    """Return a filesystem-friendly version of the provided name."""

    if not name:
        return "layer"
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", name.strip())
    return sanitized or "layer"


class CaptureError(RuntimeError):
    """The canvas could not be rendered onto the requested grid."""


def render_map_image(map_settings):
    """Render ``map_settings`` (blocking) and return the QImage; raises CaptureError on failure."""

    from qgis.core import QgsMapRendererSequentialJob

    job = QgsMapRendererSequentialJob(map_settings)
    job.start()
    job.waitForFinished()
    image = job.renderedImage()
    errors = [f"{e.layerID}: {e.message}" for e in job.errors()]
    if image.isNull():
        raise CaptureError(f"the map render produced no image ({'; '.join(errors) or 'no error reported'})")
    return image


def capture_settings(map_canvas, device_pixel_ratio: float = 1.0):
    """A copy of the canvas's map settings for capture, at ``device_pixel_ratio``."""

    settings = map_canvas.mapSettings()
    settings.setDevicePixelRatio(float(device_pixel_ratio))
    return settings


def capture_canvas_image(canvas, file_path: str, logger=None):
    """Render the canvas view to ``file_path``: the map output size times the screen's pixel ratio.

    Returns ``(True, "render_job")`` or ``(False, "failed")``. The image covers
    ``canvas.extent()`` exactly (no widget frame), at the canvas's device pixel
    ratio, as the pre-rebuild screen grab did on high-DPI screens.
    """

    log = logger or _logger
    try:
        settings = capture_settings(canvas, canvas.devicePixelRatioF())
        image = render_map_image(settings)
        if image.save(file_path, "PNG"):
            log.info("Rendered canvas capture %sx%s to %s", image.width(), image.height(), file_path)
            return True, "render_job"
        log.error("Saving the canvas render to %s failed", file_path)
    except Exception as exc:  # noqa: BLE001 - reported to the caller as a failed capture
        log.error("Canvas render failed: %s", exc)
    return False, "failed"


def canvas_grid(map_settings, mode: str, size: int = 1024) -> Tuple[Tuple[float, ...], int, int]:
    """Declared grid ``(geotransform, width, height)`` for a rendered capture.

    ``viewport_full``: the canvas grid itself (visible extent, output size).
    ``center_1024``: ``size`` x ``size`` pixels at the canvas scale, centred on the
    canvas; it may reach beyond the visible view, and nothing is resampled. The
    canvas must be north-up (rotation 0) so the grid is axis-aligned.
    """

    if abs(float(map_settings.rotation())) > 1e-9:
        raise CaptureError("rendered captures need a north-up canvas (map rotation 0)")
    extent = map_settings.visibleExtent()
    out = map_settings.outputSize()
    width, height = int(out.width()), int(out.height())
    px = extent.width() / width
    py = extent.height() / height
    if abs(px - py) > 1e-9 * max(abs(px), abs(py)):
        raise CaptureError(f"canvas pixels are not square ({px} x {py})")
    x0, y0 = extent.xMinimum(), extent.yMaximum()
    if mode == "center_1024":
        c0, r0 = (width - size) // 2, (height - size) // 2
        x0, y0 = x0 + c0 * px, y0 - r0 * px
        width = height = int(size)
    elif mode != "viewport_full":
        raise CaptureError(f"unknown capture mode {mode!r}")
    return (x0, px, 0.0, y0, 0.0, -px), width, height


def _crs_wkt(crs) -> str:
    from osgeo import osr

    authid = crs.authid() if crs.isValid() else ""
    srs = osr.SpatialReference()
    if authid and srs.SetFromUserInput(authid) == 0:
        return srs.ExportToWkt()
    return crs.toWkt()


def qimage_rgb(image):
    """``[H, W, 3]`` uint8 copy of a QImage's RGB channels."""

    from qgis.PyQt.QtGui import QImage

    fmt = QImage.Format.Format_RGBA8888
    rgba = image.convertToFormat(fmt)
    w, h, bpl = rgba.width(), rgba.height(), rgba.bytesPerLine()
    ptr = rgba.constBits()
    ptr.setsize(h * bpl)
    return np.frombuffer(ptr, np.uint8).reshape(h, bpl // 4, 4)[:, :w, :3].copy()


def _qimage_gray(image):
    """``[H, W]`` uint8 copy of a QImage's gray levels."""

    from qgis.PyQt.QtGui import QImage

    gray = image.convertToFormat(QImage.Format.Format_Grayscale8)
    w, h, bpl = gray.width(), gray.height(), gray.bytesPerLine()
    ptr = gray.constBits()
    ptr.setsize(h * bpl)
    return np.frombuffer(ptr, np.uint8).reshape(h, bpl)[:, :w].copy()


def load_image(path) -> np.ndarray:
    """An image file as ``[H, W, 3]`` RGB ``uint8``, or ``[H, W]`` for an 8-bit grayscale file.

    Every other kind (alpha, palette, gray with alpha, 1-bit, 16-bit gray) becomes RGB;
    an alpha channel is dropped, as Pillow's ``convert("RGB")`` did before.
    """

    from qgis.PyQt.QtGui import QImage

    image = QImage(str(path))
    if image.isNull():
        raise CaptureError(f"cannot read the image {path}")
    if image.format() == QImage.Format.Format_Grayscale8:
        return _qimage_gray(image)
    return qimage_rgb(image)


def array_to_qimage(array: np.ndarray):
    """A QImage owning a copy of an ``[H, W, 3]`` RGB or ``[H, W]`` grayscale ``uint8`` array."""

    from qgis.PyQt.QtGui import QImage

    data = np.ascontiguousarray(array, dtype=np.uint8)
    if data.ndim == 2:
        fmt, channels = QImage.Format.Format_Grayscale8, 1
    elif data.ndim == 3 and data.shape[2] == 3:
        fmt, channels = QImage.Format.Format_RGB888, 3
    else:
        raise CaptureError(f"expected an [H, W, 3] or [H, W] image, got shape {list(data.shape)}")
    height, width = data.shape[:2]
    return QImage(data.tobytes(), width, height, width * channels, fmt).copy()


def save_image(array: np.ndarray, path, fmt: str = "PNG") -> None:
    """Write an ``[H, W, 3]`` or ``[H, W]`` ``uint8`` array as an image file."""

    if not array_to_qimage(array).save(str(path), fmt):
        raise CaptureError(f"saving {path} as {fmt} failed")


def _resized(array: np.ndarray, width: int, height: int) -> np.ndarray:
    """``array`` resized to ``width`` x ``height`` with Qt's smooth (bilinear) filter."""

    from qgis.PyQt.QtCore import Qt

    scaled = array_to_qimage(array).scaled(
        width, height, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
    )
    return _qimage_gray(scaled) if array.ndim == 2 else qimage_rgb(scaled)


def render_capture(map_canvas, path: str, mode: str, *, size: int = 1024, logger=None) -> dict:
    """Render the canvas layers onto the declared grid and write an RGB GeoTIFF with GDAL.

    Main thread only (it reads the live canvas). Returns ``path``, ``geotransform``,
    ``crs`` (WKT), ``width``, ``height``, ``mode``, ``extent`` (QgsRectangle string).
    """

    from osgeo import gdal
    from qgis.PyQt.QtCore import QSize

    log = logger or _logger
    settings = capture_settings(map_canvas)
    gt, width, height = canvas_grid(settings, mode, size)
    extent = QgsRectangle(gt[0], gt[3] + height * gt[5], gt[0] + width * gt[1], gt[3])
    settings.setOutputSize(QSize(width, height))
    settings.setExtent(extent)
    visible = settings.visibleExtent()
    for got, want in ((visible.xMinimum(), extent.xMinimum()), (visible.yMaximum(), extent.yMaximum()),
                      (visible.width(), extent.width()), (visible.height(), extent.height())):
        if abs(got - want) > 1e-6 * max(abs(gt[1]), 1e-12):
            raise CaptureError(f"QGIS adjusted the capture extent ({visible.toString()} vs {extent.toString()})")
    rgb = qimage_rgb(render_map_image(settings))
    if rgb.shape[:2] != (height, width):
        raise CaptureError(f"render is {rgb.shape[1]}x{rgb.shape[0]}, expected {width}x{height}")
    crs_wkt = _crs_wkt(settings.destinationCrs())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(str(path), width, height, 3, gdal.GDT_Byte,
                                             options=["TILED=YES", "COMPRESS=LZW", "PHOTOMETRIC=RGB"])
    if ds is None:
        raise CaptureError(f"cannot create {path}: {gdal.GetLastErrorMsg()}")
    ds.SetGeoTransform(gt)
    ds.SetProjection(crs_wkt)
    ds.SetMetadata({"nxmndr_capture_mode": mode, "nxmndr_capture_method": "render_job"})
    err = ds.WriteRaster(0, 0, width, height, np.ascontiguousarray(rgb).tobytes(), buf_type=gdal.GDT_Byte,
                         band_list=[1, 2, 3], buf_pixel_space=3, buf_line_space=3 * width, buf_band_space=1)
    ds.FlushCache()
    ds = None
    if err != 0:
        raise CaptureError(f"writing {path} failed")
    log.info("Rendered %s capture %sx%s to %s", mode, width, height, path)
    return {
        "path": str(path),
        "geotransform": tuple(gt),
        "crs": crs_wkt,
        "width": width,
        "height": height,
        "mode": mode,
        "extent": extent.toString(),
    }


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
    image: np.ndarray,
    target_size: int = 1024,
    method_prefix: str = "",
    logger=None,
) -> np.ndarray:
    """Extract a center crop of ``target_size`` pixels, scaling up if needed.

    ``image`` is ``[H, W, 3]`` or ``[H, W]`` ``uint8`` (``load_image``). A side shorter than
    ``target_size`` is first scaled up with Qt's smooth (bilinear) filter; Pillow's
    Lanczos filter did that before.
    """

    log = logger or _logger
    height, width = image.shape[:2]
    original_size = (width, height)
    prefix = f"{method_prefix}: " if method_prefix else ""

    if width < target_size or height < target_size:
        scale = max(target_size / max(width, 1), target_size / max(height, 1))
        new_width = max(int(round(width * scale)), target_size)
        new_height = max(int(round(height * scale)), target_size)
        image = _resized(image, new_width, new_height)
        log.info("%sScaled up %s to %s (scale: %.2f)", prefix, original_size, (new_width, new_height), scale)
        height, width = image.shape[:2]
    left = (width - target_size) // 2
    top = (height - target_size) // 2
    cropped_image = image[top:top + target_size, left:left + target_size].copy()
    log.info(
        "%sCenter cropped %s to %s (crop box: %s,%s,%s,%s)",
        prefix,
        (width, height),
        (target_size, target_size),
        left,
        top,
        left + target_size,
        top + target_size,
    )
    return cropped_image


def save_georeferenced_result(
    result_image: np.ndarray,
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
    """Persist an image (``[H, W, 3]`` or ``[H, W]`` ``uint8``) as a GeoTIFF with optional vectorization."""

    from osgeo import gdal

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

        img_array = np.asarray(result_image)
        if img_array.ndim == 3:
            img_array = img_array[:, :, :3]  # RGB; an alpha channel is dropped
        elif img_array.ndim != 2:
            raise ValueError(f"expected an [H, W, 3] or [H, W] image, got shape {list(img_array.shape)}")
        is_rgb = img_array.ndim == 3
        palette_entries = None
        palette_applied = False

        if color_map and isinstance(color_map, list) and is_rgb:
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

        elif is_rgb:
            bands = [img_array[:, :, i] for i in range(3)]
        else:
            bands = [img_array]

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

        log.info("Using GDAL to save georeferenced GeoTIFF")

        first_band_dtype = bands[0].dtype if bands else np.dtype(np.uint8)
        if first_band_dtype == np.uint8:
            gdal_type, band_dtype = gdal.GDT_Byte, np.uint8
        elif first_band_dtype == np.uint16:
            gdal_type, band_dtype = gdal.GDT_UInt16, np.uint16
        else:
            gdal_type, band_dtype = gdal.GDT_UInt32, np.uint32

        ds = gdal.GetDriverByName("GTiff").Create(str(output_path), width, height, len(bands), gdal_type)
        if ds is None:
            raise OSError(f"cannot create {output_path}: {gdal.GetLastErrorMsg()}")
        ds.SetGeoTransform(geotransform)
        ds.SetProjection(_crs_wkt(crs))
        if palette_entries and len(bands) == 1:
            # before any pixel is written: GTiff fixes the photometric tag at the first write
            colormap = gdal.ColorTable()
            for entry in palette_entries:
                rgb = entry.get("rgb")
                if not rgb:
                    continue
                class_id = int(entry.get("id", 0))
                alpha = 0 if class_id == 0 else 255
                colormap.SetColorEntry(class_id, (int(rgb[0]), int(rgb[1]), int(rgb[2]), alpha))
            if colormap.GetCount():
                ds.GetRasterBand(1).SetRasterColorTable(colormap)
        for index, band in enumerate(bands, 1):
            data = np.ascontiguousarray(band, dtype=band_dtype)
            if ds.GetRasterBand(index).WriteRaster(0, 0, width, height, data.tobytes(), buf_type=gdal_type) != 0:
                raise OSError(f"writing band {index} of {output_path} failed: {gdal.GetLastErrorMsg()}")
        ds.FlushCache()
        ds = None

        log.info("Successfully saved georeferenced GeoTIFF using GDAL")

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
        save_image(result_image, output_path, "TIFF")
    else:
        log.info("Segmentation result saved to: %s", output_path)
