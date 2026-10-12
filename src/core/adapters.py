# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Raster-source adapters: read one tile's chip from the job's input grid.

CONTRACTS.md section 6. ``GdalRasterAdapter`` is the host implementation: exact
integer windows through QGIS's own GDAL, the requested bands in model order, no
resampling and no renderer stretch; scale/offset only when the descriptor asks for
it. The same adapter reads ``rendered`` inputs, because a rendered input is a
GeoTIFF that QGIS rendered onto the declared grid on the main thread before the
job started (``widgets/canvas.py``). ``RasterioRasterAdapter`` is the optional
reader behind the same protocol, kept for fidelity comparisons (plan: raster IO
decision); nothing in the plugin requires it.

Conventions (contracts.tiles): chips are ``[chip_height, chip_width, bands]`` of
``descriptor.dtype``; pixels outside ``tile.read_window`` are padding filled with
the input nodata (0 when there is none, or when nodata does not fit the dtype) and
are invalid in the mask. A pixel inside the raster is valid when GDAL's mask band
says so for every requested band (nodata values, NaN nodata, alpha bands and
internal masks). The adapter opens its own dataset handle and never touches QGIS
layers, so a background task may own it; one adapter is used by one thread at a time.

A native descriptor may describe a sub-window of the source: its geotransform must
be the source geotransform moved by a whole number of pixels, and the window must
lie inside the source raster.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from ..contracts import InputDescriptor, TileSpec, TilingSpec, map_to_pixel


class RasterSourceError(RuntimeError):
    """The input raster cannot be opened or read as described."""


class RasterSourceAdapter(Protocol):
    def describe(self) -> InputDescriptor: ...

    def read_chip(self, tile: TileSpec, tiling: TilingSpec) -> Tuple[Any, Any]:
        """(chip [chip_height, chip_width, len(bands)] of descriptor.dtype, valid mask [chip_height, chip_width] bool)."""

    def close(self) -> None: ...


# ------------------------------------------------------------------ GDAL URIs

def split_gdal_uri(uri: str) -> Tuple[str, List[str]]:
    """Split a QGIS GDAL-provider URI into (GDAL path, open options).

    QGIS writes open options as ``path|option:KEY=VALUE|option:...``. Other
    ``|key=value`` suffixes are not raster open options and are rejected rather
    than silently dropped.
    """

    parts = str(uri).split("|")
    path, options = parts[0], []
    for part in parts[1:]:
        if part.startswith("option:"):
            options.append(part[len("option:"):])
        elif part:
            raise RasterSourceError(f"unsupported GDAL provider URI component {part!r} in {uri!r}")
    if not path:
        raise RasterSourceError(f"GDAL provider URI {uri!r} has no path")
    return path, options


# ------------------------------------------------------------------ helpers

def _numpy():
    import numpy

    return numpy


def _gdal():
    # The exception mode is process-wide state that QGIS and other plugins share,
    # so it is left alone: every call below checks for a None result instead.
    from osgeo import gdal

    return gdal


def _open(path: str, open_options: Sequence[str]):
    gdal = _gdal()
    try:
        ds = gdal.OpenEx(path, gdal.OF_RASTER | gdal.OF_READONLY, open_options=list(open_options))
    except RuntimeError as exc:  # when the process runs GDAL with exceptions enabled
        raise RasterSourceError(f"GDAL cannot open {path}: {exc}") from exc
    if ds is None:
        raise RasterSourceError(f"GDAL cannot open {path}: {gdal.GetLastErrorMsg()}")
    return ds


_GDAL_TYPE_NAMES = {
    "Byte": "uint8",
    "Int8": "int8",
    "UInt16": "uint16",
    "Int16": "int16",
    "UInt32": "uint32",
    "Int32": "int32",
    "UInt64": "uint64",
    "Int64": "int64",
    "Float32": "float32",
    "Float64": "float64",
}


def gdal_type_to_numpy(gdal_type: int) -> str:
    gdal = _gdal()
    name = _GDAL_TYPE_NAMES.get(gdal.GetDataTypeName(gdal_type))
    if name is None:
        raise RasterSourceError(f"unsupported GDAL data type {gdal.GetDataTypeName(gdal_type)}")
    return name


def numpy_to_gdal_type(dtype: Any) -> int:
    gdal = _gdal()
    name = _numpy().dtype(dtype).name
    for gdal_name, np_name in _GDAL_TYPE_NAMES.items():
        if np_name == name:
            return gdal.GetDataTypeByName(gdal_name)
    raise RasterSourceError(f"no GDAL data type for numpy dtype {name}")


def grid_offset(source_gt: Sequence[float], grid_gt: Sequence[float]) -> Tuple[int, int]:
    """Whole-pixel (col, row) offset of ``grid_gt`` inside ``source_gt``.

    Raises when the grids differ by anything but a whole-pixel translation.
    """

    for i in (1, 2, 4, 5):
        if not math.isclose(source_gt[i], grid_gt[i], rel_tol=1e-9, abs_tol=1e-12):
            raise RasterSourceError(
                f"input grid {tuple(grid_gt)} does not share the source grid's pixel size and rotation {tuple(source_gt)}"
            )
    col, row = map_to_pixel(source_gt, grid_gt[0], grid_gt[3])
    icol, irow = round(col), round(row)
    if abs(col - icol) > 1e-6 or abs(row - irow) > 1e-6:
        raise RasterSourceError(f"input grid origin is {col:.6f}, {row:.6f} source pixels away; must be whole pixels")
    return int(icol), int(irow)


def fill_value(descriptor: InputDescriptor) -> Any:
    """Padding value: the input nodata when it fits ``descriptor.dtype``, else 0."""

    np = _numpy()
    nodata = descriptor.nodata
    dtype = np.dtype(descriptor.dtype)
    if nodata is None:
        return dtype.type(0)
    if dtype.kind == "f":
        return dtype.type(nodata)
    if math.isnan(nodata) or math.isinf(nodata) or nodata != int(nodata):
        return dtype.type(0)
    info = np.iinfo(dtype)
    return dtype.type(int(nodata)) if info.min <= nodata <= info.max else dtype.type(0)


def _check_bands(descriptor: InputDescriptor, count: int) -> None:
    bad = [b for b in descriptor.bands if b > count]
    if bad:
        raise RasterSourceError(f"bands {bad} requested but the source has {count} band(s)")


def _cast_target(descriptor: InputDescriptor, native: str) -> None:
    np = _numpy()
    if descriptor.apply_scale_offset:
        return  # float32/float64 chip enforced by InputDescriptor
    if not np.can_cast(np.dtype(native), np.dtype(descriptor.dtype), casting="safe"):
        raise RasterSourceError(
            f"source samples are {native}; converting them to {descriptor.dtype} would lose values. "
            "Request a wider chip dtype (for example float32) instead."
        )


def _place(descriptor, tile, tiling, data, valid, scales=None, offsets=None):
    """Chip and mask for ``tile`` from the read-window samples ``data`` [h, w, bands]."""

    np = _numpy()
    dtype = np.dtype(descriptor.dtype)
    fill = fill_value(descriptor)
    if dtype.kind == "f" and not np.isfinite(fill):
        fill = 0  # a NaN/inf nodata is not sent: the server rejects non-finite chips; validity is the mask
    chip = np.full((tiling.chip_height, tiling.chip_width, len(descriptor.bands)), fill, dtype=dtype)
    mask = np.zeros((tiling.chip_height, tiling.chip_width), dtype=bool)
    if data is not None:
        oc, orow = tile.read_offset
        h, w = data.shape[:2]
        if descriptor.apply_scale_offset and scales is not None:
            block = data.astype(dtype)
            block *= np.asarray(scales, dtype=dtype)
            block += np.asarray(offsets, dtype=dtype)
            block[~valid] = fill
        else:
            block = data.astype(dtype, copy=False)
        chip[orow:orow + h, oc:oc + w] = block
        mask[orow:orow + h, oc:oc + w] = valid
        if dtype.kind == "f":
            chip[~mask] = fill  # invalid samples (nodata) carry the finite fill too
    return chip, mask


# ------------------------------------------------------------------ GDAL adapter

class GdalRasterAdapter:
    """Native (or pre-rendered) windowed reads through the host's own GDAL."""

    def __init__(self, descriptor: InputDescriptor) -> None:
        gdal = _gdal()
        np = _numpy()
        self._descriptor = descriptor
        ds = _open(*split_gdal_uri(descriptor.source_uri))
        self._ds = ds
        _check_bands(descriptor, ds.RasterCount)
        source_gt = tuple(ds.GetGeoTransform())
        self._col0, self._row0 = grid_offset(source_gt, descriptor.geotransform)
        if (
            self._col0 < 0
            or self._row0 < 0
            or self._col0 + descriptor.width > ds.RasterXSize
            or self._row0 + descriptor.height > ds.RasterYSize
        ):
            raise RasterSourceError(
                f"input grid {descriptor.width}x{descriptor.height} at source pixel "
                f"({self._col0}, {self._row0}) is outside the {ds.RasterXSize}x{ds.RasterYSize} source"
            )
        bands = [ds.GetRasterBand(b) for b in descriptor.bands]
        natives = [gdal_type_to_numpy(b.DataType) for b in bands]
        self._native = np.result_type(*[np.dtype(n) for n in natives]).name
        if self._native not in _GDAL_TYPE_NAMES.values():
            raise RasterSourceError(f"bands {descriptor.bands} have no common GDAL data type ({natives})")
        _cast_target(descriptor, self._native)
        self._gdal_type = numpy_to_gdal_type(self._native)
        self._itemsize = np.dtype(self._native).itemsize
        # Mask bands to read: skip bands whose samples are all valid, and read a
        # per-dataset mask once.
        self._mask_bands = []
        per_dataset_seen = False
        for band in bands:
            flags = band.GetMaskFlags()
            if flags & gdal.GMF_ALL_VALID:
                continue
            if flags & gdal.GMF_PER_DATASET:
                if per_dataset_seen:
                    continue
                per_dataset_seen = True
            self._mask_bands.append(band.GetMaskBand())
        self._scales = [b.GetScale() if b.GetScale() is not None else 1.0 for b in bands]
        self._offsets = [b.GetOffset() if b.GetOffset() is not None else 0.0 for b in bands]

    def describe(self) -> InputDescriptor:
        return self._descriptor

    def read_window(self, col_off: int, row_off: int, width: int, height: int):
        """Samples [height, width, bands] in the native common dtype, and the valid mask."""

        np = _numpy()
        nb = len(self._descriptor.bands)
        x, y = col_off + self._col0, row_off + self._row0
        raw = self._ds.ReadRaster(
            x, y, width, height,
            buf_type=self._gdal_type,
            band_list=list(self._descriptor.bands),
            buf_pixel_space=self._itemsize * nb,
            buf_line_space=self._itemsize * nb * width,
            buf_band_space=self._itemsize,
        )
        if raw is None:
            raise RasterSourceError(f"GDAL read of window {x},{y} {width}x{height} failed: {_gdal().GetLastErrorMsg()}")
        data = np.frombuffer(bytearray(raw), dtype=self._native).reshape(height, width, nb)
        valid = np.ones((height, width), dtype=bool)
        for mask_band in self._mask_bands:
            mraw = mask_band.ReadRaster(x, y, width, height, buf_type=_gdal().GDT_Byte)
            if mraw is None:
                raise RasterSourceError(f"GDAL mask read of window {x},{y} failed: {_gdal().GetLastErrorMsg()}")
            valid &= np.frombuffer(mraw, dtype=np.uint8).reshape(height, width) > 0
        return data, valid

    def read_chip(self, tile: TileSpec, tiling: TilingSpec):
        rw = tile.read_window
        data, valid = self.read_window(rw.col_off, rw.row_off, rw.width, rw.height)
        return _place(self._descriptor, tile, tiling, data, valid, self._scales, self._offsets)

    def close(self) -> None:
        self._ds = None


# ------------------------------------------------------------------ rasterio adapter (optional)

class RasterioRasterAdapter:
    """The same reads through rasterio; optional, for fidelity comparisons only."""

    def __init__(self, descriptor: InputDescriptor) -> None:
        import rasterio

        np = _numpy()
        self._descriptor = descriptor
        path, open_options = split_gdal_uri(descriptor.source_uri)
        kwargs: Dict[str, str] = dict(opt.split("=", 1) for opt in open_options)
        self._src = rasterio.open(path, **kwargs)
        _check_bands(descriptor, self._src.count)
        self._col0, self._row0 = grid_offset(tuple(self._src.transform.to_gdal()), descriptor.geotransform)
        natives = [self._src.dtypes[b - 1] for b in descriptor.bands]
        self._native = np.result_type(*[np.dtype(n) for n in natives]).name
        _cast_target(descriptor, self._native)
        self._scales = [self._src.scales[b - 1] for b in descriptor.bands]
        self._offsets = [self._src.offsets[b - 1] for b in descriptor.bands]

    def describe(self) -> InputDescriptor:
        return self._descriptor

    def read_window(self, col_off: int, row_off: int, width: int, height: int):
        from rasterio.windows import Window

        np = _numpy()
        window = Window(col_off + self._col0, row_off + self._row0, width, height)
        bands = list(self._descriptor.bands)
        data = self._src.read(bands, window=window, out_dtype=self._native)
        masks = self._src.read_masks(bands, window=window)
        return np.ascontiguousarray(np.transpose(data, (1, 2, 0))), np.all(masks > 0, axis=0)

    def read_chip(self, tile: TileSpec, tiling: TilingSpec):
        rw = tile.read_window
        data, valid = self.read_window(rw.col_off, rw.row_off, rw.width, rw.height)
        return _place(self._descriptor, tile, tiling, data, valid, self._scales, self._offsets)

    def close(self) -> None:
        self._src.close()


# ------------------------------------------------------------------ descriptors

def describe_gdal_source(
    uri: str,
    *,
    mode: str = "native",
    provider_key: str = "gdal",
    bands: Optional[Sequence[int]] = None,
    dtype: Optional[str] = None,
    window: Optional[Tuple[int, int, int, int]] = None,
    apply_scale_offset: bool = False,
) -> InputDescriptor:
    """InputDescriptor for a GDAL-readable raster, optionally a sub-window of it.

    ``bands`` defaults to every band; ``dtype`` defaults to the bands' common
    native dtype (float32 when ``apply_scale_offset`` is set); ``window`` is
    ``(col_off, row_off, width, height)`` in source pixels. ``nodata`` is band 1's
    nodata value when every requested band declares the same one, else None (the
    GDAL mask bands still mark nodata pixels invalid per band).
    """

    np = _numpy()
    ds = _open(*split_gdal_uri(uri))
    try:
        band_list = tuple(bands) if bands else tuple(range(1, ds.RasterCount + 1))
        missing = [b for b in band_list if b > ds.RasterCount]
        if missing:
            raise RasterSourceError(f"bands {missing} requested but the source has {ds.RasterCount} band(s)")
        gt = tuple(ds.GetGeoTransform())
        col, row, width, height = window or (0, 0, ds.RasterXSize, ds.RasterYSize)
        if col or row:
            gt = (gt[0] + col * gt[1] + row * gt[2], gt[1], gt[2], gt[3] + col * gt[4] + row * gt[5], gt[4], gt[5])
        natives = [gdal_type_to_numpy(ds.GetRasterBand(b).DataType) for b in band_list]
        if dtype is None:
            dtype = "float32" if apply_scale_offset else np.result_type(*[np.dtype(n) for n in natives]).name
        nodatas = {ds.GetRasterBand(b).GetNoDataValue() for b in band_list}
        nodata = None
        if len(nodatas) == 1:
            nodata = next(iter(nodatas))
        elif all(v is not None and math.isnan(v) for v in nodatas):
            nodata = float("nan")
        return InputDescriptor(
            mode=mode,
            source_uri=uri,
            provider_key=provider_key,
            crs=ds.GetProjection() or "",
            geotransform=gt,
            width=int(width),
            height=int(height),
            bands=band_list,
            dtype=dtype,
            nodata=nodata,
            apply_scale_offset=apply_scale_offset,
        )
    finally:
        ds = None


def open_adapter(descriptor: InputDescriptor) -> RasterSourceAdapter:
    """The host adapter for ``descriptor`` (GDAL, for native and rendered inputs)."""

    return GdalRasterAdapter(descriptor)


__all__ = [
    "GdalRasterAdapter",
    "RasterSourceAdapter",
    "RasterSourceError",
    "RasterioRasterAdapter",
    "describe_gdal_source",
    "fill_value",
    "gdal_type_to_numpy",
    "grid_offset",
    "numpy_to_gdal_type",
    "open_adapter",
    "split_gdal_uri",
]
