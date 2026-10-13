# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tile placement and incremental output writers (QGIS-free).

One convention for every job, local or remote (CONTRACTS.md 2.2): the tile plan
is ``contracts.plan_tiles``; a tile's chip starts at ``tile.chip_origin``; its
prediction has the chip's height and width; the tile writes
``prediction[crop_row : crop_row + dest.height, crop_col : crop_col + dest.width]``
to ``tile.dest_window``. Written windows partition the output, so the result does
not depend on the order in which tiles finish (plan item 11).

Writers receive one tile at a time and write it straight into the output file,
so memory does not grow with the raster (plan item 10). Each raster output has a
validity mask: a pixel is valid only when its tile succeeded and its input pixel
was valid. Failed, skipped and cancelled tiles stay invalid, so they cannot pass
for real background. ``invalidate(tile)`` puts a tile that one of its other
outputs failed to write back to never written (CONTRACTS.md decision 40): raster
pixels 0 with the mask invalid, the tile's detections and embedding file removed.
GeoTIFF outputs are written at their final path from the start, marked partial
(GDAL metadata ``NXMNDR_PARTIAL=1``) until ``finalize``, and flushed after every
tile, so another GDAL handle sees each written tile while the job runs
(CONTRACTS.md decision 51). While the job runs their mask is GDAL's external
``<path>.msk``; ``finalize`` copies the GeoTIFF with the mask made internal and
replaces the file, so the delivered GeoTIFF has an internal mask and no sidecar.
The GeoPackage and the embeddings directory are written under a temporary name in
the output directory and renamed into place by ``finalize``. ``abort`` deletes
every output.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

from ..contracts import TileSpec, TilingSpec


class TilingError(ValueError):
    """A prediction does not fit the tile plan."""


def crop_to_dest(tile: TileSpec, tiling: TilingSpec, prediction):
    """The part of a chip-sized prediction (``[H, W]`` or ``[H, W, bands]``) that ``tile`` writes."""

    if prediction.shape[:2] != (tiling.chip_height, tiling.chip_width):
        raise TilingError(
            f"prediction shape {tuple(prediction.shape)} does not match the "
            f"{tiling.chip_height}x{tiling.chip_width} chip of tile {tile.tile_id}"
        )
    cc, cr = tile.crop_offset
    dw = tile.dest_window
    return prediction[cr:cr + dw.height, cc:cc + dw.width]


# GDAL metadata item that marks a GeoTIFF still being written; finalize removes it.
PARTIAL_KEY = "NXMNDR_PARTIAL"
# Researcher dial: the largest GeoTIFF block aligned with the written windows. GeoTIFF
# blocks must be multiples of 16; a block of one window means a reader never sees a
# half-written block, because each tile's write covers whole blocks only. 2048 bounds
# the block (and the block cache entry) at 2048 x 2048 pixels; beyond it, or for a
# window that is not a multiple of 16, GDAL's default block is kept.
MAX_ALIGNED_BLOCK = 2048


def aligned_block_size(tiling: TilingSpec) -> Optional[Tuple[int, int]]:
    """``(width, height)`` of a GeoTIFF block equal to the written window, or None for GDAL's default."""

    sizes = (tiling.stride_x, tiling.stride_y)
    if all(size % 16 == 0 and size <= MAX_ALIGNED_BLOCK for size in sizes):
        return sizes
    return None


def partial_path(final_path: str) -> str:
    """Temporary name in the same directory, so the final rename is atomic."""

    head, tail = os.path.split(final_path)
    stem, ext = os.path.splitext(tail)
    return os.path.join(head, f".{stem}.partial{ext}")


class TileWriter(Protocol):
    path: str

    def write(self, tile: TileSpec, data, valid) -> None:
        """Write ``data`` ``[dest_h, dest_w]`` (or ``[dest_h, dest_w, bands]``) and its valid mask."""

    def invalidate(self, tile: TileSpec) -> None:
        """Put ``tile``'s window back to never written: 0 in every band, mask invalid."""

    def finalize(self) -> str: ...

    def abort(self) -> None: ...


class GdalRasterWriter:
    """Incremental GeoTIFF on the input grid, with a per-dataset mask band.

    Written at ``path`` itself and flushed after every tile, so a layer can show it while
    the job runs; ``NXMNDR_PARTIAL=1`` until ``finalize`` (CONTRACTS.md decision 51). The
    mask is the external ``<path>.msk`` while the job runs and internal in the finalized file.
    """

    CREATION_OPTIONS = ("TILED=YES", "COMPRESS=LZW", "BIGTIFF=IF_SAFER")

    def __init__(
        self,
        path: str,
        *,
        width: int,
        height: int,
        geotransform: Sequence[float],
        crs: str,
        dtype: str,
        bands: int = 1,
        band_names: Sequence[str] = (),
        metadata: Optional[Dict[str, str]] = None,
        block_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        from osgeo import gdal

        from .adapters import numpy_to_gdal_type

        import numpy as np

        self.path = path
        self._dtype = np.dtype(dtype)
        self._bands = int(bands)
        self._gdal_type = numpy_to_gdal_type(self._dtype)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        _remove(path)
        options = list(self.CREATION_OPTIONS)
        if block_size:  # aligned_block_size: one block per written window
            options += [f"BLOCKXSIZE={int(block_size[0])}", f"BLOCKYSIZE={int(block_size[1])}"]
        driver = gdal.GetDriverByName("GTiff")
        ds = driver.Create(path, int(width), int(height), self._bands, self._gdal_type, options=options)
        if ds is None:
            raise OSError(f"cannot create {path}: {gdal.GetLastErrorMsg()}")
        ds.SetGeoTransform(tuple(float(v) for v in geotransform))
        if crs:
            ds.SetProjection(crs)
        for index, name in enumerate(band_names, start=1):
            ds.GetRasterBand(index).SetDescription(str(name))
        ds.SetMetadata(dict({str(k): str(v) for k, v in (metadata or {}).items()}, **{PARTIAL_KEY: "1"}))
        # External mask while the job runs: flushing an internal mask after every tile broke
        # BoundedMemoryTest's 64 MiB bound; the .msk sidecar did not (decision 51).
        previous = gdal.GetThreadLocalConfigOption("GDAL_TIFF_INTERNAL_MASK", None)
        gdal.SetThreadLocalConfigOption("GDAL_TIFF_INTERNAL_MASK", "NO")
        try:
            if ds.CreateMaskBand(gdal.GMF_PER_DATASET) != 0:
                raise OSError(f"cannot create the mask band of {path}: {gdal.GetLastErrorMsg()}")
        finally:
            gdal.SetThreadLocalConfigOption("GDAL_TIFF_INTERNAL_MASK", previous)
        self._options = options
        self._ds = ds
        self._mask = ds.GetRasterBand(1).GetMaskBand()
        self._mask_ds = self._mask.GetDataset()  # the sidecar <path>.msk, a TIFF dataset of its own

    def write(self, tile: TileSpec, data, valid) -> None:
        import numpy as np

        dw = tile.dest_window
        arr = np.ascontiguousarray(data, dtype=self._dtype)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.shape != (dw.height, dw.width, self._bands):
            raise TilingError(f"tile {tile.tile_id}: data {arr.shape} does not fit window {dw.to_list()}")
        size = self._dtype.itemsize
        err = self._ds.WriteRaster(
            dw.col_off, dw.row_off, dw.width, dw.height, arr.tobytes(),
            buf_type=self._gdal_type,
            band_list=list(range(1, self._bands + 1)),
            buf_pixel_space=size * self._bands,
            buf_line_space=size * self._bands * dw.width,
            buf_band_space=size,
        )
        mask = np.where(np.asarray(valid, dtype=bool), 255, 0).astype(np.uint8)
        err2 = self._mask.WriteRaster(dw.col_off, dw.row_off, dw.width, dw.height, mask.tobytes())
        if err != 0 or err2 != 0:
            raise OSError(f"tile {tile.tile_id}: GDAL write failed")
        # The tile's blocks, its mask and both directories on disk, so another GDAL handle sees
        # the tile now. GTiff keeps the last block it wrote in a buffer that only the next flush
        # writes, so each dataset is flushed twice: one flush of either leaves its tile unseen
        # (GDAL 3.12, QGIS 3.44.9). The image first, so a reader never sees a valid mask over
        # values not yet written.
        self._ds.FlushCache()
        self._ds.FlushCache()
        self._mask_ds.FlushCache()
        self._mask_ds.FlushCache()

    def invalidate(self, tile: TileSpec) -> None:
        """Put ``tile``'s window back to never written: 0 in every band, mask invalid.

        The files carry no nodata value; validity is the mask, and 0 is what a pixel no
        tile wrote holds.
        """

        import numpy as np

        dw = tile.dest_window
        self.write(tile, np.zeros((dw.height, dw.width, self._bands), self._dtype),
                   np.zeros((dw.height, dw.width), bool))

    def set_metadata_item(self, key: str, value: str) -> None:
        self._ds.SetMetadataItem(str(key), str(value))

    def finalize(self) -> str:
        """Close, then replace ``path`` with a verified copy whose mask is internal (decision 51)."""

        ds, self._ds, self._mask, self._mask_ds = self._ds, None, None, None
        if ds is None:
            raise OSError(f"{self.path} was already closed")
        ds.SetMetadataItem(PARTIAL_KEY, None)  # removes the item
        ds.FlushCache()
        ds = None  # closes the image and its .msk
        tmp = partial_path(self.path)
        _remove(tmp)
        try:
            _copy_with_internal_mask(self.path, tmp, self._options)
        except Exception:
            _remove(tmp)
            raise
        os.replace(tmp, self.path)
        for leftover in (self.path + ".msk", self.path + ".aux.xml"):
            try:
                os.remove(leftover)
            except FileNotFoundError:
                pass
        return self.path

    def abort(self) -> None:
        self._ds = self._mask = self._mask_ds = None  # closes the dataset if it is open
        _remove(self.path)
        _remove(partial_path(self.path))


def _copy_with_internal_mask(src: str, dst: str, options: Sequence[str]) -> None:
    """Copy the GeoTIFF ``src`` (mask in ``src.msk``) to ``dst`` with the same creation options,
    georeferencing, band descriptions and metadata and the mask internal, then check ``dst``:
    per-dataset mask, no sidecar, same size, every block of every band and of the mask equal.

    Block by block, freeing both datasets' cached blocks after each block, then the mask
    after the image: ``gdal.Translate`` and ``Band.Checksum`` fill GDAL's block cache and
    raised BoundedMemoryTest's peak RSS growth above its 64 MiB bound (decision 51).
    """

    from osgeo import gdal

    keys = ("GDAL_TIFF_INTERNAL_MASK", "GDAL_PAM_ENABLED")
    previous = {key: gdal.GetThreadLocalConfigOption(key, None) for key in keys}
    gdal.SetThreadLocalConfigOption("GDAL_TIFF_INTERNAL_MASK", "YES")
    # Without PAM, statistics a reader of the partial file saved in src.aux.xml are not copied
    # into the delivered file; everything this writer sets is stored in the TIFF itself.
    gdal.SetThreadLocalConfigOption("GDAL_PAM_ENABLED", "NO")
    try:
        source = gdal.Open(src)
        if source is None:
            raise OSError(f"cannot open {src}: {gdal.GetLastErrorMsg()}")
        width, height, count = source.RasterXSize, source.RasterYSize, source.RasterCount
        first = source.GetRasterBand(1)
        copy = gdal.GetDriverByName("GTiff").Create(dst, width, height, count, first.DataType, options=list(options))
        if copy is None:
            raise OSError(f"cannot create {dst}: {gdal.GetLastErrorMsg()}")
        copy.SetGeoTransform(source.GetGeoTransform())
        if source.GetProjection():
            copy.SetProjection(source.GetProjection())
        copy.SetMetadata(source.GetMetadata())
        for index in range(1, count + 1):
            copy.GetRasterBand(index).SetDescription(source.GetRasterBand(index).GetDescription())
        if copy.CreateMaskBand(gdal.GMF_PER_DATASET) != 0:
            raise OSError(f"cannot create the mask band of {dst}: {gdal.GetLastErrorMsg()}")
        block_w, block_h = first.GetBlockSize()
        windows = [(x, y, min(block_w, width - x), min(block_h, height - y))
                   for y in range(0, height, block_h) for x in range(0, width, block_w)]
        bands = list(range(1, count + 1))
        masks = (first.GetMaskBand().GetDataset(), copy.GetRasterBand(1).GetMaskBand().GetDataset())
        for read_ds, write_ds, band_list in ((source, copy, bands), masks + ([1],)):  # the image, then the mask
            for window in windows:
                if write_ds.WriteRaster(*window, read_ds.ReadRaster(*window, band_list=band_list), band_list=band_list) != 0:
                    raise OSError(f"cannot write {dst}: {gdal.GetLastErrorMsg()}")
                write_ds.FlushCache()
                read_ds.FlushCache()
        masks = read_ds = write_ds = first = None
        copy.FlushCache()
        copy = None
        copy = gdal.Open(dst)
        if copy is None:
            raise OSError(f"cannot open {dst}: {gdal.GetLastErrorMsg()}")
        problems = []
        if copy.GetFileList() != [dst]:
            problems.append(f"files {copy.GetFileList()}")
        if (copy.RasterXSize, copy.RasterYSize, copy.RasterCount) != (width, height, count):
            problems.append("size")
        elif any(copy.GetRasterBand(i).GetMaskFlags() != gdal.GMF_PER_DATASET for i in bands):
            problems.append("mask flags")
        else:
            a_mask = source.GetRasterBand(1).GetMaskBand().GetDataset()
            b_mask = copy.GetRasterBand(1).GetMaskBand().GetDataset()
            for a, b, band_list in ((source, copy, bands), (a_mask, b_mask, [1])):
                for window in windows:
                    if a.ReadRaster(*window, band_list=band_list) != b.ReadRaster(*window, band_list=band_list):
                        problems.append(f"pixels at {window}" if a is source else f"mask at {window}")
                        break
                    a.FlushCache()
                    b.FlushCache()
            a = b = a_mask = b_mask = None
        source = copy = None
        if problems:
            raise OSError(f"the copy of {src} with an internal mask differs: {', '.join(problems)}")
    finally:
        for key, value in previous.items():
            gdal.SetThreadLocalConfigOption(key, value)


class MemoryRasterWriter:
    """In-memory writer with the same contract (previews and tests)."""

    def __init__(self, path: str, *, width: int, height: int, dtype: str, bands: int = 1, **_ignored: Any) -> None:
        import numpy as np

        self.path = path
        self.data = np.zeros((height, width, bands), dtype=dtype)
        self.valid = np.zeros((height, width), dtype=bool)
        self.writes = np.zeros((height, width), dtype=np.int32)
        self.metadata: Dict[str, str] = {}
        self.finalized = False
        self.aborted = False

    def set_metadata_item(self, key: str, value: str) -> None:
        self.metadata[str(key)] = str(value)

    def write(self, tile: TileSpec, data, valid) -> None:
        dw = tile.dest_window
        block = data if data.ndim == 3 else data[:, :, None]
        self.data[dw.row_off:dw.row_off + dw.height, dw.col_off:dw.col_off + dw.width] = block
        self.valid[dw.row_off:dw.row_off + dw.height, dw.col_off:dw.col_off + dw.width] = valid
        self.writes[dw.row_off:dw.row_off + dw.height, dw.col_off:dw.col_off + dw.width] += 1

    def invalidate(self, tile: TileSpec) -> None:
        dw = tile.dest_window
        self.data[dw.row_off:dw.row_off + dw.height, dw.col_off:dw.col_off + dw.width] = 0
        self.valid[dw.row_off:dw.row_off + dw.height, dw.col_off:dw.col_off + dw.width] = False

    def finalize(self) -> str:
        self.finalized = True
        return self.path

    def abort(self) -> None:
        self.aborted = True


class OgrPolygonWriter:
    """Incremental GeoPackage polygon layer (detections), renamed into place on finalize."""

    def __init__(self, path: str, *, crs: str, layer_name: str = "detections") -> None:
        from osgeo import ogr, osr

        self.path = path
        self._tmp = partial_path(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        _remove(self._tmp)
        driver = ogr.GetDriverByName("GPKG")
        ds = driver.CreateDataSource(self._tmp)
        if ds is None:
            raise OSError(f"cannot create {self._tmp}")
        srs = None
        if crs:
            srs = osr.SpatialReference()
            srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            if srs.SetFromUserInput(crs) != 0:
                srs = None
        layer = ds.CreateLayer(layer_name, srs, ogr.wkbPolygon)
        for name, kind in (("tile_id", ogr.OFTString), ("class_id", ogr.OFTInteger), ("batch_index", ogr.OFTInteger)):
            layer.CreateField(ogr.FieldDefn(name, kind))
        self._ds, self._layer, self._ogr = ds, layer, ogr
        self.count = 0

    def add(self, tile_id: str, polygons) -> None:
        """``polygons``: iterable of (ring [(x, y), ...] closed, class_id, batch_index)."""

        ogr = self._ogr
        count = self.count
        self._layer.StartTransaction()
        try:
            for ring_points, class_id, batch_index in polygons:
                ring = ogr.Geometry(ogr.wkbLinearRing)
                for x, y in ring_points:
                    ring.AddPoint_2D(float(x), float(y))
                poly = ogr.Geometry(ogr.wkbPolygon)
                poly.AddGeometry(ring)
                feature = ogr.Feature(self._layer.GetLayerDefn())
                feature.SetField("tile_id", str(tile_id))
                feature.SetField("class_id", int(class_id))
                feature.SetField("batch_index", int(batch_index))
                feature.SetGeometry(poly)
                if self._layer.CreateFeature(feature) != 0:
                    raise OSError(f"cannot write a detection of tile {tile_id}")
                count += 1
        except Exception:
            self._layer.RollbackTransaction()  # none of this tile's detections stay
            raise
        if self._layer.CommitTransaction() != 0:
            raise OSError(f"cannot commit the detections of tile {tile_id}")
        self.count = count

    def invalidate(self, tile: TileSpec) -> None:
        """Delete ``tile``'s detections (none are left when ``add`` rolled back)."""

        layer = self._layer
        tile_id = str(tile.tile_id).replace("'", "''")
        layer.SetAttributeFilter(f"tile_id = '{tile_id}'")
        try:
            fids = [feature.GetFID() for feature in layer]
        finally:
            layer.SetAttributeFilter(None)
        for fid in fids:
            if layer.DeleteFeature(fid) != 0:
                raise OSError(f"cannot delete detection {fid} of tile {tile.tile_id}")
            self.count -= 1

    def finalize(self) -> str:
        self._layer = None
        ds, self._ds = self._ds, None
        ds.FlushCache()
        ds = None
        os.replace(self._tmp, self.path)
        return self.path

    def abort(self) -> None:
        self._layer = self._ds = None
        _remove(self._tmp)


class EmbeddingWriter:
    """One ``<tile_id>.npy`` per tile plus ``manifest.json``, in a directory renamed on finalize."""

    def __init__(self, path: str, *, manifest: Dict[str, Any]) -> None:
        import shutil

        self.path = path
        self._tmp = partial_path(path)
        shutil.rmtree(self._tmp, ignore_errors=True)
        os.makedirs(self._tmp)
        self._manifest = dict(manifest)
        self._tiles: Dict[str, Dict[str, Any]] = {}

    def add(self, tile: TileSpec, embeddings) -> None:
        import numpy as np

        arr = np.ascontiguousarray(embeddings)
        np.save(os.path.join(self._tmp, f"{tile.tile_id}.npy"), arr, allow_pickle=False)
        self._tiles[tile.tile_id] = {
            "file": f"{tile.tile_id}.npy",
            "shape": [int(v) for v in arr.shape],
            "dtype": str(arr.dtype),
            "chip_origin": list(tile.chip_origin),
            "dest_window": tile.dest_window.to_list(),
        }

    def invalidate(self, tile: TileSpec) -> None:
        """Remove ``tile``'s embedding file and manifest entry."""

        try:
            os.remove(os.path.join(self._tmp, f"{tile.tile_id}.npy"))
        except FileNotFoundError:
            pass
        self._tiles.pop(tile.tile_id, None)

    def finalize(self) -> str:
        import json
        import shutil

        manifest = dict(self._manifest, tiles=self._tiles)
        with open(os.path.join(self._tmp, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
        shutil.rmtree(self.path, ignore_errors=True)
        os.replace(self._tmp, self.path)
        return self.path

    def abort(self) -> None:
        import shutil

        shutil.rmtree(self._tmp, ignore_errors=True)


def _remove(path: str) -> None:
    for candidate in (path, path + ".aux.xml", path + ".msk"):
        try:
            os.remove(candidate)
        except FileNotFoundError:
            pass


def chip_nbytes(tiling: TilingSpec, bands: int, dtype: str) -> int:
    import numpy as np

    return tiling.chip_width * tiling.chip_height * int(bands) * np.dtype(dtype).itemsize


def window_bounds(tile: TileSpec) -> Tuple[int, int, int, int]:
    """``(col0, row0, col1, row1)`` of the dest window, end-exclusive."""

    dw = tile.dest_window
    return dw.col_off, dw.row_off, dw.col_off + dw.width, dw.row_off + dw.height


__all__ = [
    "EmbeddingWriter",
    "GdalRasterWriter",
    "MAX_ALIGNED_BLOCK",
    "MemoryRasterWriter",
    "OgrPolygonWriter",
    "PARTIAL_KEY",
    "TileWriter",
    "TilingError",
    "aligned_block_size",
    "chip_nbytes",
    "crop_to_dest",
    "partial_path",
    "window_bounds",
]
