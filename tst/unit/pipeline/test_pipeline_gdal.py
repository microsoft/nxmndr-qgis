# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Native raster fidelity through the host GDAL (core/adapters.py, core/tiling.py writers).

Needs osgeo (QGIS's own Python; the dev venv has none, so these tests skip there
and tst/integration/pipeline/test_pipeline_qgis_python.py runs them under QGIS's
Python). Coordinate-coded rasters check exact native-grid placement, crop/halo
handling, rotated transforms, band order, dtypes, nodata (including NaN) and
padding; the optional rasterio adapter is compared chip by chip; a large raster
shows that host memory stays bounded while a job streams.
"""

import json
import math
import os
import resource
import shutil
import sys
import tempfile
import tracemalloc
import unittest

import _pipeline_support as sup

if sup.HAVE_GDAL and sup.HAVE_NUMPY:
    import numpy as np
    from osgeo import gdal, osr

    from nxmndr_qgis.contracts import TileManifest, TilingSpec, pixel_to_map
    from nxmndr_qgis.core.adapters import (
        GdalRasterAdapter,
        RasterSourceError,
        RasterioRasterAdapter,
        describe_gdal_source,
        split_gdal_uri,
    )
    from nxmndr_qgis.core.tiling import (
        EmbeddingWriter,
        GdalRasterWriter,
        OgrPolygonWriter,
        aligned_block_size,
        partial_path,
    )
    from nxmndr_qgis.inference.io import OutputSet
    from nxmndr_qgis.inference.orchestrator import JobControl, run_tiled_job

ROTATED_GT = (440720.0, 60.0, 8.0, 3751320.0, 5.0, -60.0)


def wkt(epsg=32611):
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    return srs.ExportToWkt()


def write_tif(path, array, gt, *, nodata=None, scale=None, offset=None, options=("TILED=YES",)):
    """GeoTIFF from ``array`` [H, W, bands] with raw GDAL writes (no gdal_array)."""

    arr = np.ascontiguousarray(array if array.ndim == 3 else array[:, :, None])
    h, w, nb = arr.shape
    gtype = {"uint8": gdal.GDT_Byte, "uint16": gdal.GDT_UInt16, "int16": gdal.GDT_Int16,
             "float32": gdal.GDT_Float32, "float64": gdal.GDT_Float64, "int32": gdal.GDT_Int32}[arr.dtype.name]
    ds = gdal.GetDriverByName("GTiff").Create(path, w, h, nb, gtype, options=list(options))
    ds.SetGeoTransform(gt)
    ds.SetProjection(wkt())
    for b in range(nb):
        band = ds.GetRasterBand(b + 1)
        if nodata is not None:
            band.SetNoDataValue(nodata)
        if scale is not None:
            band.SetScale(scale)
            band.SetOffset(offset)
        band.WriteRaster(0, 0, w, h, np.ascontiguousarray(arr[:, :, b]).tobytes())
    ds.FlushCache()
    ds = None
    return path


def read_tif(path):
    ds = gdal.Open(path)
    nb, w, h = ds.RasterCount, ds.RasterXSize, ds.RasterYSize
    band = ds.GetRasterBand(1)
    dtype = {gdal.GDT_UInt16: np.uint16, gdal.GDT_Float32: np.float32, gdal.GDT_UInt32: np.uint32,
             gdal.GDT_Byte: np.uint8}[band.DataType]
    data = np.frombuffer(band.ReadRaster(0, 0, w, h), dtype=dtype).reshape(h, w)
    mask_band = band.GetMaskBand()
    mask = np.frombuffer(mask_band.ReadRaster(0, 0, w, h), dtype=np.uint8).reshape(h, w) > 0
    info = {"gt": ds.GetGeoTransform(), "wkt": ds.GetProjection(), "bands": nb, "mask_flags": band.GetMaskFlags(),
            "metadata": ds.GetMetadata()}
    ds = None
    return data, mask, info


@unittest.skipUnless(sup.HAVE_GDAL and sup.HAVE_NUMPY, "needs osgeo and numpy (run under QGIS's Python)")
class GdalAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nxmndr-gdal-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def tif(self, name, *args, **kwargs):
        return write_tif(os.path.join(self.tmp, name), *args, **kwargs)

    def run_identity(self, desc, tiling, *, max_inflight=None, transport=None):
        req = sup.request(desc, tiling, output_dir=os.path.join(self.tmp, "out"))
        manifest = sup.build_manifest(req, session_id="sess")
        outcome = run_tiled_job(req, manifest, adapter=GdalRasterAdapter(desc),
                                transport=transport or sup.FakeTransport(), emit=sup.EventLog(),
                                control=JobControl(), max_inflight=max_inflight)
        return outcome, manifest

    def test_native_identity_round_trip_places_pixels_and_keeps_georeferencing(self):
        h, w = 45, 70
        code = sup.coordinate_code(h, w, "float32")
        path = self.tif("code.tif", code, (1000.0, 2.0, 0.0, 5000.0, 0.0, -2.0))
        desc = describe_gdal_source(path)
        self.assertEqual((desc.width, desc.height, desc.bands, desc.dtype), (w, h, (1,), "float32"))
        for tiling in (sup.tiling(16), sup.tiling(224, 32), sup.tiling(9, 4)):
            outcome, manifest = self.run_identity(desc, tiling)
            self.assertEqual(outcome.kind, "result", outcome.message)
            out, mask, info = read_tif(outcome.outputs[0].path)
            np.testing.assert_array_equal(out, code)
            self.assertTrue(mask.all())
            self.assertEqual(info["gt"], desc.geotransform)
            self.assertEqual(info["mask_flags"], gdal.GMF_PER_DATASET)
            self.assertFalse(os.path.exists(partial_path(outcome.outputs[0].path)))
            self.assertEqual(info["metadata"]["nxmndr_job_id"], manifest.job_id)
            os.remove(outcome.outputs[0].path)

    def test_rotated_and_skewed_grid_is_kept_exactly(self):
        h, w = 40, 50
        code = sup.coordinate_code(h, w, "float32")
        path = self.tif("rot.tif", code, ROTATED_GT)
        desc = describe_gdal_source(path)
        outcome, manifest = self.run_identity(desc, sup.tiling(24, 8))
        out, mask, info = read_tif(outcome.outputs[0].path)
        np.testing.assert_array_equal(out, code)
        self.assertEqual(info["gt"], ROTATED_GT)
        tile = manifest.tile("r1_c2")  # dest window (16, 8, 8, 8)
        self.assertEqual(tile.geometry[0], pixel_to_map(ROTATED_GT, 16, 8))
        self.assertEqual(tile.geometry[2], pixel_to_map(ROTATED_GT, 24, 16))

    def test_band_order_dtypes_and_border_padding(self):
        h, w = 21, 30
        base = sup.coordinate_code(h, w, "float64")
        for dtype in ("uint8", "uint16", "int16", "float32", "float64"):
            arr = np.stack([(base % 200).astype(dtype), (base % 7).astype(dtype), (base % 11).astype(dtype)], axis=-1)
            path = self.tif(f"b_{dtype}.tif", arr, (0.0, 1.0, 0.0, 0.0, 0.0, -1.0))
            desc = describe_gdal_source(path, bands=(3, 1))
            self.assertEqual(desc.dtype, dtype)
            manifest = TileManifest.build(job_id="j", session_id="s", crs="", geotransform=desc.geotransform,
                                          width=w, height=h, tiling=sup.tiling(16, 8))
            adapter = GdalRasterAdapter(desc)
            for tile in manifest.tiles:
                chip, valid = adapter.read_chip(tile, manifest.tiling)
                self.assertEqual((chip.shape, chip.dtype.name), ((16, 16, 2), dtype))
                rw, (oc, orow) = tile.read_window, tile.read_offset
                inside = arr[rw.row_off:rw.row_off + rw.height, rw.col_off:rw.col_off + rw.width]
                np.testing.assert_array_equal(chip[orow:orow + rw.height, oc:oc + rw.width, 0], inside[:, :, 2])
                np.testing.assert_array_equal(chip[orow:orow + rw.height, oc:oc + rw.width, 1], inside[:, :, 0])
                self.assertEqual(int(valid.sum()), rw.width * rw.height)
                pad = np.ones((16, 16), bool)
                pad[orow:orow + rw.height, oc:oc + rw.width] = False
                self.assertTrue((chip[pad] == 0).all())
            adapter.close()

    def test_nodata_including_nan_is_invalid_and_pads_with_nodata(self):
        arr = sup.coordinate_code(20, 20, "float32")
        arr[2, 3] = np.nan
        path = self.tif("nan.tif", arr, (0.0, 1.0, 0.0, 0.0, 0.0, -1.0), nodata=float("nan"))
        desc = describe_gdal_source(path)
        self.assertTrue(math.isnan(desc.nodata))
        manifest = TileManifest.build(job_id="j", session_id="s", crs="", geotransform=desc.geotransform,
                                      width=20, height=20, tiling=sup.tiling(16))
        chip, valid = GdalRasterAdapter(desc).read_chip(manifest.tile("r0_c0"), manifest.tiling)
        self.assertFalse(valid[2, 3])
        self.assertEqual(int((~valid).sum()), 1)
        chip, valid = GdalRasterAdapter(desc).read_chip(manifest.tile("r1_c1"), manifest.tiling)
        self.assertTrue((chip[5:, 5:] == 0).all())             # NaN nodata: padding gets the finite fill 0
        self.assertFalse(valid[4:, :].any() or valid[:, 4:].any())

        ints = (sup.coordinate_code(20, 20, "uint16") % 50).astype("uint16")
        ipath = self.tif("nd.tif", ints, (0.0, 1.0, 0.0, 0.0, 0.0, -1.0), nodata=0)
        idesc = describe_gdal_source(ipath)
        outcome, _ = self.run_identity(idesc, sup.tiling(8))
        out, mask, _ = read_tif(outcome.outputs[0].path)
        np.testing.assert_array_equal(mask, ints != 0)     # output mask = tile ok and input valid

    def test_scale_offset_only_when_asked_and_lossy_casts_are_refused(self):
        arr = (sup.coordinate_code(10, 10, "uint16") % 100).astype("uint16")
        path = self.tif("so.tif", arr, (0.0, 1.0, 0.0, 0.0, 0.0, -1.0), scale=0.5, offset=10.0)
        m = TileManifest.build(job_id="j", session_id="s", crs="", geotransform=(0.0, 1.0, 0.0, 0.0, 0.0, -1.0),
                               width=10, height=10, tiling=sup.tiling(10))
        raw_chip, _ = GdalRasterAdapter(describe_gdal_source(path)).read_chip(m.tiles[0], m.tiling)
        np.testing.assert_array_equal(raw_chip[:, :, 0], arr)
        scaled, _ = GdalRasterAdapter(describe_gdal_source(path, apply_scale_offset=True)).read_chip(m.tiles[0], m.tiling)
        np.testing.assert_allclose(scaled[:, :, 0], arr * 0.5 + 10.0)
        with self.assertRaises(RasterSourceError):
            GdalRasterAdapter(describe_gdal_source(path, dtype="uint8"))
        widened, _ = GdalRasterAdapter(describe_gdal_source(path, dtype="float32")).read_chip(m.tiles[0], m.tiling)
        self.assertEqual(widened.dtype, np.float32)

    def test_native_sub_window_reads_the_right_source_pixels(self):
        h, w = 60, 80
        code = sup.coordinate_code(h, w, "float32")
        path = self.tif("win.tif", code, ROTATED_GT)
        desc = describe_gdal_source(path, window=(13, 7, 30, 20))
        self.assertEqual((desc.geotransform[0], desc.geotransform[3]), pixel_to_map(ROTATED_GT, 13, 7))
        outcome, _ = self.run_identity(desc, sup.tiling(8))
        out, mask, info = read_tif(outcome.outputs[0].path)
        np.testing.assert_array_equal(out, code[7:27, 13:43])
        self.assertEqual(info["gt"], desc.geotransform)
        # windows outside the source, or off the pixel grid, are refused
        with self.assertRaises(RasterSourceError):
            GdalRasterAdapter(describe_gdal_source(path, window=(70, 0, 20, 10)))
        shifted = desc.__class__(**{**desc.__dict__, "geotransform": (desc.geotransform[0] + 7.0,) + desc.geotransform[1:]})
        with self.assertRaises(RasterSourceError):
            GdalRasterAdapter(shifted)

    def test_gdal_provider_uri_open_options(self):
        path = self.tif("opt.tif", sup.coordinate_code(8, 8, "float32"), (0.0, 1.0, 0.0, 0.0, 0.0, -1.0))
        self.assertEqual(split_gdal_uri(f"{path}|option:NUM_THREADS=1"), (path, ["NUM_THREADS=1"]))
        desc = describe_gdal_source(f"{path}|option:NUM_THREADS=1")
        GdalRasterAdapter(desc).close()
        with self.assertRaises(RasterSourceError):
            split_gdal_uri(f"{path}|layername=foo")

    def test_writers_finalize_and_abort_cleanly(self):
        # The GeoTIFF is written at its final path (decision 51); the GeoPackage and the
        # embeddings directory are renamed into place by finalize.
        out = os.path.join(self.tmp, "w", "pred.tif")
        writer = GdalRasterWriter(out, width=8, height=8, geotransform=(0, 1, 0, 0, 0, -1), crs=wkt(), dtype="uint16")
        m = TileManifest.build(job_id="j", session_id="s", crs="", geotransform=(0.0, 1.0, 0.0, 0.0, 0.0, -1.0),
                               width=8, height=8, tiling=sup.tiling(4))
        writer.write(m.tile("r0_c0"), np.full((4, 4), 7, np.uint16), np.ones((4, 4), bool))
        self.assertTrue(os.path.exists(out) and not os.path.exists(partial_path(out)))
        self.assertEqual(writer.finalize(), out)
        data, mask, _ = read_tif(out)
        self.assertTrue((data[:4, :4] == 7).all() and mask[:4, :4].all())
        self.assertFalse(mask[4:, :].any() or mask[:, 4:].any())   # never-written tiles are invalid
        aborted = GdalRasterWriter(os.path.join(self.tmp, "w", "gone.tif"), width=4, height=4,
                                   geotransform=(0, 1, 0, 0, 0, -1), crs="", dtype="float32")
        aborted.abort()
        self.assertEqual(sorted(os.listdir(os.path.join(self.tmp, "w"))), ["pred.tif"])

        vec = OgrPolygonWriter(os.path.join(self.tmp, "v", "det.gpkg"), crs=wkt())
        vec.add("r0_c0", [([(0, 0), (1, 0), (1, -1), (0, -1), (0, 0)], 3, 0)])
        self.assertEqual(os.listdir(os.path.join(self.tmp, "v")), [os.path.basename(partial_path(vec.path))])
        path = vec.finalize()
        from osgeo import ogr

        ds = ogr.Open(path)
        self.assertEqual(ds.GetLayerByName("detections").GetFeatureCount(), 1)
        ds = None
        emb = EmbeddingWriter(os.path.join(self.tmp, "e", "emb"), manifest={"job_id": "j"})
        emb.add(m.tile("r0_c1"), np.ones((1, 4), np.float32))
        self.assertEqual(os.listdir(os.path.join(self.tmp, "e")), [os.path.basename(partial_path(emb.path))])
        path = emb.finalize()
        self.assertEqual(sorted(os.listdir(path)), ["manifest.json", "r0_c1.npy"])

    def test_output_set_writes_geotiffs_on_the_input_grid(self):
        desc = sup.descriptor(20, 10, gt=ROTATED_GT, crs=wkt())
        req = sup.request(desc, sup.tiling(10), output_dir=os.path.join(self.tmp, "os"))
        manifest = sup.build_manifest(req, session_id="s")
        outputs = OutputSet(req, manifest)
        from nxmndr_qgis.core.decode import DecodedTile

        for tile in manifest.tiles:
            outputs.write(tile, DecodedTile("labels", array=np.full((10, 10), 3, np.uint16)), np.ones((10, 10), bool))
        refs = outputs.finalize()
        data, mask, info = read_tif(refs[0].path)
        self.assertTrue((data == 3).all() and mask.all())
        self.assertEqual(info["gt"], ROTATED_GT)
        self.assertEqual(info["metadata"]["NXMNDR_LABEL_VALUES"], "3")


@unittest.skipUnless(sup.HAVE_GDAL and sup.HAVE_NUMPY, "needs osgeo and numpy (run under QGIS's Python)")
class ProgressiveGeoTiffTest(unittest.TestCase):
    """The GeoTIFF lifecycle that lets a layer show a running job (CONTRACTS.md decision 51)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nxmndr-progressive-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.m = TileManifest.build(job_id="j", session_id="s", crs="", geotransform=(0.0, 1.0, 0.0, 32.0, 0.0, -1.0),
                                    width=48, height=32, tiling=sup.tiling(16))

    def writer(self, name="p.tif", **kwargs):
        return GdalRasterWriter(os.path.join(self.tmp, name), width=48, height=32, geotransform=self.m.geotransform,
                                crs=wkt(), dtype="uint16", metadata={"nxmndr_job_id": "j"}, **kwargs)

    def test_written_at_the_final_path_and_partial_until_finalize(self):
        writer = self.writer()
        self.assertEqual(sorted(os.listdir(self.tmp)), ["p.tif", "p.tif.msk"])   # the mask is a sidecar while the job runs
        writer.write(self.m.tile("r0_c0"), np.full((16, 16), 3, np.uint16), np.ones((16, 16), bool))
        metadata = read_tif(writer.path)[2]["metadata"]
        self.assertEqual((metadata.get("NXMNDR_PARTIAL"), metadata.get("nxmndr_job_id")), ("1", "j"))
        writer.set_metadata_item("NXMNDR_LABEL_VALUES", "3")
        with open(writer.path + ".aux.xml", "w") as fh:   # statistics a reader of the partial file saved
            fh.write('<PAMDataset><PAMRasterBand band="1"><Metadata>'
                     '<MDI key="STATISTICS_MAXIMUM">3</MDI></Metadata></PAMRasterBand></PAMDataset>')
        self.assertEqual(writer.finalize(), os.path.join(self.tmp, "p.tif"))
        self.assertEqual(os.listdir(self.tmp), ["p.tif"])
        metadata = read_tif(writer.path)[2]["metadata"]
        self.assertNotIn("NXMNDR_PARTIAL", metadata)
        ds = gdal.Open(writer.path)
        self.assertNotIn("STATISTICS_MAXIMUM", ds.GetRasterBand(1).GetMetadata())   # not copied into the file
        ds = None
        self.assertEqual((metadata.get("NXMNDR_LABEL_VALUES"), metadata.get("nxmndr_job_id")), ("3", "j"))

    def test_another_handle_sees_each_tile_and_its_mask_as_soon_as_it_is_written(self):
        writer = self.writer(block_size=aligned_block_size(self.m.tiling))
        expected = np.zeros((32, 48), np.uint16)
        for n, tile in enumerate(self.m.tiles, start=1):
            dw = tile.dest_window
            writer.write(tile, np.full((16, 16), n, np.uint16), np.ones((16, 16), bool))
            expected[dw.row_off:dw.row_off + 16, dw.col_off:dw.col_off + 16] = n
            data, mask, info = read_tif(writer.path)   # a fresh read-only handle while the writer is open
            np.testing.assert_array_equal(data, expected, err_msg=tile.tile_id)
            np.testing.assert_array_equal(mask, expected > 0, err_msg=tile.tile_id)
            self.assertEqual(info["mask_flags"], gdal.GMF_PER_DATASET)
            self.assertTrue(os.path.exists(writer.path + ".msk"))   # read from the sidecar
        writer.invalidate(self.m.tile("r0_c1"))   # a rewritten window is seen too (decision 40)
        expected[:16, 16:32] = 0
        data, mask, _ = read_tif(writer.path)
        np.testing.assert_array_equal(data, expected)
        np.testing.assert_array_equal(mask, expected > 0)
        writer.finalize()
        # the delivered file: one GeoTIFF, the mask internal, the same pixels and mask, LZW, tiled
        # with the aligned block, no nodata value, not partial
        self.assertEqual(os.listdir(self.tmp), ["p.tif"])
        data, mask, info = read_tif(writer.path)
        np.testing.assert_array_equal(data, expected)
        np.testing.assert_array_equal(mask, expected > 0)
        self.assertEqual(info["mask_flags"], gdal.GMF_PER_DATASET)
        self.assertNotIn("NXMNDR_PARTIAL", info["metadata"])
        self.assertEqual((info["gt"], info["wkt"]), (self.m.geotransform, wkt()))
        ds = gdal.Open(writer.path)
        band = ds.GetRasterBand(1)
        self.assertEqual(ds.GetFileList(), [writer.path])
        self.assertEqual(ds.GetMetadataItem("COMPRESSION", "IMAGE_STRUCTURE"), "LZW")
        self.assertEqual((band.GetBlockSize(), band.GetMaskBand().GetBlockSize()), ([16, 16], [16, 16]))
        self.assertIsNone(band.GetNoDataValue())
        ds = None

    def test_blocks_are_the_written_window_when_it_is_a_multiple_of_16_up_to_2048(self):
        def tiling(x, y):
            return TilingSpec(chip_width=x, chip_height=y, window_width=x, window_height=y, stride_x=x, stride_y=y)

        self.assertEqual(aligned_block_size(tiling(16, 16)), (16, 16))
        self.assertEqual(aligned_block_size(tiling(64, 48)), (64, 48))
        self.assertEqual(aligned_block_size(tiling(2048, 2048)), (2048, 2048))
        for x, y in ((40, 64), (64, 40), (2064, 64), (64, 4096)):
            self.assertIsNone(aligned_block_size(tiling(x, y)), (x, y))
        # through OutputSet: the job's stride, or GDAL's default 256 x 256
        from nxmndr_qgis.core.decode import DecodedTile

        for stride, block in ((16, [16, 16]), (24, [256, 256])):
            desc = sup.descriptor(48, 32, crs=wkt())
            req = sup.request(desc, sup.tiling(stride), output_dir=os.path.join(self.tmp, f"s{stride}"))
            manifest = sup.build_manifest(req, session_id="s")
            outputs = OutputSet(req, manifest)
            tile = manifest.tiles[0]
            dw = tile.dest_window
            outputs.write(tile, DecodedTile("labels", array=np.ones((stride, stride), np.uint16)), np.ones((dw.height, dw.width), bool))
            (ref,) = outputs.finalize()
            ds = gdal.Open(ref.path)
            self.assertEqual(ds.GetRasterBand(1).GetBlockSize(), block, stride)
            self.assertEqual(ds.GetRasterBand(1).GetMaskBand().GetBlockSize(), block, stride)
            ds = None

    def test_abort_removes_the_file_at_the_final_path(self):
        writer = self.writer()
        writer.write(self.m.tile("r0_c0"), np.full((16, 16), 3, np.uint16), np.ones((16, 16), bool))
        with open(writer.path + ".aux.xml", "w") as fh:   # statistics a reader of the partial file saved
            fh.write("<PAMDataset/>")
        with open(partial_path(writer.path), "w") as fh:   # the copy a finalize that failed left
            fh.write("partial")
        self.assertEqual(sorted(os.listdir(self.tmp)), [".p.partial.tif", "p.tif", "p.tif.aux.xml", "p.tif.msk"])
        writer.abort()
        self.assertEqual(os.listdir(self.tmp), [])


@unittest.skipUnless(sup.HAVE_GDAL and sup.HAVE_NUMPY, "needs osgeo and numpy (run under QGIS's Python)")
class TransactionalOutputTest(unittest.TestCase):
    """A tile is ok only when every output took it (rebuild-wave5 review W1; CONTRACTS.md decision 40),
    with the real GeoTIFF, GeoPackage and embedding writers."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nxmndr-w1-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.m = TileManifest.build(job_id="j", session_id="s", crs="", geotransform=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0),
                                    width=4, height=2, tiling=sup.tiling(2))

    def test_each_writer_puts_an_invalidated_tile_back_to_never_written(self):
        from osgeo import ogr

        raster = GdalRasterWriter(os.path.join(self.tmp, "p.tif"), width=4, height=2,
                                  geotransform=self.m.geotransform, crs=wkt(), dtype="uint16")
        for tile in self.m.tiles:
            raster.write(tile, np.full((2, 2), 5, np.uint16), np.ones((2, 2), bool))
        raster.invalidate(self.m.tile("r0_c0"))
        data, mask, _ = read_tif(raster.finalize())
        self.assertFalse(data[:, :2].any() or mask[:, :2].any())
        self.assertTrue((data[:, 2:] == 5).all() and mask[:, 2:].all())

        ring = [(0, 0), (1, 0), (1, -1), (0, -1), (0, 0)]
        vec = OgrPolygonWriter(os.path.join(self.tmp, "d.gpkg"), crs=wkt())
        vec.add("r0_c0", [(ring, 1, 0)])
        vec.add("r0_c1", [(ring, 2, 0), (ring, 3, 0)])

        def half_written():  # one detection, then the tile's add fails: the transaction rolls back
            yield ring, 4, 0
            raise OSError("injected detection failure")

        with self.assertRaises(OSError):
            vec.add("r1_c9", half_written())
        vec.invalidate(self.m.tile("r0_c0"))
        self.assertEqual(vec.count, 2)
        ds = ogr.Open(vec.finalize())
        layer = ds.GetLayerByName("detections")
        self.assertEqual(sorted(f.GetField("tile_id") for f in layer), ["r0_c1", "r0_c1"])
        ds = None

        emb = EmbeddingWriter(os.path.join(self.tmp, "e"), manifest={"job_id": "j"})
        for tile in self.m.tiles:
            emb.add(tile, np.ones((1, 4), np.float32))
        emb.invalidate(self.m.tile("r0_c0"))
        path = emb.finalize()
        self.assertEqual(sorted(os.listdir(path)), ["manifest.json", "r0_c1.npy"])
        with open(os.path.join(path, "manifest.json")) as fh:
            self.assertEqual(sorted(json.load(fh)["tiles"]), ["r0_c1"])

    def test_the_review_scenario_leaves_the_failed_tile_invalid_in_both_finalized_geotiffs(self):
        # Two 2x2 tiles, mask and confidence; the confidence GeoTIFF writer fails on the first tile
        # after the prediction GeoTIFF took it (the write lands, then raises).
        desc = sup.descriptor(4, 2, gt=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), crs=wkt())
        req = sup.request(desc, sup.tiling(2), output_dir=os.path.join(self.tmp, "out"))
        manifest = sup.build_manifest(req, session_id="sess")
        outputs = OutputSet(req, manifest, raster_writer=sup.faulty(GdalRasterWriter, fail_write={"confidence": ["r0_c0"]}))
        log = sup.EventLog()
        outcome = run_tiled_job(req, manifest, adapter=sup.MemoryAdapter(desc, np.zeros((2, 4), np.float32)),
                                transport=sup.FakeTransport(sup.bundle_server()), emit=log, outputs=outputs)
        self.assertEqual((outcome.kind, outcome.message), ("result", "1 of 2 tiles succeeded; 1 failed; 0 skipped"))
        codes = {e.tile_id: e.error_code for e in log.events if e.kind == "tile_state" and e.tile_state == "error"}
        self.assertEqual(codes, {"r0_c0": "write_failed"})
        paths = {ref.role: ref.path for ref in outcome.outputs}
        self.assertEqual(sorted(paths), ["confidence", "prediction"])
        for role, kept in (("prediction", 2), ("confidence", 0.75)):
            data, mask, _ = read_tif(paths[role])
            self.assertFalse(mask[:, :2].any(), role)   # the failed tile
            self.assertFalse(data[:, :2].any(), role)
            self.assertTrue(mask[:, 2:].all(), role)    # the tile that succeeded
            np.testing.assert_allclose(data[:, 2:], kept)
        self.assertEqual(sorted(os.listdir(os.path.join(self.tmp, "out"))),
                         sorted(os.path.basename(p) for p in paths.values()))   # no partial file left


@unittest.skipUnless(sup.HAVE_GDAL and sup.HAVE_NUMPY and sup.HAVE_RASTERIO, "needs osgeo, numpy and rasterio")
class RasterioComparisonTest(unittest.TestCase):
    """The GDAL adapter against the pre-rebuild reader's library, chip by chip (plan: raster IO decision)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nxmndr-rio-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def compare(self, path, *, bands=None, window=None, tiling=None, dtype=None):
        desc = describe_gdal_source(path, bands=bands, window=window, dtype=dtype)
        tiling = tiling or sup.tiling(16, 8)
        manifest = TileManifest.build(job_id="j", session_id="s", crs="", geotransform=desc.geotransform,
                                      width=desc.width, height=desc.height, tiling=tiling)
        g, r = GdalRasterAdapter(desc), RasterioRasterAdapter(desc)
        for tile in manifest.tiles:
            gc, gv = g.read_chip(tile, tiling)
            rc, rv = r.read_chip(tile, tiling)
            np.testing.assert_array_equal(gc, rc, err_msg=f"{os.path.basename(path)} {tile.tile_id}")
            np.testing.assert_array_equal(gv, rv, err_msg=f"{os.path.basename(path)} {tile.tile_id} mask")
            self.assertEqual(gc.dtype, rc.dtype)
        g.close()
        r.close()
        return len(manifest.tiles)

    def test_identical_chips_and_masks(self):
        base = sup.coordinate_code(37, 53, "float64")
        cases = [
            ("u8.tif", np.stack([(base % 251).astype("uint8")] * 3, axis=-1), {}, {"bands": (3, 1, 2)}),
            ("u16nd.tif", (base % 60000).astype("uint16"), {"nodata": 0}, {}),
            ("i16.tif", (base % 3000 - 1500).astype("int16"), {"nodata": -1500}, {}),
            ("f32nan.tif", np.where(base % 17 == 0, np.nan, base).astype("float32"), {"nodata": float("nan")}, {}),
            ("f64.tif", base, {}, {"window": (5, 3, 40, 30)}),
            ("rot.tif", base.astype("float32"), {}, {"window": (2, 2, 30, 30)}),
        ]
        tiles = 0
        for name, arr, write_kw, cmp_kw in cases:
            gt = ROTATED_GT if name == "rot.tif" else (100.0, 0.5, 0.0, 200.0, 0.0, -0.5)
            path = write_tif(os.path.join(self.tmp, name), arr, gt, **write_kw)
            tiles += self.compare(path, **cmp_kw)
            tiles += self.compare(path, tiling=sup.tiling(224, 32), **cmp_kw)
        self.assertGreater(tiles, 50)


@unittest.skipUnless(sup.HAVE_GDAL and sup.HAVE_NUMPY, "needs osgeo and numpy")
class BoundedMemoryTest(unittest.TestCase):
    """Plan item 10: host memory stays near window x chip bytes while a large raster streams."""

    SIZE = 8192          # 8192 x 8192 uint16 = 128 MiB of input, 128 MiB of output
    CHIP = 512           # 256 tiles of 512 KiB
    WINDOW = 4

    GDAL_CACHE = 32 * 2**20  # GDAL's own block cache is process-wide; capped here so RSS shows the pipeline

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nxmndr-mem-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        previous = gdal.GetCacheMax()
        gdal.SetCacheMax(self.GDAL_CACHE)
        self.addCleanup(gdal.SetCacheMax, previous)

    def test_large_raster_streams_with_bounded_numpy_memory(self):
        path = os.path.join(self.tmp, "large.tif")
        ds = gdal.GetDriverByName("GTiff").Create(path, self.SIZE, self.SIZE, 1, gdal.GDT_UInt16,
                                                  options=["TILED=YES", "COMPRESS=LZW"])
        ds.SetGeoTransform((0.0, 1.0, 0.0, 0.0, 0.0, -1.0))
        band = ds.GetRasterBand(1)
        rows = np.arange(256, dtype=np.uint16)[:, None]
        block = np.ascontiguousarray((rows * 7 + np.arange(self.SIZE, dtype=np.uint16)[None, :]) % 65000)
        for r in range(0, self.SIZE, 256):
            band.WriteRaster(0, r, self.SIZE, 256, block.tobytes())
        ds = None
        desc = describe_gdal_source(path)
        req = sup.request(desc, sup.tiling(self.CHIP), output_dir=os.path.join(self.tmp, "out"))
        manifest = sup.build_manifest(req, session_id="s")

        def server(chip, tile_id, options):  # an integer identity model (uint16 class map)
            out = np.ascontiguousarray(chip[:, :, 0])
            return {"output": out.tobytes(), "shape": out.shape, "dtype": "uint16",
                    "metadata": {"result_type": "segmentation_mask", "payload_format": "raw"}}

        transport = sup.FakeTransport(server, max_inflight=16)
        rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        tracemalloc.start()
        try:
            outcome = run_tiled_job(req, manifest, adapter=GdalRasterAdapter(desc), transport=transport,
                                    emit=sup.EventLog(), max_inflight=self.WINDOW)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_growth = (rss_after - rss_before) * (1 if sys.platform == "darwin" else 1024)  # bytes
        self.assertEqual(outcome.kind, "result", outcome.message)
        self.assertLessEqual(transport.peak_outstanding, self.WINDOW)
        chip_bytes = self.CHIP * self.CHIP * 2
        raster_bytes = self.SIZE * self.SIZE * 2
        # A few copies per outstanding chip (read buffer, chip, response bytes, decode);
        # an unbounded pipeline would hold the whole raster (128 MiB) or more.
        bound = 8 * (self.WINDOW + 2) * chip_bytes
        sys.stderr.write(
            f"\n[bounded memory] tiles={len(manifest.tiles)} numpy peak={peak / 2**20:.1f} MiB "
            f"bound={bound / 2**20:.1f} MiB raster={raster_bytes / 2**20:.0f} MiB "
            f"ru_maxrss growth={rss_growth / 2**20:.1f} MiB (GDAL cache capped at {self.GDAL_CACHE / 2**20:.0f} MiB)\n"
        )
        self.assertLess(peak, bound)
        self.assertLess(peak, raster_bytes / 4)
        # whole-process high-water mark, including GDAL's capped cache: far below one raster
        self.assertLess(rss_growth, raster_bytes / 2)
        data, mask, _ = read_tif(outcome.outputs[0].path)
        self.assertTrue(mask.all())
        np.testing.assert_array_equal(data[:256], block)
        np.testing.assert_array_equal(data[-256:], block)


if __name__ == "__main__":
    unittest.main()
