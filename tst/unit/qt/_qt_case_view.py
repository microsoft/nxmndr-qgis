# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The inference view's job wiring: preview manifest, start_job, legend, overlay life cycle.

Runs in QGIS's own Python (test_qt_cases.py), with nothing stubbed: the view imports on
pristine QGIS. ``InferenceWidget.run_inference`` builds the real ``contracts.JobRequest``
(chunk 3's builder) and hands ``InferenceController.start_job`` a runner; here the runner
is ``_qt_fake_stream.FakeTileStream`` over the manifest of that request (the real
``JobRunner`` over a real server is chunk 3's QGIS.app probe). The preview grid, the
submitted manifest, the controller, the presenter, the overlay and the legend are the
production ones.
"""

import dataclasses
import functools
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from _qt_support import register_plugin_package

register_plugin_package()

from qgis.testing import start_app  # noqa: E402

APP = start_app()

from osgeo import gdal, osr  # noqa: E402
from qgis.core import Qgis, QgsPointXY, QgsProject, QgsRasterLayer, QgsTask  # noqa: E402
from qgis.gui import QgisInterface, QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication  # noqa: E402
from qgis.PyQt.QtGui import QColor  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow, QWidget  # noqa: E402

from _qt_fake_stream import FakeTileStream  # noqa: E402
from _qt_support import REPO_ROOT  # noqa: E402
from nxmndr_qgis.contracts import JobEvent  # noqa: E402
from nxmndr_qgis.inference.orchestrator import JobControl, build_manifest, fail_job, run_tiled_job  # noqa: E402
from nxmndr_qgis.runtime import LaunchSpec, WorkerSupervisor, build_worker_env, default_contracts_dir  # noqa: E402
from nxmndr_qgis.runtime.qt import QProcessTransport, QtScheduler  # noqa: E402
from nxmndr_qgis.widgets.inference_job import JobBuildError  # noqa: E402
from nxmndr_qgis.widgets.inference_widget import WORKER_STARTING_STATUS, InferenceWidget  # noqa: E402
from nxmndr_qgis.widgets.inference_worker import JobRunner  # noqa: E402

gdal.UseExceptions()

SCRIPT = [
    ("submit", "r0_c0"),
    ("submit", "r0_c1"),
    ("gate", "go"),
    ("respond", "r0_c0", "ok"),
    ("respond", "r0_c1", "error"),
    ("submit", "r1_c0"),
    ("respond", "r1_c0", "ok"),
    ("submit", "r1_c1"),
    ("respond", "r1_c1", "ok"),
    ("end",),
]


class _OrchestratedRun:
    """Runner for ``InferenceController.start_job``: the real orchestrator, OutputSet and GeoTIFF writers
    over the pipeline tests' scripted transport, one tile at a time, held before the tiles named in ``holds``
    until the test opens that hold (decision 51: the result layer must show while the job runs)."""

    def __init__(self, request, holds):
        sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
        import _pipeline_support as sup

        self.request = request
        self.manifest = build_manifest(request, session_id="s-run")
        self.control = JobControl()
        self.holds = {tile_id: threading.Event() for tile_id in holds}
        self.transport = sup.FakeTransport(self._labels, max_inflight=1, before_response=self._hold)
        self.thread = None
        self.outcome = None

    @staticmethod
    def _labels(chip, tile_id, options):
        import numpy as np

        out = np.full(chip.shape[:2], {"r0_c0": 1, "r0_c1": 2, "r1_c0": 3, "r1_c1": 4}[tile_id], np.uint16)
        out[:8, :8] = 0  # background
        return {"output": out.tobytes(), "shape": out.shape, "dtype": "uint16",
                "metadata": {"result_type": "segmentation_mask", "payload_format": "raw"}}

    def _hold(self, tile_id):
        gate = self.holds.get(tile_id)
        while gate is not None and not gate.wait(0.01):
            if self.control.cancelled:
                return

    def start(self, emit):
        from nxmndr_qgis.core.adapters import open_adapter

        def run():
            self.outcome = run_tiled_job(self.request, self.manifest, adapter=open_adapter(self.request.input),
                                         transport=self.transport, emit=emit, control=self.control, max_inflight=1)

        self.thread = threading.Thread(target=run, name="orchestrated-run", daemon=True)
        self.thread.start()

    def cancel(self):
        self.control.cancel()

    def stop(self):
        self.control.cancel()
        if self.thread is not None:
            self.thread.join(10.0)


def _stub_worker_spec(start_delay_s):
    """Launch spec of chunk 2's stub worker (a loopback socket for the gRPC service) that takes
    ``start_delay_s`` to report ready, with the production scrubbed environment."""

    boot = os.path.join(REPO_ROOT, "tst", "unit", "runtime", "_runtime_worker_boot.py")
    env = build_worker_env(dict(os.environ, NXMNDR_TEST_STUB_DELAY=str(start_delay_s))).env
    args = ("-E", "-s", "-B", "-u", boot, "--worker-src", os.path.join(REPO_ROOT, "worker"), "--stub", "--",
            "--contracts-dir", default_contracts_dir())
    return LaunchSpec(program=os.environ["C6_STUB_PYTHON"], args=args, env=env, cwd=tempfile.mkdtemp())


class _HeldTask(QgsTask):
    """Stands in for the tiled task once the worker is ready: holds until released, then ends the job."""

    def __init__(self, manifest, emit, control, release):
        super().__init__("nxmndr held view test task", QgsTask.Flag.CanCancel)
        self._manifest, self._emit, self._control, self._release = manifest, emit, control, release

    def run(self):
        self._release.wait(60)
        self._control.outcome = fail_job(self._manifest, "test task released", error_code="internal",
                                         emit=self._emit)
        return False


class _RegistrySettings:
    """The two ``PluginSettings`` methods ``ModelRegistry`` uses, stored as JSON text like the real ones."""

    def __init__(self):
        self.text = ""

    def model_registry(self):
        return json.loads(self.text) if self.text else {}

    def set_model_registry(self, registry):
        self.text = json.dumps(registry) if registry else ""


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


class ViewWiringTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.mkdtemp(prefix="c6-view-")
        path = os.path.join(tmp, "input.tif")
        ds = gdal.GetDriverByName("GTiff").Create(path, 256, 256, 3, gdal.GDT_Byte)
        ds.SetGeoTransform((0.0, 1.0, 0.0, 256.0, 0.0, -1.0))
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)
        ds.SetProjection(srs.ExportToWkt())
        ds = None
        self.layer = QgsRasterLayer(path, "input")
        self.assertTrue(self.layer.isValid())
        QgsProject.instance().addMapLayer(self.layer)
        self.addCleanup(QgsProject.instance().removeMapLayer, self.layer.id())

        self.window = QMainWindow()
        self.canvas = QgsMapCanvas(self.window)
        self.canvas.resize(300, 300)
        self.canvas.setDestinationCrs(self.layer.crs())
        self.canvas.setLayers([self.layer])
        self.canvas.setExtent(self.layer.extent())
        self.iface = mock.Mock(spec=QgisInterface)
        self.iface.mainWindow.return_value = self.window
        self.iface.mapCanvas.return_value = self.canvas
        self.iface.activeLayer.return_value = self.layer
        self.iface.addToolBar.side_effect = self.window.addToolBar

        self.requests = []
        self.streams = []
        self.widget = InferenceWidget({"name": "model", "path": "/tmp/model.onnx", "source": "local"}, iface=self.iface)
        self.widget._create_job_runner = self._fake_runner
        self.addCleanup(self.widget.cleanup)
        self.widget.show()
        QCoreApplication.processEvents()
        self.widget.capture_mode_combo.setCurrentIndex(self.widget.capture_mode_combo.findData("layer_full"))
        self.widget.chip_spin.setValue(128)
        self.widget.stride_spin.setValue(128)
        # As a user does: open "Additional settings", then "Tiling options" (a collapsed,
        # hidden group box emits no collapsedStateChanged).
        self.widget.additional_group.setCollapsed(False)
        self.widget.tiling_group.setCollapsed(False)
        QCoreApplication.processEvents()

    def _fake_runner(self, request):
        stream = FakeTileStream(build_manifest(request, session_id="s-test"), SCRIPT, JobEvent)
        self.requests.append(request)
        self.streams.append(stream)
        self.addCleanup(stream.cancel)
        return stream

    @property
    def overlay(self):
        return self.widget._tiling_overlay

    def test_preview_is_the_submitted_manifest_and_the_run_colors_it(self):
        preview = self.widget.preview_manifest(self.layer, "layer_full")
        self.assertEqual(self.overlay.preview_tile_ids, [t.tile_id for t in preview.tiles])
        self.assertEqual(self.overlay.preview_tile_ids, ["r0_c0", "r0_c1", "r1_c0", "r1_c1"])
        self.assertFalse(self.widget.tile_legend.isVisible())

        self.widget.run_inference()
        (request,) = self.requests
        self.assertEqual((request.operation, request.input.mode, request.provider.compute_kind),
                         ("tiled_inference", "native", "local"))
        presenter = self.widget._tile_presenter
        board = presenter.board
        self.assertIsNotNone(board)
        self.assertEqual(board.job_id, request.job_id)
        # The job's outlines are the submitted manifest's, equal to the preview's.
        self.assertEqual(board.tile_ids, tuple(t.tile_id for t in preview.tiles))
        self.assertEqual([board.geometry(t.tile_id) for t in preview.tiles], [t.geometry for t in preview.tiles])
        self.assertIs(self.overlay.job_board, board)
        self.assertTrue(self.widget._running)
        self.assertTrue(wait_until(lambda: board.state("r0_c0") == "in_flight" and self.overlay.painted_state("r0_c1") == "in_flight"))
        self.assertTrue(self.widget.tile_legend.isVisible())
        self.assertEqual(self.widget.tile_legend.counts()["in_flight"], 2)
        self.assertTrue(self.overlay.band_style("r0_c0")[2])  # tiling group expanded: visible

        # Preview settings change while running: the job display stays.
        self.widget.chip_spin.setValue(64)
        QCoreApplication.processEvents()
        self.assertIs(self.overlay.job_board, board)

        self.streams[0].open("go")
        self.assertTrue(wait_until(lambda: board.terminal == "result"))
        self.assertTrue(wait_until(lambda: self.overlay.painted_state("r1_c1") == "ok"))
        self.assertEqual(board.states(), {"r0_c0": "ok", "r0_c1": "error", "r1_c0": "ok", "r1_c1": "ok"})
        self.assertEqual(self.widget.tile_legend.counts(), {"pending": 0, "in_flight": 0, "ok": 3, "error": 1, "cancelled": 0})
        self.assertTrue(wait_until(lambda: not self.widget._running))
        self.assertEqual(self.widget.infer_button.text(), "Run Inference")

        # Hide disposes the overlay; show recreates it from the retained board.
        self.widget.hide()
        QCoreApplication.processEvents()
        self.assertIsNone(self.widget._tiling_overlay)
        self.widget.show()
        QCoreApplication.processEvents()
        self.assertIsNot(self.overlay, None)
        self.assertIs(self.overlay.job_board, board)
        self.assertEqual({t: self.overlay.painted_state(t) for t in board.tile_ids}, board.states())

        # Collapsing the tiling group leaves the job tiles visible (the toggle governs the
        # preview grid only); state is unchanged.
        self.widget.tiling_group.setCollapsed(True)
        QCoreApplication.processEvents()
        self.assertTrue(self.overlay.band_style("r0_c0")[2])
        self.assertTrue(self.overlay.tiles_visible)
        self.assertEqual(self.overlay.painted_state("r0_c0"), "ok")

        # A settings change after the run gives the display back to the preview manifest.
        self.widget.tiling_group.setCollapsed(False)
        self.widget.chip_spin.setValue(128)
        QCoreApplication.processEvents()
        self.assertIsNone(presenter.board)
        self.assertIsNone(self.overlay.job_board)
        self.assertFalse(self.widget.tile_legend.isVisible())
        self.assertEqual(self.overlay.preview_tile_ids, ["r0_c0", "r0_c1", "r1_c0", "r1_c1"])

    def _run_held(self, *holds):
        """Run Inference with the real orchestrator writing to a fresh directory; returns ``(run, out_dir)``."""

        out_dir = tempfile.mkdtemp(prefix="c6-progressive-")
        runs = []

        def runner(request):
            run = _OrchestratedRun(dataclasses.replace(request, output_dir=out_dir), holds)
            runs.append(run)
            self.addCleanup(run.stop)
            return run

        self.widget._create_job_runner = runner
        self.widget.run_inference()
        (run,) = runs
        return run, out_dir

    @staticmethod
    def _palette(layer):
        renderer = layer.renderer()
        if renderer.type() != "paletted":
            return renderer.type()
        return [(c.value, c.color.name(QColor.NameFormat.HexArgb)) for c in renderer.classes()]

    @staticmethod
    def _window(path, col, row):
        import numpy as np

        ds = gdal.Open(path)  # a fresh read-only handle
        band = ds.GetRasterBand(1)
        data = np.frombuffer(band.ReadRaster(col, row, 128, 128), np.uint16).reshape(128, 128)
        mask = np.frombuffer(band.GetMaskBand().ReadRaster(col, row, 128, 128), np.uint8).reshape(128, 128)
        partial = ds.GetMetadataItem("NXMNDR_PARTIAL")
        ds = None
        return data, mask, partial

    @staticmethod
    def _open_files():
        """``(st_dev, st_ino)`` of every file this process has open."""

        fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
        out = set()
        for name in os.listdir(fd_dir):
            try:
                st = os.fstat(int(name))
            except (OSError, ValueError):
                continue
            out.add((st.st_dev, st.st_ino))
        return out

    def test_the_result_layer_shows_the_first_tile_while_the_job_runs_and_is_kept_to_the_end(self):
        # Decision 51: the layer appears with the first written tile, fills in, and the finished job
        # styles that same layer (no second layer), named and styled as a finished job's layer was.
        from nxmndr_qgis.inference.io import style_label_layer

        project = QgsProject.instance()
        name = "input model.onnx prediction"
        run, out_dir = self._run_held("r0_c1", "r1_c0")
        board = self.widget._tile_presenter.board
        self.assertTrue(wait_until(lambda: bool(project.mapLayersByName(name))))
        (layer,) = project.mapLayersByName(name)
        self.addCleanup(lambda: project.mapLayer(layer.id()) and project.removeMapLayer(layer.id()))
        path = os.path.join(out_dir, f"model_{run.request.job_id[:8]}_prediction.tif")
        # the first tile is ok, the second is held before its response: the job is running
        # r0_c1's submission follows r0_c0's response on the job thread; on a loaded CI runner it
        # can still be pending when the first tile's layer appears, so wait for it.
        self.assertTrue(wait_until(lambda: board.state("r0_c1") == "in_flight"))
        self.assertEqual(board.state("r0_c0"), "ok")
        self.assertTrue(self.widget._running and run.thread.is_alive())
        self.assertEqual(layer.source(), path)
        running = [os.stat(p) for p in (path, path + ".msk")]   # the image and its sidecar mask
        data, mask, partial = self._window(path, 0, 0)
        self.assertEqual((int(data[0, 0]), int(data[127, 127]), partial), (0, 1, "1"))
        self.assertTrue((mask == 255).all())
        self.assertFalse(self._window(path, 128, 128)[1].any())   # a tile not written yet is invalid
        self.assertEqual([v for v, _ in self._palette(layer)], [0, 1])
        self.assertEqual(self._palette(layer)[0][1], "#00000000")  # background transparent
        self.assertEqual(layer.customProperty("nxmndr_job_id"), run.request.job_id)

        # hide and show recreate the overlay; the layer belongs to the project and stays
        self.widget.hide()
        QCoreApplication.processEvents()
        self.widget.show()
        QCoreApplication.processEvents()
        self.assertIs(project.mapLayer(layer.id()), layer)

        # the second tile: the coalesced refresh reloads the layer and adds its class to the palette
        run.holds["r0_c1"].set()
        self.assertTrue(wait_until(lambda: [v for v, _ in self._palette(layer)] == [0, 1, 2]))
        self.assertEqual(layer.dataProvider().sample(QgsPointXY(200.5, 200.5), 1), (2.0, True))
        self.assertEqual(board.state("r1_c0"), "in_flight")

        run.holds["r1_c0"].set()
        self.assertTrue(wait_until(lambda: not self.widget._running))
        self.assertEqual([lyr.id() for lyr in project.mapLayersByName(name)], [layer.id()])
        self.assertIs(project.mapLayer(layer.id()), layer)
        self.assertEqual(layer.name(), name)
        self.assertEqual(layer.source(), path)
        self.assertIsNone(self._window(path, 0, 0)[2])   # finalized: no longer partial
        # finalize replaced the file (decision 51): the layer reads the new one and nothing keeps
        # the replaced image or its removed sidecar open
        final = os.stat(path)
        self.assertFalse(os.path.exists(path + ".msk"))
        self.assertNotEqual(final.st_ino, running[0].st_ino)
        open_files = self._open_files()
        self.assertIn((final.st_dev, final.st_ino), open_files)
        self.assertFalse({(st.st_dev, st.st_ino) for st in running} & open_files)
        fresh = QgsRasterLayer(path, "fresh")
        self.assertTrue(style_label_layer(fresh, path))
        self.assertEqual(self._palette(layer), self._palette(fresh))   # the finished job's styling
        self.assertEqual([v for v, _ in self._palette(layer)], [0, 1, 2, 3, 4])
        self.assertEqual(layer.customProperty("nxmndr_job_id"), run.request.job_id)
        self.assertEqual(self.widget._provisional, {})

    def test_a_cancelled_run_removes_its_layer_and_leaves_no_file(self):
        project = QgsProject.instance()
        name = "input model.onnx prediction"
        run, out_dir = self._run_held("r0_c1")
        self.assertTrue(wait_until(lambda: bool(project.mapLayersByName(name))))
        self.assertTrue(os.listdir(out_dir))
        self.widget.cancel_inference()
        self.assertTrue(wait_until(lambda: not self.widget._running))
        run.thread.join(10.0)
        self.assertEqual(run.outcome.kind, "cancelled")
        self.assertEqual(project.mapLayersByName(name), [])
        self.assertEqual(os.listdir(out_dir), [])   # no raster, no statistics file
        self.assertEqual(self.widget._provisional, {})

    def test_a_result_that_cannot_be_attached_removes_the_layer_shown_while_it_ran(self):
        # Attaching the finished outputs can raise (a file that does not load): the job ends in error,
        # and the layer shown while it ran must leave the project, not stay there untracked.
        project = QgsProject.instance()
        name = "input model.onnx prediction"
        failure = RuntimeError("output did not load as a layer")
        with mock.patch("nxmndr_qgis.widgets.inference_widget.attach_job_outputs", side_effect=failure):
            run, _ = self._run_held("r0_c1")
            self.assertTrue(wait_until(lambda: bool(project.mapLayersByName(name))))
            layer_id = project.mapLayersByName(name)[0].id()
            self.addCleanup(lambda: project.mapLayer(layer_id) and project.removeMapLayer(layer_id))
            run.holds["r0_c1"].set()
            self.assertTrue(wait_until(lambda: not self.widget._running))
        run.thread.join(10.0)
        self.assertEqual(run.outcome.kind, "result")
        self.assertIn("output did not load as a layer", self.widget.status_label.text())
        self.assertIsNone(project.mapLayer(layer_id))
        self.assertEqual(self.widget._provisional, {})

    def test_cancel_marks_unfinished_tiles_cancelled_and_resets_the_button(self):
        self.widget.run_inference()
        board = self.widget._tile_presenter.board
        self.assertTrue(wait_until(lambda: board.state("r0_c1") == "in_flight"))
        self.widget.cancel_inference()
        self.assertTrue(wait_until(lambda: board.terminal == "cancelled"))
        self.assertEqual(set(board.states().values()), {"cancelled"})
        self.assertTrue(wait_until(lambda: self.overlay.painted_state("r1_c1") == "cancelled"))
        self.assertEqual(self.widget.tile_legend.counts()["cancelled"], 4)
        self.assertTrue(wait_until(lambda: not self.widget._running))
        self.assertTrue(self.widget.infer_button.isEnabled())

    def test_a_request_that_cannot_be_built_leaves_the_view_ready(self):
        # wave2-chunk-3 [1]: the UI used to switch to "running" before the request was built.
        error = JobBuildError("remote provider remote-0 has no endpoint")
        with mock.patch.object(self.widget, "build_job_request", side_effect=error), \
                mock.patch("nxmndr_qgis.widgets.inference_widget.QMessageBox.warning") as warning:
            self.widget.run_inference()
        warning.assert_called_once()
        self.assertEqual(self.requests, [])
        self.assertFalse(self.widget._running)
        self.assertEqual(self.widget.infer_button.text(), "Run Inference")
        self.assertIn("has no endpoint", self.widget.status_label.text())

    def test_task_change_updates_the_return_embeddings_default(self):
        # wave2-prep [4]: this path called an undefined _apply_return_embeddings_default.
        checkbox = self.widget.return_embeddings_checkbox
        self.assertIsNotNone(checkbox)
        self.widget._return_embeddings_user_set = False
        checkbox.setChecked(False)
        self.widget._update_return_embeddings_default("embedding")
        self.assertTrue(checkbox.isChecked())
        self.assertIs(self.widget.inference_settings["return_embeddings"], True)
        self.assertFalse(self.widget._return_embeddings_user_set)
        self.widget._update_return_embeddings_default("segmentation")
        self.assertFalse(checkbox.isChecked())
        self.assertIs(self.widget.inference_settings["return_embeddings"], False)

    def test_the_capture_does_not_force_hidden_tiles_visible(self):
        # wave2-chunk-6 [4]: the capture renders the map settings without canvas items.
        self.widget.tiling_group.setCollapsed(True)
        QCoreApplication.processEvents()
        self.assertFalse(self.overlay.tiles_visible)
        capture = self.widget._capture_canvas_for_remote(self.layer, "viewport_full")
        self.assertTrue(os.path.isfile(capture["path"]))
        self.assertFalse(self.overlay.tiles_visible)

    def test_each_run_writes_to_a_directory_of_its_own_timestamp(self):
        # A rendered capture and the outputs of its run share the run's timestamp directory; a later
        # run on a native raster must not be filed under the capture's timestamp.
        import datetime
        import itertools
        import types
        from pathlib import Path

        from nxmndr_qgis.widgets import inference_job

        ticks = itertools.count(1)
        clock = types.SimpleNamespace(timezone=datetime.timezone, datetime=types.SimpleNamespace(
            now=lambda tz=None: datetime.datetime(2026, 1, 1, 0, 0, next(ticks), tzinfo=tz)))
        project_dir = Path(tempfile.mkdtemp(prefix="c6-runs-"))
        requests = []

        def runner(request):
            requests.append(request)
            stream = FakeTileStream(build_manifest(request, session_id="s-runs"), [("end",)], JobEvent)
            self.addCleanup(stream.cancel)
            return stream

        self.widget._create_job_runner = runner
        with mock.patch.object(inference_job, "datetime", clock), \
                mock.patch.object(self.widget, "_get_project_directory", return_value=project_dir):
            with mock.patch.object(self.widget, "_layer_needs_rendered_input", return_value=True):
                self.widget.run_inference()
            self.assertTrue(wait_until(lambda: not self.widget._running))
            capture = Path(self.widget.inference_settings["capture_layer_source"])
            self.widget.run_inference()
            self.assertTrue(wait_until(lambda: not self.widget._running))
        rendered, native = requests
        self.assertEqual((rendered.input.mode, native.input.mode), ("rendered", "native"))
        run_dir = Path(rendered.output_dir).parents[1]   # <timestamp>/outputs/<layer>
        self.assertEqual(capture.parents[2], run_dir)     # <timestamp>/inputs/<layer>/<capture>.tif
        self.assertEqual(run_dir.name, "20260101_000001")
        self.assertEqual(Path(native.output_dir).parents[1].name, "20260101_000002")

    def _add_raster(self, name, bands, dtype=gdal.GDT_Byte, size=96):
        path = os.path.join(tempfile.mkdtemp(prefix="c6-view-layer-"), f"{name}.tif")
        ds = gdal.GetDriverByName("GTiff").Create(path, size, size, bands, dtype)
        ds.SetGeoTransform((0.0, 1.0, 0.0, float(size), 0.0, -1.0))
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)
        ds.SetProjection(srs.ExportToWkt())
        ds = None
        layer = QgsRasterLayer(path, name)
        self.assertTrue(layer.isValid())
        QgsProject.instance().addMapLayer(layer)
        self.addCleanup(QgsProject.instance().removeMapLayer, layer.id())
        return layer

    def _select(self, layer):
        self.widget._populate_layer_combo()
        self.widget.layer_combo.setCurrentIndex(self.widget.layer_combo.findData(layer.id()))
        QCoreApplication.processEvents()

    def _run_once(self):
        """Run Inference with a runner that ends at once; return the request it submitted."""

        def runner(request):
            self.requests.append(request)
            stream = FakeTileStream(build_manifest(request, session_id="s-once"), [("end",)], JobEvent)
            self.addCleanup(stream.cancel)
            return stream

        count = len(self.requests)
        self.widget._create_job_runner = runner
        self.widget.run_inference()
        self.assertTrue(wait_until(lambda: not self.widget._running))
        self.assertEqual(len(self.requests), count + 1, self.widget.status_label.text())
        return self.requests[-1]

    def _preview(self):
        """The preview the overlay draws: its tile IDs and its capture bound (the canvas CRS is the layers')."""

        geom = self.overlay._capture_band.asGeometry()  # held: vertices() iterates over it
        return self.overlay.preview_tile_ids, [(round(p.x(), 6), round(p.y(), 6)) for p in geom.vertices()]

    @staticmethod
    def _outline(request):
        """What a preview of ``request``'s grid draws: its manifest's tile IDs and its input grid's outline."""

        from nxmndr_qgis.contracts import pixel_to_map

        inp = request.input
        corners = ((0, 0), (inp.width, 0), (inp.width, inp.height), (0, inp.height), (0, 0))
        return ([t.tile_id for t in build_manifest(request, session_id="s-outline").tiles],
                [tuple(round(v, 6) for v in pixel_to_map(inp.geotransform, c, r)) for c, r in corners])

    def test_the_preview_follows_the_layer_the_bands_and_sam_not_the_last_run(self):
        # The preview is the grid the next Run reads with the view as it is now. It used to read the band
        # mapping and the capture the last Run stored: after a layer switch it vanished (a stored band the
        # new layer lacks) or outlined the last capture, and the SAM-style checkbox left it as it was.
        self.widget.chip_spin.setValue(32)
        self.widget.stride_spin.setValue(32)
        four, three = self._add_raster("four", 4), self._add_raster("three", 3)
        u16 = self._add_raster("u16", 4, gdal.GDT_UInt16)

        self._select(four)
        self.widget.band_r_combo.setCurrentIndex(self.widget.band_r_combo.findData(4))
        self.assertEqual(tuple(self._run_once().input.bands), (4, 2, 3))
        self._select(three)  # red 4 does not exist here: the selector falls back to its default
        self.assertIsNone(self.widget.band_r_combo.currentData())
        self.assertIsNotNone(self.widget.preview_manifest(three, "layer_full"))
        preview = self._preview()
        self.assertTrue(preview[0])
        self.assertEqual(preview, self._outline(self._run_once()))

        with mock.patch.object(self.widget, "_layer_needs_rendered_input", return_value=True):
            rendered = self._run_once()
        self._select(four)
        preview = self._preview()
        native = self._run_once()
        self.assertEqual((rendered.input.mode, native.input.mode), ("rendered", "native"))
        self.assertEqual(preview, self._outline(native))
        self.assertNotEqual(preview, self._outline(rendered))

        self._select(u16)
        self.assertEqual(self._preview(), self._outline(self._run_once()))  # read from the file
        self.widget.sam_style_checkbox.setChecked(True)  # a 16-bit raster: SAM-style runs on the map as drawn
        QCoreApplication.processEvents()
        preview = self._preview()
        sam = self._run_once()
        self.assertEqual(sam.input.mode, "rendered")
        self.assertEqual(preview, self._outline(sam))

        # SAM-style on an 8-bit 4-band raster: the map as drawn with every band at its default, the file
        # once a choice makes three bands to read.
        self._select(four)
        self.assertEqual(self._preview(), self._outline(self._run_once()))
        self.widget.band_r_combo.setCurrentIndex(self.widget.band_r_combo.findData(3))
        preview = self._preview()
        chosen = self._run_once()
        self.assertEqual((chosen.input.mode, tuple(chosen.input.bands)), ("native", (3, 2, 3)))
        self.assertEqual(preview, self._outline(chosen))

    def test_the_job_takes_the_selector_selection_and_the_task_from_the_view(self):
        # wave2-chunk-4 [0]: ModelSelection.from_dict(model_info[SELECTION_KEY]), not the legacy keys.
        from nxmndr_qgis.contracts import ModelSelection
        from nxmndr_qgis.model_selection import SELECTION_KEY

        embedded = ModelSelection(source_kind="local", locator="/models/other.onnx", format="onnx",
                                  task="classification", model_class="", revision="")
        self.widget.model_info[SELECTION_KEY] = embedded.to_dict()
        self.widget.run_inference()
        (request,) = self.requests
        self.assertEqual(request.model.locator, "/models/other.onnx")
        self.assertEqual(request.model.task, "segmentation")  # the view's task combo wins

    def test_the_view_offers_segmentation_only_and_a_saved_hidden_task_opens_as_it(self):
        # Object detection and embedding generation are hidden: for an Ultralytics YOLO model the
        # server refuses an embedding task and answers object detection with instance masks.
        # Entries an earlier version saved with either task open, run and are labelled as segmentation.
        from nxmndr_qgis.model_selection import SELECTION_KEY, normalize_selection

        combo = self.widget.task_combo
        self.assertEqual([(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())],
                         [("Segmentation", "segmentation")])
        for saved in ("object_detection", "embedding", "embedding_generation", "detection", "Object Detection",
                      "Embedding Generation"):
            with self.subTest(saved=saved):
                info = {"name": "model", "path": "/tmp/model.onnx", "source": "local", "task_type": saved,
                        "pipeline": saved}
                info[SELECTION_KEY] = normalize_selection(info).to_dict()
                self.assertNotEqual(info[SELECTION_KEY]["task"], "segmentation")
                reopened = InferenceWidget(info, iface=self.iface)
                self.addCleanup(reopened.cleanup)
                self.assertEqual(reopened.task_combo.currentData(), "segmentation")
                self.assertFalse(reopened.return_embeddings_checkbox.isChecked())
                self.assertEqual(reopened.model_card.meta_label.text(), "Pipeline: segmentation")
                requests = []

                def runner(request, requests=requests):
                    requests.append(request)
                    stream = FakeTileStream(build_manifest(request, session_id="s-saved"), [("end",)], JobEvent)
                    self.addCleanup(stream.cancel)
                    return stream

                reopened._create_job_runner = runner
                reopened.run_inference()
                (request,) = requests
                self.assertEqual((request.options["task_type"], request.model.task), ("segmentation", "segmentation"))
                self.assertNotIn("return_embeddings", request.options)
        # A Hugging Face model's card names the task the view runs, not a hidden pipeline tag.
        for tag in ("object-detection", "zero-shot-object-detection", "feature-extraction", "image-feature-extraction"):
            hf = self.widget._build_card_info({"source": "hf", "name": "org/detector", "repo_id": "org/detector",
                                               "pipeline": tag})
            self.assertEqual(hf["pipeline"], "segmentation", tag)

    def test_hugging_face_token_reaches_open_session_only_through_model_token(self):
        # wave2-chunk-4 [0], wave2-chunk-3 [4]
        from nxmndr_qgis.contracts import ModelSelection
        from nxmndr_qgis.model_selection import SELECTION_KEY

        settings = mock.Mock()
        settings.huggingface_token.return_value = "hf_dummy_token_for_test"
        self.widget.settings = settings
        hf = ModelSelection(source_kind="huggingface", locator="org/model", format="huggingface",
                            task="segmentation", model_class="", revision="main")
        self.widget.model_info[SELECTION_KEY] = hf.to_dict()
        self.widget.run_inference()
        (request,) = self.requests
        self.assertNotIn("hf_dummy_token_for_test", repr(request.to_dict()))
        runner = InferenceWidget._create_job_runner(self.widget, request)  # the production factory
        self.assertEqual(runner._model_token(), "hf_dummy_token_for_test")
        onnx = dataclasses.replace(request, model=ModelSelection(source_kind="local", locator="/m.onnx", format="onnx"))
        self.assertIsNone(InferenceWidget._create_job_runner(self.widget, onnx)._model_token)

    def test_a_saved_entry_reopens_with_the_tiling_it_was_run_with(self):
        # Decision 49 (audit row "Chip size, stride and band mapping stored with the saved entry"):
        # the run records the entry, the Saved tab's payload reopens the view with the same tiling.
        from nxmndr_qgis.model_registry import ModelRegistry
        from nxmndr_qgis.model_selection import prepare_model_info
        from nxmndr_qgis.provider_registry import ProviderRegistry

        registry = ModelRegistry(_RegistrySettings(), provider_registry=ProviderRegistry([]))
        self.widget.model_registry = registry
        self.widget.stride_spin.setValue(64)
        for combo, band in zip((self.widget.band_r_combo, self.widget.band_g_combo, self.widget.band_b_combo),
                               (3, 2, 1)):
            combo.setCurrentIndex(combo.findData(band))
        self.widget.run_inference()
        (request,) = self.requests
        self.assertEqual((request.tiling.chip_width, request.tiling.stride_x, request.input.bands), (128, 64, (3, 2, 1)))

        (entry,) = registry.list_models("local")
        payload = dict(entry["model"], preferred_provider_id=entry["provider_id"])  # what the Saved card emits
        reopened = InferenceWidget(prepare_model_info(payload), iface=self.iface)
        self.addCleanup(reopened.cleanup)
        self.assertEqual((reopened.chip_spin.value(), reopened.stride_spin.value()), (128, 64))
        self.assertEqual([c.currentData() for c in (reopened.band_r_combo, reopened.band_g_combo,
                                                    reopened.band_b_combo)], [3, 2, 1])

    def _run_to_result(self, outputs):
        """Run the job; its runner ends at once with a result carrying ``outputs``."""

        def runner(request):
            stream = FakeTileStream(build_manifest(request, session_id="s-test"),
                                    [("raw", {"kind": "result", "outputs": tuple(outputs)})], JobEvent)
            self.requests.append(request)
            self.addCleanup(stream.cancel)
            return stream

        self.widget._create_job_runner = runner
        self.widget.run_inference()
        self.assertTrue(wait_until(lambda: not self.widget._running))

    def test_result_layers_are_named_after_the_input_layer_the_model_and_the_role(self):
        # Decision 49 (audit rows "Result raster layer name", "Object detection result layer").
        from nxmndr_qgis.contracts import OutputRef
        from nxmndr_qgis.core.tiling import OgrPolygonWriter

        work = tempfile.mkdtemp(prefix="c6-names-")
        raster = os.path.join(work, "model_prediction.tif")
        ds = gdal.GetDriverByName("GTiff").Create(raster, 4, 4, 1, gdal.GDT_UInt16)
        ds.SetGeoTransform((0.0, 1.0, 0.0, 256.0, 0.0, -1.0))
        ds = None
        writer = OgrPolygonWriter(os.path.join(work, "model_detections.gpkg"), crs="EPSG:3857")
        writer.add("r0_c0", [([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)], 1, 0)])
        vector = writer.finalize()
        project = QgsProject.instance()
        before = set(project.mapLayers())
        self._run_to_result([OutputRef(path=raster, role="prediction"), OutputRef(path=vector, role="vector")])
        added = [project.mapLayer(i) for i in set(project.mapLayers()) - before]
        self.addCleanup(lambda: [project.removeMapLayer(lyr.id()) for lyr in added])
        self.assertEqual(sorted(lyr.name() for lyr in added),
                         ["input model.onnx detections", "input model.onnx prediction"])

    def test_the_status_line_names_the_embeddings_directory(self):
        # Decision 49 (audit row "Embedding output files"): embeddings have no layer.
        from nxmndr_qgis.contracts import OutputRef

        directory = os.path.join(tempfile.mkdtemp(prefix="c6-emb-"), "model_job0001_embeddings")
        self._run_to_result([OutputRef(path=directory, role="embedding")])
        self.assertEqual(self.widget.status_label.text(),
                         f"Inference complete for model.onnx on input. Embeddings written to {directory}")
        self._run_to_result([])  # a job without embeddings names none
        self.assertEqual(self.widget.status_label.text(), "Inference complete for model.onnx on input.")

    def test_the_status_line_says_the_local_worker_is_starting_until_it_is_ready(self):
        """A local job whose worker is not running: while the plugin's supervisor starts the stub worker
        (held 1 s before it reports ready), the status line says the worker is starting and the bar is
        busy; once the job's task is queued on the ready worker, the job's status and 0-100 progress
        return. Before, the line read "Running inference ..." at 0 % from the start."""

        release = threading.Event()
        self.addCleanup(release.set)
        endpoints = []

        def held_task(request, manifest, *, endpoint, emit, control, max_inflight, model_token):
            endpoints.append(endpoint)
            return _HeldTask(manifest, emit, control, release)

        sup = WorkerSupervisor(lambda: _stub_worker_spec(1.0), QProcessTransport, QtScheduler())
        self.addCleanup(sup.stop)
        self.widget.worker_supervisor = sup
        del self.widget._create_job_runner  # the view's own runner factory, not setUp's fake stream
        bar = self.widget.progress_bar
        with mock.patch("nxmndr_qgis.widgets.inference_widget.JobRunner",
                        functools.partial(JobRunner, task_factory=held_task)):
            self.widget.run_inference()
        self.assertEqual(sup.state, "starting")
        self.assertEqual(self.widget.status_label.text(), WORKER_STARTING_STATUS)
        self.assertEqual((bar.minimum(), bar.maximum()), (0, 0))  # busy, not 0 %
        wait_until(lambda: False, timeout=0.3)
        self.assertEqual((sup.state, self.widget.status_label.text()), ("starting", WORKER_STARTING_STATUS))

        self.assertTrue(wait_until(lambda: endpoints, timeout=60), (sup.state, sup.error))
        self.assertEqual(endpoints, [sup.endpoint])
        self.assertEqual(self.widget.status_label.text(),
                         "Running inference using model.onnx on input via Local (this machine)...")
        self.assertEqual((bar.minimum(), bar.maximum(), bar.value()), (0, 100, 0))
        release.set()
        self.assertTrue(wait_until(lambda: not self.widget._running))
        self.assertIn("test task released", self.widget.status_label.text())

    def test_return_embeddings_is_off_for_an_instance_model(self):
        # Decision 49: the server fails every tile of an ultralytics_yolo request with return_embeddings
        # (CONTRACTS.md 2.9). A Saved entry may still carry return_embeddings=True.
        yolo = InferenceWidget({"name": "delineate", "path": "/tmp/delineate.pt", "source": "local",
                                "model_class": "ultralytics_yolo", "return_embeddings": True}, iface=self.iface)
        self.addCleanup(yolo.cleanup)
        checkbox = yolo.return_embeddings_checkbox
        self.assertEqual((checkbox.isEnabled(), checkbox.isChecked()), (False, False))
        self.assertIn("Ultralytics YOLO", checkbox.toolTip())
        yolo._update_return_embeddings_default("embedding")  # the hidden task's default ticks it for other models
        self.assertFalse(checkbox.isChecked())
        yolo.task_combo.setCurrentIndex(yolo.task_combo.findData("segmentation"))
        requests = []

        def runner(request):
            requests.append(request)
            stream = FakeTileStream(build_manifest(request, session_id="s-yolo"), [("end",)], JobEvent)
            self.addCleanup(stream.cancel)
            return stream

        yolo._create_job_runner = runner
        yolo.run_inference()
        (request,) = requests
        self.assertEqual(request.model.model_class, "ultralytics_yolo")
        self.assertNotIn("return_embeddings", request.options)
        # Any other model keeps the control.
        self.assertTrue(self.widget.return_embeddings_checkbox.isEnabled())

    def test_back_while_a_job_runs_says_so_before_the_job_is_cancelled(self):
        # Decision 49 (audit row "Back (or closing the view) while a job runs"): closing the view cancels
        # the job and the view cannot show the outcome, so QGIS's message bar says it first.
        order = []
        push = self.iface.messageBar.return_value.pushMessage
        push.side_effect = lambda title, text, **kwargs: order.append(("message", text))
        self.widget.back_button.click()  # no job: nothing to say
        self.assertEqual(order, [])

        self.widget.run_inference()  # SCRIPT holds the job at its gate
        stream = self.streams[0]
        cancel = stream.cancel
        stream.cancel = lambda: (order.append(("cancel",)), cancel())
        self.assertTrue(self.widget._running)
        self.widget.back_requested.connect(self.widget.cleanup)  # what WorkflowManagerWidget does on Back
        self.widget.back_button.click()
        self.assertEqual(order, [("message", "Inference cancelled on input: the inference view was closed."),
                                 ("cancel",)])
        self.assertEqual(push.call_args.kwargs["level"], Qgis.MessageLevel.Info)

    def test_sam_checkbox_toggles_the_toolbar(self):
        toolbar = self.widget.sam_toolbar_widget
        self.assertTrue(toolbar.isHidden())
        self.widget.sam_style_checkbox.setChecked(True)  # toggled(bool), not stateChanged(int)
        self.assertFalse(toolbar.isHidden())
        self.assertIsNotNone(toolbar.positive_tool)
        self.widget.sam_style_checkbox.setChecked(False)
        self.assertTrue(toolbar.isHidden())


class WorkflowCleanupTest(unittest.TestCase):
    def test_cleanup_stops_the_selector_threads(self):
        # wave2-chunk-4 [2]: the dock can be torn down without a closeEvent.
        from nxmndr_qgis.widgets import workflow_manager

        selector = QWidget()
        selector.cleanup = mock.Mock()
        selector.model_selected = mock.Mock()
        with mock.patch.object(workflow_manager, "ModelSourceSelector", return_value=selector), \
                mock.patch.object(workflow_manager, "ModelRegistry"), \
                mock.patch.object(workflow_manager, "get_provider_registry_or_default"):
            workflow = workflow_manager.WorkflowManagerWidget(settings=mock.Mock())
        workflow.cleanup()
        selector.cleanup.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
