# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Quick Labels view and cloud mixin: the worker call, the model combo, the import surface.

Needs QGIS's Python with an offscreen Qt platform; skipped in the dev venv. chunk 3's
raster modules are replaced by recording stand-ins (_cloud_raster_standins.py) because
they import OpenCV and Pillow, which pristine QGIS lacks; the worker is a fake
supervisor that answers like the real handler (the real handler and worker process are
covered by test_cloud_handler.py and test_cloud_worker_process.py, the georeferenced
output by tst/integration/cloud/).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import _cloud_support as support
from _cloud_support import AZURE_TOKEN, HAVE_QGIS, OPENAI_KEY, FakeSupervisor, mask_png

if HAVE_QGIS:
    from qgis.core import QgsRectangle

SETTINGS_DIR = None
APP = None
HERE = os.path.dirname(os.path.abspath(__file__))


def setUpModule():
    global SETTINGS_DIR, APP
    if not HAVE_QGIS:
        return
    SETTINGS_DIR = tempfile.mkdtemp(prefix="nxmndr-c5-ql-")
    support.ensure_proj_data()
    support.isolate_qsettings(SETTINGS_DIR)
    support.bare_subpackage("widgets")
    support.bare_subpackage("core")  # core/__init__.py imports nxmndr (owner 3)
    import _cloud_raster_standins

    _cloud_raster_standins.install(support.PKG)
    from qgis.PyQt.QtWidgets import QApplication

    APP = QApplication.instance() or QApplication([])


def tearDownModule():
    if SETTINGS_DIR:
        shutil.rmtree(SETTINGS_DIR, ignore_errors=True)


def spin(predicate, timeout=10.0):
    from qgis.PyQt.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    return predicate()


class FakeIface:
    def __init__(self, canvas):
        self._canvas = canvas

    def mapCanvas(self):
        return self._canvas

    def activeLayer(self):
        return None


@unittest.skipUnless(HAVE_QGIS, "qgis not importable; run with QGIS's Python (offscreen)")
class QuickLabelsCloudTest(unittest.TestCase):
    def setUp(self):
        from qgis.core import QgsCoordinateReferenceSystem, QgsProject, QgsRasterLayer, QgsSettings
        from qgis.gui import QgsMapCanvas
        from qgis.PyQt.QtWidgets import QMessageBox

        QgsSettings().remove("plugins/nxmndr")
        QgsProject.instance().clear()
        from nxmndr_qgis import plugin_settings
        from nxmndr_qgis.runtime.qt import QtScheduler
        from nxmndr_qgis.widgets import quick_labels_cloud, quick_labels_widget

        self.ql_mod = quick_labels_widget
        self.cloud_mod = quick_labels_cloud
        self.tmp = Path(tempfile.mkdtemp(prefix="nxmndr-c5-ql-run-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.vault = support.fake_auth_vault()
        self.settings = plugin_settings.PluginSettings(credential_vault=self.vault)
        self.settings.set_quick_labels_cloud_provider("openai")
        self.settings.set_quick_labels_connection_mode("direct")
        self.settings.set_openai_base_url("http://127.0.0.1:9/v1")
        self.key_ref, _, _ = self.settings.set_openai_api_key(OPENAI_KEY)
        from nxmndr_qgis.runtime import RuntimeSettings

        self.settings.set_runtime_settings(RuntimeSettings(worker_python="/x/python"))  # a worker is configured

        tif = self.tmp / "input.tif"
        self._write_tif(tif)
        self.layer = QgsRasterLayer(str(tif), "input")
        self.assertTrue(self.layer.isValid())
        QgsProject.instance().addMapLayer(self.layer)
        self.canvas = QgsMapCanvas()
        self.canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
        self.canvas.setLayers([self.layer])
        self.canvas.setExtent(self.layer.extent())
        self.scheduler = QtScheduler()
        self.jobs = []
        self.answer = self.default_answer
        self.sup = FakeSupervisor(self.scheduler, ready_after=0.05, answer=lambda *a: self.answer(*a))

        patcher = mock.patch.object(quick_labels_widget, "QMessageBox")
        self.qmb = patcher.start()
        self.addCleanup(patcher.stop)
        patcher2 = mock.patch.object(quick_labels_cloud, "QMessageBox")
        self.qmb_cloud = patcher2.start()
        self.addCleanup(patcher2.stop)
        self.widget = self.make_widget()

    def _write_tif(self, path):
        from osgeo import gdal, osr

        ds = gdal.GetDriverByName("GTiff").Create(str(path), 64, 64, 3, gdal.GDT_Byte)
        ds.SetGeoTransform((1000.0, 10.0, 0.0, 2000.0, 0.0, -10.0))
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)
        ds.SetProjection(srs.ExportToWkt())
        for band in range(1, 4):
            ds.GetRasterBand(band).Fill(band * 40)
        ds = None

    def make_widget(self, **kwargs):
        widget = self.ql_mod.QuickLabelsWidget(
            iface=FakeIface(self.canvas), settings=self.settings, worker_supervisor=lambda: self.sup,
            azure_token_provider=lambda: AZURE_TOKEN, **kwargs)
        widget.output_dir = self.tmp / "out"
        widget.output_dir.mkdir(exist_ok=True)
        widget.capture_extent = QgsRectangle(1000.0, 1360.0, 1640.0, 2000.0)
        widget.input_layer_combo.setLayer(self.layer)
        self.addCleanup(widget.deleteLater)
        return widget

    def default_answer(self, rid, job, secrets):
        from nxmndr_qgis.contracts import WorkerEvent

        self.jobs.append((job, dict(secrets)))
        if job.operation == "model_catalog":
            return WorkerEvent("helper_result", request_id=rid, result={
                "models": ["gpt-image-1", "gpt-image-1-mini"], "listing": "available", "image_edit_verified": False})
        raw = os.path.join(job.output_dir, f"{job.options['output_stem']}_api_raw.png")
        with open(raw, "wb") as fh:
            fh.write(mask_png())
        result = {"outputs": [raw], "size": [16, 16], "cloud_provider": job.provider.cloud_provider,
                  "connection_mode": job.provider.connection_mode, "model": job.provider.model}
        if job.options.get("align") == "true":
            aligned = os.path.join(job.output_dir, f"{job.options['output_stem']}_api_aligned.png")
            with open(aligned, "wb") as fh:
                fh.write(mask_png())
            result["alignment"] = {"requested": True, "status": "aligned", "path": aligned,
                                   "matrix": [[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]], "correlation": 0.97}
        return WorkerEvent("helper_result", request_id=rid, result=result)

    def calls(self, name):
        return [kwargs for call, kwargs in getattr(self.widget, "raster_calls", []) if call == name]

    def edit_jobs(self):
        return [(job, secrets) for job, secrets in self.jobs if job.operation == "cloud_image_edit"]

    # ------------------------------------------------------------ generation

    def test_generation_sends_the_capture_to_the_worker_and_writes_the_returned_image(self):
        self.widget.alignment_checkbox.setChecked(False)
        self.widget.generate_quick_labels()
        (job, secrets), = self.edit_jobs()
        self.assertEqual(secrets, {self.key_ref: OPENAI_KEY})
        # The job's grid is the capture extent over 1024 x 1024 pixels.
        self.assertEqual(job.input.geotransform, (1000.0, 640.0 / 1024, 0.0, 2000.0, 0.0, -640.0 / 1024))
        self.assertEqual((job.provider.cloud_provider, job.provider.connection_mode, job.provider.model),
                         ("openai", "direct", "gpt-image-1"))
        self.assertEqual(job.input.source_uri, str(self.tmp / "out" / "input_cropped_1024.png"))
        self.assertEqual(job.input.crs, "EPSG:3857")
        self.assertEqual(job.options["align"], "false")
        self.assertIn("segmentation map", job.options["prompt"])
        self.assertNotIn(OPENAI_KEY, json.dumps(job.to_dict()))

        # Georeferencing was fixed before the call; the writer got the returned image.
        (locate,) = self.calls("_align_and_locate_result")
        self.assertEqual((locate["alignment_enabled"], locate["result"]), (False, None))
        (write,) = self.calls("_write_unaligned_result_layer")
        self.assertEqual(write["result"].path, str(self.tmp / "out" / "input_api_raw.png"))
        self.assertEqual(write["cropped_extent"], self.widget.capture_extent)
        self.assertEqual(write["selected_model"], "gpt-image-1")
        self.assertEqual(self.calls("_write_aligned_result_layer"), [])
        # The layer state is restored on the map canvas (it was the canvas module before).
        self.assertIs(self.calls("restore_layer_visibility")[-1]["map_canvas"], self.canvas)
        self.assertFalse((self.tmp / "out" / "input_api_raw.png").exists())  # intermediate removed
        self.qmb.critical.assert_not_called()
        self.assertEqual(self.widget.generate_button.text(), "Generate Quick Labels")

    def test_host_debug_logs_hold_no_secret(self):
        import logging

        records = []

        class Keep(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        keep = Keep(level=logging.DEBUG)
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(keep)
        root.setLevel(logging.DEBUG)
        try:
            self.widget.alignment_checkbox.setChecked(False)
            self.widget.generate_quick_labels()
            self.settings.set_quick_labels_cloud_provider("azure_openai")
            self.settings.set_azure_direct_endpoint("http://127.0.0.1:9")
            self.settings.set_azure_auth({"access_token": AZURE_TOKEN, "refresh_token": "refresh-SENTINEL"})
            self.widget.generate_quick_labels()
        finally:
            root.removeHandler(keep)
            root.setLevel(old_level)
        self.assertEqual(len(self.edit_jobs()), 2)
        self.assertTrue(any("Calling" in r for r in records), "no Quick Labels log records were captured")
        self.assertEqual([r for r in records if "SENTINEL" in r], [])

    def test_aligned_result_uses_the_worker_alignment(self):
        self.widget.alignment_checkbox.setChecked(True)
        self.widget.generate_quick_labels()
        (job, _), = self.edit_jobs()
        self.assertEqual(job.options["align"], "true")
        (write,) = self.calls("_write_aligned_result_layer")
        self.assertEqual(write["aligned_result"].path, str(self.tmp / "out" / "input_api_aligned.png"))
        self.assertEqual(write["warp_matrix"].tolist(), [[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]])
        self.assertAlmostEqual(write["correlation"], 0.97)

    def test_alignment_unavailable_in_the_worker_is_reported(self):
        from nxmndr_qgis.contracts import WorkerEvent

        def answer(rid, job, secrets):
            event = self.default_answer(rid, job, secrets)
            result = dict(event.result)
            result["alignment"] = {"requested": True, "status": "unavailable",
                                   "reason": "OpenCV (cv2) is not installed in the worker environment"}
            return WorkerEvent("helper_result", request_id=rid, result=result)

        self.answer = answer
        self.widget.alignment_checkbox.setChecked(True)
        self.widget.generate_quick_labels()
        self.assertEqual(self.calls("_write_aligned_result_layer"), [])
        self.assertEqual(self.calls("_write_unaligned_result_layer"), [])
        (args, _kwargs), = self.qmb.warning.call_args_list
        self.assertIn("OpenCV (cv2) is not installed", args[2])

    def test_http_errors_show_the_api_error_dialogs(self):
        from nxmndr_qgis.contracts import WorkerEvent

        self.answer = lambda rid, job, secrets: WorkerEvent(
            "helper_error", request_id=rid, error_code="not_found", message="API endpoint not found (HTTP 404): x")
        self.widget.generate_quick_labels()
        (args, _kwargs), = self.qmb.critical.call_args_list
        self.assertEqual(args[1], "API Endpoint Not Found")
        self.assertEqual(self.calls("_write_unaligned_result_layer"), [])

    def test_cancel_while_the_worker_runs(self):
        def answer(rid, job, secrets):
            if job.operation != "cloud_image_edit":
                return self.default_answer(rid, job, secrets)
            self.jobs.append((job, dict(secrets)))
            self.widget.cancel_generation()  # the user presses Cancel while the request runs
            return None  # the fake worker only answers the cancel

        self.answer = answer
        self.widget.generate_quick_labels()
        self.assertEqual(len(self.sup.cancelled), 1)
        self.assertEqual(self.calls("_write_unaligned_result_layer"), [])
        self.qmb.critical.assert_not_called()

    def test_generate_stays_disabled_until_the_cancelled_run_ends(self):
        # A click on Generate while the worker has not yet confirmed the cancel must not
        # start a second run inside the first run's wait: the first run's late
        # cancellation then showed "API Call Failed" and restored the second run's
        # layer snapshot.
        def answer(rid, job, secrets):
            if job.operation != "cloud_image_edit" or self.edit_jobs():
                return self.default_answer(rid, job, secrets)
            self.jobs.append((job, dict(secrets)))
            self.widget.cancel_generation()  # the user presses Cancel while the request runs
            return None  # the fake worker only answers the cancel

        button_at_cancel = []
        send_cancel = self.sup.cancel_helper

        def cancel_helper(rid):
            button = self.widget.generate_button
            button_at_cancel.append((button.isEnabled(), button.text()))
            self.sup.timers.append(self.scheduler.call_later(0.0, button.click))  # before the confirmation
            return send_cancel(rid)

        self.sup.cancel_helper = cancel_helper
        self.answer = answer
        self.widget.generate_quick_labels()
        self.assertEqual(self.qmb.critical.call_args_list, [])
        self.assertEqual(len(self.edit_jobs()), 1)
        self.assertEqual(self.calls("_write_unaligned_result_layer"), [])
        self.assertEqual(button_at_cancel, [(False, "Cancelling...")])
        self.assertTrue(self.widget.generate_button.isEnabled())
        self.assert_ui_restored()

    def test_generate_is_enabled_again_when_a_cancelled_run_raises(self):
        def write(**_kwargs):
            self.widget.cancel_generation()  # the user presses Cancel while the layer is written
            raise ImportError("No module named 'rasterio'")

        self.widget.alignment_checkbox.setChecked(False)
        self.qmb.critical.side_effect = RuntimeError("the error dialog failed")
        with mock.patch.object(self.widget, "_write_unaligned_result_layer", side_effect=write):
            with self.assertRaises(RuntimeError):
                self.widget.generate_quick_labels()
        self.assertTrue(self.widget.generate_button.isEnabled())
        self.assertEqual(self.widget.generate_button.text(), "Generate Quick Labels")

    def test_generate_is_idle_again_after_a_run_that_ends_without_resetting_it(self):
        # an exit without a cancel and without the run's own reset (here: no iface to capture from)
        self.widget.iface = None
        self.widget.generate_quick_labels()
        self.assertTrue(self.widget.generate_button.isEnabled())
        self.assertEqual(self.widget.generate_button.text(), "Generate Quick Labels")

    def test_map_crs_change_during_the_call_discards_the_result(self):
        from qgis.core import QgsCoordinateReferenceSystem

        def answer(rid, job, secrets):
            self.canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
            return self.default_answer(rid, job, secrets)

        self.answer = answer
        self.widget.generate_quick_labels()
        self.assertEqual(self.calls("_write_unaligned_result_layer"), [])
        self.assertEqual(self.qmb.warning.call_args_list[0][0][1], "Map CRS Changed")

    def assert_ui_restored(self):
        self.assertEqual(self.widget.generate_button.text(), "Generate Quick Labels")
        self.assertTrue(self.widget.progress_bar.isHidden())
        self.assertEqual(self.widget.progress_bar.format(), "%p%")
        (restore,) = self.calls("restore_layer_visibility")
        self.assertIs(restore["map_canvas"], self.canvas)

    def test_a_failure_after_the_answer_is_saved_is_reported_and_resets_the_ui(self):
        # wave5-ci.md interface [0]: the writer's ImportError on a QGIS without rasterio was only logged
        # (no layer, no dialog, the button stayed "Cancel label generation").
        self.widget.alignment_checkbox.setChecked(False)
        with mock.patch.object(self.widget, "_write_unaligned_result_layer",
                               side_effect=ImportError("No module named 'rasterio'")) as write:
            self.widget.generate_quick_labels()
        write.assert_called_once()
        self.assertEqual(len(self.edit_jobs()), 1)  # the worker answered and the answer was saved
        (args, _kwargs), = self.qmb.critical.call_args_list
        self.assertEqual(args[1], "Quick Labels Generation Failed")
        self.assertIn("No module named 'rasterio'", args[2])
        self.assert_ui_restored()

    def test_a_capture_file_that_was_not_written_is_reported_and_resets_the_ui(self):
        with mock.patch.object(self.widget, "_capture_canvas_to_file", return_value=(True, "stub")):
            self.widget.generate_quick_labels()  # capture reports success but writes no file
        self.assertEqual(self.edit_jobs(), [])
        (args, _kwargs), = self.qmb.critical.call_args_list
        self.assertEqual(args[1], "Canvas Capture Failed")
        self.assertIn("input_canvas.png", args[2])
        self.assert_ui_restored()

    def test_no_worker_explains_the_runtime_setting(self):
        widget = self.ql_mod.QuickLabelsWidget(iface=FakeIface(self.canvas), settings=self.settings)
        self.addCleanup(widget.deleteLater)
        widget.output_dir = self.tmp / "out"
        widget.output_dir.mkdir(exist_ok=True)
        widget.capture_extent = QgsRectangle(1000.0, 1360.0, 1640.0, 2000.0)
        widget.input_layer_combo.setLayer(self.layer)
        widget.generate_quick_labels()
        (args, _kwargs), = self.qmb_cloud.warning.call_args_list
        self.assertIn("Worker Python", args[2])
        self.assertEqual(self.jobs, [])

    def test_proxy_and_azure_requests_carry_their_own_credentials(self):
        self.settings.set_quick_labels_connection_mode("proxy")
        self.settings.set_azure_shim_host("http://127.0.0.1:9")
        self.widget.alignment_checkbox.setChecked(False)
        self.widget.generate_quick_labels()
        self.settings.set_quick_labels_cloud_provider("azure_openai")
        self.settings.set_quick_labels_connection_mode("direct")
        self.settings.set_azure_direct_endpoint("http://127.0.0.1:9")
        self.settings.set_azure_auth({"access_token": AZURE_TOKEN})
        self.widget.model_combo.setEditText("labels-deployment")
        self.widget.generate_quick_labels()
        (proxy_job, proxy_secrets), (azure_job, azure_secrets) = self.edit_jobs()
        self.assertEqual((proxy_job.provider.connection_mode, proxy_job.provider.credential_ref, proxy_secrets),
                         ("proxy", "", {}))
        self.assertEqual((azure_job.provider.cloud_provider, azure_job.provider.model),
                         ("azure_openai", "labels-deployment"))
        self.assertEqual(list(azure_secrets.values()), [AZURE_TOKEN])
        self.assertNotIn(OPENAI_KEY, json.dumps(azure_secrets))

    # ------------------------------------------------------------ model combo

    def test_model_combo_fills_at_once_then_merges_the_listed_models(self):
        self.widget.populate_model_combo()
        items = [self.widget.model_combo.itemText(i) for i in range(self.widget.model_combo.count())]
        self.assertEqual(items[0], "gpt-image-1")  # the configured model, before any answer
        self.assertTrue(spin(lambda: self.widget.model_combo.findText("gpt-image-1-mini") >= 0))
        self.assertTrue(self.widget.model_combo.isEditable())
        catalog = [job for job, _ in self.jobs if job.operation == "model_catalog"]
        self.assertTrue(catalog)
        self.assertEqual(catalog[-1].provider.cloud_provider, "openai")

    def test_manual_model_id_is_used_and_remembered(self):
        self.widget.model_combo.setEditText("my-own-model")
        self.assertEqual(self.widget.get_selected_model(), "my-own-model")
        self.widget.alignment_checkbox.setChecked(False)
        self.widget.generate_quick_labels()
        (job, _), = self.edit_jobs()
        self.assertEqual(job.provider.model, "my-own-model")
        self.widget.populate_model_combo()
        self.assertGreaterEqual(self.widget.model_combo.findText("my-own-model"), 0)

    def test_no_list_request_without_a_configured_worker(self):
        from nxmndr_qgis.runtime import RuntimeSettings

        self.settings.set_runtime_settings(RuntimeSettings())
        self.jobs.clear()
        self.widget.populate_model_combo()
        spin(lambda: False, 0.3)
        self.assertEqual(self.jobs, [])
        self.assertEqual(self.sup.starts, 0)


@unittest.skipUnless(HAVE_QGIS, "qgis not importable; run with QGIS's Python")
class ImportSurfaceTest(unittest.TestCase):
    """Chunk 5's modules load no PIL, cv2, nxmndr or openai (plan bug 19; chunk 5 Done)."""

    def test_modules_import_without_forbidden_packages(self):
        script = f"""
import json, sys
sys.path.insert(0, {HERE!r})
import _cloud_support as support
support.bare_subpackage("widgets")
support.bare_subpackage("widgets.azure")
support.bare_subpackage("core")
import _cloud_raster_standins
_cloud_raster_standins.install(support.PKG)
before = set(sys.modules)
import nxmndr_qgis.cloud, nxmndr_qgis.plugin_settings, nxmndr_qgis.provider_registry
import nxmndr_qgis.widgets.plugin_settings_dialog, nxmndr_qgis.widgets.quick_labels_cloud
import nxmndr_qgis.widgets.quick_labels_widget
import nxmndr_qgis.widgets.azure.azure_login_dialog
loaded = sorted(m for m in sys.modules if m.split(".")[0] in ("PIL", "cv2", "nxmndr", "openai", "grpc", "torch"))
print(json.dumps({{"forbidden": loaded, "new": len(set(sys.modules) - before)}}))
"""
        proc = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        report = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(report["forbidden"], [])
        self.assertGreater(report["new"], 10)


if __name__ == "__main__":
    unittest.main()
