# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The plugin's reachable surface equals docs/rebuild/UI_SURFACE.md (CONTRACTS.md decision 45).

Runs in QGIS's own Python (test_qt_cases.py). SurfaceGateTest builds the plugin with a
minimal QgisInterface and opens every surface it can open offline: the Model Browser, the
inference view of a local ONNX model chosen on its Local tab (with the SAM Prompts toolbar
that view adds), Quick Labels and Settings. It checks that the Models menu actions and the
docks equal the table's kept rows, that every located row matches the screen (kept
present, removed absent), that no button or action starts disabled without code that
enables it, and that no text on screen matches the placeholder patterns of
scripts/release_check.py's ui-placeholders gate.

The other classes are link tests the table cites: each drives one control of the running
plugin through the production code to what it produces (the JobRequest a run submits,
the ready worker's model classes, the prompt toolbar's storage, the dialog it opens).
"""

import importlib.util
import inspect
import os
import re
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from _qt_support import REPO_ROOT, register_plugin_package

register_plugin_package()

from qgis.testing import start_app  # noqa: E402

APP = start_app()

from osgeo import gdal, osr  # noqa: E402
from qgis.core import QgsProject, QgsRasterLayer  # noqa: E402
from qgis.gui import QgisInterface, QgsMapCanvas, QgsMapLayerComboBox, QgsMapMouseEvent  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication, QEvent, QPoint, Qt  # noqa: E402
from qgis.PyQt.QtGui import QAction  # noqa: E402
from qgis.PyQt.QtTest import QTest  # noqa: E402
from qgis.PyQt.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QRadioButton,
    QTabWidget,
    QTextEdit,
    QToolBar,
    QWidget,
)

from _qt_fake_stream import FakeTileStream  # noqa: E402
from nxmndr_qgis.cloud.credentials import memory_vault  # noqa: E402
from nxmndr_qgis.contracts import JobEvent  # noqa: E402
from nxmndr_qgis.inference.orchestrator import build_manifest  # noqa: E402
from nxmndr_qgis.model_selection import catalog_model_classes  # noqa: E402
from nxmndr_qgis.plugin_settings import PluginSettings  # noqa: E402
from nxmndr_qgis.runtime import READY  # noqa: E402
from nxmndr_qgis.ui import ModelBrowserUI  # noqa: E402
from nxmndr_qgis.widgets import inference_job as inference_job_module  # noqa: E402
from nxmndr_qgis.widgets import inference_widget as inference_widget_module  # noqa: E402
from nxmndr_qgis.widgets import local_widget as local_widget_module  # noqa: E402
from nxmndr_qgis.widgets import plugin_settings_dialog  # noqa: E402

gdal.UseExceptions()

TABLE = os.path.join(REPO_ROOT, "docs", "rebuild", "UI_SURFACE.md")
STATUSES = ("kept", "removed", "hidden until ready")
ROW = re.compile(r"^\|(?P<entry>.+?)\|\s*(?P<status>kept|removed|hidden until ready)\s*\|(?P<proof>.*)\|\s*$")
LOCATOR = re.compile(r"`(?P<kind>menu|dock|tab|toolbar|action|button|checkbox|radio|option):(?P<text>[^`]+)`")


def _release_check():
    """scripts/release_check.py as a module: the placeholder patterns of its ui-placeholders gate."""

    path = os.path.join(REPO_ROOT, "scripts", "release_check.py")
    spec = importlib.util.spec_from_file_location("_nxmndr_release_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RELEASE_CHECK = _release_check()


def surface_rows():
    """``[(status, [(kind, text), ...], entry)]`` for every table row of UI_SURFACE.md."""

    rows = []
    with open(TABLE, encoding="utf-8") as fh:
        for line in fh:
            match = ROW.match(line.strip())
            if match:
                entry = match.group("entry")
                rows.append((match.group("status"), [(m.group("kind"), m.group("text")) for m in LOCATOR.finditer(entry)],
                             entry.strip()))
    return rows


def pump(seconds=0.0):
    deadline = time.monotonic() + seconds
    QCoreApplication.processEvents()
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.01)


def write_rgb_raster(path, size=128, bands=3, dtype=gdal.GDT_Byte):
    ds = gdal.GetDriverByName("GTiff").Create(path, size, size, bands, dtype)
    ds.SetGeoTransform((0.0, 1.0, 0.0, float(size), 0.0, -1.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(3857)
    ds.SetProjection(srs.ExportToWkt())
    for band in range(bands):
        ds.GetRasterBand(band + 1).Fill(40 * (band + 1))
    ds = None
    return path


class Plugin:
    """The plugin UI on a minimal QgisInterface, with a memory credential vault."""

    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="c6-surface-")
        self.window = QMainWindow()
        self.canvas = QgsMapCanvas(self.window)
        self.canvas.resize(300, 300)
        self.iface = mock.Mock(spec=QgisInterface)
        self.iface.mainWindow.return_value = self.window
        self.iface.mapCanvas.return_value = self.canvas
        self.iface.addToolBar.side_effect = self.window.addToolBar
        self.layer = QgsRasterLayer(write_rgb_raster(os.path.join(self.tmp, "input.tif")), "surface input")
        assert self.layer.isValid()
        QgsProject.instance().addMapLayer(self.layer)
        self.iface.activeLayer.return_value = self.layer
        self.canvas.setDestinationCrs(self.layer.crs())
        self.canvas.setLayers([self.layer])
        self.canvas.setExtent(self.layer.extent())
        self.ui = ModelBrowserUI(self.window, self.iface)
        self.ui.plugin_settings = PluginSettings(credential_vault=memory_vault())
        self.model_path = os.path.join(self.tmp, "tiny.onnx")
        with open(self.model_path, "wb") as fh:
            fh.write(b"an ONNX file the view never loads")

    def open_view(self, hf_result=None):
        """The inference view, reached as a user does: the Local tab's Select Model, or a Hugging
        Face tab result card's selection (``hf_result``, the payload the card emits)."""

        self.ui.show_panel()
        workflow = self.ui.workflow_manager
        if hf_result is None:
            local = workflow.model_selector.local_widget
            local.file_path.setText(self.model_path)
            local.select_button.setEnabled(True)
            local.select_button.click()
        else:
            workflow.model_selector.hf_widget.model_selected.emit(hf_result)
        pump()
        view = workflow.inference_widget
        assert view is not None, "no inference view after the selection"
        return view

    def close(self):
        self.ui.unload()
        QgsProject.instance().removeMapLayer(self.layer.id())
        self.window.deleteLater()
        pump()


def fake_runner(requests):
    """A runner factory for InferenceWidget._create_job_runner: records the request, ends the job."""

    def create(request):
        requests.append(request)
        return FakeTileStream(build_manifest(request, session_id="s-surface"), [("end",)], JobEvent)

    return create


def run_view(view):
    """Press Run Inference; return the JobRequest the view submitted."""

    requests = []
    view._create_job_runner = fake_runner(requests)
    view.infer_button.click()
    pump()
    assert requests, view.status_label.text()
    deadline = time.monotonic() + 10
    while view._running and time.monotonic() < deadline:
        pump(0.02)
    return requests[-1]


def _text_of(obj):
    """Every string ``obj`` shows: text, tooltips, titles, placeholder text, items, tabs."""

    texts = []
    if isinstance(obj, QAction):
        texts += [obj.text(), obj.toolTip(), obj.statusTip(), obj.whatsThis()]
        return texts
    if not isinstance(obj, QWidget):
        return texts
    texts += [obj.toolTip(), obj.statusTip(), obj.whatsThis()]
    if obj.isWindow() or isinstance(obj, QDockWidget):
        texts.append(obj.windowTitle())
    if isinstance(obj, (QAbstractButton, QLabel)):
        texts.append(obj.text())
    if isinstance(obj, (QLineEdit, QTextEdit, QPlainTextEdit)):
        texts.append(obj.placeholderText())
    if isinstance(obj, QGroupBox):
        texts.append(obj.title())
    if isinstance(obj, QToolBar):
        texts.append(obj.windowTitle())
    if isinstance(obj, QComboBox) and not isinstance(obj, QgsMapLayerComboBox):
        for i in range(obj.count()):
            tip = obj.itemData(i, Qt.ItemDataRole.ToolTipRole)
            texts += [obj.itemText(i), tip if isinstance(tip, str) else ""]
    if isinstance(obj, QTabWidget):
        for i in range(obj.count()):
            texts += [obj.tabText(i), obj.tabToolTip(i)]
    return [t for t in texts if t]


class SurfaceGateTest(unittest.TestCase):
    """docs/rebuild/UI_SURFACE.md against the running plugin (CONTRACTS.md decision 45)."""

    @classmethod
    def setUpClass(cls):
        cls.plugin = Plugin()
        ui = cls.plugin.ui
        ui.initGui()
        cls.view = cls.plugin.open_view()
        cls.view.sam_style_checkbox.setChecked(True)  # the SAM Prompts toolbar, as the table's row shows it
        ui.show_quick_labels_panel()
        pump(0.3)  # Quick Labels fills its model combo 100 ms after construction
        cls.dialogs = []

        def capture(dialog):
            cls.dialogs.append(dialog)
            return 0  # dismissed

        with mock.patch.object(plugin_settings_dialog.PluginSettingsDialog, "exec", capture):
            ui.show_settings_dialog()
        # Widgets already handed to deleteLater are not part of the surface. The Saved tab
        # rebuilds its result cards on every registry change and deleteLater()s the old ones,
        # which stay in the widget tree until an event loop runs; PyQt drops their Python
        # wrappers at deleteLater, so the gate would meet bare QWidgets with no attributes
        # (seen on QGIS 4.2.3 / PyQt6, where the garbage collector ran before this point).
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        pump()
        cls.roots = [cls.plugin.window] + cls.dialogs
        cls.objects = cls._objects(cls.roots)

    @classmethod
    def tearDownClass(cls):
        for dialog in cls.dialogs:
            dialog.deleteLater()
        cls.plugin.close()

    @staticmethod
    def _objects(roots):
        seen, found = set(), []
        for root in roots:
            for obj in [root] + root.findChildren(QWidget) + root.findChildren(QAction):
                if id(obj) not in seen:
                    seen.add(id(obj))
                    found.append(obj)
        return found

    def on_screen(self):
        """``{kind: {text, ...}}`` for every located kind, from the surfaces the class opened."""

        ui = self.plugin.ui
        found = {kind: set() for kind in ("menu", "dock", "tab", "toolbar", "action", "button", "checkbox", "radio",
                                          "option")}
        found["menu"] = {a.text() for a in ui.menu.actions() if not a.isSeparator()}
        for obj in self.objects:
            if isinstance(obj, QDockWidget):
                found["dock"].add(obj.windowTitle())
            elif isinstance(obj, QToolBar):
                found["toolbar"].add(obj.windowTitle())
                found["action"].update(a.text() for a in obj.actions() if a.text())
            elif isinstance(obj, QTabWidget):
                found["tab"].update(obj.tabText(i) for i in range(obj.count()))
            elif isinstance(obj, QCheckBox):
                found["checkbox"].add(obj.text())
            elif isinstance(obj, QRadioButton):
                found["radio"].add(obj.text())
            elif isinstance(obj, QAbstractButton):
                found["button"].add(obj.text())
            elif isinstance(obj, QComboBox) and not isinstance(obj, QgsMapLayerComboBox):
                found["option"].update(obj.itemText(i) for i in range(obj.count()))
        return found

    def test_the_table_has_rows_of_every_status_in_use(self):
        rows = surface_rows()
        self.assertGreater(len(rows), 40)
        self.assertEqual({status for status, _loc, _entry in rows} - set(STATUSES), set())
        self.assertIn("kept", {status for status, _loc, _entry in rows})
        self.assertIn("removed", {status for status, _loc, _entry in rows})

    def test_menu_actions_and_docks_equal_the_kept_rows(self):
        kept = {"menu": set(), "dock": set()}
        for status, locators, _entry in surface_rows():
            for kind, text in locators:
                if kind in kept and status == "kept":
                    kept[kind].add(text)
        screen = self.on_screen()
        self.assertEqual(screen["menu"], kept["menu"])
        self.assertEqual(screen["dock"], kept["dock"])
        self.assertEqual([a.text() for a in self.plugin.ui.menu.actions()], ["Browse models", "Quick Labels", "Settings..."])

    def test_every_located_row_matches_the_screen(self):
        screen = self.on_screen()
        problems = []
        for status, locators, entry in surface_rows():
            for kind, text in locators:
                present = text in screen[kind]
                if status == "kept" and not present:
                    problems.append(f"kept but not on screen: {kind}:{text} ({entry[:60]})")
                if status != "kept" and present:
                    problems.append(f"{status} but on screen: {kind}:{text} ({entry[:60]})")
        self.assertEqual(problems, [])

    def test_no_button_or_action_starts_disabled_without_code_that_enables_it(self):
        # The holder of each control: an attribute, or a key of a dict the object keeps
        # (the Settings dialog's provider rows hold their Remove buttons that way).
        owners = {}

        def hold(cls, name, value, depth=0):
            if isinstance(value, (QAbstractButton, QAction)):
                owners.setdefault(id(value), (cls, name))
            elif depth < 3 and isinstance(value, dict):
                for key, item in value.items():
                    hold(cls, key if isinstance(key, str) else name, item, depth + 1)
            elif depth < 3 and isinstance(value, (list, tuple)):
                for item in value:
                    hold(cls, name, item, depth + 1)

        for obj in [self.plugin.ui] + self.objects:
            for name, value in getattr(obj, "__dict__", {}).items():
                hold(type(obj), name, value)
        problems = []
        for obj in self.objects:
            if isinstance(obj, QAbstractButton):
                disabled = obj.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled)
            elif isinstance(obj, QAction):
                disabled = not obj.isEnabled()
            else:
                continue
            if not disabled or not obj.text():
                continue
            owner = owners.get(id(obj))
            if owner is None:
                problems.append(f"{obj.text()!r} is disabled and no attribute holds it, so no code can enable it")
                continue
            cls, name = owner
            held = rf"(?:\b{re.escape(name)}|\[[\'\"]{re.escape(name)}[\'\"]\])"
            enable = re.compile(held + r"\.(?:setEnabled\((?!\s*False\s*\))|setDisabled\((?!\s*True\s*\)))")
            sources = {inspect.getsourcefile(k) for k in cls.__mro__ if k.__module__.startswith("nxmndr_qgis")}
            if not any(enable.search(open(path, encoding="utf-8").read()) for path in sources if path):
                problems.append(f"{cls.__name__}.{name} ({obj.text()!r}) is disabled and nothing enables it")
        self.assertEqual(problems, [])

    def test_no_text_on_screen_is_a_placeholder(self):
        problems = []
        for obj in self.objects:
            for text in _text_of(obj):
                words = RELEASE_CHECK.placeholder_words(text, shown=True)
                if words:
                    problems.append(f"{type(obj).__name__}: {words}: {text[:80]!r}")
        self.assertEqual(problems, [])
        self.assertGreater(sum(len(_text_of(o)) for o in self.objects), 100)  # the walk saw the surfaces

    def test_the_segmentation_panel_cannot_be_constructed(self):
        import nxmndr_qgis.widgets as widgets

        with self.assertRaises(AttributeError):
            widgets.SegmentationWidget  # noqa: B018 - the lazy export is gone
        self.assertIsNone(importlib.util.find_spec("nxmndr_qgis.widgets.segmentation"))
        self.assertFalse(hasattr(self.view, "_open_segmentation_widget"))


class LocalClassesTest(unittest.TestCase):
    """The Local tab's model classes follow the ready local worker (UI_SURFACE.md, Model Browser)."""

    def setUp(self):
        self.plugin = Plugin()
        self.addCleanup(self.plugin.close)

    def test_no_worker_is_started_to_read_the_classes(self):
        ui = self.plugin.ui
        self.assertIsNone(ui.worker_capabilities())
        ui.show_panel()
        classes = ui.workflow_manager.model_selector.local_widget.model_class_selector
        # no worker is ready: the list frozen from the locked worker (src/model_catalog.json)
        self.assertEqual(classes.offered_classes(), ("ultralytics_yolo",) + catalog_model_classes())
        self.assertIsNone(ui._worker_supervisor)  # reading the list created no supervisor

    def test_a_ready_worker_drives_the_list(self):
        ui = self.plugin.ui
        caps = {"instance_model_classes": "", "pytorch_model_classes": "", "stream_context_version": "1"}
        supervisor = SimpleNamespace(state="starting", ready_info=None, stop=lambda *a, **k: True)
        ui._worker_supervisor = supervisor
        self.assertIsNone(ui.worker_capabilities())  # not ready yet
        supervisor.state, supervisor.ready_info = READY, SimpleNamespace(capabilities=caps)
        self.assertEqual(ui.worker_capabilities(), caps)
        ui.show_panel()
        selector = ui.workflow_manager.model_selector
        classes = selector.local_widget.model_class_selector
        self.assertEqual(classes.offered_classes(), ())  # this worker's Python has no ultralytics, no catalog
        caps["instance_model_classes"] = "ultralytics_yolo"
        caps["pytorch_model_classes"] = "torchgeo:unet,torchvision:resnet18"
        selector.tabs.setCurrentIndex(selector.tabs.indexOf(selector.local_widget))
        # the list equals what the worker advertises, plus Ultralytics YOLO
        self.assertEqual(classes.offered_classes(), ("ultralytics_yolo", "torchgeo:unet", "torchvision:resnet18"))


class LocalClassFilterTest(unittest.TestCase):
    """The Local tab's class combo, driven with key clicks (UI_SURFACE.md, Model Browser): typing filters
    the list, Enter or a click on the filtered list picks, a typed label or catalog name selects, and
    any other text is refused with the reason."""

    def setUp(self):
        self.plugin = Plugin()
        self.addCleanup(self.plugin.close)
        self.plugin.window.show()
        self.plugin.ui.show_panel()
        pump()
        self.local = self.plugin.ui.workflow_manager.model_selector.local_widget
        self.classes = self.local.model_class_selector
        self.edit = self.classes.combo.lineEdit()
        self.edit.setFocus()
        pump()

    def type(self, text):
        self.edit.selectAll()
        QTest.keyClick(self.edit, Qt.Key.Key_Backspace)
        QTest.keyClicks(self.edit, text)
        pump(0.05)

    def filtered(self):
        completer = self.classes.completer
        model = completer.completionModel()
        return [model.index(row, 0).data() for row in range(model.rowCount())]

    def test_typing_filters_the_list_ignoring_case(self):
        self.type("RESNET1")
        rows = self.filtered()
        self.assertTrue(self.classes.completer.popup().isVisible())
        self.assertIn("torchvision / resnet18", rows)
        self.assertIn("torchgeo / resnet152", rows)
        self.assertTrue(all("resnet1" in row.lower() for row in rows), rows)
        self.assertLess(len(rows), self.classes.combo.count() - 1)  # narrower than the offered list
        self.type("dinov2")  # anywhere in the label, not only at its start
        self.assertEqual(self.filtered(), ["torchgeo / vit_base_patch14_dinov2", "torchgeo / vit_small_patch14_dinov2"])

    def test_enter_on_the_filtered_list_picks_the_class(self):
        self.type("unet")
        self.assertEqual(self.filtered(), ["torchgeo / unet"])
        popup = self.classes.completer.popup()
        popup.setCurrentIndex(self.classes.completer.completionModel().index(0, 0))
        QTest.keyClick(popup, Qt.Key.Key_Return)
        pump()
        self.assertEqual((self.classes.get_selected_class(), self.edit.text()), ("torchgeo:unet", "torchgeo / unet"))
        self.assertEqual(self.classes.class_error(), "")
        # torchgeo's unet takes both constructor arguments: both fields are shown
        self.assertFalse(self.classes.num_classes_edit.isHidden() or self.classes.in_channels_edit.isHidden())

    def test_a_typed_label_or_catalog_name_selects_in_any_case(self):
        for typed in ("TORCHVISION:ResNet18", "torchvision / resnet18"):
            self.classes.set_selected_class(None)
            self.type(typed)
            QTest.keyClick(self.classes.completer.popup() if self.classes.completer.popup().isVisible() else self.edit,
                           Qt.Key.Key_Return)
            pump()
            self.assertEqual(self.classes.get_selected_class(), "torchvision:resnet18", typed)
            self.assertEqual(self.edit.text(), "torchvision / resnet18")
            # torchvision classifiers take RGB only: the class-count field, no band field
            self.assertEqual((self.classes.num_classes_edit.isHidden(), self.classes.in_channels_edit.isHidden()),
                             (False, True))

    def test_other_text_is_refused_with_the_reason(self):
        self.type("resnet9000")
        self.assertEqual(self.filtered(), [])
        QTest.keyClick(self.edit, Qt.Key.Key_Return)
        pump()
        reason = self.classes.error_label.text()
        self.assertIn("No offered model class is named 'resnet9000'", reason)
        self.assertFalse(self.classes.error_label.isHidden())
        self.assertIsNone(self.classes.get_selected_class())
        self.assertEqual(self.classes.combo.count() - 1, len(self.classes.offered_classes()))  # nothing was added
        path = os.path.join(self.plugin.tmp, "weights.pt")
        with open(path, "wb") as fh:
            fh.write(b"weights")
        self.local.file_path.setText(path)
        emitted, warnings = [], []
        self.local.model_selected.connect(emitted.append)
        with mock.patch.object(local_widget_module.QMessageBox, "warning",
                               side_effect=lambda *a: warnings.append(a[1:3])):
            self.local.select_button.setEnabled(True)
            self.local.select_button.click()
        self.assertEqual(emitted, [])
        self.assertEqual(warnings, [("Model cannot run", reason)])


class ViewLinkTest(unittest.TestCase):
    """Inference view and SAM Prompts toolbar controls, each to what it produces (UI_SURFACE.md)."""

    def setUp(self):
        self.plugin = Plugin()
        self.addCleanup(self.plugin.close)
        self.view = self.plugin.open_view()
        self.view._populate_layer_combo()
        self.view.layer_combo.setCurrentIndex(self.view.layer_combo.findData(self.plugin.layer.id()))
        self.view.capture_mode_combo.setCurrentIndex(self.view.capture_mode_combo.findData("layer_full"))
        self.view.chip_spin.setValue(64)
        self.view.stride_spin.setValue(64)

    def test_back_returns_to_the_model_sources(self):
        workflow = self.plugin.ui.workflow_manager
        self.assertTrue(workflow.model_selector.isHidden())
        self.view.back_button.click()
        pump()
        self.assertIsNone(workflow.inference_widget)
        self.assertFalse(workflow.model_selector.isHidden())

    def test_open_model_card_opens_the_card_url(self):
        view = self.plugin.open_view({"source": "hf", "name": "org/model", "model_id": "org/model",
                                      "repo_id": "org/model", "pipeline": "image-segmentation",
                                      "url": "https://huggingface.co/org/model"})
        self.assertFalse(view.model_card.open_button.isHidden())
        with mock.patch.object(inference_widget_module.QDesktopServices, "openUrl") as open_url:
            view.model_card.open_button.click()
        (url,), _ = open_url.call_args
        self.assertEqual(url.toString(), "https://huggingface.co/org/model")

    def test_refresh_reloads_the_raster_layers(self):
        path = write_rgb_raster(os.path.join(self.plugin.tmp, "later.tif"), size=32)
        later = QgsRasterLayer(path, "added later")
        QgsProject.instance().addMapLayer(later)
        self.addCleanup(QgsProject.instance().removeMapLayer, later.id())
        self.view.layer_refresh_button.click()
        combo = self.view.layer_combo
        self.assertIn("added later", [combo.itemText(i) for i in range(combo.count())])

    def test_return_embeddings_reaches_the_request(self):
        self.view.task_combo.setCurrentIndex(self.view.task_combo.findData("segmentation"))
        self.view.return_embeddings_checkbox.setChecked(True)
        request = run_view(self.view)
        self.assertEqual((request.options.get("return_embeddings"), request.options.get("task_type")),
                         ("true", "segmentation"))
        self.view.return_embeddings_checkbox.setChecked(False)
        self.assertNotIn("return_embeddings", run_view(self.view).options)

    def test_band_mapping_reaches_the_request(self):
        for combo, band in ((self.view.band_r_combo, 3), (self.view.band_g_combo, 2), (self.view.band_b_combo, 1)):
            combo.setCurrentIndex(combo.findData(band))
        request = run_view(self.view)
        self.assertEqual((request.input.mode, tuple(request.input.bands)), ("native", (3, 2, 1)))

    def test_a_band_left_at_its_default_reads_its_default_band(self):
        # One band chosen, the others at their defaults: each default channel reads its own default
        # band, and the chosen band stays. A BGR raster's swap leaves green at its default.
        red, green, blue = self.view.band_r_combo, self.view.band_g_combo, self.view.band_b_combo
        red.setCurrentIndex(red.findData(3))
        self.assertEqual((green.currentData(), blue.currentData()), (None, None))
        self.assertEqual((green.currentText(), blue.currentText()), ("Band 2 (2) - default", "Band 3 (3) - default"))
        self.assertEqual(tuple(run_view(self.view).input.bands), (3, 2, 3))
        blue.setCurrentIndex(blue.findData(1))
        self.assertEqual(tuple(run_view(self.view).input.bands), (3, 2, 1))

    def _select_new_layer(self, name, bands, dtype=gdal.GDT_Byte, uri=None, provider="gdal"):
        if uri is None:
            uri = write_rgb_raster(os.path.join(self.plugin.tmp, f"{name}.tif"), size=64, bands=bands, dtype=dtype)
        layer = QgsRasterLayer(uri, name, provider)
        assert layer.isValid(), name
        QgsProject.instance().addMapLayer(layer)
        self.addCleanup(QgsProject.instance().removeMapLayer, layer.id())
        self.view.layer_refresh_button.click()
        self.view.layer_combo.setCurrentIndex(self.view.layer_combo.findData(layer.id()))
        return layer

    def test_with_every_band_at_its_default_the_job_reads_the_layers_own_bands(self):
        self._select_new_layer("four bands", 4)
        self.assertEqual(tuple(run_view(self.view).input.bands), (1, 2, 3, 4))
        self.view.band_r_combo.setCurrentIndex(self.view.band_r_combo.findData(4))
        self.assertEqual(tuple(run_view(self.view).input.bands), (4, 2, 3))

    def test_a_default_band_the_layer_lacks_stops_the_run_with_the_reason(self):
        self._select_new_layer("one band", 1)
        self.view.band_r_combo.setCurrentIndex(self.view.band_r_combo.findData(1))
        requests = []
        self.view._create_job_runner = fake_runner(requests)
        with mock.patch.object(inference_widget_module.QMessageBox, "warning") as warning:
            self.view.infer_button.click()
            pump()
        self.assertEqual(requests, [])
        self.assertFalse(self.view._running)
        (_parent, title, text), _ = warning.call_args
        self.assertEqual(title, "Inference not started")
        self.assertIn("green band 2 and blue band 3", text)
        self.assertIn(text, self.view.status_label.text())

    def test_band_choices_are_disabled_with_the_reason_when_the_job_runs_on_the_map_as_drawn(self):
        # A rendered input holds the bands the layer's symbology draws, so no band choice can reach the job:
        # the selectors are disabled with the reason under them, the job takes no band mapping, and the
        # choice applies again once the input is read from the file. Before, the selectors stayed enabled
        # and the job dropped the choice without a word.
        combos = (self.view.band_r_combo, self.view.band_g_combo, self.view.band_b_combo)
        note = self.view.band_mapping_note
        for combo, band in zip(combos, (3, 2, 1)):
            combo.setCurrentIndex(combo.findData(band))
        self._select_new_layer("sixteen bit", 4, gdal.GDT_UInt16)
        self.assertEqual(([c.isEnabled() for c in combos], note.isHidden()), ([True] * 3, True))
        self.view.sam_style_checkbox.setChecked(True)  # a SAM-style model on a raster that is not 8-bit
        self.assertEqual([c.isEnabled() for c in combos], [False] * 3)
        self.assertEqual((note.isHidden(), note.text()), (False, inference_job_module.RENDERED_SAM_NOTE))
        self.assertEqual([c.currentData() for c in combos], [3, 2, 1])  # kept for a native input
        request = run_view(self.view)
        self.assertEqual((request.input.mode, tuple(request.input.bands)), ("rendered", (1, 2, 3)))
        self.assertNotIn("band_mapping", self.view.inference_settings)
        self.assertNotIn("band_mapping", self.view.model_info)  # the Saved entry records no mapping for it
        self.view.sam_style_checkbox.setChecked(False)
        self.assertEqual(([c.isEnabled() for c in combos], note.isHidden()), ([True] * 3, True))
        request = run_view(self.view)
        self.assertEqual((request.input.mode, tuple(request.input.bands)), ("native", (3, 2, 1)))

        # A layer GDAL cannot read (an XYZ web map; nothing fetches its tiles here)
        self._select_new_layer("web map", 1, uri="type=xyz&url=http://127.0.0.1:9/%7Bz%7D/%7Bx%7D/%7By%7D.png"
                                                 "&zmin=0&zmax=19", provider="wms")
        self.assertEqual([c.isEnabled() for c in combos], [False] * 3)
        self.assertEqual((note.isHidden(), note.text()), (False, inference_job_module.RENDERED_LAYER_NOTE))
        self.assertIn("symbology", note.text())
        self.assertEqual(run_view(self.view).input.mode, "rendered")
        self.assertNotIn("band_mapping", self.view.inference_settings)
        self.view.layer_combo.setCurrentIndex(self.view.layer_combo.findData(self.plugin.layer.id()))
        self.assertEqual(([c.isEnabled() for c in combos], note.isHidden()), ([True] * 3, True))

    def test_with_sam_style_a_band_choice_reads_the_file_or_stops_with_the_reason(self):
        # A SAM-style model on an 8-bit raster reads the file when the job reads three bands. With every band
        # at its default on a 4-band raster it runs on the map as drawn and the note says so; the selectors
        # stay enabled, since a choice makes the job read the file. A chosen band the layer lacks stops the
        # run with the reason; before, the job ran on the map as drawn and dropped the choice.
        combos = (self.view.band_r_combo, self.view.band_g_combo, self.view.band_b_combo)
        note = self.view.band_mapping_note
        self.view.sam_style_checkbox.setChecked(True)
        self._select_new_layer("four bands", 4)
        self.assertEqual([c.isEnabled() for c in combos], [True] * 3)
        self.assertEqual((note.isHidden(), note.text()),
                         (False, inference_job_module.SAM_DEFAULT_BANDS_NOTE.format(count=4)))
        self.assertEqual(run_view(self.view).input.mode, "rendered")
        self.assertNotIn("band_mapping", self.view.inference_settings)
        self.view.band_r_combo.setCurrentIndex(self.view.band_r_combo.findData(3))
        self.assertTrue(note.isHidden())
        request = run_view(self.view)
        self.assertEqual((request.input.mode, tuple(request.input.bands)), ("native", (3, 2, 3)))

        self._select_new_layer("one band", 1)
        self.view.band_r_combo.setCurrentIndex(self.view.band_r_combo.findData(1))
        requests = []
        self.view._create_job_runner = fake_runner(requests)
        with mock.patch.object(inference_widget_module.QMessageBox, "warning") as warning:
            self.view.infer_button.click()
            pump()
        self.assertEqual(requests, [])
        (_parent, title, text), _ = warning.call_args
        self.assertEqual(title, "Inference not started")
        self.assertIn("green band 2 and blue band 3", text)

    def test_sam_thresholds_reach_the_request(self):
        self.view.sam_style_checkbox.setChecked(True)
        toolbar = self.view.sam_toolbar_widget
        toolbar.conf_threshold_slider.setValue(300)
        toolbar.mask_threshold_slider.setValue(700)
        self.assertEqual((toolbar.conf_threshold_label.text(), toolbar.mask_threshold_label.text()), ("0.300", "0.700"))
        toolbar.text_input.setText("field")
        request = run_view(self.view)
        self.assertEqual((request.options.get("sam_conf_threshold"), request.options.get("sam_mask_threshold")),
                         ("0.3", "0.7"))
        self.assertEqual(request.prompts.text, "field")

    def test_sam_clear_and_undo(self):
        self.view.sam_style_checkbox.setChecked(True)
        toolbar = self.view.sam_toolbar_widget
        canvas = self.plugin.canvas

        def press(tool, x, y):
            tool.canvasPressEvent(QgsMapMouseEvent(canvas, QEvent.Type.MouseButtonPress, QPoint(x, y),
                                                   Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                                                   Qt.KeyboardModifier.NoModifier))

        press(toolbar.positive_tool, 40, 40)
        press(toolbar.positive_tool, 60, 60)
        press(toolbar.negative_tool, 80, 80)
        toolbar.undo_action.trigger()
        _points, labels = toolbar.point_storage.get_points_and_labels()
        self.assertEqual(labels.tolist(), [1, 1])
        toolbar.bbox_storage.set_rect(canvas.getCoordinateTransform().toMapCoordinates(10, 10),
                                      canvas.getCoordinateTransform().toMapCoordinates(50, 50))
        toolbar.text_input.setText("field")
        toolbar.clear_action.trigger()
        self.assertEqual(toolbar.point_storage.get_points_and_labels(), (None, None))
        self.assertIsNone(toolbar.bbox_storage.get_bbox())
        self.assertEqual(toolbar.text_input.text(), "")
        self.assertIsNone(run_view(self.view).prompts)  # nothing left to send


class ChipSizeLockTest(unittest.TestCase):
    """The inference view's chip size follows the class picked on the Local tab (CONTRACTS.md decision 50):
    a catalog class that takes one chip size only sets it and locks the spin box with a note, and the
    job runs that size; another class (Back, then that class) opens the view unlocked."""

    def setUp(self):
        self.plugin = Plugin()
        self.addCleanup(self.plugin.close)
        # A run records the selection in the Saved tab's registry (QGIS settings of this process):
        # put back what was there, so SurfaceGateTest's Saved tab stays as the other cases leave it.
        settings = self.plugin.ui.plugin_settings
        self.addCleanup(settings.set_model_registry, settings.model_registry())
        self.weights = os.path.join(self.plugin.tmp, "weights.pt")
        with open(self.weights, "wb") as fh:
            fh.write(b"a state dict the view never loads")

    def open_class(self, model_class):
        """Select ``model_class`` with the weights file on the Local tab, as a user does; the view."""

        self.plugin.ui.show_panel()
        workflow = self.plugin.ui.workflow_manager
        if workflow.inference_widget is not None:
            workflow.inference_widget.back_button.click()
            pump()
        local = workflow.model_selector.local_widget
        local.model_class_selector.set_selected_class(model_class)
        self.assertEqual(local.model_class_selector.get_selected_class(), model_class)
        local.file_path.setText(self.weights)
        local.select_button.setEnabled(True)
        local.select_button.click()
        pump()
        view = workflow.inference_widget
        self.assertIsNotNone(view, "no inference view after the selection")
        view._populate_layer_combo()
        view.layer_combo.setCurrentIndex(view.layer_combo.findData(self.plugin.layer.id()))
        view.capture_mode_combo.setCurrentIndex(view.capture_mode_combo.findData("layer_full"))
        return view

    def test_a_fixed_size_class_locks_the_chip_size_and_another_class_unlocks_it(self):
        view = self.open_class("torchvision:vit_b_16")  # no worker is ready: src/model_catalog.json
        spin, note = view.chip_spin, view.chip_size_note
        self.assertEqual((spin.value(), spin.isReadOnly()), (224, True))
        self.assertFalse(note.isHidden())
        self.assertEqual(note.text(), "torchvision / vit_b_16 takes only 224 x 224 chips.")
        spin.setFocus()
        for key in (Qt.Key.Key_Up, Qt.Key.Key_PageDown, Qt.Key.Key_Backspace, Qt.Key.Key_9):
            QTest.keyClick(spin, key)
        self.assertEqual(spin.value(), 224)  # the keys change nothing
        request = run_view(view)
        self.assertEqual((request.tiling.chip_width, request.tiling.chip_height), (224, 224))
        self.assertEqual(request.model.model_class, "torchvision:vit_b_16")

        view = self.open_class("torchvision:resnet18")  # takes any chip size
        spin, note = view.chip_spin, view.chip_size_note
        self.assertFalse(spin.isReadOnly())
        self.assertTrue(note.isHidden())
        self.assertEqual(spin.value(), 512)  # the default chip size
        spin.setValue(96)
        self.assertEqual(run_view(view).tiling.chip_width, 96)

    def test_the_ready_workers_sizes_decide(self):
        caps = {"instance_model_classes": "", "stream_context_version": "1",
                "pytorch_model_classes": "torchvision:resnet18,torchvision:vit_b_16",
                "pytorch_model_input_sizes": "torchvision:resnet18=96"}
        self.plugin.ui._worker_supervisor = SimpleNamespace(state=READY, ready_info=SimpleNamespace(capabilities=caps),
                                                            stop=lambda *a, **k: True)
        view = self.open_class("torchvision:resnet18")
        self.assertEqual((view.chip_spin.value(), view.chip_spin.isReadOnly()), (96, True))
        self.assertEqual(view.chip_size_note.text(), "torchvision / resnet18 takes only 96 x 96 chips.")
        view = self.open_class("torchvision:vit_b_16")  # this worker lists no size for it
        self.assertFalse(view.chip_spin.isReadOnly())
        self.assertTrue(view.chip_size_note.isHidden())


class QuickLabelsLinkTest(unittest.TestCase):
    def setUp(self):
        self.plugin = Plugin()
        self.addCleanup(self.plugin.close)

    def test_configure_item_opens_the_settings(self):
        ui = self.plugin.ui
        ui.show_quick_labels_panel()
        pump(0.3)
        combo = ui.quick_labels_widget.model_combo
        index = combo.findText("Configure...")
        self.assertGreater(index, 0)
        opened = []
        with mock.patch.object(plugin_settings_dialog.PluginSettingsDialog, "exec",
                               lambda dialog: opened.append(dialog) or 0):
            combo.activated.emit(index)
        self.assertEqual(len(opened), 1)
        self.assertIsInstance(opened[0], plugin_settings_dialog.PluginSettingsDialog)
        opened[0].deleteLater()
        self.assertNotEqual(combo.currentText(), "Configure...")  # the previous model stays selected


if __name__ == "__main__":
    unittest.main()
