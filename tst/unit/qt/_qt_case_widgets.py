# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Smoke tests for chunk 6's panels and toolbars after the Qt5/Qt6 audit.

Runs in QGIS's own Python (test_qt_cases.py). Covers what constructs on a pristine
QGIS: the SAM toolbar and its map tools (QgsMapMouseEvent.originalMapPoint in place of
toMapCoordinates(event.pos())) and the Geo-SAM text prompt toolbar. The inference view itself imports chunk 3's and chunk 4's modules, which still
need PIL and nxmndr at module scope, so it is not constructed here.
"""

import unittest
from unittest import mock

from _qt_support import register_plugin_package

register_plugin_package()

from qgis.testing import start_app  # noqa: E402

APP = start_app()

from qgis.core import QgsCoordinateReferenceSystem, QgsRectangle  # noqa: E402
from qgis.gui import QgisInterface, QgsMapCanvas, QgsMapMouseEvent  # noqa: E402
from qgis.PyQt.QtCore import QEvent, QPoint, Qt  # noqa: E402
from qgis.PyQt.QtWidgets import QApplication, QMainWindow  # noqa: E402

from nxmndr_qgis.widgets.geo_sam_prompt_toolbar import GeoSamPromptToolbar  # noqa: E402
from nxmndr_qgis.widgets.sam_toolbar import SAMToolbar  # noqa: E402


def _canvas():
    canvas = QgsMapCanvas()
    canvas.resize(200, 200)
    canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
    canvas.setExtent(QgsRectangle(0, 0, 200, 200))
    canvas.show()
    QApplication.processEvents()
    return canvas


def _mouse(canvas, kind, x, y):
    return QgsMapMouseEvent(
        canvas, kind, QPoint(x, y), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )


class SamToolbarTest(unittest.TestCase):
    def setUp(self):
        self.canvas = _canvas()
        self.window = QMainWindow()
        self.iface = mock.Mock(spec=QgisInterface)
        self.iface.mapCanvas.return_value = self.canvas
        self.iface.mainWindow.return_value = self.window
        self.toolbar = SAMToolbar(self.iface)
        self.toolbar.initialize_tools()

    def tearDown(self):
        self.toolbar.cleanup()

    def test_point_tools_store_map_points_and_labels(self):
        expected = self.canvas.getCoordinateTransform().toMapCoordinates(50, 60)
        self.toolbar.positive_tool.canvasPressEvent(_mouse(self.canvas, QEvent.Type.MouseButtonPress, 50, 60))
        self.toolbar.negative_tool.canvasPressEvent(_mouse(self.canvas, QEvent.Type.MouseButtonPress, 120, 30))
        points, labels = self.toolbar.point_storage.get_points_and_labels()
        self.assertEqual(labels.tolist(), [1, 0])
        self.assertAlmostEqual(points[0][0], expected.x())
        self.assertAlmostEqual(points[0][1], expected.y())

    def test_rect_tool_draws_a_box(self):
        tool = self.toolbar.rect_tool
        tool.canvasPressEvent(_mouse(self.canvas, QEvent.Type.MouseButtonPress, 20, 20))
        tool.canvasMoveEvent(_mouse(self.canvas, QEvent.Type.MouseMove, 80, 90))
        tool.canvasReleaseEvent(_mouse(self.canvas, QEvent.Type.MouseButtonRelease, 80, 90))
        a = self.canvas.getCoordinateTransform().toMapCoordinates(20, 20)
        b = self.canvas.getCoordinateTransform().toMapCoordinates(80, 90)
        box = self.toolbar.bbox_storage.get_bbox()
        expected = [min(a.x(), b.x()), min(a.y(), b.y()), max(a.x(), b.x()), max(a.y(), b.y())]
        for got, want in zip(box, expected):
            self.assertAlmostEqual(got, want)

    def test_actions_are_checkable_qactions(self):
        from qgis.PyQt.QtGui import QAction

        for action in (self.toolbar.positive_action, self.toolbar.negative_action, self.toolbar.bbox_action):
            self.assertIsInstance(action, QAction)
            self.assertTrue(action.isCheckable())


class PanelsConstructTest(unittest.TestCase):
    def test_geo_sam_prompt_toolbar(self):
        toolbar = GeoSamPromptToolbar()
        self.assertEqual(toolbar.text_prompt.count(), 4)

    def test_quick_labels_panel_constructs_without_pil_cv2_rasterio_or_nxmndr(self):
        # wave2-chunk-5 [1], wave2-chunk-6 [6], wave2-prep [3]: pristine QGIS ships no PIL or
        # cv2 (an import would fail here), and rasterio and nxmndr must not load either.
        import sys

        from nxmndr_qgis.plugin_settings import PluginSettings
        from nxmndr_qgis.widgets.quick_labels_widget import QuickLabelsWidget

        settings = PluginSettings(credential_vault=mock.Mock())
        iface = mock.Mock(spec=QgisInterface)
        iface.mapCanvas.return_value = _canvas()
        widget = QuickLabelsWidget(iface=iface, settings=settings, worker_supervisor=lambda: None)
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in ("PIL", "cv2", "rasterio", "nxmndr"))
        self.assertEqual(loaded, [])
        # QT_MIGRATION rule 5 (wave2-chunk-6 [6]): the options persist through toggled(bool).
        previous = (settings.quick_labels_align_output(), settings.quick_labels_vectorize_output())
        self.addCleanup(settings.set_quick_labels_align_output, previous[0])
        self.addCleanup(settings.set_quick_labels_vectorize_output, previous[1])
        for checkbox, read in ((widget.alignment_checkbox, settings.quick_labels_align_output),
                               (widget.vectorize_checkbox, settings.quick_labels_vectorize_output)):
            for value in (not checkbox.isChecked(), checkbox.isChecked()):
                checkbox.setChecked(value)
                self.assertIs(read(), value)

    def test_hugging_face_login_and_model_registry_load_without_nxmndr(self):
        # wave2-chunk-6 [5]: Settings' Hugging Face login and the Model Browser on pristine QGIS.
        import sys

        from nxmndr_qgis import model_registry  # noqa: F401
        from nxmndr_qgis.widgets.huggingface import HuggingFaceLoginDialog

        dialog = HuggingFaceLoginDialog(None)
        self.assertFalse(dialog.isVisible())
        self.assertEqual(sorted(m for m in sys.modules if m.split(".")[0] in ("nxmndr", "huggingface_hub", "torch")), [])


class OpenAILoginDialogTest(unittest.TestCase):
    """The Authentication tab's Log in to OpenAI dialog: a key field, OK and Cancel."""

    def setUp(self):
        from nxmndr_qgis.widgets.openai_login_dialog import OpenAILoginDialog

        self.dialog = OpenAILoginDialog(None)
        self.addCleanup(self.dialog.deleteLater)
        self.received = []
        self.dialog.token_received.connect(self.received.append)

    def button(self, which):
        from qgis.PyQt.QtWidgets import QDialogButtonBox

        return self.dialog.button_box.button(getattr(QDialogButtonBox.StandardButton, which))

    def test_ok_is_enabled_only_while_a_key_is_entered(self):
        from qgis.PyQt.QtWidgets import QLineEdit

        self.assertEqual(self.dialog.windowTitle(), "OpenAI Login")
        self.assertTrue(self.dialog.isModal())
        self.assertEqual(self.dialog.key_edit.echoMode(), QLineEdit.EchoMode.Password)
        self.assertEqual(self.dialog.key_edit.placeholderText(), "sk-...")
        self.assertFalse(self.button("Ok").isEnabled())
        self.dialog.key_edit.setText("   ")
        self.assertFalse(self.button("Ok").isEnabled())
        self.dialog.key_edit.setText("sk-test")
        self.assertTrue(self.button("Ok").isEnabled())
        self.dialog.key_edit.clear()
        self.assertFalse(self.button("Ok").isEnabled())

    def test_ok_emits_the_trimmed_key(self):
        from qgis.PyQt.QtWidgets import QDialog

        self.dialog.key_edit.setText("  sk-test-SENTINEL  ")
        self.button("Ok").click()
        self.assertEqual(self.received, ["sk-test-SENTINEL"])
        self.assertEqual(self.dialog.result(), QDialog.DialogCode.Accepted)

    def test_cancel_emits_nothing(self):
        from qgis.PyQt.QtWidgets import QDialog

        self.dialog.key_edit.setText("sk-test-SENTINEL")
        self.button("Cancel").click()
        self.assertEqual(self.received, [])
        self.assertEqual(self.dialog.result(), QDialog.DialogCode.Rejected)


if __name__ == "__main__":
    unittest.main()
