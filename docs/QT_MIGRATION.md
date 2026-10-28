# Qt5/Qt6 compatibility rules

Owner: the qt-ui area (`OWNERSHIP.md`). Plugin code imports Qt only through `qgis.PyQt`. These rules cover the other constructs that work only in Qt5. `scripts/release_check.py` runs the repository-wide check as a release gate.

## Evidence and status

- **Qt5:** on QGIS 3.44.9 (Qt 5.15.18, PyQt 5.15.10), every "both" form below resolves and has the same value as the Qt5 form. `from qgis.PyQt.QtGui import QAction` is valid in both generations: on Qt5 the QGIS shim `qgis/PyQt/QtGui.py` re-exports `QAction` from `QtWidgets`.
- **Source for the Qt6 rules:** the QGIS wiki guide linked from the QGIS 4.0 changelog, "Plugin migration to be compatible with Qt5 and Qt6" (https://github.com/qgis/QGIS/wiki/Plugin-migration-to-be-compatible-with-Qt5-and-Qt6): scoped enums, `QAction` moved to `QtGui`, and the metadata rule quoted in "Supported QGIS versions" below.
- **Qt6:** the Qt6 lane (QGIS 4.2.3, Qt 6.8.2, PyQt 6.9.0) runs `tst/unit/qt` and `tst/integration/qt` in CI, inside the full suite (`docs/HARNESS.md` section 2).

## Rules

1. **Imports.** Only `qgis.PyQt.*`, never `PyQt5`/`PyQt6`. Take `QAction`, `QActionGroup` and `QShortcut` from `qgis.PyQt.QtGui` (their Qt6 home).
2. **Enums.** Always write the enum type: `Class.EnumType.MEMBER`. PyQt6 has no unscoped members. Common cases in this repository:

   | Qt5 only | Both |
   |---|---|
   | `Qt.AlignTop`, `Qt.AlignLeft`, `Qt.AlignCenter` | `Qt.AlignmentFlag.AlignTop` (same pattern) |
   | `Qt.Checked` | `Qt.CheckState.Checked` (see rule 5) |
   | `Qt.RightDockWidgetArea` | `Qt.DockWidgetArea.RightDockWidgetArea` |
   | `Qt.ScrollBarAlwaysOff` | `Qt.ScrollBarPolicy.ScrollBarAlwaysOff` |
   | `Qt.PointingHandCursor`, `Qt.CrossCursor` | `Qt.CursorShape.PointingHandCursor` |
   | `Qt.WA_StyledBackground`, `Qt.WA_Hover` | `Qt.WidgetAttribute.WA_StyledBackground` |
   | `Qt.ToolTipRole`, `Qt.UserRole` | `Qt.ItemDataRole.ToolTipRole` |
   | `Qt.TextSelectableByMouse`, `Qt.RichText` | `Qt.TextInteractionFlag.TextSelectableByMouse`, `Qt.TextFormat.RichText` |
   | `Qt.Horizontal`, `Qt.LeftButton` | `Qt.Orientation.Horizontal`, `Qt.MouseButton.LeftButton` |
   | `QSizePolicy.Expanding` | `QSizePolicy.Policy.Expanding` |
   | `QComboBox.AdjustToMinimumContentsLengthWithIcon`, `QComboBox.InsertAtTop` | `QComboBox.SizeAdjustPolicy.…`, `QComboBox.InsertPolicy.InsertAtTop` |
   | `QDialog.Accepted` | `QDialog.DialogCode.Accepted` |
   | `QDialogButtonBox.Ok`, `QMessageBox.Ok`, `QMessageBox.ActionRole` | `QDialogButtonBox.StandardButton.Ok`, `QMessageBox.StandardButton.Ok`, `QMessageBox.ButtonRole.ActionRole` |
   | `QFileDialog.ShowDirsOnly`, `QScrollArea.NoFrame` | `QFileDialog.Option.ShowDirsOnly`, `QFrame.Shape.NoFrame` |
   | `QPainter.Antialiasing` | `QPainter.RenderHint.Antialiasing` |
   | `QImage.Format_RGBA8888` | `QImage.Format.Format_RGBA8888` |
   | `QgsWkbTypes.LineGeometry`, `QgsWkbTypes.PolygonGeometry` | `Qgis.GeometryType.Line`, `Qgis.GeometryType.Polygon` |
   | `QgsMapLayer.RasterLayer` | `Qgis.LayerType.Raster` |
   | `QgsMapLayerProxyModel.RasterLayer`, `QgsMapLayerComboBox.RasterLayer` | `Qgis.LayerFilter.RasterLayer` (the second form does not exist in 3.44.9 at all) |
   | `QgsVertexMarker.ICON_CIRCLE` | `QgsVertexMarker.IconType.ICON_CIRCLE` |
   | `QgsTask.CanCancel`, `QgsVectorFileWriter.NoError`, `QgsVectorFileWriter.CreateOrOverwriteFile` | `QgsTask.Flag.CanCancel`, `QgsVectorFileWriter.WriterError.NoError`, `QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteFile` |
   | `QgsRasterBandStats.Min`, `QgsContrastEnhancement.StretchToMinimumMaximum` | `QgsRasterBandStats.Stats.Min`, `QgsContrastEnhancement.ContrastEnhancementAlgorithm.StretchToMinimumMaximum` |
   | `QMessageBox.Information`, `QEvent.HoverEnter` | `QMessageBox.Icon.Information`, `QEvent.Type.HoverEnter` |

   Combining flags with `|` works on scoped members in both generations.
3. **No bare ints for enum arguments.** PyQt6 rejects them. Example: `QgsMessageLog.logMessage(msg, tag, level=2)` becomes `level=Qgis.MessageLevel.Critical`.
4. **Modal dialogs.** `dialog.exec()`, not `exec_()`. Compare the result with `QDialog.DialogCode.Accepted`.
5. **Check boxes.** `stateChanged(int)` compared with `Qt.Checked` is never true in PyQt6 (an int does not equal an enum member there). Connect `toggled(bool)` instead, or read `isChecked()`.
6. **Mouse positions.** In a map tool use `QgsMapMouseEvent.originalMapPoint()` (map units) or `originalPixelPoint()`, not `toMapCoordinates(event.pos())`. For a plain `QMouseEvent` use `qt_compat.mouse_event_point(event)` (`position().toPoint()` in Qt6, `pos()` in Qt5).
7. **Field types.** `QgsField(name, QVariant.Int)` becomes `QgsField(name, QMetaType.Type.Int)` (`QMetaType` from `qgis.PyQt.QtCore`); `QVariant.String` is `QMetaType.Type.QString`, `QVariant.LongLong` is `QMetaType.Type.LongLong`, `QVariant.Double` and `QVariant.Bool` are `QMetaType.Type.Double` and `QMetaType.Type.Bool`. On 3.44.9 each gives a field of the same `type()` as the `QVariant` form.
8. **Image buffers.** Take the format as `QImage.Format.Format_RGBA8888`; read pixels with `ptr = img.constBits(); ptr.setsize(img.sizeInBytes())` and `numpy.frombuffer(ptr, numpy.uint8)`. The harness's `qimage_to_array` does this; it runs on the Qt5 and the Qt6 lanes.
9. **Threads.** Only the main thread creates or changes layers, `QgsProject`, widgets and canvas items. Cross-thread results arrive through a signal connected with `Qt.ConnectionType.QueuedConnection` to a slot of a `QObject` that lives on the main thread. `qt_compat.is_main_thread()` checks it.
10. **Deleted wrappers.** After unload a Python wrapper can outlive its C++ object. Guard late callbacks with `qt_compat.is_deleted(obj)`.

## How to audit a file

Run the audit in QGIS's own Python (it resolves every `Class.NAME` against the installed bindings):

```
arch -arm64 /Applications/QGIS.app/Contents/MacOS/python -B tst/unit/qt/_qt_audit.py src/widgets/your_file.py
```

It prints `direct-binding`, `exec_`, `unscoped-enum`, `unknown-attribute` and `qvariant-type` findings per line and exits 1 when there is any. `tst/unit/qt/_qt_case_audit.py` runs it over every file `OWNERSHIP.md` lists for the qt-ui area. Rules 3, 5, 6, 8 and 9 need a reading of the code; the audit cannot decide them.

With QGIS 3.44.9's bindings, the audit exits 0 over every `src/` file. `scripts/release_check.py --qgis-python <QGIS python>` runs it over every `src/` file as a release gate, beside the `(from|import) PyQt[56]` grep.

## Supported QGIS versions (decision)

`qgisMinimumVersion=3.40`, `qgisMaximumVersion=4.99`.

- **Why 3.40.** It is the oldest QGIS whose bindings the code was checked against (QGIS-LTR 3.40.5, below). Nothing older was checked, so nothing older is advertised. The code uses scoped QGIS enums (`Qgis.GeometryType`, `Qgis.LayerType`, `Qgis.LayerFilter`, `Qgis.MessageLevel`) and `QgsField(name, QMetaType.Type)`. All resolve on 3.44.9. With QGIS-LTR 3.40.5's own bindings (macOS x86_64, Python 3.9.5, Qt 5.15.2), the audit resolved every scoped name used in `src/`, and every `src/` file compiled under its Python 3.9. No lane runs QGIS 3.40: there is no official QGIS 3.40 image, and the QGIS-LTR 3.40.5 macOS build exits with SIGSEGV under `QT_QPA_PLATFORM=offscreen` before Python starts (`HARNESS.md` section 2). The plugin has not run on 3.40, so the 3.40 claim is untested.
- **Why 4.99.** The QGIS wiki guide: "If your plugin targets more than one major QGIS version (e.g. both QGIS 3 and 4), you must explicitly set `qgisMaximumVersion` in `metadata.txt`, for example: `qgisMaximumVersion=4.99`". The same guide says `supportsQt6=True` is no longer needed, so it is not added.
- **Cost.** Users of QGIS 3.22 to 3.38, which the earlier plugin (commit 83a4d91) advertised, do not see the plugin in the plugin manager. 3.40 and the 4.x releases other than 4.2.3 are the claim of this decision, not tested facts (the tested lanes: `HARNESS.md` section 2).
- **Where it is recorded.** Here, and in `metadata.txt`.
