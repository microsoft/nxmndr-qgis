# Qt5/Qt6 migration recipe for plugin owners (chunk 6)

Branch `rebuild/chunk-6`, 2026-09-27. Spec: `qgis-rebuild-plan.md` revision 5, chunk 6. Chunk 0 already rewrote every `PyQt5` import to `qgis.PyQt` (`558dc70`). This recipe is for the remaining Qt5-only constructs. Chunk 6 applied it to every file it owns; the other owners apply it to theirs. Chunk 8 turns the repository-wide check into a merge gate.

## Evidence and status

- **Verified** on pristine QGIS 3.44.9 (Qt 5.15.18, PyQt 5.15.10, macOS arm64), this session: every "both" form below resolves and has the same value as the Qt5 form; `QDialog.exec` exists; `QDialog.DialogCode.Accepted == 1`; `QgsField("a", QMetaType.Type.Int)` builds an integer field; the QGIS shim `qgis/PyQt/QtGui.py` re-exports `QAction` from `QtWidgets` when `QT_VERSION < 0x060000`, and `qgis/PyQt/QtWidgets.py` carries the matching Qt6 block (`from PyQt6.QtGui import QAction ...`), so `from qgis.PyQt.QtGui import QAction` is valid in both generations.
- **Source for the Qt6 rules:** the QGIS wiki guide linked from the QGIS 4.0 changelog, "Plugin migration to be compatible with Qt5 and Qt6" (https://github.com/qgis/QGIS/wiki/Plugin-migration-to-be-compatible-with-Qt5-and-Qt6, read 2026-09-27): scoped enums, `QAction` moved to `QtGui`, and the metadata rule quoted in "Supported QGIS versions" below.
- **Not verified:** nothing here ran on Qt6. No QGIS 4 host exists on this machine. Chunk 7's Qt6 lane must run `tst/unit/qt` and `tst/integration/qt` there. (Later: both run on the Qt6 lane, QGIS 4.2.3 with PyQt 6.9.0, inside the full suite since qgis-headless run 36439946764; `docs/rebuild/HARNESS.md` section 2.)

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
8. **Image buffers.** Take the format as `QImage.Format.Format_RGBA8888`; read pixels with `ptr = img.constBits(); ptr.setsize(img.sizeInBytes())` and `numpy.frombuffer(ptr, numpy.uint8)`. Chunk 7's `qimage_to_array` does this on Qt5; on Qt6 it is inferred, not run.
9. **Threads.** Only the main thread creates or changes layers, `QgsProject`, widgets and canvas items. Cross-thread results arrive through a signal connected with `Qt.ConnectionType.QueuedConnection` to a slot of a `QObject` that lives on the main thread. `qt_compat.is_main_thread()` checks it.
10. **Deleted wrappers.** After unload a Python wrapper can outlive its C++ object. Guard late callbacks with `qt_compat.is_deleted(obj)`.

## How to audit a file

Run the audit in QGIS's own Python (it resolves every `Class.NAME` against the installed bindings):

```
arch -arm64 /Applications/QGIS.app/Contents/MacOS/python -B tst/unit/qt/_qt_audit.py src/widgets/your_file.py
```

It prints `direct-binding`, `exec_`, `unscoped-enum`, `unknown-attribute` and `qvariant-type` findings per line and exits 1 when there is any. `tst/unit/qt/_qt_case_audit.py` runs it over every chunk-6 file listed in `OWNERSHIP.md`. Rules 3, 5, 6, 8 and 9 need a reading of the code; the audit cannot decide them.

## Findings in files other owners hold (audit at this branch)

**Status at `rebuild/chunk-8` (integrator):** every finding below is fixed. `tst/unit/qt/_qt_audit.py` over all 87 `src/` files exits 0 with QGIS 3.44.9's bindings and with QGIS-LTR 3.40.5's bindings, and `scripts/release_check.py --qgis-python <QGIS python>` runs it as the repository-wide merge gate beside the `(from|import) PyQt[56]` grep. The table records the state at `rebuild/chunk-6`.

| Owner | File | Findings |
|---|---|---|
| 2 | `src/runtime/qt.py` | 178: `loop.exec_` as a fallback after `getattr(loop, "exec", None)`; harmless, `exec` exists in PyQt5 5.15 |
| 3 | `src/widgets/inference_job.py` | 486 `QgsMapLayer.RasterLayer`; 797 `QgsRasterBandStats.Max`, `.Min` |
| 3 | `src/widgets/inference_worker.py` | 95 `QgsTask.CanCancel`; 147 `QgsMapLayer.RasterLayer`; 934 `QgsContrastEnhancement.StretchToMinimumMaximum`; 1528, 1593 `QgsVectorFileWriter.NoError`; 1481, 1713, 1714 `QVariant.String`/`Double` field types |
| 3 | `src/widgets/quick_labels_raster.py` | 170, 172 `QVariant.LongLong`/`Int` field types; 217 `QgsVectorFileWriter.CreateOrOverwriteFile`; 226 `QgsVectorFileWriter.NoError` |
| 3 | `src/widgets/segmentation/snic_segmenter.py` | 289-291 `QVariant.Int`/`Double`/`Bool` field types |
| 4 | `src/widgets/azure/azure_aifoundry_widget.py` | 355 `Qt.AlignCenter`; 610-611 `QSizePolicy`, `QComboBox` size policy; 721-728 `QMessageBox.Information`, `.ActionRole`, `.Ok`; 729 `exec_()` |
| 4 | `src/widgets/huggingface/huggingface.py` | 307 `Qt.AlignLeft`; 311 `Qt.ScrollBarAlwaysOff`; 317 `QSizePolicy` |
| 4 | `src/widgets/model_class_selector.py` | 25-26 `QSizePolicy`, `QComboBox` size policy |
| 4 | `src/widgets/previous_models_widget.py` | 39, 59, 66, 158 `QSizePolicy`; 54, 147 `Qt.AlignLeft`/`AlignCenter`; 58 `Qt.ScrollBarAlwaysOff`; 60 `QScrollArea.NoFrame` |
| 4 | `src/widgets/search_result.py` | 16 findings: `Qt.WA_StyledBackground`, `Qt.PointingHandCursor`, `Qt.WA_Hover`, `QSizePolicy`, `Qt.LeftButton`, `QEvent` types (lines 60-206) |
| 5 | `src/widgets/azure/azure_login_dialog.py` | 149, 157 `Qt.RichText`; 159, 165 `Qt.TextBrowserInteraction`, `TextSelectableBy*`; 169 `QDialogButtonBox.Close` |
| 5 | `src/widgets/plugin_settings_dialog.py` | 77 `QDialogButtonBox.Ok`/`Cancel`; 693, 704 `QFileDialog.ShowDirsOnly` |
| 5 | `src/widgets/quick_labels_widget.py` | 120, 125 `Qt.Checked` (rule 5; fixed in the wiring pass with `toggled(bool)`); 307, 319 `QgsMapLayerProxyModel.RasterLayer`/`VectorLayer`; 420 `QSizePolicy`; 439 `Qt.AlignCenter` |

## Supported QGIS versions (decision)

`qgisMinimumVersion=3.40`, `qgisMaximumVersion=4.99`.

- **Why 3.40.** It is the oldest lane in the plan's required matrix (chunk 7: QGIS 3.40.x Qt5, 3.44.x Qt5, 4.latest Qt6, macOS arm64 3.44.x). The plan says not to keep 3.22 only because the old metadata had it, and no lane tests anything older than 3.40, so nothing older is advertised. The code now uses scoped QGIS enums (`Qgis.GeometryType`, `Qgis.LayerType`, `Qgis.LayerFilter`, `Qgis.MessageLevel`) and `QgsField(name, QMetaType.Type)`. All resolve on 3.44.9. The QGIS 3.40 API reference lists `Qgis.GeometryType` and `Qgis.LayerFilter`; the others were not confirmed for 3.40 (the reference page was read only in part). The 3.40 lane is the proof, and it does not run yet (Docker daemon off here; chunk 7's lane definitions have placeholders). **[chunk 8]** With QGIS-LTR 3.40.5's own bindings (the x86_64 macOS bundle on the development machine, Python 3.9.5, Qt 5.15.2), the audit resolves every scoped name used in `src/` (`Qgis.LayerType`, `Qgis.LayerFilter`, `QgsRasterBandStats.Stats`, `QMetaType.Type` and the Qt enums), and every `src/` file compiles under its Python 3.9. That build exits with SIGSEGV under `QT_QPA_PLATFORM=offscreen` before Python starts, with or without the plugin, so the plugin never ran on 3.40.
- **Why 4.99.** The QGIS wiki guide: "If your plugin targets more than one major QGIS version (e.g. both QGIS 3 and 4), you must explicitly set `qgisMaximumVersion` in `metadata.txt`, for example: `qgisMaximumVersion=4.99`". The same guide says `supportsQt6=True` is no longer needed, so it is not added.
- **Cost.** Users of QGIS 3.22 to 3.38 no longer see the plugin in the plugin manager. Until chunk 7's 3.40 and Qt6 lanes pass, 3.40 and 4.x are the claim of this decision, not tested facts.
- **Where it is recorded.** Here, and in `metadata.txt` (applied in the wiring pass, branch `rebuild/wiring`, from chunk 6's interface request [7]).
