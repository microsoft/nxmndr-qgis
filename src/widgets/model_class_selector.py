# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIntValidator
from qgis.PyQt.QtWidgets import (
    QComboBox,
    QCompleter,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import style
from ..model_selection import (
    CONSTRUCTOR_ARGUMENTS,
    catalog_class_arguments,
    class_label,
    offered_model_classes,
)

# The combo offers the model classes the backend serves
# (model_selection.offered_model_classes: the PyTorch model catalog, and Ultralytics YOLO
# when the worker environment has ultralytics; or the ready worker's share of them) after a
# first item that means no class, for an
# ONNX file. Items show class_label ("torchvision / resnet50"); their data is the canonical
# identifier the worker resolves ("torchvision:resnet50", "ultralytics_yolo"), which
# get_selected_class() returns.
#
# The combo is editable: typing filters the list (a QCompleter that matches anywhere in a
# label, ignoring case), and Enter or a click picks. Text that is an offered label or
# identifier (any case) selects that class; any other text is refused with the reason
# (class_error); there is no free-text class. A class that takes num_classes or
# in_channels shows an optional field for each; an empty field leaves the value to the
# server, which infers it from the weights file.
NO_CLASS_TEXT = "Select model class..."
FILTER_HINT = "Type part of a name to filter"
ARGUMENT_LABELS = {"num_classes": "Classes (num_classes):", "in_channels": "Input bands (in_channels):"}
ARGUMENT_HINT = "from the weights file"
ARGUMENT_TIPS = {
    "num_classes": "Number of classes the checkpoint was trained with. Empty: the server reads it from the weights file.",
    "in_channels": "Number of input bands the checkpoint takes. Empty: the server reads it from the weights file.",
}
INT_MAX = 2**31 - 1


class ModelClassSelector(QWidget):
    def __init__(self, parent=None, classes=None):
        super().__init__(parent)
        style.apply_plugin_styles(self)
        outer = QVBoxLayout(self)
        self.setLayout(outer)
        row = QHBoxLayout()
        self.label = QLabel("Model class:")
        self.label.setStyleSheet(style.control_label_style())
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo.setStyleSheet(style.combo_box_style())
        self.combo.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(12)
        combo_view = self.combo.view()
        if combo_view is not None and combo_view.minimumWidth() < 220:
            combo_view.setMinimumWidth(220)
        self.combo.lineEdit().setPlaceholderText(FILTER_HINT)
        self.completer = QCompleter(self.combo.model(), self.combo)
        self.completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.combo.setCompleter(self.completer)
        self.combo.addItem(NO_CLASS_TEXT)
        row.addWidget(self.label)
        row.addWidget(self.combo)
        outer.addLayout(row)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(style.caption_style("#b00020"))
        self.error_label.setHidden(True)
        outer.addWidget(self.error_label)

        grid = QGridLayout()
        self.argument_labels = {}
        self.argument_edits = {}
        for line, key in enumerate(CONSTRUCTOR_ARGUMENTS):
            label = QLabel(ARGUMENT_LABELS[key])
            label.setStyleSheet(style.control_label_style())
            edit = QLineEdit()
            edit.setValidator(QIntValidator(1, INT_MAX, edit))
            edit.setPlaceholderText(ARGUMENT_HINT)
            edit.setToolTip(ARGUMENT_TIPS[key])
            grid.addWidget(label, line, 0)
            grid.addWidget(edit, line, 1)
            self.argument_labels[key] = label
            self.argument_edits[key] = edit
        self.num_classes_edit = self.argument_edits["num_classes"]
        self.in_channels_edit = self.argument_edits["in_channels"]
        outer.addLayout(grid)

        self.combo.currentIndexChanged.connect(self._on_index_changed)
        self.combo.lineEdit().editingFinished.connect(self._on_editing_finished)
        self.set_offered_classes(offered_model_classes(None) if classes is None else classes)

    # ------------------------------------------------------------------ offered classes

    def set_offered_classes(self, classes):
        """Offer ``classes`` after the no-class item; keep the current choice if it is still offered."""
        current = self.get_selected_class()
        self.combo.blockSignals(True)
        try:
            while self.combo.count() > 1:
                self.combo.removeItem(1)
            for name in classes:
                self.combo.addItem(class_label(name), name)
            index = self.combo.findData(current) if current else -1
            self.combo.setCurrentIndex(index if index > 0 else 0)
            self.combo.setEditText(self.combo.itemText(self.combo.currentIndex()))
        finally:
            self.combo.blockSignals(False)
        self._show_error("")
        self._update_arguments()

    def offered_classes(self):
        return tuple(self.combo.itemData(i) for i in range(1, self.combo.count()))

    # ------------------------------------------------------------------ the typed text

    def _resolve(self, text):
        """``(index, reason)``: the item ``text`` names (0 for no class), or -1 and why not."""
        typed = (text or "").strip()
        if not typed or typed == NO_CLASS_TEXT:
            return 0, ""
        key = typed.casefold()
        for i in range(1, self.combo.count()):
            if self.combo.itemText(i).casefold() == key or str(self.combo.itemData(i)).casefold() == key:
                return i, ""
        return -1, (f"No offered model class is named {typed!r}. Type part of a name and pick a class "
                    "from the list, or clear the field for an ONNX file.")

    def commit(self):
        """Select the class the typed text names, or show why the text is refused; True when selected."""
        index, reason = self._resolve(self.combo.currentText())
        if index < 0:
            self._show_error(reason)
            return False
        if index != self.combo.currentIndex():
            self.combo.setCurrentIndex(index)
        self.combo.setEditText(self.combo.itemText(index))
        self._show_error("")
        self._update_arguments()
        return True

    def class_error(self):
        """Why the typed text names no offered class, or "" when it names one (or none, for ONNX)."""
        return self._resolve(self.combo.currentText())[1]

    def get_selected_class(self):
        index, _reason = self._resolve(self.combo.currentText())
        return self.combo.itemData(index) if index > 0 else None

    def set_selected_class(self, class_name):
        idx = self.combo.findData(class_name) if class_name else 0
        if idx < 0:
            idx = self.combo.findText(class_name)
        if idx >= 0:
            self.combo.setCurrentIndex(idx)
            self.combo.setEditText(self.combo.itemText(idx))
            self._show_error("")
            self._update_arguments()

    # ------------------------------------------------------------------ constructor arguments

    def constructor_arguments(self):
        """``{argument: text}`` of the filled fields the selected class takes (ModelSpec metadata)."""
        arguments = {}
        for key in catalog_class_arguments(self.get_selected_class()):
            text = self.argument_edits[key].text().strip()
            if text:
                arguments[key] = text
        return arguments

    def _update_arguments(self):
        taken = catalog_class_arguments(self.get_selected_class())
        for key in CONSTRUCTOR_ARGUMENTS:
            self.argument_labels[key].setHidden(key not in taken)
            self.argument_edits[key].setHidden(key not in taken)

    # ------------------------------------------------------------------ signals

    def _on_index_changed(self, _index):
        for edit in self.argument_edits.values():
            edit.clear()  # the values belonged to the previous class
        self._show_error("")
        self._update_arguments()

    def _on_editing_finished(self):
        popup = self.completer.popup()
        if popup is not None and popup.isVisible():
            return  # Enter on the filtered list: the completer picks the highlighted class next
        self.commit()

    def _show_error(self, text):
        self.error_label.setText(text)
        self.error_label.setHidden(not text)
