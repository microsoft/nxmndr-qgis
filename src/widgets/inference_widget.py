# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import os
from typing import Optional, Tuple

from qgis.PyQt.QtCore import pyqtSignal, Qt, QTimer, QUrl
from qgis.PyQt.QtGui import QDesktopServices, QColor, QPainter, QPen
from qgis.PyQt.QtWidgets import (
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QProgressBar,
    QHBoxLayout,
    QSpinBox,
    QComboBox,
    QCheckBox,
    QGroupBox,
    QMessageBox,
    QFrame,
    QGridLayout,
    QSizePolicy,
)

from qgis.core import Qgis, QgsProject
from qgis.gui import QgsCollapsibleGroupBox

from .. import style
from ..contracts import ContractError, OutputRef
from ..inference.io import (
    attach_job_outputs,
    attach_provisional_output,
    detach_provisional_outputs,
    style_provisional_layer,
)
from ..qgis_logging import get_qgis_logger
from ..model_registry import ModelRegistry, ModelUsageRegistryMixin
from ..model_selection import (
    HIDDEN_TASKS,
    ULTRALYTICS_YOLO,
    class_label,
    normalize_selection,
    required_input_size,
    shown_task_label,
)
from ..provider_registry import populate_provider_combo
from .inference_worker import DEFAULT_TASK, JobRunner
from .huggingface import build_hf_card_info, extract_hf_token
from .inference_controller import InferenceController
from .inference_job import SAM_DEFAULT_BANDS_NOTE, InferenceJobMixin, JobBuildError
from .tiling import TileStatusLegend, TileStatusPresenter, TilingOverlay
from .sam_toolbar import SAMToolbar

logger = get_qgis_logger("nxmndr.inference_widget")


# The hidden tasks stay listed so that HIDDEN_TASKS alone decides what the combo offers and
# what the model cards call a stored task.
TASK_CHOICES = [
    (value, label)
    for value, label in (
        ("object_detection", "Object Detection"),
        ("segmentation", "Segmentation"),
        ("embedding", "Embedding Generation"),
    )
    if value not in HIDDEN_TASKS
]

EMBEDDING_TASK_VALUES = {"embedding"}
# Why "Return embeddings" is off for an instance model: the server fails every tile of an
# ultralytics_yolo request that asks for embeddings (CONTRACTS.md 2.9 and decision 49).
INSTANCE_MODEL_EMBEDDINGS_TOOLTIP = (
    "Ultralytics YOLO models return instance masks without embeddings; "
    "the server fails every tile of a request that asks for them."
)
# Why the chip size is locked for a catalog class that takes one chip size only: the server
# fails every tile of another size (CONTRACTS.md 2.6, decision 50).
FIXED_CHIP_SIZE_NOTE = "{model} takes only {size} x {size} chips."
# The status line while a local job waits for its worker to start. No tile is sent before the worker
# is ready, so the job has no progress to show, and a cold start took 42 s on an Apple M4 Max (97 s
# with the CPU and disk throttled).
WORKER_STARTING_STATUS = "Starting the local worker..."


class SelectedModelCard(QWidget):
    """Compact summary card for the currently selected model."""

    def __init__(self, info=None, parent=None):
        super().__init__(parent)
        self._info = {}
        self._url = None
        self._bg_color = QColor("#2f3645")
        self._border_color = QColor("#4f5d75")
        self.setObjectName("selectedModelCard")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._build_ui()
        if info:
            self.update_info(info)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(6)

        self.setStyleSheet(
            f"""
            #selectedModelTitle {{
                color: #ffffff;
                font-weight: 600;
                font-size: {style.BASE_FONT_PX}px;
            }}
            #selectedModelMeta {{
                color: #e1e6f3;
                font-size: {style.SMALL_FONT_PX}px;
            }}
            #selectedModelStats {{
                color: #b7c2d8;
                font-size: {style.SMALL_FONT_PX}px;
            }}
            #selectedModelDescription {{
                color: #d3daeb;
                font-size: {style.SMALL_FONT_PX}px;
            }}
            QPushButton#selectedModelLink {{
                color: #1d2333;
                background-color: #dce4ff;
                border-radius: 7px;
                padding: 6px 22px;
                font-size: {style.BUTTON_FONT_PX}px;
            }}
            QPushButton#selectedModelLink:hover {{
                background-color: #c6d4ff;
            }}
            """
        )

        self.title_label = QLabel()
        self.title_label.setObjectName("selectedModelTitle")
        layout.addWidget(self.title_label)

        self.meta_label = QLabel()
        self.meta_label.setObjectName("selectedModelMeta")
        self.meta_label.setWordWrap(True)
        self.meta_label.hide()
        layout.addWidget(self.meta_label)

        self.stats_label = QLabel()
        self.stats_label.setObjectName("selectedModelStats")
        self.stats_label.hide()
        layout.addWidget(self.stats_label)

        self.desc_label = QLabel()
        self.desc_label.setObjectName("selectedModelDescription")
        self.desc_label.setWordWrap(True)
        self.desc_label.hide()
        layout.addWidget(self.desc_label)

        layout.addSpacing(4)

        self.open_button = QPushButton("Open Model Card")
        self.open_button.setObjectName("selectedModelLink")
        self.open_button.clicked.connect(self._open_url)
        self.open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_button.hide()

        button_row = QHBoxLayout()
        button_row.setContentsMargins(0, 0, 0, 0)
        button_row.addStretch(1)
        button_row.addWidget(self.open_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)

    def update_info(self, info=None):
        self._info = info or {}

        name = str(self._info.get("name") or "").strip() or "Selected model"
        self.title_label.setText(name)

        pipeline = str(self._info.get("pipeline") or "").strip()
        if pipeline:
            self.meta_label.setText(f"Pipeline: {pipeline}")
            self.meta_label.show()
        else:
            self.meta_label.hide()

        stats_parts = []
        downloads = self._info.get("downloads")
        if downloads not in (None, ""):
            try:
                stats_parts.append(f"Downloads: {int(downloads):,}")
            except (ValueError, TypeError):
                stats_parts.append(f"Downloads: {downloads}")
        likes = self._info.get("likes")
        if likes not in (None, ""):
            try:
                stats_parts.append(f"Likes: {int(likes):,}")
            except (ValueError, TypeError):
                stats_parts.append(f"Likes: {likes}")
        stats_text = " | ".join(stats_parts)
        self.stats_label.setText(stats_text)
        self.stats_label.setVisible(bool(stats_text))

        source_label = str(self._info.get("source_label") or "").strip()
        description = str(self._info.get("description") or "").strip()
        extra_lines = []
        if source_label:
            extra_lines.append(f"Source: {source_label}")
        if description:
            first_line = description.splitlines()[0]
            if len(first_line) > 200:
                first_line = first_line[:197].rstrip() + "..."
            extra_lines.append(first_line)

        if extra_lines:
            self.desc_label.setText("\n".join(extra_lines))
            self.desc_label.show()
        else:
            self.desc_label.hide()

        self._url = str(self._info.get("url") or "").strip() or None
        self.open_button.setVisible(bool(self._url))

    def _open_url(self) -> None:
        if not self._url:
            return
        QDesktopServices.openUrl(QUrl(self._url))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(0, 0, -1, -1)
        painter.setPen(QPen(self._border_color, 1))
        painter.setBrush(self._bg_color)
        painter.drawRoundedRect(rect, 8, 8)
        super().paintEvent(event)


class InferenceWidget(InferenceJobMixin, ModelUsageRegistryMixin, QWidget):
    """Widget controlling model inference with run/cancel and back navigation."""

    # Reusing existing signal; emitting empty string on back navigation.
    model_selected = pyqtSignal(str)
    back_requested = pyqtSignal()
    registry_updated = pyqtSignal()

    # Researcher dial: reload and repaint the result layers of a running job at most every
    # 200 ms (CONTRACTS.md decision 51). A human notices tiles arriving on the scale of
    # hundreds of milliseconds, and a repaint of a large raster costs tens of milliseconds;
    # one flush applies the latest state of every output marked since the previous one.
    PROVISIONAL_REFRESH_MS = 200

    def __init__(
        self,
        model_info,
        parent=None,
        iface=None,
        settings=None,
        model_registry: Optional[ModelRegistry] = None,
        worker_supervisor=None,
        worker_capabilities=None,
    ):
        super().__init__(parent)
        self.logger = get_qgis_logger("nxmndr.InferenceWidget")
        # Callable returning the local worker's supervisor (created on first use, ui.py).
        self.worker_supervisor = worker_supervisor
        # Callable returning the ready local worker's Capabilities, or None (ui.py).
        self.worker_capabilities = worker_capabilities
        self.model_info = model_info
        # Separate inference settings (do not mutate original model_info)
        self.inference_settings = {}
        capture_mode_default = model_info.get("capture_mode") or "center_1024"
        self.inference_settings["capture_mode"] = str(capture_mode_default)

        # Add HuggingFace token from settings if available
        if settings:
            hf_token = extract_hf_token(settings, self.inference_settings)
            if hf_token:
                self.inference_settings["huggingface_token"] = hf_token

        inferred_task = (
            model_info.get("task_type")
            or model_info.get("task")
            or model_info.get("pipeline")
        )
        normalized_task = self._normalize_task_value(
            str(inferred_task) if inferred_task else None
        )
        if normalized_task:
            self.inference_settings["task_type"] = normalized_task
            self.inference_settings["pipeline"] = normalized_task
        embeddings_source = model_info.get("return_embeddings")
        if embeddings_source is None:
            embeddings_source = self.inference_settings.get("return_embeddings")
        if embeddings_source is None and normalized_task in EMBEDDING_TASK_VALUES:
            embeddings_source = True
        # An instance model (Ultralytics YOLO) never gets return_embeddings (decision 49).
        self._instance_model = self._is_instance_model(model_info)
        self._initial_return_embeddings = self._coerce_bool(embeddings_source) and not self._instance_model
        self._return_embeddings_user_set = (
            model_info.get("return_embeddings") is not None
        )
        self.return_embeddings_checkbox = None
        tiling_info = {}
        if isinstance(model_info.get("tiling"), dict):
            tiling_info = dict(model_info.get("tiling"))
        self._band_mapping_default = self._parse_band_mapping(
            tiling_info.get("band_mapping")
            or model_info.get("band_mapping")
            or self.inference_settings.get("band_mapping")
        )
        self._stride_default = self._parse_int_single(
            tiling_info.get("stride")
            or model_info.get("stride")
            or self.inference_settings.get("stride")
        )
        self._chip_size_default = self._parse_int_single(
            tiling_info.get("chip_size")
            or model_info.get("chip_size")
            or self.inference_settings.get("chip_size")
        )
        # A catalog class that takes one chip size only gets that size, locked (decision 50).
        self._model_class = self._selected_model_class(model_info)
        self._required_chip_size = self._read_required_chip_size(self._model_class)
        if self._required_chip_size:
            self._chip_size_default = self._required_chip_size
        self.band_mapping_group = None
        self.band_r_combo = None
        self.band_g_combo = None
        self.band_b_combo = None
        self.band_mapping_note = None
        self.stride_group = None
        self.stride_spin = None
        self.chip_group = None
        self.chip_spin = None
        self.chip_size_note = None
        self._band_comboboxes: list[Tuple[str, QComboBox]] = []
        self._current_layer = None
        self._tiling_overlay = None  # type: Optional[TilingOverlay]
        self._tiling_overlay_canvas = None
        # Tile status of the current or last job (legend + overlay); created in init_ui.
        self.tile_legend = None  # type: Optional[TileStatusLegend]
        self._tile_presenter = None  # type: Optional[TileStatusPresenter]
        self.backend = None
        self.iface = iface  # QGIS interface reference

        # SAM toolbar widget
        self.sam_toolbar_widget = None
        self.model = None
        self.controller: Optional[InferenceController] = None
        self._running = False
        self.settings = settings
        self.model_registry = model_registry
        self.provider_map = {}
        self._current_layer_name = None
        # The current job's status line once its tiles run (the worker start shows its own).
        self._running_status = ""
        # Name prefix of the current job's result layers: "<input layer name> <model basename>".
        self._job_layer_prefix = ""
        # The current job's outputs (contracts.OutputRef), once the controller attaches them.
        self._job_outputs = ()
        # Result layers shown while their job runs (decision 51): job ID -> output path ->
        # {"layer_id", "role", "info" (latest output_progress message), "styled" (its renderer's)}.
        # The layers belong to the project; this registry outlives the overlay (hide/show).
        self._provisional = {}
        self._provisional_dirty = set()  # (job_id, path) to reload at the next flush
        self._provisional_timer = QTimer(self)
        self._provisional_timer.setSingleShot(True)
        self._provisional_timer.setInterval(self.PROVISIONAL_REFRESH_MS)
        self._provisional_timer.timeout.connect(self._flush_provisional)
        self.card_info = self._build_card_info(self.model_info)
        self.model_card = None
        self.init_ui()

    def _initialize_tiling_controls(self) -> None:
        self._refresh_band_mapping_choices()
        self._set_band_mapping_values(self._band_mapping_default)

        if self.stride_group is not None and self.stride_spin:
            # Get resolved stride value and set it
            _, stride_pair = self._get_tiling_pixels()
            self.stride_spin.setValue(stride_pair[0])

        if self.chip_group is not None and self.chip_spin:
            # Get resolved chip value and set it
            chip_pair, _ = self._get_tiling_pixels()
            self.chip_spin.setValue(chip_pair[0])

        self._update_tiling_overlay()
        self._update_tiling_display_defaults()

    def _update_tiling_display_defaults(self) -> None:
        chip_pair, stride_pair = self._get_tiling_pixels()
        self._update_spin_auto_display(self.chip_spin, chip_pair[0])
        self._update_spin_auto_display(self.stride_spin, stride_pair[0])

    def _update_spin_auto_display(
        self, spin: Optional[QSpinBox], fallback: int
    ) -> None:
        if spin is None:
            return
        fallback_value = None
        try:
            fallback_value = max(1, int(fallback)) if fallback else None
        except Exception:
            fallback_value = None
        text = str(fallback_value) if fallback_value else ""
        if spin.specialValueText() != text:
            spin.setSpecialValueText(text)
        if fallback_value and spin.minimum() == 0 and spin.value() == 0:
            try:
                editor = spin.lineEdit()
            except Exception:
                editor = None
            if editor is not None:
                editor.setText(text)

    def _refresh_band_mapping_choices(self, layer=None) -> None:
        if not self._band_comboboxes:
            return

        if layer is None:
            layer = self._get_selected_layer()

        entries: list[Tuple[int, str]] = []
        if layer and layer.isValid():
            try:
                band_count = int(layer.bandCount() or 0)
            except Exception:
                band_count = 0
            for idx in range(1, band_count + 1):
                label = None
                try:
                    raw = layer.bandName(idx)
                    label = str(raw).strip() if raw is not None else ""
                except Exception:
                    label = ""
                label = label or f"Band {idx}"
                entries.append((idx, f"{label} ({idx})"))

        if not entries:
            entries = [(1, "Band 1 (1)"), (2, "Band 2 (2)"), (3, "Band 3 (3)")]

        # The run resolves a default channel to this same band (_collect_tiling_settings).
        default_mapping = self._default_bands()

        label_lookup = {idx: text for idx, text in entries}

        for name, combo in self._band_comboboxes:
            if combo is None:
                continue
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            preferred_value = default_mapping.get(name)
            preferred_label = None
            if preferred_value is not None:
                preferred_label = label_lookup.get(int(preferred_value))
                if not preferred_label:
                    preferred_label = f"Band {preferred_value}"
            if not preferred_label and entries:
                preferred_label = entries[0][1]
            auto_text = f"{preferred_label} - default" if preferred_label else "Default"
            combo.addItem(auto_text, None)
            for idx, text in entries:
                combo.addItem(text, idx)
            if current is not None:
                target_idx = combo.findData(current)
                if target_idx >= 0:
                    combo.setCurrentIndex(target_idx)
                else:
                    combo.setCurrentIndex(0)
            else:
                combo.setCurrentIndex(0)
            combo.blockSignals(False)

    def _set_band_mapping_values(self, mapping: Optional[dict]) -> None:
        if not self._band_comboboxes:
            return
        mapping = mapping or {}
        for name, combo in self._band_comboboxes:
            if combo is None:
                continue
            target = mapping.get(name)
            combo.blockSignals(True)
            if target is not None:
                index = combo.findData(int(target))
                combo.setCurrentIndex(index if index >= 0 else 0)
            else:
                combo.setCurrentIndex(0)
            combo.blockSignals(False)

    def _on_tiling_group_collapsed(self, collapsed: bool) -> None:
        overlay = self._ensure_tiling_overlay()
        if overlay is None:
            return
        if not self._job_displayed():
            # The toggle governs the preview grid only; a displayed job keeps its tiles.
            overlay.set_tiles_visible(not collapsed)
        self._update_tiling_overlay()

    def _job_displayed(self) -> bool:
        """True while the overlay shows a job's tiles (running or finished, until reset)."""
        return self._tile_presenter is not None and self._tile_presenter.board is not None

    def _on_tiling_group_toggled(self, checked: bool) -> None:
        collapsed_attr = getattr(self.tiling_group, "isCollapsed", None)
        if callable(collapsed_attr):
            try:
                collapsed = bool(collapsed_attr())
            except Exception:
                collapsed = not checked
        else:
            collapsed = not checked
        self._on_tiling_group_collapsed(collapsed)

    def _ensure_tiling_overlay(self) -> Optional[TilingOverlay]:
        if self._tiling_overlay is not None:
            return self._tiling_overlay
        if not self.iface or not hasattr(self.iface, "mapCanvas"):
            return None
        try:
            canvas = self.iface.mapCanvas()
        except Exception:
            canvas = None
        if canvas is None:
            return None
        self._tiling_overlay = TilingOverlay(canvas, parent=self)
        self._tiling_overlay_canvas = canvas
        try:
            canvas.extentsChanged.connect(self._update_tiling_overlay)
        except Exception:
            pass
        if self._tile_presenter is not None:
            # A recreated overlay (after hide/show) repaints the job's current states.
            self._tile_presenter.attach_overlay(self._tiling_overlay)
        return self._tiling_overlay

    def _dispose_tiling_overlay(self) -> None:
        overlay = self._tiling_overlay
        canvas = self._tiling_overlay_canvas
        if canvas is not None:
            try:
                canvas.extentsChanged.disconnect(self._update_tiling_overlay)
            except Exception:
                pass
        self._tiling_overlay_canvas = None
        self._tiling_overlay = None
        if overlay is not None:
            try:
                overlay.deactivate()
            except Exception:
                pass
            overlay.deleteLater()

    def _on_tiling_settings_changed(self, *args) -> None:  # noqa: ANN002 - Qt signals
        """Layer, capture area, chip, stride, band choice or SAM-style changed: a finished job's display
        gives way to the preview."""
        if not self._running and self._tile_presenter is not None and self._tile_presenter.board is not None:
            self._tile_presenter.reset()
        self._update_tiling_overlay()

    def _tiling_group_collapsed(self) -> bool:
        collapsed = True
        group = getattr(self, "tiling_group", None)
        if group is not None:
            collapsed_attr = getattr(group, "isCollapsed", None)
            if callable(collapsed_attr):
                try:
                    collapsed = bool(collapsed_attr())
                except Exception:
                    collapsed = True
            elif hasattr(group, "isCheckable"):
                try:
                    collapsed = not bool(group.isChecked())
                except Exception:
                    collapsed = True
        return collapsed

    def _update_band_mapping_state(self) -> None:
        """Enable the band selectors when a band choice can reach the job; else disable them, keeping their
        values for a layer read from its file, and say why under them."""

        note = self.band_mapping_note
        if note is None:
            return
        layer = self._get_selected_layer()
        if layer is not None and layer.type() != Qgis.LayerType.Raster:
            layer = None
        reason = self._rendered_input_reason(layer)
        for _name, combo in self._band_comboboxes:
            combo.setEnabled(reason is None)
        if reason is None and self._layer_needs_rendered_input(layer):
            # A SAM-style model on an 8-bit raster without three bands to read: a choice reads the file,
            # so the selectors stay enabled.
            reason = SAM_DEFAULT_BANDS_NOTE.format(count=layer.bandCount())
        note.setText(reason or "")
        note.setVisible(bool(reason))

    def _update_tiling_overlay(self, *args) -> None:  # noqa: ANN002 - Qt signals
        # Every change that can switch the input between the file and the rendered map (layer, band
        # choice, SAM-style) redraws the preview through here, so the band selectors follow it too.
        self._update_band_mapping_state()
        self._update_tiling_display_defaults()
        overlay = self._ensure_tiling_overlay()
        if overlay is None:
            return
        if self._job_displayed():
            # A job is displayed: its tiles come from the job, not from the preview settings,
            # and they stay visible whether or not the Tiling options group is expanded.
            overlay.set_tiles_visible(True)
            return
        layer = self._get_selected_layer()
        if layer is None or layer.type() != Qgis.LayerType.Raster:
            overlay.clear()
            return
        # The tiles a run would submit now: the same manifest the job builds (chunk 3).
        manifest = self.preview_manifest(layer, self._current_capture_mode(), max_tiles=overlay.MAX_CHIPS)
        overlay.show_preview(manifest)
        overlay.set_tiles_visible(not self._tiling_group_collapsed())

    def _current_capture_mode(self) -> str:
        """The capture mode a run would use now (``_prepare_run_settings`` reads the same)."""

        combo = getattr(self, "capture_mode_combo", None)
        value = combo.currentData() if combo is not None else None
        return str(value or self.inference_settings.get("capture_mode") or "center_1024")

    @staticmethod
    def _selected_model_class(model_info) -> str:
        """The selection's model class ("" when the payload names no usable model)."""

        try:
            return normalize_selection(model_info or {}).model_class
        except ContractError:
            return ""

    def _read_required_chip_size(self, model_class: str) -> Optional[int]:
        """The chip size ``model_class`` requires: the ready worker's Capabilities, else
        src/model_catalog.json (``model_selection.required_input_size``); read once, when the
        view opens."""

        capabilities = None
        if callable(self.worker_capabilities):
            try:
                capabilities = self.worker_capabilities()
            except Exception as exc:  # the frozen sizes apply
                self.logger.warning("Could not read the local worker's capabilities: %s", exc)
        return required_input_size(model_class, capabilities)

    def _apply_chip_size_lock(self) -> None:
        """Set the chip size to the selected class's required size and lock it with a note,
        or leave it free for a class without one (decision 50)."""

        spin, note = self.chip_spin, self.chip_size_note
        if spin is None or note is None:
            return
        size = self._required_chip_size
        if size:
            text = FIXED_CHIP_SIZE_NOTE.format(model=class_label(self._model_class), size=size)
            spin.setValue(size)
            spin.setReadOnly(True)
            spin.setToolTip(text)
            note.setText(text)
            note.show()
        else:
            spin.setReadOnly(False)
            spin.setToolTip("")
            note.clear()
            note.hide()

    @staticmethod
    def _is_instance_model(model_info) -> bool:
        """Whether the selection is an Ultralytics YOLO instance model."""

        try:
            return normalize_selection(model_info or {}).model_class == ULTRALYTICS_YOLO
        except ContractError:
            return False

    def _apply_return_embeddings_setting(self, value, mark_user: bool) -> None:
        coerced = self._coerce_bool(value) and not self._instance_model
        if mark_user:
            self._return_embeddings_user_set = True
        self.inference_settings["return_embeddings"] = coerced
        if isinstance(self.model_info, dict):
            self.model_info["return_embeddings"] = coerced

    def _on_return_embeddings_toggled(self, checked: bool) -> None:
        self._apply_return_embeddings_setting(checked, mark_user=True)

    def _update_return_embeddings_default(self, task_value: Optional[str]) -> None:
        checkbox = getattr(self, "return_embeddings_checkbox", None)
        if checkbox is None:
            return
        if self._return_embeddings_user_set:
            # Respect user preference once explicitly set.
            self._apply_return_embeddings_setting(checkbox.isChecked(), mark_user=False)
            return
        canonical = self._normalize_task_value(task_value) if task_value else None
        should_enable = canonical in EMBEDDING_TASK_VALUES and not self._instance_model
        current_state = checkbox.isChecked()
        if current_state == should_enable:
            self._apply_return_embeddings_setting(current_state, mark_user=False)
            return
        signals_blocked = checkbox.blockSignals(True)
        try:
            checkbox.setChecked(should_enable)
        finally:
            checkbox.blockSignals(signals_blocked)
        self._apply_return_embeddings_setting(should_enable, mark_user=False)

    # ---------- Lifecycle / Cleanup ----------
    def cleanup(self):
        """Stop threads and clear references (important for plugin reload)."""
        self._dispose_tiling_overlay()

        # Stop controller-managed thread/worker; events still queued are ignored.
        if self.controller:
            try:
                self.controller.shutdown()
            except Exception:
                pass
            self.controller = None
        # A job that never reaches its terminal event here deletes its files: its layers go now.
        self._provisional_timer.stop()
        for job_id in list(self._provisional):
            self._detach_provisional(job_id)

        self.backend = None
        self.model = None

        # Clean up SAM toolbar
        if self.sam_toolbar_widget:
            try:
                self.sam_toolbar_widget.cleanup()
                if self.iface:
                    # Use mainWindow().removeToolBar() instead of iface.removeToolBar()
                    self.iface.mainWindow().removeToolBar(self.sam_toolbar_widget)
                self.sam_toolbar_widget.deleteLater()
            except (RuntimeError, TypeError):
                pass
            self.sam_toolbar_widget = None

    def closeEvent(self, event):  # noqa: N802 (Qt override)
        self.cleanup()
        super().closeEvent(event)

    def showEvent(self, event):  # noqa: N802 (Qt override)
        super().showEvent(event)
        self._update_tiling_overlay()

    def hideEvent(self, event):  # noqa: N802 (Qt override)
        self._dispose_tiling_overlay()
        super().hideEvent(event)

    # ---------- UI Setup ----------
    def init_ui(self):
        style.apply_plugin_styles(self)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(16, 16, 16, 16)
        self.layout.setSpacing(12)

        # Header row
        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        self.back_button = QPushButton("< Back")
        self.back_button.clicked.connect(self.on_back_clicked)
        self.back_button.setStyleSheet(style.button_style())
        header_row.addWidget(self.back_button)
        header_row.addStretch(1)
        self.layout.addLayout(header_row)

        # Model card section
        if self.card_info:
            self.model_card = self._create_model_card(self.card_info)
            if self.model_card:
                self.model_section_label = QLabel("Selected Model")
                self.model_section_label.setStyleSheet(
                    style.compose_styles(
                        style.color_rule("#2f3648"),
                        style.section_title_style(),
                    )
                )
                self.layout.addWidget(self.model_section_label)
                self.layout.addWidget(self.model_card)

        # Inference settings section
        self.settings_section_label = QLabel("Inference Settings")
        self.settings_section_label.setStyleSheet(
            style.compose_styles(
                style.color_rule("#2f3648"),
                style.section_title_style(),
            )
        )
        self.layout.addWidget(self.settings_section_label)
        self.layout.addSpacing(4)

        # Controls frame
        controls_frame = QFrame()
        controls_frame.setObjectName("inferenceControlsFrame")
        controls_frame.setStyleSheet(
            f"""
            #inferenceControlsFrame {{
                background-color: #ffffff;
                border: 1px solid #d9dee7;
                border-radius: 8px;
            }}
            #inferenceControlsFrame QLabel {{
                color: #2f3648;
                font-size: {style.LABEL_FONT_PX}px;
            }}
            """
        )
        controls_layout = QGridLayout(controls_frame)
        controls_layout.setContentsMargins(14, 14, 14, 14)
        controls_layout.setHorizontalSpacing(12)
        controls_layout.setVerticalSpacing(10)

        model_id_full = (
            self.model_info.get("path")
            or self.model_info.get("model_id")
            or self.model_info.get("name")
            or "model"
        )
        self.model_id = os.path.basename(model_id_full)

        self.layer_combo = QComboBox()
        self.layer_combo.setEditable(False)
        self._configure_combo(self.layer_combo, min_chars=14)
        self.layer_combo.currentIndexChanged.connect(self._on_layer_changed)
        self.layer_refresh_button = QPushButton("Refresh")
        self.layer_refresh_button.setFixedWidth(80)
        self.layer_refresh_button.clicked.connect(self._populate_layer_combo)
        self.layer_refresh_button.setToolTip("Reload raster layers from the map")
        self.layer_refresh_button.setStyleSheet(style.button_style())

        layer_label = QLabel("Input")
        layer_label.setBuddy(self.layer_combo)
        controls_layout.addWidget(layer_label, 0, 0)
        controls_layout.addWidget(self.layer_combo, 0, 1, 1, 2)
        controls_layout.addWidget(self.layer_refresh_button, 0, 3)

        self.task_combo = QComboBox()
        self.task_combo.setEditable(False)
        self._configure_combo(self.task_combo, min_chars=12)
        for value, label in TASK_CHOICES:
            self.task_combo.addItem(label, value)
        task_label = QLabel("Task")
        task_label.setBuddy(self.task_combo)
        controls_layout.addWidget(task_label, 1, 0)
        controls_layout.addWidget(self.task_combo, 1, 1, 1, 3)

        self.provider_combo = QComboBox()
        self.provider_combo.setEditable(False)
        self._configure_combo(self.provider_combo, min_chars=12)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        provider_label = QLabel("Provider")
        provider_label.setBuddy(self.provider_combo)
        controls_layout.addWidget(provider_label, 2, 0)
        controls_layout.addWidget(self.provider_combo, 2, 1, 1, 3)

        initial_task_raw = (
            self.inference_settings.get("task_type")
            or self.model_info.get("task_type")
            or self.model_info.get("task")
            or self.model_info.get("pipeline")
            or DEFAULT_TASK
        )
        initial_task = (
            self._normalize_task_value(
                str(initial_task_raw) if initial_task_raw else None
            )
            or DEFAULT_TASK
        )
        if initial_task:
            idx = self.task_combo.findData(initial_task)
            if idx < 0:
                idx = self.task_combo.findData(DEFAULT_TASK)
            if idx >= 0:
                self.task_combo.setCurrentIndex(idx)
        if self.task_combo.currentIndex() < 0 and self.task_combo.count():
            self.task_combo.setCurrentIndex(0)
        self.task_combo.currentIndexChanged.connect(self._on_task_changed)
        self._on_task_changed(self.task_combo.currentIndex())

        self.additional_group = QgsCollapsibleGroupBox("Additional settings")
        self.additional_group.setCollapsed(True)
        self.additional_group.setStyleSheet(
            f"QgsCollapsibleGroupBox {{ background-color: transparent; margin: 10px 0 0 0; padding: 2px 0; border: none; }}"
            f"QgsCollapsibleGroupBox::title {{ margin-left: 18px; padding: 0; font-size: {style.SECTION_TITLE_FONT_PX}px; font-weight: normal; }}"
            f"QgsCollapsibleGroupBox::indicator {{ margin-right: 6px; }}"
        )
        additional_layout = QGridLayout()
        additional_layout.setContentsMargins(12, 16, 12, 4)
        additional_layout.setHorizontalSpacing(12)
        additional_layout.setVerticalSpacing(8)

        self.capture_mode_combo = QComboBox()
        self._configure_combo(self.capture_mode_combo, min_chars=16)
        self.capture_mode_combo.addItem("Viewport center (1024 px)", "center_1024")
        self.capture_mode_combo.addItem("Entire viewport", "viewport_full")
        self.capture_mode_combo.addItem("Full layer extent", "layer_full")
        center_index = self.capture_mode_combo.findData("center_1024")
        if center_index >= 0:
            self.capture_mode_combo.setItemData(
                center_index,
                "Center 1024 px around viewport center",
                Qt.ItemDataRole.ToolTipRole,
            )
        capture_default = self.inference_settings.get("capture_mode", "center_1024")
        capture_index = self.capture_mode_combo.findData(capture_default)
        if capture_index >= 0:
            self.capture_mode_combo.setCurrentIndex(capture_index)
        self.capture_mode_combo.currentIndexChanged.connect(self._on_tiling_settings_changed)
        capture_label = QLabel("Capture area")
        capture_label.setBuddy(self.capture_mode_combo)
        additional_layout.addWidget(capture_label, 0, 0)
        additional_layout.addWidget(self.capture_mode_combo, 0, 1, 1, 3)

        self.return_embeddings_checkbox = QCheckBox("Return embeddings")
        self.return_embeddings_checkbox.setToolTip(
            "Include embedding vectors in the inference results when supported."
        )
        self.return_embeddings_checkbox.setChecked(self._initial_return_embeddings)
        self.return_embeddings_checkbox.setEnabled(not self._instance_model)
        if self._instance_model:
            self.return_embeddings_checkbox.setToolTip(INSTANCE_MODEL_EMBEDDINGS_TOOLTIP)
        self.return_embeddings_checkbox.toggled.connect(
            self._on_return_embeddings_toggled
        )
        self.return_embeddings_checkbox.setStyleSheet(style.control_label_style())
        additional_layout.addWidget(self.return_embeddings_checkbox, 1, 0, 1, 4)

        self.sam_style_checkbox = QCheckBox("SAM-style model")
        self.sam_style_checkbox.setToolTip(
            "Enable if the selected model supports SAM-style interactive prompts."
        )
        self.sam_style_checkbox.setChecked(False)
        self.sam_style_checkbox.setStyleSheet(style.control_label_style())
        self.sam_style_checkbox.toggled.connect(self._toggle_sam_toolbar)
        additional_layout.addWidget(self.sam_style_checkbox, 2, 0, 1, 4)

        # SAM Toolbar - create at top level like Geo-SAM does
        self.sam_toolbar_widget = SAMToolbar(self.iface)
        if self.iface:
            # Add toolbar using same method as Geo-SAM - QGIS will position it correctly
            self.iface.addToolBar(self.sam_toolbar_widget)
            self.sam_toolbar_widget.setVisible(False)

        self.tiling_group = QgsCollapsibleGroupBox("Tiling options")
        self.tiling_group.setCollapsed(True)
        self.tiling_group.setStyleSheet(
            f"QgsCollapsibleGroupBox {{ background-color: transparent; border: none; }}"
            f"QgsCollapsibleGroupBox::title {{ margin-left: 18px; padding: 0; font-size: {style.SECTION_TITLE_FONT_PX}px; font-weight: normal; }}"
            f"QgsCollapsibleGroupBox::indicator {{ margin-right: 6px; }}"
        )
        collapse_signal = getattr(self.tiling_group, "collapsedStateChanged", None)
        if collapse_signal:
            collapse_signal.connect(self._on_tiling_group_collapsed)
        elif hasattr(self.tiling_group, "toggled"):
            try:
                self.tiling_group.toggled.connect(self._on_tiling_group_toggled)
            except Exception:
                pass
        geo_layout = QVBoxLayout()
        geo_layout.setContentsMargins(8, 8, 8, 8)
        geo_layout.setSpacing(10)
        self.tiling_group.setLayout(geo_layout)

        self.band_mapping_group = QGroupBox("Band mapping")
        band_title_style = style.section_title_style("500")
        band_layout = QGridLayout()
        band_layout.setContentsMargins(12, 8, 12, 8)
        band_layout.setHorizontalSpacing(8)
        band_layout.setVerticalSpacing(6)
        self.band_mapping_group.setLayout(band_layout)
        self.band_mapping_group.setStyleSheet(
            f"QGroupBox::title {{ {band_title_style} }}"
        )
        self.band_r_combo = QComboBox()
        self.band_g_combo = QComboBox()
        self.band_b_combo = QComboBox()
        for combo in (self.band_r_combo, self.band_g_combo, self.band_b_combo):
            combo.setEditable(False)
            self._configure_combo(combo, min_chars=10)
        band_layout.addWidget(QLabel("Red band"), 0, 0)
        band_layout.addWidget(self.band_r_combo, 0, 1)
        band_layout.addWidget(QLabel("Green band"), 1, 0)
        band_layout.addWidget(self.band_g_combo, 1, 1)
        band_layout.addWidget(QLabel("Blue band"), 2, 0)
        band_layout.addWidget(self.band_b_combo, 2, 1)
        self.band_mapping_note = QLabel("")
        self.band_mapping_note.setWordWrap(True)
        self.band_mapping_note.setStyleSheet(style.caption_style())
        self.band_mapping_note.hide()
        band_layout.addWidget(self.band_mapping_note, 3, 0, 1, 2)
        self._band_comboboxes = [
            ("red", self.band_r_combo),
            ("green", self.band_g_combo),
            ("blue", self.band_b_combo),
        ]
        for _name, combo in self._band_comboboxes:
            # With a SAM-style model the bands read decide between the file and the rendered map,
            # so a band choice can change the grid the preview shows.
            combo.currentIndexChanged.connect(self._on_tiling_settings_changed)
        geo_layout.addWidget(self.band_mapping_group)

        # Tiling controls layout - chip size and stride side by side
        tiling_controls_layout = QHBoxLayout()
        tiling_controls_layout.setSpacing(12)

        self.chip_group = QGroupBox("Chip size")
        chip_title_style = style.section_title_style("500")
        chip_layout = QGridLayout()
        chip_layout.setContentsMargins(12, 8, 12, 8)
        chip_layout.setHorizontalSpacing(8)
        chip_layout.setVerticalSpacing(6)
        self.chip_group.setLayout(chip_layout)
        self.chip_group.setStyleSheet(f"QGroupBox::title {{ {chip_title_style} }}")
        self.chip_spin = QSpinBox()
        self.chip_spin.setRange(0, 8192)
        self.chip_spin.setSpecialValueText("")
        chip_layout.addWidget(QLabel("Size (px)"), 0, 0)
        chip_layout.addWidget(self.chip_spin, 0, 1)
        self.chip_size_note = QLabel("")
        self.chip_size_note.setWordWrap(True)
        self.chip_size_note.setStyleSheet(style.caption_style())
        self.chip_size_note.hide()
        chip_layout.addWidget(self.chip_size_note, 1, 0, 1, 2)
        tiling_controls_layout.addWidget(self.chip_group)

        self.stride_group = QGroupBox("Stride")
        stride_title_style = style.section_title_style("500")
        stride_layout = QGridLayout()
        stride_layout.setContentsMargins(12, 8, 12, 8)
        stride_layout.setHorizontalSpacing(8)
        stride_layout.setVerticalSpacing(6)
        self.stride_group.setLayout(stride_layout)
        self.stride_group.setStyleSheet(f"QGroupBox::title {{ {stride_title_style} }}")
        self.stride_spin = QSpinBox()
        self.stride_spin.setRange(0, 2048)
        self.stride_spin.setSpecialValueText("")
        stride_layout.addWidget(QLabel("Size (px)"), 0, 0)
        stride_layout.addWidget(self.stride_spin, 0, 1)
        tiling_controls_layout.addWidget(self.stride_group)

        geo_layout.addLayout(tiling_controls_layout)

        for spin in (self.chip_spin, self.stride_spin):
            if spin is not None:
                spin.valueChanged.connect(self._on_tiling_settings_changed)

        geo_layout.addStretch(1)
        additional_layout.addWidget(self.tiling_group, 3, 0, 1, 4)

        additional_layout.setColumnStretch(1, 1)
        additional_layout.setColumnStretch(3, 1)
        self.additional_group.setLayout(additional_layout)
        controls_layout.addWidget(self.additional_group, 3, 0, 1, 4)

        self.infer_button = QPushButton("Run Inference")
        self.infer_button.clicked.connect(self.on_button_clicked)
        self.infer_button.setMinimumWidth(150)
        self.infer_button.setStyleSheet(style.button_style())
        button_row = QHBoxLayout()
        button_row.setContentsMargins(0, 6, 0, 0)
        button_row.addStretch(1)
        button_row.addWidget(self.infer_button)
        button_row.addStretch(1)
        controls_layout.addLayout(button_row, 4, 0, 1, 4)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        controls_layout.addWidget(self.progress_bar, 6, 0, 1, 4)

        # Tile status legend: labels and counts, shown while a job is displayed.
        self.tile_legend = TileStatusLegend(self)
        self.tile_legend.setVisible(False)
        controls_layout.addWidget(self.tile_legend, 8, 0, 1, 4)
        self._tile_presenter = TileStatusPresenter(lambda: self._tiling_overlay, self.tile_legend, parent=self)

        self.status_label = QLabel("")
        self.status_label.setObjectName("inferenceStatusLabel")
        self.status_label.setWordWrap(True)
        caption_rules = style.compose_styles(
            style.color_rule("#3a425a"), style.font_rule(style.CAPTION_FONT_PX)
        )
        self.status_label.setStyleSheet(f"#inferenceStatusLabel {{ {caption_rules} }}")
        self.status_label.setTextInteractionFlags(
            self.status_label.textInteractionFlags() | Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.status_label.hide()
        controls_layout.addWidget(self.status_label, 7, 0, 1, 4)

        controls_layout.setColumnStretch(1, 1)
        controls_layout.setColumnStretch(2, 1)
        controls_layout.setColumnStretch(3, 0)

        self.layout.addWidget(controls_frame)
        self.layout.addStretch(1)

        self.refresh_provider_options()
        self._populate_layer_combo()
        self._update_model_card_provider()
        self._update_capture_mode_state()
        self._initialize_tiling_controls()
        self._apply_chip_size_lock()
        current_task_value = self.task_combo.currentData() if self.task_combo else None
        self._update_return_embeddings_default(current_task_value)
        if self.return_embeddings_checkbox is not None:
            self._apply_return_embeddings_setting(
                self.return_embeddings_checkbox.isChecked(),
                mark_user=self._return_embeddings_user_set,
            )
        self._apply_tiling_config()
        self._on_tiling_group_collapsed(self.tiling_group.isCollapsed())

    def _toggle_sam_toolbar(self, checked: bool):
        """Toggle visibility of SAM prompt toolbar."""
        # toggled(bool), not stateChanged(int): PyQt6's Qt.CheckState never equals an int.
        is_enabled = bool(checked)
        if self.sam_toolbar_widget:
            self.sam_toolbar_widget.setVisible(is_enabled)
            if is_enabled:
                self.sam_toolbar_widget.initialize_tools()
            else:
                self.sam_toolbar_widget.cleanup()
        # A SAM-style model runs on the rendered map when the job cannot read three 8-bit bands from
        # the file, so the checkbox can change the grid the preview shows.
        self._on_tiling_settings_changed()

    # ---------- Model Load (No-op now) ----------
    def load_model(self):  # retained for compatibility
        model_id = (
            self.model_info.get("path")
            or self.model_info.get("model_id")
            or self.model_info.get("name")
        )
        if model_id:
            self._set_status_message("")

    # ---------- Button Handlers ----------
    def on_button_clicked(self):
        if not self._running:
            self.run_inference()
        else:
            self.cancel_inference()

    def run_inference(self):
        # Prepare UI state
        self._populate_layer_combo()
        layer_id = self.layer_combo.currentData()
        layer_name = self.layer_combo.currentText() if layer_id else ""
        if not layer_id:
            QMessageBox.warning(
                self,
                "No raster layer",
                "Select a raster layer before running inference.",
            )
            self.layer_combo.setFocus()
            return
        layer = QgsProject.instance().mapLayer(layer_id)
        if layer is None or not layer.isValid():
            QMessageBox.warning(
                self,
                "Layer unavailable",
                "The selected raster layer could not be found in the project.",
            )
            self.layer_combo.setFocus()
            return

        layer_name = layer.name() or layer_name
        self._current_layer_name = layer_name
        layer_part = layer_name or "selected layer"

        prepared = self._prepare_run_settings(
            layer=layer, layer_id=layer_id, layer_name=layer_name
        )
        if prepared is None:
            return
        (
            capture_mode,
            provider_id,
            provider_label,
            normalized_provider_id,
            registry_label,
        ) = prepared

        # Build the job before the UI switches to "running": a request that cannot be
        # built leaves the view ready for another try (chunk 3 request [1]).
        try:
            request = self._build_inference_request(
                capture_mode=capture_mode,
                layer_id=layer_id,
                layer_name=layer_name,
                provider_id=provider_id,
            )
        except (JobBuildError, ContractError) as exc:
            self._set_status_message(f"Inference not started on {layer_part}: {exc}")
            QMessageBox.warning(self, "Inference not started", str(exc))
            return

        self._register_model_usage(normalized_provider_id, registry_label)
        self._job_layer_prefix = " ".join(part for part in (layer_name, self.model_id) if part)
        self._job_outputs = ()
        status_suffix = f" via {provider_label}" if provider_label else ""
        self._running_status = f"Running inference using {self.model_id} on {layer_part}{status_suffix}..."
        self._set_status_message(self._running_status)
        self.progress_bar.setRange(0, 100)  # a job that ended while its worker started left it busy
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self._running = True
        self.infer_button.setText("Cancel")

        if self.controller is None:
            self.controller = InferenceController(
                iface=self.iface,
                logger=self.logger,
                worker_supervisor=self.worker_supervisor,
                layer_attacher=self._attach_job_outputs,
            )
            self.controller.finished.connect(self.on_inference_finished)
            self.controller.error.connect(self.on_inference_error)
            self.controller.job_finished.connect(self._on_job_finished)
            self.controller.output_progress.connect(self._on_output_progress)
            self.controller.progress.connect(self.on_progress_update)
            self._tile_presenter.bind(self.controller)

        # The overlay shows the submitted manifest, keyed by tile ID; the previous job's
        # display gives way to it (job_started).
        runner = self._create_job_runner(request)
        self.controller.start_job(runner.manifest, runner)

    def _create_job_runner(self, request):
        """The tiled job's runner (chunk 3). Local jobs start the worker when it is not ready."""

        model_token = None
        if request.model.source_kind == "huggingface":
            # Resolved just before the session opens, never stored in the request (chunk 4 request [0]).
            model_token = lambda: extract_hf_token(self.settings, self.inference_settings) or ""  # noqa: E731
        runner = JobRunner(request, worker_supervisor=self.worker_supervisor, model_token=model_token)
        runner.worker_starting.connect(self._on_worker_starting)
        return runner

    def _on_worker_starting(self, starting):
        """While a local job waits for its worker to start, say so with a busy bar, not 0 %."""

        if not self._running:
            return
        if starting:
            self._set_status_message(WORKER_STARTING_STATUS)
            self.progress_bar.setRange(0, 0)
        else:
            self._set_status_message(self._running_status)
            self.progress_bar.setRange(0, 100)

    def _attach_job_outputs(self, outputs):
        """The controller's layer attacher: result layers named ``<input layer> <model> <role>``.

        A raster already shown while the job ran keeps its layer, which gets the final styling.
        """

        self._job_outputs = tuple(outputs)
        board = self.controller.board if self.controller else None
        job_id = board.job_id if board is not None else ""
        entries = self._provisional.get(job_id, {})
        self._provisional_dirty = {key for key in self._provisional_dirty if key[0] != job_id}
        project = QgsProject.instance()
        shown = {path: project.mapLayer(entry["layer_id"]) for path, entry in entries.items()}
        layers = attach_job_outputs(outputs, name_prefix=self._job_layer_prefix,
                                    provisional={path: layer for path, layer in shown.items() if layer is not None})
        # Forgotten only now: if the attach raises, the job ends in error and _on_job_finished
        # still finds these layers to remove.
        self._provisional.pop(job_id, None)
        return layers

    def _on_output_progress(self, job_id, path, role, info_json, metadata):
        """A written tile reached ``path``: show the layer on the first event, then refresh (decision 51)."""

        try:
            info = json.loads(info_json)
            entries = self._provisional.setdefault(job_id, {})
            entry = entries.get(path)
            if entry is None:
                output = OutputRef(path=path, role=role, metadata=metadata)
                layer = attach_provisional_output(output, info, name_prefix=self._job_layer_prefix)
                entries[path] = {"layer_id": layer.id(), "role": role, "info": info, "styled": info}
                return
            entry["info"] = info
            self._provisional_dirty.add((job_id, path))
            if not self._provisional_timer.isActive():
                self._provisional_timer.start()
        except Exception as exc:  # the display must not stop the job
            self.logger.warning("Showing %s while the job runs failed: %s", path, exc)

    def _flush_provisional(self):
        """Reload and repaint the running job's layers; rebuild a palette whose values changed."""

        dirty, self._provisional_dirty = self._provisional_dirty, set()
        project = QgsProject.instance()
        for job_id, path in dirty:
            entry = self._provisional.get(job_id, {}).get(path)
            if entry is None:
                continue  # the job ended meanwhile
            layer = project.mapLayer(entry["layer_id"])
            if layer is None:  # removed from the project: the result adds a new layer, as before
                del self._provisional[job_id][path]
                continue
            try:
                layer.dataProvider().reloadData()
                info, styled = entry["info"], entry["styled"]
                if (info.get("label_values"), info.get("instance_count")) != (
                        styled.get("label_values"), styled.get("instance_count")):
                    style_provisional_layer(layer, entry["role"], info, job_id)
                    entry["styled"] = info
                layer.triggerRepaint()
            except Exception as exc:  # noqa: BLE001 - the display must not stop the job
                self.logger.warning("Refreshing %s failed: %s", path, exc)

    def _detach_provisional(self, job_id):
        """A cancelled or failed job deletes its files: its layers leave the project first."""

        entries = self._provisional.pop(job_id, None)
        self._provisional_dirty = {key for key in self._provisional_dirty if key[0] != job_id}
        if entries:
            try:
                detach_provisional_outputs({path: entry["layer_id"] for path, entry in entries.items()})
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("Removing the layers of job %s failed: %s", job_id, exc)

    def cancel_inference(self):
        if self.controller:
            self.controller.cancel()
        self._set_status_message(f"Cancelling inference for {self.model_id}...")
        self.infer_button.setEnabled(False)

    # ---------- Worker Callbacks ----------
    def on_inference_finished(self, result):  # result unused here
        layer_name = self._current_layer_name or "selected layer"
        text = f"Inference complete for {self.model_id} on {layer_name}."
        # Embeddings have no layer: the status line names their directory (decision 49).
        embeddings = [ref.path for ref in self._job_outputs if ref.role == "embedding"]
        if embeddings:
            text += f" Embeddings written to {embeddings[0]}"
        self._set_status_message(text)
        self.progress_bar.setVisible(False)
        self._reset_button()

    def on_inference_error(self, error_msg):
        layer_name = self._current_layer_name or "selected layer"
        self._set_status_message(f"Inference failed on {layer_name}: {error_msg}")
        self.progress_bar.setVisible(False)
        self._reset_button()

    def _on_job_finished(self, job_id, kind, message):
        if kind in ("cancelled", "error"):
            self._detach_provisional(job_id)  # the job's files are deleted (decision 51)
        # result and error arrive through finished/error; a cancelled job has only this.
        if kind != "cancelled":
            return
        layer_name = self._current_layer_name or "selected layer"
        self._set_status_message(f"Inference cancelled on {layer_name}.")
        self.progress_bar.setVisible(False)
        self._reset_button()

    def on_progress_update(self, value):
        self.progress_bar.setValue(value)

    # ---------- Helpers ----------
    def _set_status_message(self, text):
        if text:
            self.status_label.setText(text)
            self.status_label.show()
        else:
            self.status_label.clear()
            self.status_label.hide()

    def _push_message(self, text: str) -> None:
        """Show ``text`` in QGIS's message bar, which stays visible after this view closes."""

        try:
            self.iface.messageBar().pushMessage("nxmndr", text, level=Qgis.MessageLevel.Info)
        except Exception as exc:  # no interface (tests, unload): the log keeps it
            self.logger.info("%s (%s)", text, exc)

    def _reset_button(self):
        self._running = False
        self.infer_button.setEnabled(True)
        self.infer_button.setText("Run Inference")

    def _configure_combo(self, combo: QComboBox, *, min_chars: int = 14) -> None:
        combo.setStyleSheet(style.combo_box_style())
        combo.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(min_chars)
        combo.setMinimumWidth(0)
        view = combo.view()
        if view is not None and view.minimumWidth() < 220:
            view.setMinimumWidth(220)

    def _populate_layer_combo(self):
        if not hasattr(self, "layer_combo"):
            return

        current_id = self.layer_combo.currentData()
        self.layer_combo.blockSignals(True)
        self.layer_combo.clear()

        project = QgsProject.instance()
        raster_layers = [
            layer
            for layer in project.mapLayers().values()
            if layer and layer.type() == Qgis.LayerType.Raster
        ]
        for layer in raster_layers:
            self.layer_combo.addItem(layer.name(), layer.id())

        if raster_layers:
            if current_id:
                idx = self.layer_combo.findData(current_id)
                if idx >= 0:
                    self.layer_combo.setCurrentIndex(idx)
            self.layer_combo.setEnabled(True)
        else:
            self.layer_combo.addItem("No raster layers available", None)
            self.layer_combo.setEnabled(False)
            self._current_layer_name = None
        self.layer_combo.blockSignals(False)
        self._update_capture_mode_state()
        self._refresh_band_mapping_choices()
        self._update_tiling_overlay()

    def refresh_provider_options(self) -> None:
        preferred = None
        if hasattr(self, "provider_combo") and self.provider_combo is not None:
            current_index = self.provider_combo.currentIndex()
            if current_index >= 0:
                preferred = self.provider_combo.itemData(current_index)
        if not preferred:
            preferred = self.inference_settings.get("provider") or self.model_info.get(
                "default_provider"
            )
        providers, provider_map, default_provider, selected_id = (
            populate_provider_combo(
                self.provider_combo,
                self.model_info,
                preferred_provider=str(preferred) if preferred else None,
                settings=self.settings,
            )
        )
        self.provider_map = provider_map
        self.model_info["provider_options"] = providers
        self.model_info["default_provider"] = default_provider
        self._update_model_card_provider()
        if selected_id:
            self.inference_settings["provider"] = selected_id
        else:
            self.inference_settings.pop("provider", None)

    def _build_card_info(self, info):
        name = (
            str(info.get("name") or "").strip()
            or str(info.get("model_id") or "").strip()
            or os.path.basename(str(info.get("path") or "").strip())
        )
        if not name:
            return None

        source_key = str(info.get("source") or "").strip().lower()

        # Hugging Face models: delegate card building to HF helper
        if source_key in {"hf", "huggingface"} or info.get("repo_id"):
            hf_card = build_hf_card_info(info)
            if hf_card:
                hf_card["pipeline"] = shown_task_label(hf_card["pipeline"])
                return hf_card

        pipeline_value = (
            str(info.get("pipeline") or "").strip()
            or str(info.get("task") or "").strip()
            or str(info.get("source") or "").strip()
        )
        pipeline = shown_task_label(pipeline_value) or "Unknown task"

        url = info.get("url") or info.get("model_url")
        if not url and info.get("repo_id"):
            url = f"https://huggingface.co/{info['repo_id']}"

        downloads = info.get("downloads")
        likes = info.get("likes")

        source_label_map = {
            "hf": "Hugging Face",
            "huggingface": "Hugging Face",
            "local": "Local file",
            "url": "Direct URL",
            "remote": "Remote provider",
        }
        source_label = source_label_map.get(source_key) or (
            source_key.title() if source_key else ""
        )

        description = (
            info.get("description")
            or info.get("model_card_summary")
            or info.get("summary")
        )
        if isinstance(description, (list, tuple)):
            description = " ".join(str(part) for part in description)

        card_payload = {
            "name": name,
            "pipeline": pipeline,
            "downloads": downloads,
            "likes": likes,
            "url": url,
        }
        if source_label:
            card_payload["source_label"] = source_label
        if description:
            card_payload["description"] = str(description)
        return card_payload

    def _create_model_card(self, card_info):
        try:
            card = SelectedModelCard(card_info, parent=self)
        except Exception:
            return None
        return card

    def _on_task_changed(self, index: int) -> None:
        combo = getattr(self, "task_combo", None)
        if combo is None:
            return
        if index < 0:
            self.inference_settings.pop("task_type", None)
            self.inference_settings.pop("pipeline", None)
            return
        task_value = combo.itemData(index)
        if not task_value:
            self.inference_settings.pop("task_type", None)
            self.inference_settings.pop("pipeline", None)
            return
        canonical_value = self._normalize_task_value(task_value) or task_value
        self.inference_settings["task_type"] = canonical_value
        self.inference_settings["pipeline"] = canonical_value
        self._update_return_embeddings_default(canonical_value)

    def _on_provider_changed(self, _index: int) -> None:
        self._update_model_card_provider()

    def _update_model_card_provider(self) -> None:
        if not self.model_card or not self.card_info:
            return

        self.model_card.update_info(self.card_info)

    def _on_layer_changed(self, _index: int) -> None:
        self._update_capture_mode_state()
        self._refresh_band_mapping_choices()
        self._on_tiling_settings_changed()

    def _update_capture_mode_state(self) -> None:
        combo = getattr(self, "capture_mode_combo", None)
        if combo is None:
            return

        layer_id = None
        if hasattr(self, "layer_combo") and self.layer_combo:
            layer_id = self.layer_combo.currentData()

        layer = None
        if layer_id:
            layer = QgsProject.instance().mapLayer(layer_id)
        elif self.iface and hasattr(self.iface, "activeLayer"):
            try:
                layer = self.iface.activeLayer()
            except Exception:
                layer = None

        allow_layer_extent = self._is_layer_extent_supported(layer)
        self._set_capture_mode_enabled("layer_full", allow_layer_extent)
        if not allow_layer_extent and combo.currentData() == "layer_full":
            fallback_idx = combo.findData("center_1024")
            if fallback_idx >= 0:
                combo.setCurrentIndex(fallback_idx)

    def _set_capture_mode_enabled(self, value: str, enabled: bool) -> None:
        combo = getattr(self, "capture_mode_combo", None)
        if combo is None:
            return
        index = combo.findData(value)
        if index < 0:
            return
        model = combo.model()
        if not hasattr(model, "item"):
            return
        item = model.item(index)
        if item is None:
            return
        item.setEnabled(enabled)
        tooltip = (
            "Full layer extent is not available for XYZ tile layers"
            if not enabled
            else ""
        )
        item.setToolTip(tooltip)

    # ---------- Back Navigation ----------
    def on_back_clicked(self):
        if self._running:
            # Back closes this view, and closing it cancels the job (cleanup): the view cannot show
            # the outcome, so QGIS's message bar says it before the job is cancelled (decision 49).
            layer_name = self._current_layer_name or "selected layer"
            self._push_message(f"Inference cancelled on {layer_name}: the inference view was closed.")
        self._set_status_message("")
        self.progress_bar.setVisible(False)
        # Notify parent to switch back via dedicated signal
        self.back_requested.emit()
