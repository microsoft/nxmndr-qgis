# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import datetime
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from PIL import Image
from PyQt5.QtCore import pyqtSignal, Qt, QUrl
from PyQt5.QtGui import QDesktopServices, QColor, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication,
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

from qgis.core import QgsMapLayer, QgsProject, QgsRasterBandStats, QgsRectangle
from qgis.gui import QgsCollapsibleGroupBox

from .. import style
from ..qgis_logging import get_qgis_logger
from ..model_registry import ModelRegistry
from ..provider_registry import populate_provider_combo
from ..inference.contracts import CaptureConfig, InferenceRequest, TilingConfig
from ..inference.tiling import (
    parse_band_mapping,
    parse_int_pair,
    parse_int_single,
    resolve_chip_stride,
)
from .inference_worker import DEFAULT_TASK, normalize_task
from . import canvas
from .huggingface import build_hf_card_info, extract_hf_token
from .inference_controller import InferenceController
from .segmentation import SegmentationWidget
from .tiling import TilingOverlay
from .sam_toolbar import SAMToolbar

logger = get_qgis_logger("nxmndr.inference_widget")


TASK_CHOICES = [
    ("object_detection", "Object Detection"),
    ("segmentation", "Segmentation"),
    ("embedding", "Embedding Generation"),
]

EMBEDDING_TASK_VALUES = {"embedding"}


class SelectedModelCard(QWidget):
    """Compact summary card for the currently selected model."""

    def __init__(self, info=None, parent=None):
        super().__init__(parent)
        self._info = {}
        self._url = None
        self._bg_color = QColor("#2f3645")
        self._border_color = QColor("#4f5d75")
        self.setObjectName("selectedModelCard")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.setAttribute(Qt.WA_StyledBackground, True)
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
        self.open_button.setCursor(Qt.PointingHandCursor)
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
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(0, 0, -1, -1)
        painter.setPen(QPen(self._border_color, 1))
        painter.setBrush(self._bg_color)
        painter.drawRoundedRect(rect, 8, 8)
        super().paintEvent(event)


class InferenceWidget(QWidget):
    """Widget controlling model inference with run/cancel and back navigation."""

    # Reusing existing signal; emitting empty string on back navigation.
    model_selected = pyqtSignal(str)
    back_requested = pyqtSignal()
    registry_updated = pyqtSignal()

    def __init__(
        self,
        model_info,
        parent=None,
        iface=None,
        settings=None,
        model_registry: Optional[ModelRegistry] = None,
    ):
        super().__init__(parent)
        self.logger = get_qgis_logger("nxmndr.InferenceWidget")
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
        self._initial_return_embeddings = self._coerce_bool(embeddings_source)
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
        self.band_mapping_group = None
        self.band_r_combo = None
        self.band_g_combo = None
        self.band_b_combo = None
        self.stride_group = None
        self.stride_spin = None
        self.chip_group = None
        self.chip_spin = None
        self._band_comboboxes: list[Tuple[str, QComboBox]] = []
        self._current_layer = None
        self._tiling_overlay = None  # type: Optional[TilingOverlay]
        self._tiling_overlay_canvas = None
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
        self.card_info = self._build_card_info(self.model_info)
        self.model_card = None
        self.init_ui()

    @staticmethod
    def _normalize_task_value(task_value: Optional[str]) -> Optional[str]:
        return normalize_task(task_value)

    @staticmethod
    def _coerce_bool(value) -> bool:
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @staticmethod
    def _parse_band_mapping(value) -> Optional[dict]:
        return parse_band_mapping(value)

    @staticmethod
    def _parse_int_pair(value) -> Optional[Tuple[int, int]]:
        return parse_int_pair(value)

    @staticmethod
    def _parse_int_single(value) -> Optional[int]:
        return parse_int_single(value)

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

    def _collect_tiling_settings(self) -> dict:
        config: dict = {}
        if self._band_comboboxes:
            mapping: dict[str, int] = {}
            for name, combo in self._band_comboboxes:
                if combo is None:
                    mapping = {}
                    break
                value = combo.currentData()
                if value is None:
                    mapping = {}
                    break
                try:
                    mapping[name] = int(value)
                except (TypeError, ValueError):
                    mapping = {}
                    break
            if mapping:
                config["band_mapping"] = mapping

        # Get resolved pixel values (includes defaults when spinbox is at 0)
        chip_pair, stride_pair = self._get_tiling_pixels()

        if chip_pair and chip_pair[0] > 0:
            config["chip_size"] = [chip_pair[0], chip_pair[1]]
            self.logger.debug(
                f"Collecting tiling settings: chip_size={config['chip_size']}"
            )

        if stride_pair and stride_pair[0] > 0:
            config["stride"] = [stride_pair[0], stride_pair[1]]

        return config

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

        default_mapping: dict[str, int] = {
            "red": 1,
            "green": 2,
            "blue": 3,
        }
        if isinstance(self._band_mapping_default, dict):
            for key, value in self._band_mapping_default.items():
                try:
                    key_name = str(key).strip().lower()
                    key_alias = {"r": "red", "g": "green", "b": "blue"}
                    key_name = key_alias.get(key_name, key_name)
                    if key_name:
                        default_mapping[key_name] = int(value)
                except (TypeError, ValueError):
                    continue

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
        overlay.set_tiles_visible(not collapsed)
        self._update_tiling_overlay()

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

    def _update_tiling_overlay(self, *args) -> None:  # noqa: ANN002 - Qt signals
        self._update_tiling_display_defaults()
        overlay = self._ensure_tiling_overlay()
        if overlay is None:
            return
        layer = self._get_selected_layer()
        canvas = self._tiling_overlay_canvas
        if canvas is None and self.iface and hasattr(self.iface, "mapCanvas"):
            try:
                canvas = self.iface.mapCanvas()
            except Exception:
                canvas = None
            if canvas is not None:
                self._tiling_overlay_canvas = canvas
        if canvas is None or layer is None or layer.type() != QgsMapLayer.RasterLayer:
            overlay.clear()
            return
        capture_extent = self._determine_capture_extent(layer, canvas)
        if capture_extent is None or capture_extent.isEmpty():
            return
        capture_mode = None
        if hasattr(self, "capture_mode_combo") and self.capture_mode_combo:
            try:
                capture_mode = self.capture_mode_combo.currentData()
            except Exception:
                capture_mode = None

        converter, units_y, units_x = self._make_pixel_converter(
            layer,
            capture_extent=capture_extent,
            canvas=canvas,
            capture_mode=capture_mode,
        )
        if converter is None or not units_x or not units_y:
            return
        chip_pixels, stride_pixels = self._get_tiling_pixels()
        capture_width_units = capture_extent.width()
        capture_height_units = capture_extent.height()
        width_px = capture_width_units / units_x if units_x else 0.0
        height_px = capture_height_units / units_y if units_y else 0.0
        try:
            if hasattr(self, "logger") and self.logger:
                self.logger.debug(
                    "Capture window: %.2f x %.2f units (%.2f x %.2f px); chip=%s; stride=%s",
                    capture_width_units,
                    capture_height_units,
                    width_px,
                    height_px,
                    chip_pixels,
                    stride_pixels,
                )
        except Exception:
            pass
        overlay.update_geometry(capture_extent, converter, chip_pixels, stride_pixels)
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
        overlay.set_tiles_visible(not collapsed)

    def _make_pixel_converter(
        self,
        layer,
        *,
        capture_extent: Optional[QgsRectangle] = None,
        canvas=None,
        capture_mode: Optional[str] = None,
    ) -> Tuple[Optional[Callable[[int, int], Tuple[float, float]]], float, float]:
        pixel_height = pixel_width = 0.0
        if capture_extent is not None and capture_mode:
            pixel_width, pixel_height = self._estimate_capture_pixels(
                capture_mode, capture_extent, layer, canvas
            )
        if capture_extent is not None and pixel_width > 0 and pixel_height > 0:
            units_x = capture_extent.width() / float(pixel_width)
            units_y = capture_extent.height() / float(pixel_height)

            def conv_from_capture(px_h: int, px_w: int) -> Tuple[float, float]:
                return float(px_h) * units_y, float(px_w) * units_x

            return conv_from_capture, units_y, units_x

        try:
            units_x = abs(layer.rasterUnitsPerPixelX())
        except Exception:
            units_x = 0.0
        try:
            units_y = abs(layer.rasterUnitsPerPixelY())
        except Exception:
            units_y = 0.0
        if not units_x or not units_y:
            try:
                extent = layer.extent()
                width = max(1, int(layer.width()))
                height = max(1, int(layer.height()))
                if not units_x and width:
                    units_x = extent.width() / float(width)
                if not units_y and height:
                    units_y = extent.height() / float(height)
            except Exception:
                return None, 0.0, 0.0
        if not units_x or not units_y:
            return None, 0.0, 0.0

        def converter(px_h: int, px_w: int) -> Tuple[float, float]:
            return float(px_h) * units_y, float(px_w) * units_x

        return converter, units_y, units_x

    def _estimate_capture_pixels(
        self,
        capture_mode: str,
        capture_extent: QgsRectangle,
        layer,
        canvas,
    ) -> Tuple[float, float]:
        capture_mode = (capture_mode or "").lower()
        if capture_mode == "center_1024":
            return 1024.0, 1024.0
        if capture_mode == "viewport_full" and canvas is not None:
            try:
                size = canvas.size()
                return float(max(1, int(size.width()))), float(
                    max(1, int(size.height()))
                )
            except Exception:
                pass
        if capture_mode == "layer_full" and layer is not None:
            try:
                return float(max(1, int(layer.width()))), float(
                    max(1, int(layer.height()))
                )
            except Exception:
                pass
        # Fallback to canvas metrics if available
        if canvas is not None:
            try:
                size = canvas.size()
                return float(max(1, int(size.width()))), float(
                    max(1, int(size.height()))
                )
            except Exception:
                pass
        return 0.0, 0.0

    def _get_tiling_pixels(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        chip_default = self._chip_size_default if self._chip_size_default else None
        stride_default = self._stride_default if self._stride_default else None

        chip_input = None
        if self.chip_spin is not None:
            try:
                chip_input = int(self.chip_spin.value())
            except Exception:
                chip_input = None
        if chip_input is None or chip_input <= 0:
            chip_input = chip_default or 512

        stride_input = None
        if self.stride_spin is not None:
            try:
                stride_input = int(self.stride_spin.value())
            except Exception:
                stride_input = None
        if stride_input is None or stride_input <= 0:
            stride_input = stride_default or chip_input

        return resolve_chip_stride(chip_input, stride_input, chip_fallback=512)

    def _determine_capture_extent(self, layer, map_canvas) -> Optional[QgsRectangle]:
        if map_canvas is None:
            return None
        try:
            current_extent = map_canvas.extent()
        except Exception:
            current_extent = None
        mode = None
        if hasattr(self, "capture_mode_combo") and self.capture_mode_combo:
            try:
                mode = self.capture_mode_combo.currentData()
            except Exception:
                mode = None
        if mode == "layer_full" and layer is not None:
            try:
                layer_extent = layer.extent()
                if layer_extent is not None and not layer_extent.isEmpty():
                    return QgsRectangle(layer_extent)
            except Exception:
                pass
        if current_extent is None or current_extent.isEmpty():
            return None
        if mode == "center_1024":
            width = height = 0
            try:
                size = map_canvas.size()
                width = max(1, int(size.width()))
                height = max(1, int(size.height()))
            except Exception:
                width = height = 0
            if width and height:
                try:
                    cropped = canvas.calculate_cropped_extent(
                        map_canvas,
                        (width, height),
                        1024,
                        logger=self.logger,
                    )
                    if cropped is not None and not cropped.isEmpty():
                        return QgsRectangle(cropped)
                except Exception:
                    pass
        return QgsRectangle(current_extent)

    def _get_selected_layer(self):
        layer_id = None
        if hasattr(self, "layer_combo") and self.layer_combo:
            layer_id = self.layer_combo.currentData()
        if layer_id:
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer and layer.isValid():
                return layer
        if self.iface and hasattr(self.iface, "activeLayer"):
            try:
                layer = self.iface.activeLayer()
                if layer and layer.isValid():
                    return layer
            except Exception:
                pass
        return None

    def _apply_tiling_config(self) -> None:
        config = self._collect_tiling_settings()
        targets = [self.inference_settings, self.model_info]
        keys = ("tiling", "band_mapping", "stride", "chip_size")
        if config:
            for target in targets:
                if not isinstance(target, dict):
                    continue
                target["tiling"] = config
                if "band_mapping" in config:
                    target["band_mapping"] = config["band_mapping"]
                else:
                    target.pop("band_mapping", None)
                if "stride" in config:
                    target["stride"] = config["stride"]
                else:
                    target.pop("stride", None)
                if "chip_size" in config:
                    target["chip_size"] = config["chip_size"]
                else:
                    target.pop("chip_size", None)
        else:
            for target in targets:
                if not isinstance(target, dict):
                    continue
                for key in keys:
                    target.pop(key, None)

    def _apply_return_embeddings_setting(self, value, mark_user: bool) -> None:
        coerced = self._coerce_bool(value)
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
        should_enable = canonical in EMBEDDING_TASK_VALUES
        current_state = checkbox.isChecked()
        if current_state == should_enable:
            self._apply_return_embeddings_setting(current_state, mark_user=False)
            return
        signals_blocked = checkbox.blockSignals(True)
        try:
            checkbox.setChecked(should_enable)
        finally:
            checkbox.blockSignals(signals_blocked)
        self._apply_return_embeddings_default(should_enable)

    def _open_segmentation_widget(self):
        """Open the segmentation widget for interactive annotation."""
        try:
            # Create and show segmentation widget
            seg_widget = SegmentationWidget(
                model_info=self.model_info,
                parent=self.window(),
                iface=self.iface,
                settings=self.settings,
            )

            # Connect back button to close the widget
            seg_widget.back_clicked.connect(seg_widget.close)

            # Show as a separate window
            seg_widget.setWindowTitle(
                f"Interactive Segmentation - {self.model_info.get('name', 'Model')}"
            )
            seg_widget.resize(700, 800)
            seg_widget.show()

        except Exception as exc:
            logger.error("Failed to open segmentation widget: %s", exc, exc_info=True)
            QMessageBox.critical(
                self, "Error", f"Failed to open segmentation widget:\n{exc}"
            )

    # ---------- Lifecycle / Cleanup ----------
    def cleanup(self):
        """Stop threads and clear references (important for plugin reload)."""
        self._dispose_tiling_overlay()

        # Stop controller-managed thread/worker
        if self.controller:
            try:
                self.controller.stop()
            except Exception:
                pass
            self.controller = None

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
            f"QgsCollapsibleGroupBox {{ margin: 10px 0 0 0; padding: 2px 0; border: none; }}"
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
                Qt.ToolTipRole,
            )
        capture_default = self.inference_settings.get("capture_mode", "center_1024")
        capture_index = self.capture_mode_combo.findData(capture_default)
        if capture_index >= 0:
            self.capture_mode_combo.setCurrentIndex(capture_index)
        self.capture_mode_combo.currentIndexChanged.connect(self._update_tiling_overlay)
        capture_label = QLabel("Capture area")
        capture_label.setBuddy(self.capture_mode_combo)
        additional_layout.addWidget(capture_label, 0, 0)
        additional_layout.addWidget(self.capture_mode_combo, 0, 1, 1, 3)

        self.return_embeddings_checkbox = QCheckBox("Return embeddings")
        self.return_embeddings_checkbox.setToolTip(
            "Include embedding vectors in the inference results when supported."
        )
        self.return_embeddings_checkbox.setChecked(self._initial_return_embeddings)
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
        self.sam_style_checkbox.stateChanged.connect(self._toggle_sam_toolbar)
        additional_layout.addWidget(self.sam_style_checkbox, 2, 0, 1, 4)

        # SAM Toolbar - create at top level like Geo-SAM does
        self.sam_toolbar_widget = SAMToolbar(self.iface)
        if self.iface:
            # Add toolbar using same method as Geo-SAM - QGIS will position it correctly
            self.iface.addToolBar(self.sam_toolbar_widget)
            self.sam_toolbar_widget.setVisible(False)

        self.tiling_group = QgsCollapsibleGroupBox("Tiling options")
        self.tiling_group.setCollapsed(True)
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
        self._band_comboboxes = [
            ("red", self.band_r_combo),
            ("green", self.band_g_combo),
            ("blue", self.band_b_combo),
        ]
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
                spin.valueChanged.connect(self._update_tiling_overlay)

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

        # Segmentation button
        self.segmentation_button = QPushButton("Interactive Segmentation")
        self.segmentation_button.clicked.connect(self._open_segmentation_widget)
        self.segmentation_button.setMinimumWidth(150)
        self.segmentation_button.setStyleSheet(style.button_style())
        self.segmentation_button.setToolTip(
            "Open interactive segmentation widget with SNIC auto-segmentation, "
            "model decoder, and prompt-based modes"
        )
        seg_button_row = QHBoxLayout()
        seg_button_row.setContentsMargins(0, 6, 0, 0)
        seg_button_row.addStretch(1)
        seg_button_row.addWidget(self.segmentation_button)
        seg_button_row.addStretch(1)
        controls_layout.addLayout(seg_button_row, 5, 0, 1, 4)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        controls_layout.addWidget(self.progress_bar, 6, 0, 1, 4)

        self.status_label = QLabel("")
        self.status_label.setObjectName("inferenceStatusLabel")
        self.status_label.setWordWrap(True)
        caption_rules = style.compose_styles(
            style.color_rule("#3a425a"), style.font_rule(style.CAPTION_FONT_PX)
        )
        self.status_label.setStyleSheet(f"#inferenceStatusLabel {{ {caption_rules} }}")
        self.status_label.setTextInteractionFlags(
            self.status_label.textInteractionFlags() | Qt.TextSelectableByMouse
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
        current_task_value = self.task_combo.currentData() if self.task_combo else None
        self._update_return_embeddings_default(current_task_value)
        if self.return_embeddings_checkbox is not None:
            self._apply_return_embeddings_setting(
                self.return_embeddings_checkbox.isChecked(),
                mark_user=self._return_embeddings_user_set,
            )
        self._apply_tiling_config()
        self._on_tiling_group_collapsed(self.tiling_group.isCollapsed())

    def _toggle_sam_toolbar(self, state):
        """Toggle visibility of SAM prompt toolbar."""
        is_enabled = state == Qt.Checked
        if self.sam_toolbar_widget:
            self.sam_toolbar_widget.setVisible(is_enabled)
            if is_enabled:
                self.sam_toolbar_widget.initialize_tools()
            else:
                self.sam_toolbar_widget.cleanup()

    def _register_model_usage(self, provider_id: str, provider_label: str) -> None:
        if not self.model_registry:
            return
        payload = self._build_registry_payload(provider_id)
        if not payload:
            return
        try:
            saved = self.model_registry.register_model(
                provider_id,
                provider_label,
                payload,
            )
        except Exception as exc:
            if hasattr(self, "logger"):
                try:
                    self.logger.debug("Failed to register model: %s", exc)
                except Exception:
                    pass
            return
        if saved:
            self.registry_updated.emit()

    def _build_registry_payload(self, provider_id: str) -> Optional[Dict[str, Any]]:
        if not isinstance(self.model_info, dict):
            return None
        raw: Dict[str, Any] = dict(self.model_info)
        raw["preferred_provider_id"] = provider_id
        pipeline = self.inference_settings.get("pipeline")
        if pipeline:
            raw["pipeline"] = pipeline
        task_type = self.inference_settings.get("task_type")
        if task_type:
            raw["task_type"] = task_type
        raw.pop("provider_options", None)
        raw.pop("default_provider", None)
        raw.pop("model_spec", None)
        if "model_spec_dict" in raw:
            raw["model_spec_dict"] = self._coerce_json(raw["model_spec_dict"])
        sanitized = self._sanitize_for_registry(raw)
        if not sanitized:
            return None
        if "model_id" not in sanitized:
            identifier = (
                sanitized.get("model_id")
                or sanitized.get("path")
                or sanitized.get("repo_id")
                or sanitized.get("name")
            )
            if identifier:
                sanitized["model_id"] = str(identifier)
        return sanitized

    def _sanitize_for_registry(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {}
        for key, value in raw.items():
            if key in {
                "provider_options",
                "default_provider",
                "preview_image",
                "access_token",
            }:
                continue
            coerced = self._coerce_json(value)
            if coerced is not None:
                snapshot[key] = coerced
        if "source" not in snapshot and raw.get("source"):
            snapshot["source"] = str(raw["source"])
        return snapshot

    def _coerce_json(self, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            result: Dict[str, Any] = {}
            for key, item in value.items():
                coerced = self._coerce_json(item)
                if coerced is not None:
                    result[str(key)] = coerced
            return result
        if isinstance(value, (list, tuple, set)):
            items = [self._coerce_json(item) for item in value]
            return [item for item in items if item is not None]
        try:
            text = str(value)
        except Exception:
            text = ""
        return text or None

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

        band_stats = self._gather_layer_band_statistics(layer)
        if band_stats:
            self.inference_settings["band_statistics"] = band_stats
        else:
            self.inference_settings.pop("band_statistics", None)

        # Capture UI values into inference_settings (leave model_info unchanged)
        self.inference_settings.pop("num_workers", None)
        self.inference_settings.pop("output_window_size", None)
        if hasattr(self, "capture_mode_combo") and self.capture_mode_combo:
            try:
                capture_value = self.capture_mode_combo.currentData()
            except Exception:
                capture_value = None
            if capture_value:
                self.inference_settings["capture_mode"] = capture_value

        capture_mode = str(self.inference_settings.get("capture_mode") or "center_1024")
        self.inference_settings["capture_mode"] = capture_mode
        self._clear_capture_settings()

        if hasattr(self, "task_combo") and self.task_combo:
            task_index = self.task_combo.currentIndex()
            if task_index >= 0:
                self._on_task_changed(task_index)

        provider_id = None
        provider_details = None
        if hasattr(self, "provider_combo") and self.provider_combo:
            idx = self.provider_combo.currentIndex()
            if idx >= 0:
                provider_id = self.provider_combo.itemData(idx)
                provider_details = self.provider_map.get(provider_id)
        if provider_id:
            self.inference_settings["provider"] = provider_id
            if provider_details and provider_details.get("endpoint"):
                self.inference_settings["provider_endpoint"] = provider_details[
                    "endpoint"
                ]
                if provider_details.get("provider_name"):
                    self.inference_settings["provider_name"] = provider_details[
                        "provider_name"
                    ]
            else:
                self.inference_settings.pop("provider_endpoint", None)
                self.inference_settings.pop("provider_name", None)
            cache_dir_value = None
            if provider_details:
                cache_dir_value = provider_details.get("model_cache_dir")
            if cache_dir_value:
                self.inference_settings["provider_cache_dir"] = cache_dir_value
                self.model_info["provider_cache_dir"] = cache_dir_value
            else:
                self.inference_settings.pop("provider_cache_dir", None)
                self.model_info.pop("provider_cache_dir", None)
        else:
            self.inference_settings.pop("provider", None)
            self.inference_settings.pop("provider_endpoint", None)
            self.inference_settings.pop("provider_name", None)
            self.inference_settings.pop("provider_cache_dir", None)
            self.model_info.pop("provider_cache_dir", None)

        if self.return_embeddings_checkbox is not None:
            self._apply_return_embeddings_setting(
                self.return_embeddings_checkbox.isChecked(),
                mark_user=self._return_embeddings_user_set,
            )

        self._apply_tiling_config()

        # Capture SAM prompt settings if SAM-style model is enabled
        if self.sam_style_checkbox and self.sam_style_checkbox.isChecked():
            if self.sam_toolbar_widget:
                prompts = self.sam_toolbar_widget.get_prompts()
                self.inference_settings.update(prompts)
        else:
            self.inference_settings.pop("sam_text_prompt", None)
            self.inference_settings.pop("sam_input_points", None)
            self.inference_settings.pop("sam_input_labels", None)
            self.inference_settings.pop("sam_input_bbox", None)

        if (
            provider_id
            and isinstance(provider_id, str)
            and provider_id.lower().startswith("remote-")
        ):
            if capture_mode in {"center_1024", "viewport_full"}:
                try:
                    capture_info = self._capture_canvas_for_remote(layer, capture_mode)
                    self._apply_capture_settings(capture_info)
                except Exception as exc:
                    message = str(exc)
                    if hasattr(self, "logger"):
                        try:
                            self.logger.error(
                                "Failed to capture canvas for inference: %s", message
                            )
                        except Exception:
                            pass
                    self._set_status_message(f"Capture failed: {message}")
                    QMessageBox.critical(
                        self,
                        "Capture Failed",
                        "Unable to capture the map canvas for inference input.\n\n"
                        f"Details: {message}",
                    )
                    return
            # No additional action needed when capture mode requests full extent

        self.inference_settings["layer_id"] = layer_id
        self.inference_settings["layer_name"] = layer_name
        provider_label = None
        if provider_details:
            provider_label = provider_details.get("label") or provider_id
        elif provider_id:
            provider_label = provider_id
        normalized_provider_id = provider_id or "local"
        registry_label = provider_label
        if not registry_label:
            registry_label = (
                "Local (this machine)"
                if normalized_provider_id == "local"
                else normalized_provider_id
            )
        self._register_model_usage(normalized_provider_id, registry_label)
        status_suffix = f" via {provider_label}" if provider_label else ""
        self._set_status_message(
            f"Running inference using {self.model_id} on {layer_part}{status_suffix}..."
        )
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self._running = True
        self.infer_button.setText("Cancel")

        debug_mode_setting = getattr(self, "debug_mode", None)
        if debug_mode_setting is None:
            debug_mode_setting = self.model_info.get("debug_mode", True)
        debug_mode = self._coerce_bool(debug_mode_setting)

        # Dispatch through controller using task-specific runner
        capture_config = CaptureConfig(
            mode=capture_mode,
            layer_source=self.inference_settings.get("layer_source"),
            layer_id=layer_id,
            layer_name=layer_name,
            output_dir=self.inference_settings.get("capture_output_dir"),
            run_timestamp=self.inference_settings.get("run_timestamp"),
            extent=self.inference_settings.get("capture_extent"),
        )
        tiling_config = TilingConfig(
            chip_size=self.inference_settings.get("chip_size"),
            stride=self.inference_settings.get("stride"),
            band_mapping=self.inference_settings.get("band_mapping"),
        )
        normalized_task = (
            normalize_task(self.inference_settings.get("task_type") or DEFAULT_TASK)
            or DEFAULT_TASK
        )

        self.inference_settings["task_type"] = normalized_task
        self.inference_settings["pipeline"] = normalized_task

        request = InferenceRequest(
            task_type=normalized_task,
            provider_id=provider_id or "local",
            model_info=dict(self.model_info),
            inference_settings=dict(self.inference_settings),
            capture=capture_config,
            tiling=tiling_config,
            return_embeddings=self.inference_settings.get("return_embeddings", False),
            debug_mode=debug_mode,
        )

        if self.controller is None:
            self.controller = InferenceController(iface=self.iface, logger=self.logger)
            self.controller.finished.connect(self.on_inference_finished)
            self.controller.error.connect(self.on_inference_error)
            self.controller.progress.connect(self.on_progress_update)
            self.controller.tile_status.connect(self.on_tile_status)

        self.controller.run(request)

    def cancel_inference(self):
        if self.controller:
            self.controller.cancel()
        self._set_status_message(f"Cancelling inference for {self.model_id}...")
        self.infer_button.setEnabled(False)

    # ---------- Worker Callbacks ----------
    def on_inference_finished(self, result):  # result unused here
        layer_name = self._current_layer_name or "selected layer"
        self._set_status_message(
            f"Inference complete for {self.model_id} on {layer_name}."
        )
        self.progress_bar.setVisible(False)
        self._reset_button()

    def on_inference_error(self, error_msg):
        layer_name = self._current_layer_name or "selected layer"
        self._set_status_message(f"Inference failed on {layer_name}: {error_msg}")
        self.progress_bar.setVisible(False)
        self._reset_button()

    def on_progress_update(self, value):
        self.progress_bar.setValue(value)

    def on_tile_status(self, tile_index: int, status: str):
        overlay = getattr(self, "_tiling_overlay", None)
        if overlay is None:
            return
        try:
            overlay.set_tile_status(tile_index, status)
        except Exception:
            pass

    # ---------- Helpers ----------
    def _set_status_message(self, text):
        if text:
            self.status_label.setText(text)
            self.status_label.show()
        else:
            self.status_label.clear()
            self.status_label.hide()

    def _reset_button(self):
        self._running = False
        self.infer_button.setEnabled(True)
        self.infer_button.setText("Run Inference")

    def _configure_combo(self, combo: QComboBox, *, min_chars: int = 14) -> None:
        combo.setStyleSheet(style.combo_box_style())
        combo.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Fixed)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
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
            if layer and layer.type() == QgsMapLayer.RasterLayer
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
                return hf_card

        pipeline_value = (
            str(info.get("pipeline") or "").strip()
            or str(info.get("task") or "").strip()
            or str(info.get("source") or "").strip()
        )
        pipeline = pipeline_value or "Unknown task"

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
        self._update_tiling_overlay()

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

    def _is_layer_extent_supported(self, layer) -> bool:
        if layer is None:
            return True
        if not layer.isValid():
            return False
        if layer.type() != QgsMapLayer.RasterLayer:
            return False

        provider_key = ""
        try:
            if hasattr(layer, "providerType"):
                provider_key = (layer.providerType() or "").lower()
        except Exception:
            provider_key = ""

        if not provider_key:
            try:
                provider = (
                    layer.dataProvider() if hasattr(layer, "dataProvider") else None
                )
                if provider and hasattr(provider, "name"):
                    provider_key = (provider.name() or "").lower()
            except Exception:
                provider_key = ""

        if provider_key == "xyz":
            return False

        try:
            source = (layer.source() or "").lower()
        except Exception:
            source = ""
        if "type=xyz" in source:
            return False

        try:
            extent = layer.extent()
            if hasattr(extent, "isEmpty") and extent.isEmpty():
                return False
        except Exception:
            pass

        return True

    def _clear_capture_settings(self) -> None:
        for key in (
            "capture_layer_source",
            "capture_width",
            "capture_height",
            "capture_extent",
            "capture_method",
            "capture_temp_dir",
            "capture_temp_dirs",
            "capture_output_dir",
            "layer_source_override",
            "capture_format",
            "capture_timestamp",
        ):
            self.inference_settings.pop(key, None)

    def _get_project_directory(self) -> Optional[Path]:
        try:
            project = QgsProject.instance()
        except Exception:
            project = None

        project_path = ""
        if project is not None:
            try:
                project_path = project.fileName() or ""
            except Exception as exc:
                self.logger.debug("Failed to read project filename: %s", exc)
                project_path = ""

        if project_path:
            try:
                project_file = Path(project_path).expanduser().resolve()
                if project_file.is_dir():
                    return project_file
                return project_file.parent
            except Exception as exc:
                self.logger.debug(
                    "Unable to resolve project file path '%s': %s",
                    project_path,
                    exc,
                )

        home_path = ""
        if project is not None:
            try:
                home_path = project.homePath() or ""
            except Exception as exc:
                self.logger.debug("Failed to read project homePath: %s", exc)
                home_path = ""

        if home_path:
            try:
                home_dir = Path(home_path).expanduser()
                if not home_dir.is_absolute():
                    home_dir = home_dir.resolve()
                return home_dir
            except Exception as exc:
                self.logger.debug(
                    "Unable to resolve project homePath '%s': %s", home_path, exc
                )

        return None

    def _prepare_inference_run_directory(
        self, layer_name: str, timestamp: str
    ) -> Tuple[Path, bool]:
        project_dir = self._get_project_directory()
        layer_dir = canvas.sanitize_directory_name(layer_name) or "layer"

        if project_dir is not None:
            try:
                project = QgsProject.instance()
                project_name = project.baseName()
            except Exception:
                project_name = None

            if not project_name:
                project_name = project_dir.name

            project_dir_name = canvas.sanitize_directory_name(project_name) or "project"
            if project_dir_name == "layer":
                project_dir_name = "project"

            # Use same base directory as worker: nxmndr_outputs with inputs subdirectory
            run_dir = (
                project_dir
                / "nxmndr_outputs"
                / project_dir_name
                / timestamp
                / "inputs"
                / layer_dir
            )
            run_dir.mkdir(parents=True, exist_ok=True)
            return run_dir, False

        fallback_dir = Path(tempfile.mkdtemp(prefix="nxmndr_inference_capture_"))
        self.logger.debug(
            "Using temporary directory for inference capture: %s", fallback_dir
        )
        return fallback_dir, True

    def _apply_capture_settings(self, capture_info: dict) -> None:
        path = str(capture_info.get("path", ""))
        if path:
            self.inference_settings["capture_layer_source"] = path
            self.inference_settings["layer_source_override"] = path
            self.inference_settings["layer_source"] = path
        if not path:
            layer_source_path = capture_info.get("layer_source_path")
            if layer_source_path:
                layer_source_path = str(layer_source_path)
                self.inference_settings["capture_layer_source"] = layer_source_path
                self.inference_settings["layer_source_override"] = layer_source_path
                self.inference_settings["layer_source"] = layer_source_path
        width = capture_info.get("width")
        height = capture_info.get("height")
        if width is not None:
            self.inference_settings["capture_width"] = int(width)
        if height is not None:
            self.inference_settings["capture_height"] = int(height)
        extent = capture_info.get("extent")
        if extent is not None:
            self.inference_settings["capture_extent"] = extent
        method = capture_info.get("capture_method")
        if method:
            self.inference_settings["capture_method"] = method
        output_dir = capture_info.get("output_dir")
        if output_dir:
            self.inference_settings["capture_output_dir"] = output_dir
        temp_dir = capture_info.get("temp_dir")
        if temp_dir:
            self.inference_settings["capture_temp_dir"] = temp_dir
        timestamp = capture_info.get("timestamp")
        if timestamp:
            self.inference_settings["capture_timestamp"] = timestamp
        self.inference_settings["capture_format"] = capture_info.get(
            "format", "geotiff"
        )
        band_stats = capture_info.get("band_statistics")
        if band_stats:
            self.inference_settings["band_statistics"] = band_stats
        else:
            self.inference_settings.pop("band_statistics", None)

    def _gather_layer_band_statistics(self, layer) -> Optional[list]:
        if layer is None or not layer.isValid():
            return None
        try:
            band_count = layer.bandCount()
        except Exception:
            band_count = 0
        if band_count <= 0:
            return None

        try:
            renderer = layer.renderer()
        except Exception:
            renderer = None

        used_bands = None
        if renderer is not None:
            try:
                used = renderer.usesBands()
                if used:
                    used_bands = [
                        int(band) for band in used if isinstance(band, (int, float))
                    ]
            except Exception:
                used_bands = None

        if not used_bands:
            used_bands = list(range(1, band_count + 1))

        band_stats = []
        provider = None
        for band in used_bands:
            min_val = None
            max_val = None
            contrast_fn = None
            if renderer is not None:
                contrast_fn = getattr(renderer, "contrastEnhancement", None)
            contrast = None
            if callable(contrast_fn):
                try:
                    contrast = contrast_fn(band)
                except TypeError:
                    try:
                        contrast = contrast_fn()
                    except Exception:
                        contrast = None
            if contrast is not None:
                try:
                    min_val = float(contrast.minimumValue())
                except Exception:
                    pass
                try:
                    max_val = float(contrast.maximumValue())
                except Exception:
                    pass

            if (min_val is None or max_val is None) and renderer is not None:
                minmax_fn = getattr(renderer, "minMaxValues", None)
                if callable(minmax_fn):
                    try:
                        try:
                            minmax = minmax_fn(band)
                        except TypeError:
                            minmax = minmax_fn()
                        if isinstance(minmax, dict):
                            band_key = band if band in minmax else str(band)
                            band_info = minmax.get(band_key)
                            if isinstance(band_info, dict):
                                if min_val is None and band_info.get("min") is not None:
                                    min_val = float(band_info["min"])
                                if max_val is None and band_info.get("max") is not None:
                                    max_val = float(band_info["max"])
                        elif isinstance(minmax, (list, tuple)) and len(minmax) >= 2:
                            if min_val is None and minmax[0] is not None:
                                min_val = float(minmax[0])
                            if max_val is None and minmax[1] is not None:
                                max_val = float(minmax[1])
                    except Exception:
                        pass

            if min_val is None or max_val is None:
                if provider is None:
                    try:
                        provider = layer.dataProvider()
                    except Exception:
                        provider = None
                if provider is not None:
                    try:
                        stats = layer.bandStatistics(
                            band,
                            QgsRasterBandStats.Min | QgsRasterBandStats.Max,
                        )
                        if (
                            min_val is None
                            and getattr(stats, "minimumValue", None) is not None
                        ):
                            min_val = float(stats.minimumValue)
                        if (
                            max_val is None
                            and getattr(stats, "maximumValue", None) is not None
                        ):
                            max_val = float(stats.maximumValue)
                    except Exception:
                        pass

            if min_val is None and max_val is None:
                continue
            band_stats.append({"band": int(band), "min": min_val, "max": max_val})

        return band_stats or None

    def _capture_canvas_for_remote(self, layer, capture_mode: str) -> dict:
        if not self.iface or not hasattr(self.iface, "mapCanvas"):
            raise RuntimeError("QGIS interface is unavailable for capture.")

        map_canvas = self.iface.mapCanvas()
        if map_canvas is None:
            raise RuntimeError("No active map canvas to capture.")

        map_canvas.refresh()
        QApplication.processEvents()

        prompts_hidden = False
        if getattr(self, "sam_toolbar_widget", None):
            try:
                prompts_hidden = self.sam_toolbar_widget.hide_canvas_prompts()
            except Exception:
                prompts_hidden = False

        tiling_hidden = False
        overlay = getattr(self, "_tiling_overlay", None)
        if overlay:
            try:
                overlay.set_tiles_visible(False)
                tiling_hidden = True
            except Exception:
                tiling_hidden = False

        sanitized_name = canvas.sanitize_directory_name(layer.name())
        timestamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
        self.inference_settings["run_timestamp"] = timestamp
        run_dir, run_dir_is_temp = self._prepare_inference_run_directory(
            layer.name() or sanitized_name, timestamp
        )

        try:
            screenshot_path = run_dir / f"{sanitized_name}_{timestamp}_canvas.png"
            success, method = canvas.capture_canvas_image(
                map_canvas, str(screenshot_path), logger=self.logger
            )
            if not success:
                raise RuntimeError("Failed to capture the map canvas image.")

            try:
                with Image.open(screenshot_path) as captured_image:
                    if captured_image.mode == "RGBA":
                        captured_image = captured_image.convert("RGB")

                    if capture_mode == "center_1024":
                        processed_image = canvas.center_crop(
                            captured_image,
                            target_size=1024,
                            method_prefix="Inference capture",
                            logger=self.logger,
                        )
                        extent = canvas.calculate_cropped_extent(
                            map_canvas,
                            captured_image.size,
                            1024,
                            logger=self.logger,
                        )
                    else:
                        processed_image = captured_image.copy()
                        extent = map_canvas.extent()

                    processed_image.load()
            finally:
                try:
                    screenshot_path.unlink()
                except Exception:
                    pass

            geotiff_path = run_dir / f"{sanitized_name}_{timestamp}_{capture_mode}.tif"
            canvas.save_georeferenced_result(
                processed_image,
                str(geotiff_path),
                map_canvas,
                layer.name() or sanitized_name,
                extent=extent,
                metadata={"capture_mode": capture_mode, "capture_method": method},
                vectorize=False,
                logger=self.logger,
            )

            return {
                "path": str(geotiff_path),
                "layer_source_path": str(geotiff_path),
                "run_dir": str(run_dir),
                "run_dir_is_temp": run_dir_is_temp,
                "capture_timestamp": timestamp,
                "capture_extent": extent.toString(),
                "output_dir": str(run_dir),
            }
        finally:
            if tiling_hidden and getattr(self, "_tiling_overlay", None):
                try:
                    self._tiling_overlay.set_tiles_visible(True)
                except Exception:
                    pass

            if prompts_hidden and getattr(self, "sam_toolbar_widget", None):
                try:
                    self.sam_toolbar_widget.show_canvas_prompts()
                except Exception:
                    pass

            if run_dir_is_temp and run_dir.exists():
                # Only remove empty temp dirs; keep captured files
                try:
                    run_dir.rmdir()
                except OSError:
                    pass

    # ---------- Back Navigation ----------
    def on_back_clicked(self):
        self._set_status_message("")
        self.progress_bar.setVisible(False)
        # Notify parent to switch back via dedicated signal
        self.back_requested.emit()
