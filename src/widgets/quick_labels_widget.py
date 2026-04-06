# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
Quick Labels Widget for model labeling functionality.
"""

import base64
import datetime
import io
import json
import re
import traceback
from typing import Callable, Optional
from pathlib import Path

import cv2
import numpy as np
import rasterio
import requests
from PIL import Image, TiffImagePlugin
from PyQt5.QtCore import Qt, QTimer, QVariant
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from qgis.core import (
    QgsCoordinateTransform,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsMapLayerProxyModel,
    QgsPalettedRasterRenderer,
    QgsPointXY,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
    QgsVectorFileWriter,
    QgsVectorLayer,
)
from qgis.gui import QgsCollapsibleGroupBox, QgsMapLayerComboBox
from qgis.PyQt.QtGui import QColor
from rasterio.features import shapes
from rasterio.plot import reshape_as_image
from rasterio.transform import Affine

from .. import style
from ..debug_state import is_debug_mode
from ..plugin_settings import (
    DEFAULT_GPT_IMAGE_DEPLOYMENT,
    PluginSettings,
    QUICK_LABELS_CONNECTION_DIRECT,
)
from ..qgis_logging import get_qgis_logger
from . import canvas

logger = get_qgis_logger(__name__)

# Default color map for multi-class land cover segmentation
# Canonical color map as tuples - single source of truth
DEFAULT_COLOR_MAP_TUPLES = {
    "forest": (34, 139, 34),  # Forest green - Dense tree cover
    "grassland": (154, 205, 50),  # Yellow green - Grasslands, pastures
    "cropland": (255, 215, 0),  # Gold - Agricultural fields
    "urban": (255, 0, 0),  # Red - Built-up areas, cities
    "buildings": (139, 0, 0),  # Dark red - Individual buildings, structures
    "water": (0, 100, 200),  # Deep blue - Rivers, lakes, oceans
    "wetland": (0, 150, 150),  # Teal - Marshes, swamps
    "bare_soil": (160, 82, 45),  # Saddle brown - Exposed earth
    "rock": (105, 105, 105),  # Dim gray - Rocky outcrops
    "snow_ice": (255, 250, 250),  # Snow white - Snow/ice cover
    "roads": (64, 64, 64),  # Dark gray - Transportation
    "shrubland": (107, 142, 35),  # Olive drab - Scrub vegetation
    "barren": (210, 180, 140),  # Tan - Desert, wasteland
}

# String version for prompt generation
DEFAULT_COLOR_MAP = {
    class_name: f"RGB({r},{g},{b})"
    for class_name, (r, g, b) in DEFAULT_COLOR_MAP_TUPLES.items()
}

# Base prompt template for segmentation

BASE_PROMPT_TEMPLATE = """Using your in-built image generation capabilities, create a high-resolution, precise, pixel-by-pixel multi-class segmentation map for this satellite imagery tile. The output must:    
- Have sharp, clean boundaries with no anti-aliasing or blurring between regions    
- Ensure each pixel is a solid color (no gradients or mixed colors)    
- Ensure every pixel is assigned to one of the above classes using the exact RGB values specified below    
- Accurately segment all distinct objects and regions    
- Have no text, labels, or annotations overlaid on the image - only the colored segmentation regions    
- Look like a computer vision style segmentation mask with clear class boundaries    
- EXTREMELY CRITICAL: Use only the RGB values listed here, no other colors allowed!    

REQUIREMENTS:
- Sharp, clean boundaries with no anti-aliasing or blurring
- Each pixel must be a solid color (no gradients or mixed colors)
- Accurately segment all distinct objects and regions
- No text, labels, or annotations - only colored segmentation regions
- Computer vision style mask with clear class boundaries
- Robust to satellite imagery artifacts (clouds, shadows, stitching)

{output_format}

Output a high-quality segmentation mask that maintains spatial consistency and realistic boundaries."""

CONFIGURE_MODELS_ITEM_TEXT = "Configure..."

API_SIZES = {(1024, 1024), (1024, 1536), (1536, 1024)}
# API_SIZES = {(512, 512), (768, 512), (512, 768)}


def create_quick_labels_prompt(classes_info, symbols=None):
    """Create consolidated prompt, color map, and palette usage flag."""

    color_map = [
        {
            "id": 0,
            "label": "Background",
            "key": "background",
            "rgb": [0, 0, 0],
        }
    ]

    use_default_colormap = not classes_info

    if use_default_colormap:
        color_instructions = "\n".join(
            [
                f"- {class_name}: {color}"
                for class_name, color in DEFAULT_COLOR_MAP.items()
            ]
        )

        for idx, (class_name, (r, g, b)) in enumerate(
            DEFAULT_COLOR_MAP_TUPLES.items(), start=1
        ):
            color_map.append(
                {
                    "id": idx,
                    "label": class_name.replace("_", " ").title(),
                    "key": class_name,
                    "rgb": [r, g, b],
                }
            )

        output_format = f"""Use EXACTLY these RGB colors for each land cover class:
{color_instructions}

CRITICAL: Use only these exact RGB values - no other colors allowed!"""

    else:
        class_descriptions = []
        for i, class_info in enumerate(classes_info, start=1):
            class_name = class_info.get("label", f"Class {i}")

            symbol_info = None
            if symbols and class_info.get("value") in symbols:
                symbol_info = symbols.get(class_info.get("value"))

            rgb_color = None
            if symbol_info and symbol_info.get("color"):
                color_details = symbol_info["color"]
                rgb_color = [
                    color_details.get("red", 0),
                    color_details.get("green", 0),
                    color_details.get("blue", 0),
                ]

            if rgb_color is None:
                gray_value = min(255, i * 50)
                rgb_color = [gray_value, gray_value, gray_value]
                class_descriptions.append(
                    f"- {class_name}: grayscale value {gray_value}"
                )
            else:
                class_descriptions.append(
                    f"- {class_name}: RGB({rgb_color[0]},{rgb_color[1]},{rgb_color[2]})"
                )

            color_map.append(
                {
                    "id": i,
                    "label": class_name,
                    "key": str(class_info.get("value", class_name)),
                    "rgb": rgb_color,
                }
            )

        class_list = "\n".join(class_descriptions)
        output_format = f"""Extend these existing classes to unlabeled areas:
{class_list}

Study existing labeled patterns and apply the same classes to similar regions.
Use the listed colors/values with background/unlabeled as 0 (black)."""

    prompt = BASE_PROMPT_TEMPLATE.format(output_format=output_format)
    apply_palette_to_output = use_default_colormap
    return prompt, color_map, apply_palette_to_output


def decode_band_values(packed_value, band_count):
    """Decode packed pixel value back into per-band values."""
    if band_count <= 1:
        return [int(packed_value)]

    values = []
    for band_index in range(band_count):
        shift = 8 * (band_count - band_index - 1)
        band_value = (int(packed_value) >> shift) & 0xFF
        values.append(band_value)
    return values


def polygon_geometry_from_coords(coordinates):
    """Build a QgsGeometry polygon from coordinate rings."""
    if not coordinates:
        return None

    rings = []
    for ring in coordinates:
        if not ring or len(ring) < 4:
            continue
        points = [QgsPointXY(float(x), float(y)) for x, y in ring]
        rings.append(points)

    if not rings:
        return None

    return QgsGeometry.fromPolygonXY(rings)


def geometries_from_mapping(geom_mapping):
    """Create QgsGeometry objects from a GeoJSON-style mapping."""
    if not geom_mapping:
        return []

    geom_type = geom_mapping.get("type")
    coordinates = geom_mapping.get("coordinates")

    if not coordinates:
        return []

    if geom_type == "Polygon":
        geometry = polygon_geometry_from_coords(coordinates)
        return [geometry] if geometry else []

    if geom_type == "MultiPolygon":
        geometries = []
        for polygon_coords in coordinates:
            geometry = polygon_geometry_from_coords(polygon_coords)
            if geometry:
                geometries.append(geometry)
        return geometries

    logger.debug(f"Unsupported geometry type for vectorization: {geom_type}")
    return []


def vectorize_segmentation(
    image_array,
    band_count,
    geotransform,
    crs,
    output_path,
    layer_name,
    metadata,
    skip_zero=True,
):
    """Create a vector layer by polygonizing contiguous pixel regions."""
    if image_array is None:
        logger.warning("Vectorization requested with no image data")
        return None

    height, width = image_array.shape[:2]
    logger.info(
        f"Vectorizing segmentation: image size {width}x{height}, bands={band_count}"
    )

    try:
        transform = Affine.from_gdal(*geotransform)
    except Exception as e:
        logger.error(f"Failed to build affine transform from geotransform: {e}")
        return None

    if band_count <= 1:
        combined = image_array.astype(np.uint32)
    else:
        combined = np.zeros((height, width), dtype=np.uint64)
        for band_index in range(band_count):
            shift = 8 * (band_count - band_index - 1)
            band_data = image_array[:, :, band_index].astype(np.uint64)
            combined |= band_data << shift

    geometries_iter = shapes(combined, mask=None, transform=transform)

    fields = QgsFields()
    fields.append(QgsField("packed_value", QVariant.LongLong))
    for band_index in range(band_count):
        fields.append(QgsField(f"band_{band_index + 1}", QVariant.Int))

    vector_uri = f"Polygon?crs={crs.authid()}"
    memory_layer = QgsVectorLayer(vector_uri, layer_name, "memory")
    provider = memory_layer.dataProvider()
    provider.addAttributes(fields)
    memory_layer.updateFields()

    features = []
    for geom_mapping, packed_value in geometries_iter:
        if packed_value is None:
            continue

        packed_int = int(packed_value)
        band_values = decode_band_values(packed_int, band_count)

        if skip_zero and all(value == 0 for value in band_values):
            continue

        geometries = geometries_from_mapping(geom_mapping)
        if not geometries:
            continue

        for geometry in geometries:
            if geometry is None or geometry.isEmpty():
                continue

            feature = QgsFeature(fields)
            feature.setGeometry(geometry)
            attributes = [packed_int]
            attributes.extend(int(value) for value in band_values)
            feature.setAttributes(attributes)
            features.append(feature)

    if not features:
        logger.warning("Vectorization produced no features; skipping vector layer")
        return None

    provider.addFeatures(features)
    memory_layer.updateExtents()

    save_options = QgsVectorFileWriter.SaveVectorOptions()
    save_options.driverName = "GPKG"
    save_options.fileEncoding = "UTF-8"
    save_options.layerName = layer_name
    save_options.actionOnExistingFile = QgsVectorFileWriter.CreateOrOverwriteFile

    error, _, _ = QgsVectorFileWriter.writeAsVectorFormatV2(
        memory_layer,
        str(output_path),
        QgsProject.instance().transformContext(),
        save_options,
    )

    if error != QgsVectorFileWriter.NoError:
        logger.error(
            f"Failed to write vectorized segmentation (error {error}) to {output_path}"
        )
        return None

    vector_layer_uri = f"{output_path}|layername={layer_name}"
    vector_layer = QgsVectorLayer(vector_layer_uri, layer_name, "ogr")

    if not vector_layer.isValid():
        logger.error(f"Vector layer failed to load from {vector_layer_uri}")
        return None

    for key, value in metadata.items():
        vector_layer.setCustomProperty(key, str(value))

    logger.info(f"Vectorized segmentation saved to: {output_path}")

    QgsProject.instance().addMapLayer(vector_layer)
    logger.info(
        f"Vectorized segmentation added to project as layer '{layer_name}' ({len(features)} features)"
    )
    return vector_layer


def align_images_ecc(reference_image, target_image):
    """Align target image to reference image using ECC."""
    try:
        logger.info("Starting ECC-based image alignment...")

        ref_cv = cv2.cvtColor(np.array(reference_image), cv2.COLOR_RGB2GRAY)
        target_cv = cv2.cvtColor(np.array(target_image), cv2.COLOR_RGB2GRAY)

        logger.info(f"Reference image shape: {ref_cv.shape}")
        logger.info(f"Target image shape: {target_cv.shape}")

        if ref_cv.shape != target_cv.shape:
            logger.info(
                f"Resizing target image from {target_cv.shape} to {ref_cv.shape}"
            )
            target_cv = cv2.resize(target_cv, (ref_cv.shape[1], ref_cv.shape[0]))

        warp_matrix = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)

        logger.info("Running ECC alignment algorithm...")
        try:
            cc, warp_matrix = cv2.findTransformECC(
                ref_cv, target_cv, warp_matrix, cv2.MOTION_AFFINE, criteria
            )
            logger.info(
                f"ECC alignment successful with correlation coefficient: {cc:.6f}"
            )
            logger.info(f"Transformation matrix:\n{warp_matrix}")

            if target_image.mode == "RGB":
                target_array = np.array(target_image)
                aligned_array = cv2.warpAffine(
                    target_array,
                    warp_matrix,
                    (target_array.shape[1], target_array.shape[0]),
                    flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                )
                aligned_image = Image.fromarray(aligned_array, mode="RGB")
            else:
                target_array = np.array(target_image)
                aligned_array = cv2.warpAffine(
                    target_array,
                    warp_matrix,
                    (target_array.shape[1], target_array.shape[0]),
                    flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                )
                aligned_image = Image.fromarray(aligned_array, mode="L")

            logger.info("Image alignment completed successfully")
            return aligned_image, warp_matrix, cc

        except cv2.error as cv_err:
            logger.warning(f"ECC alignment failed: {cv_err}")
            logger.info("Returning original target image without alignment")
            return target_image, None, 0.0

    except Exception as e:
        logger.error(f"Error during ECC alignment: {e}")
        logger.info("Returning original target image without alignment")
        return target_image, None, 0.0


def normalize_to_uint8(data, min_max_values=None):
    """Normalize data to 0-255 range for uint8 image format."""
    logger.debug(f"Input data shape: {data.shape}")
    logger.debug(f"Input data type: {data.dtype}")
    logger.debug(f"Input data range: min={np.nanmin(data)}, max={np.nanmax(data)}")

    valid_data = data[~np.isnan(data)]
    logger.debug(f"Valid data count: {len(valid_data)} / {data.size}")

    if len(valid_data) == 0:
        logger.warning("All data is NaN, returning zeros")
        return np.zeros_like(data, dtype=np.uint8)

    if min_max_values is not None:
        min_val, max_val = min_max_values
        logger.debug(f"Using layer min/max values: min={min_val}, max={max_val}")
    else:
        min_val = np.min(valid_data)
        max_val = np.max(valid_data)
        logger.debug(f"Using data-derived range: min={min_val}, max={max_val}")

    if max_val == min_val:
        logger.warning(f"Min and max values are equal ({max_val}), using middle gray")
        return np.full_like(data, 128, dtype=np.uint8)

    clipped_data = np.clip(data, min_val, max_val)
    normalized = (clipped_data - min_val) / (max_val - min_val) * 255

    normalized = np.nan_to_num(normalized, nan=0.0)
    result = normalized.astype(np.uint8)

    logger.debug(f"Output range: min={np.min(result)}, max={np.max(result)}")
    logger.debug(f"Output unique values count: {len(np.unique(result))}")

    return result


def get_default_class_color(class_index):
    """Provide a fallback RGB color for a class index."""

    colors = [
        QColor(255, 0, 0),
        QColor(0, 255, 0),
        QColor(0, 0, 255),
        QColor(255, 255, 0),
        QColor(255, 0, 255),
        QColor(0, 255, 255),
        QColor(255, 128, 0),
        QColor(128, 0, 255),
        QColor(0, 128, 255),
        QColor(255, 128, 128),
    ]

    return colors[class_index % len(colors)]


class QuickLabelsWidget(QWidget):
    """Widget for quick labels functionality with layer selectors."""

    def __init__(
        self,
        parent=None,
        iface=None,
        settings=None,
        open_settings_callback=None,
        azure_token_provider: Optional[Callable[[], Optional[str]]] = None,
    ):
        super().__init__(parent)
        self.iface = iface
        self.is_cancelled = False  # Flag to track cancellation
        self.worker_thread = None  # Worker thread for generation
        self.original_layer_states = {}  # Store original layer visibility states
        self.saved_input_layer = None  # Store input layer selection to preserve it

        # Shared plugin settings and callback to open the global dialog
        self.settings = settings or PluginSettings()
        self.open_settings_callback = open_settings_callback
        self.azure_token_provider = azure_token_provider

        self.last_valid_model_index = -1
        self.available_models = []

        try:
            logger.debug("QuickLabelsWidget: Setting up UI")
            self.setup_ui()
            logger.debug("QuickLabelsWidget: UI setup complete")

            logger.debug("QuickLabelsWidget: Setting active layer")
            self.set_active_layer()
            logger.debug("QuickLabelsWidget: Initialization complete")
        except Exception as e:
            logger.error(f"QuickLabelsWidget initialization error: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise

    def on_settings_changed(self):
        """Refresh widget state when shared plugin settings are updated."""

        logger.debug(
            "QuickLabelsWidget: Detected plugin settings change; refreshing UI"
        )
        self._apply_quick_label_settings_to_ui()
        self.populate_model_combo()

    def _initialize_quick_label_settings(self):
        """Load persisted quick label preferences and wire change handlers."""

        self._apply_quick_label_settings_to_ui()
        self.alignment_checkbox.stateChanged.connect(
            self._handle_alignment_checkbox_changed
        )
        self.vectorize_checkbox.stateChanged.connect(
            self._handle_vectorize_checkbox_changed
        )

    def _apply_quick_label_settings_to_ui(self):
        """Update option checkboxes to reflect persisted settings."""

        align_enabled = self.settings.quick_labels_align_output()
        vectorize_enabled = self.settings.quick_labels_vectorize_output()

        self.alignment_checkbox.blockSignals(True)
        self.vectorize_checkbox.blockSignals(True)
        self.alignment_checkbox.setChecked(align_enabled)
        self.vectorize_checkbox.setChecked(vectorize_enabled)
        self.alignment_checkbox.blockSignals(False)
        self.vectorize_checkbox.blockSignals(False)

    def _handle_alignment_checkbox_changed(self, state):
        """Persist alignment preference when user toggles the option."""

        self.settings.set_quick_labels_align_output(state == Qt.Checked)

    def _handle_vectorize_checkbox_changed(self, state):
        """Persist vectorization preference when user toggles the option."""

        self.settings.set_quick_labels_vectorize_output(state == Qt.Checked)

    def _is_direct_connection(self) -> bool:
        return (
            self.settings.quick_labels_connection_mode()
            == QUICK_LABELS_CONNECTION_DIRECT
        )

    def _current_azure_token(self) -> Optional[str]:
        if not callable(self.azure_token_provider):
            return None

        try:
            token = self.azure_token_provider()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.error(f"Failed to retrieve Azure token: {exc}")
            return None

        if not token:
            return None

        normalized = str(token).strip()
        return normalized or None

    def _ensure_connection_ready(self, context: str) -> bool:
        if not self._is_direct_connection():
            return True

        endpoint = self.settings.azure_direct_endpoint()
        api_version = self.settings.azure_direct_api_version()
        token = self._current_azure_token()

        missing = []
        if not endpoint:
            missing.append("endpoint URL")
        if not token:
            missing.append("Azure AI Foundry login (Settings > Authentication)")
        if not api_version:
            missing.append("API version")

        if missing:
            QMessageBox.warning(
                self,
                "Azure configuration required",
                "Direct Azure deployment mode is selected, but the following details "
                f"are missing: {', '.join(missing)}.\n\n"
                "Use Settings to update the configuration or sign in, then retry"
                f" {context}.",
            )
            return False

        return True

    def _build_request_headers(self):
        if not self._is_direct_connection():
            return {}

        token = self._current_azure_token()
        headers = {"Accept": "application/json"}

        if not token:
            logger.debug(
                "QuickLabelsWidget: Direct connection active but Azure token is missing"
            )
            return headers

        headers["Authorization"] = f"Bearer {token}"
        return headers

    def build_api_url(self, path):
        """Construct a URL relative to the configured Azure shim host."""

        base_url = self.settings.build_api_url(path)

        if (
            self.settings.quick_labels_connection_mode()
            == QUICK_LABELS_CONNECTION_DIRECT
        ):
            api_version = self.settings.azure_direct_api_version()
            if api_version:
                separator = "&" if "?" in base_url else "?"
                if "api-version=" not in base_url:
                    base_url = f"{base_url}{separator}api-version={api_version}"

        logger.debug(f"Constructed API URL: {base_url}")
        return base_url

    def show_plugin_settings(self):
        """Invoke the shared plugin settings dialog if available."""

        if not callable(self.open_settings_callback):
            logger.warning("Plugin settings dialog callback is not configured")
            return False

        try:
            result = self.open_settings_callback()
        except Exception as exc:
            logger.error(f"Error while opening plugin settings dialog: {exc}")
            return False

        return bool(result)

    def handle_model_combo_activated(self, index):
        """Handle selections in the model combo box, including Configure action."""

        if index < 0:
            return

        text = self.model_combo.itemText(index)

        if text == CONFIGURE_MODELS_ITEM_TEXT:
            # Restore previous selection before opening configuration dialog
            self.model_combo.blockSignals(True)
            fallback_index = self.last_valid_model_index
            if fallback_index < 0 and self.available_models:
                fallback_index = 0

            if 0 <= fallback_index < len(self.available_models):
                self.model_combo.setCurrentIndex(fallback_index)
            elif self.available_models:
                self.model_combo.setCurrentIndex(0)
            self.model_combo.blockSignals(False)

            if self.show_plugin_settings():
                self.populate_model_combo()
            return

        if index >= len(self.available_models):
            # Ignore the Configure entry
            return

        self.last_valid_model_index = index
        selected_model = text.strip()
        if selected_model:
            self.settings.set_last_selected_model(selected_model)

    def populate_model_combo(self):
        """Populate the model combo box with available vision models."""

        previous_selection = self.model_combo.currentText()
        if previous_selection == CONFIGURE_MODELS_ITEM_TEXT:
            previous_selection = ""

        self.model_combo.blockSignals(True)
        self.model_combo.clear()

        fetched_models = self.fetch_vision_models()
        logger.info(
            "populate_model_combo: Received %d models from fetch_vision_models",
            len(fetched_models),
        )
        unique_models = []
        for model in fetched_models:
            normalized = (model or "").strip()
            if normalized and normalized not in unique_models:
                unique_models.append(normalized)

        default_model = (
            self.settings.default_deployment() or DEFAULT_GPT_IMAGE_DEPLOYMENT
        )
        if default_model and default_model not in unique_models:
            unique_models.insert(0, default_model)

        if not unique_models:
            fallback = default_model or DEFAULT_GPT_IMAGE_DEPLOYMENT
            unique_models = [fallback]
            logger.warning(
                "QuickLabelsWidget: Failed to fetch models; using default deployment fallback",
            )

        self.available_models = unique_models

        for model in unique_models:
            self.model_combo.addItem(model)
            logger.debug(f"Added model to combo box: {model}")

        # Append configuration action item at the end
        self.model_combo.addItem(CONFIGURE_MODELS_ITEM_TEXT)

        last_saved_model = self.settings.last_selected_model()
        selection_target = (
            (last_saved_model or "").strip()
            or (previous_selection or "").strip()
            or default_model
            or unique_models[0]
        )

        if selection_target in unique_models:
            index = unique_models.index(selection_target)
        else:
            index = 0

        self.model_combo.setCurrentIndex(index)
        self.last_valid_model_index = index
        selected_model = unique_models[index]
        self.settings.set_last_selected_model(selected_model)

        self.model_combo.blockSignals(False)

    def get_selected_model(self):
        """Get the currently selected model from the combo box."""

        current_text = self.model_combo.currentText()

        if current_text == CONFIGURE_MODELS_ITEM_TEXT:
            if 0 <= self.last_valid_model_index < len(self.available_models):
                return self.available_models[self.last_valid_model_index]
            return self.settings.default_deployment()

        return current_text

    def populate_test_models(self):
        """Populate combo box with test models for debugging."""

        logger.info("Populating combo box with test models for debugging")
        self.model_combo.blockSignals(True)
        self.model_combo.clear()

        self.available_models = [
            "gpt-4o-vision-test",
            "gpt-4-turbo-vision-test",
            "claude-3-vision-test",
            "test-model-1",
            "test-model-2",
        ]

        for model in self.available_models:
            self.model_combo.addItem(model)
            logger.info(f"Added test model: {model}")

        self.model_combo.addItem(CONFIGURE_MODELS_ITEM_TEXT)
        self.model_combo.setCurrentIndex(0)
        self.last_valid_model_index = 0

        if self.available_models:
            self.settings.set_last_selected_model(self.available_models[0])

        self.model_combo.blockSignals(False)
        logger.info(
            f"Test models populated. Combo box has {self.model_combo.count()} items"
        )

        # Verify contents
        for i in range(self.model_combo.count()):
            logger.info(f"  Item {i}: {self.model_combo.itemText(i)}")

    def crop_center(self, image, method_prefix="", target_size=1024):
        """Delegate to shared center crop helper with configurable size."""

        return canvas.center_crop(
            image,
            target_size=target_size,
            method_prefix=method_prefix,
            logger=logger,
        )

    # existing methods continue below...

    def setup_ui(self):
        """Set up the user interface."""
        style.apply_plugin_styles(self)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)

        # Title
        title_label = QLabel("Quick Labels")
        title_label.setStyleSheet(style.section_title_style())
        layout.addWidget(title_label)

        # Input layer selector
        input_layout = QHBoxLayout()
        input_layout.setSpacing(5)  # Reduce spacing between widgets
        input_label = QLabel("Input layer:")
        input_label.setMinimumWidth(60)  # Reduced from 80 to 60
        input_label.setStyleSheet(style.control_label_style())
        self.input_layer_combo = QgsMapLayerComboBox()
        self.input_layer_combo.setFilters(QgsMapLayerProxyModel.RasterLayer)
        input_layout.addWidget(input_label)
        input_layout.addWidget(self.input_layer_combo)
        layout.addLayout(input_layout)

        # Labels layer selector (optional)
        labels_layout = QHBoxLayout()
        labels_layout.setSpacing(5)  # Reduce spacing between widgets
        labels_label = QLabel("Classes from:")
        labels_label.setMinimumWidth(60)  # Reduced from 80 to 60
        labels_label.setStyleSheet(style.control_label_style())
        self.labels_layer_combo = QgsMapLayerComboBox()
        self.labels_layer_combo.setFilters(QgsMapLayerProxyModel.VectorLayer)
        self.labels_layer_combo.setAllowEmptyLayer(True)
        self.labels_layer_combo.setShowCrs(True)
        self.labels_layer_combo.setLayer(None)  # Default to None (no labels layer)
        labels_layout.addWidget(labels_label)
        labels_layout.addWidget(self.labels_layer_combo)
        layout.addLayout(labels_layout)

        # Model selector
        model_layout = QHBoxLayout()
        model_layout.setSpacing(5)  # Reduce spacing between widgets
        model_label = QLabel("Model:")
        model_label.setMinimumWidth(60)  # Reduced from 80 to 60
        model_label.setStyleSheet(style.control_label_style())
        self.model_combo = QComboBox()
        self.model_combo.setStyleSheet(style.combo_box_style())
        self.model_combo.activated.connect(self.handle_model_combo_activated)

        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model_combo)
        layout.addLayout(model_layout)

        # Populate model combo box - do this after UI is fully set up
        # Use QTimer to delay population until after widget is fully initialized
        QTimer.singleShot(100, self.populate_model_combo)  # 100ms delay

        # Custom prompt section (collapsible)
        self.prompt_group = QgsCollapsibleGroupBox("Custom options")
        self.prompt_group.setCollapsed(True)  # Collapsed by default
        self.prompt_group.setStyleSheet(
            f"""
            QgsCollapsibleGroupBox {{ 
                margin: 2px 0px; 
                padding: 4px 0px; 
                border: none;
            }}
            QgsCollapsibleGroupBox::title {{ 
                margin-left: 20px;
                padding: 0px;
                font-weight: normal;
                font-size: {style.BASE_FONT_PX}px;
            }}
            QgsCollapsibleGroupBox::indicator {{
                margin-right: 4px;
            }}
        """
        )

        # Create a layout for the collapsible group box with proper spacing
        prompt_layout = QVBoxLayout(self.prompt_group)
        prompt_layout.setContentsMargins(
            10, 16, 10, 12
        )  # Better balanced margins with more top space
        prompt_layout.setSpacing(4)  # Small spacing between elements

        # Custom options checkboxes
        options_layout = QHBoxLayout()
        options_layout.setSpacing(6)

        self.alignment_checkbox = QCheckBox("Align output")
        self.alignment_checkbox.setStyleSheet(style.control_label_style())
        self.alignment_checkbox.setToolTip(
            "Align the generated segmentation mask to the captured imagery using ECC."
        )
        options_layout.addWidget(self.alignment_checkbox)

        self.vectorize_checkbox = QCheckBox("Vectorize")
        self.vectorize_checkbox.setStyleSheet(style.control_label_style())
        self.vectorize_checkbox.setToolTip(
            "Polygonize the segmentation mask into a vector layer after saving."
        )
        options_layout.addWidget(self.vectorize_checkbox)
        options_layout.addStretch()

        prompt_layout.addLayout(options_layout)

        self._initialize_quick_label_settings()

        # Text input for custom prompt
        self.custom_prompt_input = QTextEdit()
        self.custom_prompt_input.setPlaceholderText(
            "Enter a custom prompt to override the default segmentation instructions. Leave empty to use the default prompt."
        )
        self.custom_prompt_input.setMaximumHeight(
            90
        )  # Slightly taller for better text editing
        self.custom_prompt_input.setMinimumHeight(70)  # Better minimum height
        self.custom_prompt_input.setStyleSheet(
            f"""
            QTextEdit {{ 
                margin: 2px; 
                padding: 8px; 
                border: 1px solid #ccc; 
                border-radius: 3px;
                background-color: white;
                font-family: inherit;
                font-size: {style.BASE_FONT_PX}px;
            }}
        """
        )
        self.custom_prompt_input.setContentsMargins(0, 0, 0, 0)
        self.custom_prompt_input.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        prompt_layout.addWidget(self.custom_prompt_input)

        layout.addWidget(self.prompt_group)

        # Action buttons
        button_layout = QHBoxLayout()
        self.generate_button = QPushButton("Generate Quick Labels")
        self.generate_button.setStyleSheet(style.button_style())
        self.generate_button.clicked.connect(self.generate_quick_labels)

        button_layout.addWidget(self.generate_button)
        layout.addLayout(button_layout)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)  # Initially hidden
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setFormat("%p%")
        layout.addWidget(self.progress_bar)

        # Debug-only canvas capture button at the bottom of the panel
        self.capture_canvas_button = QPushButton("Capture Canvas Center Crop")
        self.capture_canvas_button.setStyleSheet(style.button_style())
        self.capture_canvas_button.clicked.connect(self.capture_canvas_center_crop)
        self.capture_canvas_button.setVisible(is_debug_mode())
        layout.addWidget(self.capture_canvas_button)

        # Add stretch to push content to top
        layout.addStretch()

    def capture_canvas_center_crop(self):
        """Capture the active canvas and save a 1024x1024 center crop for debugging."""
        if not is_debug_mode():
            logger.debug(
                "Capture canvas button invoked while debug mode disabled; ignoring request."
            )
            return

        if not self.iface:
            QMessageBox.warning(
                self,
                "Capture Unavailable",
                "QGIS interface is unavailable, so the canvas cannot be captured.",
            )
            logger.error("Cannot capture canvas: iface is None")
            return

        map_canvas = self.iface.mapCanvas()
        if map_canvas is None:
            QMessageBox.warning(
                self,
                "Capture Unavailable",
                "No active map canvas was found to capture.",
            )
            logger.error("Cannot capture canvas: mapCanvas returned None")
            return

        map_canvas.refresh()
        QApplication.processEvents()

        input_layer = self.input_layer_combo.currentLayer()
        layer_name = input_layer.name() if input_layer else "canvas"
        sanitized_layer_name = canvas.sanitize_directory_name(layer_name)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        output_dir = self.prepare_output_directory(layer_name, timestamp)
        if output_dir is None:
            QMessageBox.critical(
                self,
                "Project Directory Required",
                "Quick Labels requires a saved and writable QGIS project directory so results can be stored alongside the project.\n"
                "Please save the project (or adjust permissions) and try again.",
            )
            return

        full_canvas_path = output_dir / f"{sanitized_layer_name}_canvas.png"
        center_crop_path = output_dir / f"{sanitized_layer_name}_center_crop_1024.png"

        capture_success, capture_method = canvas.capture_canvas_image(
            map_canvas, str(full_canvas_path), logger
        )
        if not capture_success:
            QMessageBox.critical(
                self,
                "Canvas Capture Failed",
                "The map canvas could not be captured. See the logs for more details.",
            )
            return

        try:
            with Image.open(full_canvas_path) as saved_image:
                if saved_image.mode == "RGBA":
                    saved_image = saved_image.convert("RGB")
                cropped_image = self.crop_center(
                    saved_image, method_prefix="Debug canvas capture"
                )
                cropped_image.save(str(center_crop_path), "PNG")
                cropped_size = center_crop_path.stat().st_size
                logger.info(
                    "Saved canvas center crop to %s (%d bytes) using %s",
                    center_crop_path,
                    cropped_size,
                    capture_method,
                )
        except Exception as crop_error:
            logger.error(f"Failed to process canvas capture: {crop_error}")
            QMessageBox.critical(
                self,
                "Capture Failed",
                "The captured canvas image could not be processed. See the logs for details.",
            )
            return
        finally:
            try:
                full_canvas_path.unlink()
                logger.debug(f"Removed intermediate canvas capture {full_canvas_path}")
            except FileNotFoundError:
                logger.debug(
                    f"Intermediate canvas capture already removed: {full_canvas_path}"
                )
            except Exception as cleanup_error:
                logger.warning(
                    f"Failed to remove intermediate canvas capture {full_canvas_path}: {cleanup_error}"
                )

        QMessageBox.information(
            self,
            "Canvas Center Crop Saved",
            f"Saved 1024x1024 center crop to:\n{center_crop_path}",
        )

    def read_layer_symbology(self, layer):
        """Read classes and symbols from a vector layer's symbology."""
        if not layer:
            return None, None

        renderer = layer.renderer()
        classes = []
        symbols = {}

        try:
            # Check renderer type
            renderer_type = renderer.type()
            logger.debug(f"Layer renderer type: {renderer_type}")

            if renderer_type == "categorizedSymbol":
                # Categorized renderer - most common for classified data

                categories = renderer.categories()
                logger.debug(f"Found {len(categories)} categories in symbology")

                for category in categories:
                    class_value = category.value()
                    class_label = category.label()
                    symbol = category.symbol()

                    classes.append(
                        {"value": class_value, "label": class_label, "symbol": symbol}
                    )

                    # Extract symbol properties
                    symbol_info = self.extract_symbol_properties(symbol)
                    symbols[class_value] = symbol_info

                    logger.debug(f"Class: {class_label} (value: {class_value})")

            elif renderer_type == "graduatedSymbol":
                # Graduated renderer - for continuous data broken into ranges

                ranges = renderer.ranges()
                logger.debug(f"Found {len(ranges)} ranges in symbology")

                for range_item in ranges:
                    lower_value = range_item.lowerValue()
                    upper_value = range_item.upperValue()
                    range_label = range_item.label()
                    symbol = range_item.symbol()

                    classes.append(
                        {
                            "lower": lower_value,
                            "upper": upper_value,
                            "label": range_label,
                            "symbol": symbol,
                        }
                    )

                    symbol_info = self.extract_symbol_properties(symbol)
                    symbols[f"{lower_value}-{upper_value}"] = symbol_info

                    logger.debug(
                        f"Range: {range_label} ({lower_value} - {upper_value})"
                    )

            elif renderer_type == "singleSymbol":
                # Single symbol - all features use same symbol
                symbol = renderer.symbol()

                classes.append(
                    {"value": "single", "label": "All features", "symbol": symbol}
                )

                symbol_info = self.extract_symbol_properties(symbol)
                symbols["single"] = symbol_info

                logger.debug("Single symbol renderer")

            elif renderer_type == "RuleRenderer":
                # Rule-based renderer - uses expressions to determine symbology

                root_rule = renderer.rootRule()
                rules = root_rule.children()

                logger.debug(f"Found {len(rules)} rules in symbology")

                for rule in rules:
                    rule_label = rule.label() or "Unnamed rule"
                    rule_filter = rule.filterExpression()
                    symbol = rule.symbol()

                    classes.append(
                        {"filter": rule_filter, "label": rule_label, "symbol": symbol}
                    )

                    symbol_info = self.extract_symbol_properties(symbol)
                    symbols[rule_label] = symbol_info

                    logger.debug(f"Rule: {rule_label} (filter: {rule_filter})")

            else:
                logger.warning(f"Unsupported renderer type: {renderer_type}")
                return None, None

        except Exception as e:
            logger.error(f"Error reading layer symbology: {e}")
            return None, None

        return classes, symbols

    def extract_symbol_properties(self, symbol):
        """Extract properties from a QGIS symbol."""
        if not symbol:
            return {}

        try:
            symbol_info = {
                "type": symbol.type(),  # Point, Line, Fill
                "color": None,
                "size": None,
                "width": None,
                "opacity": symbol.opacity(),
            }

            # Get color from first symbol layer
            if symbol.symbolLayerCount() > 0:
                symbol_layer = symbol.symbolLayer(0)

                # Try to get color (different methods for different symbol types)
                if hasattr(symbol_layer, "color"):
                    color = symbol_layer.color()
                    symbol_info["color"] = {
                        "red": color.red(),
                        "green": color.green(),
                        "blue": color.blue(),
                        "alpha": color.alpha(),
                        "name": color.name(),
                    }

                # Try to get size/width
                if hasattr(symbol_layer, "size"):
                    symbol_info["size"] = symbol_layer.size()
                if hasattr(symbol_layer, "width"):
                    symbol_info["width"] = symbol_layer.width()

            return symbol_info

        except Exception as e:
            logger.error(f"Error extracting symbol properties: {e}")
            return {}

    def get_layer_classes_summary(self, layer):
        """Get a summary of classes in the layer for display/logging."""
        classes, symbols = self.read_layer_symbology(layer)

        if not classes:
            return "No classes found in layer symbology"

        summary = f"Found {len(classes)} classes in '{layer.name()}':\n"

        for class_info in classes:
            if "value" in class_info:
                summary += f"  - {class_info['label']} (value: {class_info['value']})\n"
            elif "lower" in class_info:
                summary += f"  - {class_info['label']} (range: {class_info['lower']}-{class_info['upper']})\n"
            elif "filter" in class_info:
                summary += f"  - {class_info['label']} (rule: {class_info['filter']})\n"

        return summary

    def call_image_edits_endpoint(
        self,
        prompt,
        input_image,
        reference_mask=None,
        model_name=None,
    ):
        """Call the configured Azure deployment images/edits endpoint for image editing."""

        deployment_name = (model_name or "").strip()

        try:
            if not self._ensure_connection_ready("Quick Labels generation"):
                return None

            # Use provided model or fall back to default
            default_deployment = (
                self.settings.default_deployment() or DEFAULT_GPT_IMAGE_DEPLOYMENT
            )
            deployment_name = (
                model_name or default_deployment
            ).strip() or DEFAULT_GPT_IMAGE_DEPLOYMENT

            # Convert PIL image to bytes for multipart form data
            image_buffer = io.BytesIO()
            input_image.save(image_buffer, format="PNG")
            image_bytes = image_buffer.getvalue()

            # Prepare multipart form data
            files = {"image": ("input.png", image_bytes, "image/png")}

            data = {
                "prompt": prompt,
                "n": 1,  # Number of images to generate
                "size": "1024x1024",  # Output size
            }

            # Add mask if provided
            if reference_mask is not None:
                mask_buffer = io.BytesIO()
                reference_mask.save(mask_buffer, format="PNG")
                mask_bytes = mask_buffer.getvalue()
                files["mask"] = ("mask.png", mask_bytes, "image/png")

            headers = self._build_request_headers()
            connection_desc = (
                "Azure deployment endpoint"
                if self._is_direct_connection()
                else "Azure proxy"
            )

            # Make request to configured endpoint
            url = self.build_api_url(
                f"openai/deployments/{deployment_name}/images/edits"
            )

            logger.info(
                "Calling %s via %s (images/edits): %s",
                deployment_name,
                connection_desc,
                url,
            )
            logger.info(f"Prompt: {prompt[:200]}...")
            logger.info(f"Image size: {len(image_bytes)} bytes")

            # Use 90 second timeout for main API call
            response = requests.post(
                url, files=files, data=data, headers=headers, timeout=90
            )
            logger.info(f"HTTP request completed with status: {response.status_code}")

            if response.status_code == 200:
                result = response.json()
                logger.info(
                    "Successfully received response from deployment '%s'",
                    deployment_name,
                )

                # Extract image data from response
                if "data" in result and len(result["data"]) > 0:
                    image_data = result["data"][0]

                    # Handle different response formats
                    if "url" in image_data:
                        # If URL is provided, download the image
                        image_url = image_data["url"]
                        logger.info(f"Downloading result image from: {image_url}")
                        img_response = requests.get(image_url, timeout=60)
                        if img_response.status_code == 200:
                            result_image = Image.open(io.BytesIO(img_response.content))
                            return result_image
                        else:
                            error_msg = f"Failed to download result image: HTTP {img_response.status_code}"
                            logger.error(error_msg)
                            raise requests.exceptions.HTTPError(
                                f"Image download failed ({img_response.status_code}): {error_msg}"
                            )
                    elif "b64_json" in image_data:
                        # If base64 data is provided directly
                        image_data_b64 = image_data["b64_json"]
                        image_bytes = base64.b64decode(image_data_b64)
                        result_image = Image.open(io.BytesIO(image_bytes))
                        return result_image
                    else:
                        logger.warning(
                            "Response doesn't contain expected image data format"
                        )
                        return None
                else:
                    logger.warning("Response doesn't contain image data")
                    return None

            else:
                error_msg = (
                    f"Azure request error: {response.status_code} - {response.text}"
                )
                logger.error(error_msg)
                # Raise exception for HTTP errors to properly cancel the process
                if response.status_code == 404:
                    raise requests.exceptions.HTTPError(
                        f"API endpoint not found (404): {error_msg}"
                    )
                elif response.status_code >= 400:
                    raise requests.exceptions.HTTPError(
                        f"API error ({response.status_code}): {error_msg}"
                    )
                else:
                    return None

        except requests.exceptions.RequestException as e:
            logger.error(f"Network error calling Azure endpoint: {e}")
            return None
        except Exception as e:
            logger.error(
                "Error calling deployment '%s' images/edits endpoint: %s",
                deployment_name,
                e,
            )
            return None

    def pil_image_to_base64(self, image):
        """Convert PIL image to base64 string."""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def fetch_vision_models(self):
        """Fetch available vision models from Azure shim endpoint."""
        try:
            if not self._ensure_connection_ready("retrieving the model list"):
                return []

            url = self.build_api_url("models?type=vision")
            headers = self._build_request_headers()
            connection_desc = (
                "Azure deployment endpoint"
                if self._is_direct_connection()
                else "Azure proxy"
            )

            logger.info("Fetching vision models via %s from: %s", connection_desc, url)

            response = requests.get(url, headers=headers, timeout=5)
            logger.info(f"Response status: {response.status_code}")

            if response.status_code == 200:
                result = response.json()
                logger.info(f"Raw response: {result}")

                models = result.get("data", [])
                logger.info(f"Found {len(models)} vision models in response")

                # Log each model's structure
                for i, model in enumerate(models):
                    logger.info(f"Model {i}: {model}")

                # Extract deployment names for combo box
                model_names = []
                for model in models:
                    deployment_name = model.get("deployment_name")
                    if deployment_name:
                        model_names.append(deployment_name)
                        logger.info(f"Added vision model: {deployment_name}")
                    else:
                        logger.warning(f"Model missing deployment_name: {model}")

                logger.info(f"Returning {len(model_names)} model names: {model_names}")
                return model_names
            else:
                logger.error(f"Failed to fetch models: HTTP {response.status_code}")
                logger.error(f"Response text: {response.text}")
                return []

        except requests.exceptions.RequestException as e:
            logger.error(f"Network error fetching models: {e}")
            return []
        except Exception as e:
            logger.error(f"Error fetching vision models: {e}")
            import traceback

            logger.error(f"Traceback: {traceback.format_exc()}")
            return []

    def cancel_generation(self):
        """Cancel the current generation process."""
        logger.info("User requested cancellation of generation process")
        self.is_cancelled = True
        self.reset_generate_button()
        self.hide_progress()
        logger.info("Generation cancelled by user")

    def reset_generate_button(self):
        """Reset the generate button to its normal state."""
        self.generate_button.clicked.disconnect()  # Remove any existing connections
        self.generate_button.clicked.connect(
            self.generate_quick_labels
        )  # Restore generate connection
        self.generate_button.setText("Generate Quick Labels")
        self.generate_button.setStyleSheet(
            style.button_style()
        )  # Remove any special styling

    def check_cancellation(self):
        """Check if generation has been cancelled and return True if so."""
        if self.is_cancelled:
            logger.info("Generation process was cancelled")

            # Restore original layer visibility state if it was saved
            try:
                if (
                    hasattr(self, "original_layer_states")
                    and self.original_layer_states
                    and self.iface
                ):
                    logger.info(
                        "Cancellation: Restoring original layer visibility state..."
                    )
                    map_canvas = self.iface.mapCanvas()
                    self.restore_layer_visibility(
                        map_canvas, self.original_layer_states
                    )
            except Exception as restore_error:
                logger.warning(
                    f"Failed to restore layer state during cancellation: {restore_error}"
                )

            # Restore input layer combo box selection
            try:
                if hasattr(self, "saved_input_layer") and self.saved_input_layer:
                    logger.info(
                        "Cancellation: Restoring input layer combo box selection..."
                    )
                    self.input_layer_combo.setLayer(self.saved_input_layer)
            except Exception as restore_error:
                logger.warning(
                    f"Failed to restore input layer selection during cancellation: {restore_error}"
                )

            self.reset_generate_button()
            self.hide_progress()
            return True
        return False

    def debug_combo_box_state(self):
        """Debug method to check combo box state."""
        count = self.model_combo.count()
        current = self.model_combo.currentText()
        current_index = self.model_combo.currentIndex()

        logger.info(
            f"Combo box debug - Count: {count}, Current: '{current}', Index: {current_index}"
        )
        for i in range(count):
            item_text = self.model_combo.itemText(i)
            logger.info(f"  Item {i}: '{item_text}'")

        return count, current, current_index

    def update_progress(self, value, message=""):
        """Update the progress bar and message with enhanced responsiveness."""
        self.progress_bar.setValue(value)
        if message:
            self.progress_bar.setFormat(message)
        else:
            self.progress_bar.setFormat("%p%")

        # Process events multiple times to ensure responsiveness
        for _ in range(5):
            QApplication.processEvents()
            if self.is_cancelled:
                break

    def show_progress(self):
        """Show the progress bar with an initial status message."""
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Starting...")

    def hide_progress(self):
        """Hide the progress bar and reset its formatting."""
        self.progress_bar.setVisible(False)
        self.progress_bar.setFormat("%p%")

    def get_project_directory(self):
        """Return the QGIS project directory for persisting quick labels outputs."""
        try:
            project = QgsProject.instance()
        except Exception as e:
            logger.error(f"Unable to access QgsProject instance: {e}")
            return None

        project_file = project.fileName()
        if project_file:
            try:
                project_dir = Path(project_file).resolve().parent
                logger.debug(f"Project directory resolved from fileName: {project_dir}")
                return project_dir
            except Exception as resolve_error:
                logger.warning(
                    f"Failed to resolve project directory from fileName '{project_file}': {resolve_error}"
                )

        home_path = project.homePath()
        if home_path:
            try:
                home_dir = Path(home_path)
                if not home_dir.is_absolute():
                    if project_file:
                        home_dir = Path(project_file).resolve().parent / home_dir
                    else:
                        home_dir = Path.cwd() / home_dir
                home_dir = home_dir.resolve()
                logger.debug(f"Project directory resolved from homePath: {home_dir}")
                return home_dir
            except Exception as home_error:
                logger.warning(
                    f"Failed to resolve project directory from homePath '{home_path}': {home_error}"
                )

        logger.error("Unable to determine project directory for quick labels output")
        return None

    def prepare_output_directory(self, layer_name, timestamp):
        """Create and return the per-run output directory inside the project directory."""
        project_dir = self.get_project_directory()
        if project_dir is None:
            return None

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

        layer_dir = canvas.sanitize_directory_name(layer_name)
        output_root = project_dir / "quick_labels" / project_dir_name / timestamp
        run_dir = output_root / layer_dir

        try:
            run_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.error(
                f"Failed to create quick labels output directory '{run_dir}': {e}"
            )
            return None

        logger.info(f"Using quick labels output directory: {run_dir}")
        return run_dir

    def convert_to_pil_image(self, pixel_data, layer=None):
        """Convert numpy pixel data to PIL Image using layer display settings."""
        if pixel_data is None:
            return None

        # Get layer min/max values for proper normalization
        layer_min_max = self.get_layer_min_max_values(layer) if layer else None

        # Normalize pixel data to 0-255 range for image saving
        if len(pixel_data.shape) == 2:  # Single band
            # Normalize single band to 0-255
            normalized_data = normalize_to_uint8(pixel_data, layer_min_max)
            image = Image.fromarray(normalized_data, mode="L")
        else:  # Multi-band
            # Handle multi-band data (take first 3 bands if available, or convert to RGB)
            if pixel_data.shape[-1] >= 3:
                # Use first 3 bands as RGB
                rgb_data = pixel_data[:, :, :3]
                normalized_data = np.zeros(
                    (pixel_data.shape[0], pixel_data.shape[1], 3), dtype=np.uint8
                )
                for i in range(3):
                    band_min_max = (
                        layer_min_max[i]
                        if layer_min_max and i < len(layer_min_max)
                        else None
                    )
                    normalized_data[:, :, i] = normalize_to_uint8(
                        rgb_data[:, :, i], band_min_max
                    )
                image = Image.fromarray(normalized_data, mode="RGB")
            else:
                # Convert single/dual band to grayscale
                gray_data = (
                    np.mean(pixel_data, axis=-1)
                    if len(pixel_data.shape) == 3
                    else pixel_data
                )
                band_min_max = layer_min_max[0] if layer_min_max else None
                normalized_data = normalize_to_uint8(gray_data, band_min_max)
                image = Image.fromarray(normalized_data, mode="L")

        return image

    def convert_layer_to_png(self, layer):
        """Convert entire raster layer to PNG using rasterio as default, with PIL fallback."""
        if not layer:
            logger.error("No layer provided to convert_layer_to_png")
            return None

        logger.info(f"Starting conversion for layer: {layer.name()}")

        # Get layer source file path
        layer_source = layer.source()
        logger.info(f"Layer source: {layer_source}")

        # Clean path for processing
        clean_path = layer_source.split("|")[0]  # Remove QGIS-specific parameters
        clean_path = re.sub(r"^file://", "", clean_path)  # Remove file:// prefix
        logger.info(f"Cleaned path: {clean_path}")

        # Try rasterio first (default approach for geospatial files)
        try:
            logger.info(
                "Attempting rasterio approach (default for geospatial files)..."
            )

            with rasterio.open(clean_path) as src:
                # Read all bands
                raster_data = src.read()
                logger.info(f"Rasterio read shape: {raster_data.shape}")
                logger.info(f"Rasterio data type: {raster_data.dtype}")
                logger.info(f"Rasterio bands: {src.count}")
                logger.info(f"Rasterio CRS: {src.crs}")
                logger.info(f"Rasterio bounds: {src.bounds}")

                # Convert to image format (height, width, channels)
                if len(raster_data.shape) == 3:
                    img_array = reshape_as_image(raster_data)
                else:
                    img_array = raster_data

                logger.info(f"Image array shape after reshape: {img_array.shape}")
                logger.info(
                    f"Image array data range: min={img_array.min()}, max={img_array.max()}"
                )

                # Normalize to 0-255 range
                if img_array.max() > img_array.min():
                    img_array = (
                        (img_array - img_array.min())
                        / (img_array.max() - img_array.min())
                        * 255
                    ).astype(np.uint8)
                else:
                    img_array = np.full_like(img_array, 128, dtype=np.uint8)

                # Create PIL image
                if len(img_array.shape) == 3 and img_array.shape[2] >= 3:
                    image = Image.fromarray(img_array[:, :, :3], "RGB")
                    logger.info("Created RGB image from rasterio data")
                elif len(img_array.shape) == 3 and img_array.shape[2] == 1:
                    image = Image.fromarray(img_array.squeeze(), "L")
                    logger.info(
                        "Created grayscale image from single-band rasterio data"
                    )
                else:
                    image = Image.fromarray(img_array.squeeze(), "L")
                    logger.info("Created grayscale image from rasterio data")

                logger.info(f"Rasterio success: mode={image.mode}, size={image.size}")
                return image
        except Exception as rasterio_error:
            logger.warning(
                f"Rasterio approach failed: {rasterio_error}, falling back to PIL"
            )

        # Fallback to PIL approach
        try:
            logger.info("Using PIL fallback approach...")

            # Try to determine format from extension
            clean_path_obj = Path(clean_path)
            file_ext = clean_path_obj.suffix.lower().lstrip(".")
            logger.info(f"File extension: {file_ext}")

            # Map common geospatial extensions to PIL formats
            format_mapping = {
                "tif": "TIFF",
                "tiff": "TIFF",
                "png": "PNG",
                "jpg": "JPEG",
                "jpeg": "JPEG",
                "bmp": "BMP",
                "gif": "GIF",
            }

            pil_format = format_mapping.get(file_ext, None)
            logger.info(f"Mapped PIL format: {pil_format}")

            if pil_format:
                # Try opening with explicit format
                try:
                    image = Image.open(clean_path, formats=[pil_format])
                    logger.info(
                        f"Successfully opened with explicit format: {pil_format}"
                    )
                except Exception as format_error:
                    logger.warning(
                        f"Failed with explicit format {pil_format}: {format_error}"
                    )
                    # Fallback to auto-detection
                    image = Image.open(clean_path)
            else:
                image = Image.open(clean_path)

            logger.info(
                f"PIL Image info: mode={image.mode}, size={image.size}, format={image.format}"
            )

            # Convert to RGB if needed for better compatibility
            if image.mode in ("RGBA", "LA"):
                logger.info("Converting RGBA/LA to RGB")
                # Create white background and paste image
                rgb_image = Image.new("RGB", image.size, (255, 255, 255))
                if image.mode == "RGBA":
                    rgb_image.paste(
                        image, mask=image.split()[-1]
                    )  # Use alpha channel as mask
                else:
                    rgb_image.paste(image)
                image = rgb_image
            elif image.mode == "P":
                logger.info("Converting palette mode to RGB")
                image = image.convert("RGB")
            elif image.mode not in ("RGB", "L"):
                logger.info(f"Converting {image.mode} to RGB")
                image = image.convert("RGB")

            logger.info(f"Final PIL image: mode={image.mode}, size={image.size}")
            logger.info("PIL conversion completed successfully, returning image")
            return image

        except Exception as e:
            logger.error(f"PIL fallback also failed: {e}")

            # Last resort: try with TIFF plugin registration for specific TIFF issues
            if clean_path_obj.suffix.lower() in (".tif", ".tiff"):
                try:
                    logger.info("Last resort: TIFF plugin registration...")
                    Image._plugins["TIFF"] = TiffImagePlugin.TiffImageFile
                    image = Image.open(clean_path)
                    logger.info("Success with TIFF plugin registration")
                    return (
                        image.convert("RGB")
                        if image.mode not in ("RGB", "L")
                        else image
                    )
                except Exception as tiff_error:
                    logger.error(f"TIFF plugin approach also failed: {tiff_error}")

            logger.error("All conversion approaches failed")
            return None

    def get_layer_min_max_values(self, layer):
        """Get min/max display values from layer renderer settings."""
        if not layer:
            return None

        try:
            renderer = layer.renderer()
            band_count = layer.bandCount()
            min_max_values = []

            logger.debug(f"Getting min/max values for {band_count} bands")

            for band_num in range(1, band_count + 1):
                # Try to get min/max from renderer
                if hasattr(renderer, "minimumValue") and hasattr(
                    renderer, "maximumValue"
                ):
                    min_val = renderer.minimumValue(band_num)
                    max_val = renderer.maximumValue(band_num)
                elif hasattr(layer, "dataProvider"):
                    # Fallback to data provider statistics
                    provider = layer.dataProvider()
                    stats = provider.bandStatistics(band_num)
                    min_val = stats.minimumValue
                    max_val = stats.maximumValue
                else:
                    # Last resort: use layer extent as rough guide
                    min_val = 0
                    max_val = 255

                min_max_values.append((min_val, max_val))
                logger.debug(f"Band {band_num}: min={min_val}, max={max_val}")

            return min_max_values

        except Exception as e:
            logger.error(f"Error getting layer min/max values: {e}")
            return None

    def set_active_layer(self):
        """Set the input layer to the currently active layer if it's a raster."""
        if self.iface:
            active_layer = self.iface.activeLayer()
            if (
                active_layer
                and hasattr(active_layer, "type")
                and active_layer.type() == 1
            ):  # Raster layer
                self.input_layer_combo.setLayer(active_layer)
                logger.debug(f"Set active layer as input: {active_layer.name()}")

    def get_viewport_pixels(self, layer, block_size=1024):
        """Extract a block_size x block_size pixel block centered at the current viewport."""
        if not self.iface or not layer:
            return None

        # Get the current map canvas extent (viewport)
        map_canvas = self.iface.mapCanvas()
        extent = map_canvas.extent()

        # Debug viewport information
        logger.debug(f"Viewport extent: {extent.toString()}")
        logger.debug(
            f"Viewport CRS: {map_canvas.mapSettings().destinationCrs().authid()}"
        )

        # Get the center of the viewport
        center_x = (extent.xMinimum() + extent.xMaximum()) / 2
        center_y = (extent.yMinimum() + extent.yMaximum()) / 2
        logger.debug(f"Viewport center: ({center_x}, {center_y})")

        # Get layer's data provider
        provider = layer.dataProvider()

        # Debug layer information
        logger.debug(f"Layer name: {layer.name()}")
        logger.debug(f"Layer CRS: {layer.crs().authid()}")
        logger.debug(f"Layer type: {layer.type()}")

        # Get layer extent and pixel size
        layer_extent = layer.extent()
        logger.debug(f"Layer extent: {layer_extent.toString()}")

        # Check for valid layer dimensions to prevent division by zero
        layer_width = layer.width()
        layer_height = layer.height()

        if layer_width == 0 or layer_height == 0:
            logger.error(
                f"Invalid layer dimensions: width={layer_width}, height={layer_height}"
            )
            return None

        extent_width = layer_extent.xMaximum() - layer_extent.xMinimum()
        extent_height = layer_extent.yMaximum() - layer_extent.yMinimum()

        if extent_width == 0 or extent_height == 0:
            logger.error(
                f"Invalid layer extent: width={extent_width}, height={extent_height}"
            )
            return None

        x_pixel_size = extent_width / layer_width
        y_pixel_size = extent_height / layer_height

        # Validate pixel sizes
        if x_pixel_size <= 0 or y_pixel_size <= 0:
            logger.error(
                f"Invalid pixel sizes: x_pixel_size={x_pixel_size}, y_pixel_size={y_pixel_size}"
            )
            return None

        # Calculate the block extent centered at viewport center
        half_block_x = (block_size * x_pixel_size) / 2
        half_block_y = (block_size * y_pixel_size) / 2

        block_extent = QgsRectangle(
            center_x - half_block_x,
            center_y - half_block_y,
            center_x + half_block_x,
            center_y + half_block_y,
        )

        # Debug block extent
        logger.debug(f"Block extent: {block_extent.toString()}")
        logger.debug(
            f"Block size in map units: {block_size * x_pixel_size} x {block_size * y_pixel_size}"
        )

        # Check coordinate system compatibility
        canvas_crs = map_canvas.mapSettings().destinationCrs()
        layer_crs = layer.crs()

        if canvas_crs != layer_crs:
            logger.warning(
                f"CRS mismatch: Canvas={canvas_crs.authid()}, Layer={layer_crs.authid()}"
            )
            # Transform viewport coordinates to layer CRS if needed
            transform = QgsCoordinateTransform(
                canvas_crs, layer_crs, QgsProject.instance()
            )
            try:
                transformed_extent = transform.transformBoundingBox(extent)
                center_x = (
                    transformed_extent.xMinimum() + transformed_extent.xMaximum()
                ) / 2
                center_y = (
                    transformed_extent.yMinimum() + transformed_extent.yMaximum()
                ) / 2
                logger.debug(f"Transformed viewport center: ({center_x}, {center_y})")

                # Recalculate block extent with transformed coordinates
                block_extent = QgsRectangle(
                    center_x - half_block_x,
                    center_y - half_block_y,
                    center_x + half_block_x,
                    center_y + half_block_y,
                )
                logger.debug(f"Transformed block extent: {block_extent.toString()}")
            except Exception as e:
                logger.error(f"Failed to transform coordinates: {e}")
                return None

        # Ensure the block is within the layer bounds
        if not layer_extent.intersects(block_extent):
            logger.warning("Block extent does not intersect layer bounds")
            logger.warning(f"Layer bounds: {layer_extent.toString()}")
            logger.warning(f"Block bounds: {block_extent.toString()}")
            return None

        # Clip to layer extent if needed
        clipped_extent = layer_extent.intersect(block_extent)
        logger.debug(f"Clipped extent: {clipped_extent.toString()}")

        try:
            # Read the raster data for all bands
            band_count = layer.bandCount()
            bands_data = []

            logger.debug(
                f"Reading {band_count} bands with block size {block_size}x{block_size}"
            )

            for band_num in range(1, band_count + 1):
                # Read raster block
                raster_block = provider.block(
                    band_num, clipped_extent, block_size, block_size
                )

                if raster_block.isValid():
                    logger.debug(f"Successfully read band {band_num}")
                    # Convert to numpy array
                    try:
                        band_data = np.frombuffer(raster_block.data(), dtype=np.float64)
                        expected_size = block_size * block_size
                        actual_size = len(band_data)

                        if actual_size != expected_size:
                            logger.warning(
                                f"Band {band_num}: Expected {expected_size} pixels, got {actual_size}"
                            )

                            # Calculate actual dimensions from the data size
                            actual_dimension = int(np.sqrt(actual_size))
                            logger.debug(
                                f"Actual block dimensions: {actual_dimension}x{actual_dimension}"
                            )

                            if actual_dimension * actual_dimension == actual_size:
                                # Perfect square, reshape to actual dimensions
                                band_data = band_data.reshape(
                                    (actual_dimension, actual_dimension)
                                )

                                # Resize to target dimensions using numpy interpolation
                                if actual_dimension != block_size:
                                    # Create coordinate arrays for interpolation
                                    old_coords = np.linspace(0, 1, actual_dimension)
                                    new_coords = np.linspace(0, 1, block_size)

                                    # Use numpy's interp for 1D, then apply to each row/column
                                    resized_data = np.zeros((block_size, block_size))

                                    # First interpolate along rows
                                    temp_data = np.zeros((actual_dimension, block_size))
                                    for i in range(actual_dimension):
                                        temp_data[i, :] = np.interp(
                                            new_coords, old_coords, band_data[i, :]
                                        )

                                    # Then interpolate along columns
                                    for j in range(block_size):
                                        resized_data[:, j] = np.interp(
                                            new_coords, old_coords, temp_data[:, j]
                                        )

                                    band_data = resized_data
                                    logger.debug(
                                        f"Resized from {actual_dimension}x{actual_dimension} to {band_data.shape}"
                                    )
                            else:
                                # Not a perfect square, pad to expected size and reshape
                                logger.warning(
                                    f"Data size {actual_size} is not a perfect square"
                                )
                                if actual_size < expected_size:
                                    band_data = np.pad(
                                        band_data,
                                        (0, expected_size - actual_size),
                                        mode="constant",
                                    )
                                else:
                                    band_data = band_data[:expected_size]
                                band_data = band_data.reshape((block_size, block_size))
                        else:
                            band_data = band_data.reshape((block_size, block_size))
                        bands_data.append(band_data)
                        logger.debug(
                            f"Band {band_num} data shape: {band_data.shape}, min: {np.min(band_data)}, max: {np.max(band_data)}"
                        )
                    except Exception as e:
                        logger.error(f"Error processing band {band_num} data: {e}")
                        return None
                else:
                    logger.error(
                        f"Failed to read band {band_num} - raster block is invalid"
                    )
                    return None

            # Stack bands if multiple bands, otherwise return single band
            if len(bands_data) == 1:
                return bands_data[0]
            else:
                return np.stack(bands_data, axis=-1)

        except Exception as e:
            logger.error(f"Error reading raster data: {e}")
            logger.info(
                "Attempting alternative raster reading method using pixel coordinates..."
            )
            return self._get_viewport_pixels_alternative(
                layer, block_size, center_x, center_y
            )

    def _get_viewport_pixels_alternative(self, layer, block_size, center_x, center_y):
        """Alternative method to extract viewport pixels using pixel coordinate calculations."""
        try:
            # Use raster interface directly

            provider = layer.dataProvider()
            layer_extent = layer.extent()

            # Calculate pixel coordinates
            x_pixel_size = (
                layer_extent.xMaximum() - layer_extent.xMinimum()
            ) / layer.width()
            y_pixel_size = (
                layer_extent.yMaximum() - layer_extent.yMinimum()
            ) / layer.height()

            # Convert center coordinates to pixel indices
            center_pixel_x = int((center_x - layer_extent.xMinimum()) / x_pixel_size)
            center_pixel_y = int(
                (layer_extent.yMaximum() - center_y) / y_pixel_size
            )  # Y is flipped

            # Calculate the pixel range for the block
            half_block = block_size // 2
            start_x = max(0, center_pixel_x - half_block)
            end_x = min(layer.width(), center_pixel_x + half_block)
            start_y = max(0, center_pixel_y - half_block)
            end_y = min(layer.height(), center_pixel_y + half_block)

            actual_width = end_x - start_x
            actual_height = end_y - start_y

            logger.debug(
                f"Pixel coordinates: center=({center_pixel_x}, {center_pixel_y})"
            )
            logger.debug(f"Pixel range: x=[{start_x}:{end_x}], y=[{start_y}:{end_y}]")
            logger.debug(f"Actual block size: {actual_width}x{actual_height}")

            if actual_width == 0 or actual_height == 0:
                logger.error("Block has zero dimensions")
                return None

            # Read data for each band
            bands_data = []
            for band_num in range(1, layer.bandCount() + 1):
                # Create extent for the pixel block
                block_geo_extent = QgsRectangle(
                    layer_extent.xMinimum() + start_x * x_pixel_size,
                    layer_extent.yMaximum() - end_y * y_pixel_size,
                    layer_extent.xMinimum() + end_x * x_pixel_size,
                    layer_extent.yMaximum() - start_y * y_pixel_size,
                )

                # Read the block
                raster_block = provider.block(
                    band_num, block_geo_extent, actual_width, actual_height
                )

                if raster_block.isValid():
                    # Convert to numpy array
                    band_data = np.frombuffer(raster_block.data(), dtype=np.float64)
                    if len(band_data) == actual_width * actual_height:
                        band_data = band_data.reshape((actual_height, actual_width))

                        # Pad to target size if needed
                        if actual_height != block_size or actual_width != block_size:
                            padded_data = np.zeros(
                                (block_size, block_size), dtype=np.float64
                            )
                            # Center the actual data in the padded array
                            y_offset = (block_size - actual_height) // 2
                            x_offset = (block_size - actual_width) // 2
                            padded_data[
                                y_offset : y_offset + actual_height,
                                x_offset : x_offset + actual_width,
                            ] = band_data
                            band_data = padded_data

                        bands_data.append(band_data)
                        logger.debug(
                            f"Pixel coordinate method: Band {band_num} shape: {band_data.shape}"
                        )
                    else:
                        logger.error(f"Data size mismatch for band {band_num}")
                        return None
                else:
                    logger.error(
                        f"Pixel coordinate method: Failed to read band {band_num}"
                    )
                    return None

            # Return single band or stacked bands
            if len(bands_data) == 1:
                return bands_data[0]
            else:
                return np.stack(bands_data, axis=-1)

        except Exception as e:
            logger.error(f"Pixel coordinate raster reading method also failed: {e}")
            return None

    def generate_quick_labels(self):
        """Handle the generate quick labels action with enhanced cancellation support."""
        # Reset cancellation flag and setup UI for generation
        self.is_cancelled = False
        self.generate_button.setText("Cancel label generation")
        self.generate_button.setStyleSheet(
            style.compose_styles(
                style.button_style(),
                "background-color: #ff6b6b;",
                "color: white;",
            )
        )
        self.generate_button.clicked.disconnect()  # Remove old connection
        self.generate_button.clicked.connect(
            self.cancel_generation
        )  # Connect to cancel
        self.show_progress()

        # Save current input layer selection to restore later
        input_layer = self.input_layer_combo.currentLayer()
        self.saved_input_layer = input_layer
        labels_layer = self.labels_layer_combo.currentLayer()

        if not input_layer:
            QMessageBox.warning(self, "No Input Layer", "Please select an input layer.")
            logger.warning("No input layer selected")
            self.reset_generate_button()
            self.hide_progress()
            return

        logger.info(f"Generating quick labels for input layer: {input_layer.name()}")
        self.update_progress(10, "Reading layer information...")
        if self.check_cancellation():
            return

        if labels_layer:
            logger.info(f"Using labels layer: {labels_layer.name()}")

            # Read existing classes and symbology from the labels layer
            classes, symbols = self.read_layer_symbology(labels_layer)

            if classes:
                logger.info(f"Found {len(classes)} classes in labels layer:")
                for class_info in classes:
                    if "value" in class_info:
                        logger.info(
                            f"  - Class '{class_info['label']}' (value: {class_info['value']})"
                        )
                        if class_info["value"] in symbols:
                            symbol_info = symbols[class_info["value"]]
                            if symbol_info.get("color"):
                                color = symbol_info["color"]
                                logger.info(
                                    f"    Color: RGB({color['red']}, {color['green']}, {color['blue']})"
                                )
                    elif "lower" in class_info:
                        logger.info(
                            f"  - Range '{class_info['label']}' ({class_info['lower']} - {class_info['upper']})"
                        )
                    elif "filter" in class_info:
                        logger.info(
                            f"  - Rule '{class_info['label']}' (filter: {class_info['filter']})"
                        )
            else:
                logger.warning("Could not read classes from labels layer symbology")
        else:
            logger.info(
                "No labels layer selected - will generate segmentation for common land cover types"
            )
            logger.info(
                "Using default segmentation classes: Buildings, Roads, Water, Vegetation, Bare soil"
            )
            classes, symbols = None, None

        # Check for cancellation before proceeding
        if self.check_cancellation():
            return

        try:
            debug_enabled = is_debug_mode()

            # Use map canvas to capture current view as image
            self.update_progress(20, "Capturing map canvas...")
            if self.check_cancellation():
                return
            logger.info("Capturing current map canvas view as image...")
            logger.info("Setting up canvas image capture")

            if not self.iface:
                logger.error("No iface available for map canvas access")
                return

            map_canvas = self.iface.mapCanvas()
            logger.info(f"Canvas size: {map_canvas.width()}x{map_canvas.height()}")
            logger.info(f"Canvas extent: {map_canvas.extent().toString()}")

            # Save current layer state FIRST before any modifications
            logger.info("Saving current layer visibility state...")
            self.original_layer_states = {}

            # Get all layers in the project
            if QgsProject.instance().mapLayers():
                for layer_id, layer in QgsProject.instance().mapLayers().items():
                    # Save original visibility state (both canvas layers and layer tree visibility)
                    layer_tree_layer = (
                        QgsProject.instance().layerTreeRoot().findLayer(layer_id)
                    )
                    self.original_layer_states[layer_id] = {
                        "visible_in_canvas": layer in map_canvas.layers(),
                        "visible_in_tree": layer_tree_layer.isVisible()
                        if layer_tree_layer
                        else True,
                        "layer": layer,
                    }

            # Prepare project-backed directory for saving intermediate artifacts
            logger.info("Preparing project directory for quick labels artifacts")

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            layer_dir_name = canvas.sanitize_directory_name(input_layer.name())
            output_dir = self.prepare_output_directory(input_layer.name(), timestamp)
            if output_dir is None:
                QMessageBox.critical(
                    self,
                    "Project Directory Required",
                    "Quick Labels requires a saved and writable QGIS project directory so results can be stored alongside the project.\n"
                    "Please save the project (or adjust permissions) and try again.",
                )
                self.restore_layer_visibility(map_canvas, self.original_layer_states)
                if hasattr(self, "saved_input_layer") and self.saved_input_layer:
                    self.input_layer_combo.setLayer(self.saved_input_layer)
                self.reset_generate_button()
                self.hide_progress()
                return

            filename = f"{layer_dir_name}_canvas.png"
            file_path = output_dir / filename

            # Get absolute path for logging
            full_absolute_path = file_path.resolve()

            logger.info(f"Saving canvas image as: {filename}")
            logger.info(f"Quick labels artifact directory: {output_dir}")
            logger.info(f"Full absolute path: {full_absolute_path}")

            # Hide other layers to show only input layer for canvas capture
            logger.info("Hiding other layers for clean canvas capture...")

            # Get all layers in the project and hide non-input layers
            if QgsProject.instance().mapLayers():
                for layer_id, layer in QgsProject.instance().mapLayers().items():
                    layer_tree_layer = (
                        QgsProject.instance().layerTreeRoot().findLayer(layer_id)
                    )

                    # Hide layer in layer tree to ensure it's completely invisible
                    if layer_tree_layer and layer != input_layer:
                        layer_tree_layer.setItemVisibilityChecked(False)
                        logger.debug(f"Hidden layer '{layer.name()}' in layer tree")

                # Set all layers invisible in canvas first
                map_canvas.setLayers([])
                logger.info("Cleared all layers from canvas")

                # Set only the input layer as visible in both canvas and layer tree
                map_canvas.setLayers([input_layer])
                input_layer_tree = (
                    QgsProject.instance().layerTreeRoot().findLayer(input_layer.id())
                )
                if input_layer_tree:
                    input_layer_tree.setItemVisibilityChecked(True)

                logger.info(
                    f"Set only input layer '{input_layer.name()}' as active for canvas capture"
                )
                logger.info(f"Canvas now has {len(map_canvas.layers())} layer(s)")

                # Force multiple refreshes to ensure layer changes are applied
                map_canvas.refresh()
                map_canvas.refreshAllLayers()

                # Brief pause to ensure rendering is complete
                QApplication.processEvents()

                # Verify layer isolation
                current_layers = map_canvas.layers()
                if len(current_layers) == 1 and current_layers[0] == input_layer:
                    logger.info(
                        "Layer isolation successful - only input layer is visible"
                    )
                else:
                    logger.warning(
                        f"Layer isolation may have failed - canvas has {len(current_layers)} layers"
                    )
                    for layer in current_layers:
                        logger.warning(f"  - Visible layer: {layer.name()}")

            # Save canvas as image using QGIS built-in method
            logger.info("Capturing canvas to image file...")

            # Add diagnostic information before save attempt
            logger.info(f"Canvas size: {map_canvas.size()}")
            logger.info(f"Canvas extent: {map_canvas.extent()}")
            logger.info(f"Map settings scale: {map_canvas.mapSettings().scale()}")
            logger.info(f"Canvas layers count: {len(map_canvas.layers())}")
            logger.info(f"Directory exists: {output_dir.exists()}")
            logger.info(
                f"Directory writable: {output_dir.is_dir() and output_dir.exists()}"
            )

            try:
                file_path_str = str(file_path)

                # Use centralized canvas capture method
                capture_success, capture_method = canvas.capture_canvas_image(
                    map_canvas, file_path_str, logger
                )

                if capture_success:
                    logger.info(f"Canvas capture successful using {capture_method}")
                    logger.info(
                        f"Successfully saved canvas image to: {full_absolute_path}"
                    )

                    # Verify file was actually created and get details
                    if full_absolute_path.exists():
                        file_size = full_absolute_path.stat().st_size
                        logger.info(
                            f"File verification: {full_absolute_path} exists, size: {file_size} bytes"
                        )

                        # Load the saved image for processing
                        try:
                            saved_image = Image.open(full_absolute_path)
                            logger.info(
                                f"Original image details: mode={saved_image.mode}, size={saved_image.size}, file_size={file_size} bytes"
                            )

                            # Convert RGBA to RGB for 3-channel processing if needed
                            if saved_image.mode == "RGBA":
                                saved_image = saved_image.convert("RGB")
                                logger.info(
                                    f"Converted RGBA to RGB: mode={saved_image.mode}"
                                )

                            # Extract central 1024x1024 pixels from the canvas image
                            self.update_progress(40, "Processing image...")
                            logger.info("Cropping center 1024x1024 from saved image")
                            if self.check_cancellation():
                                return
                            cropped_image = self.crop_center(saved_image)
                            logger.info(
                                f"Successfully cropped image. Size: {cropped_image.size}, Mode: {cropped_image.mode}"
                            )

                            # Save the cropped image
                            cropped_filename = f"{layer_dir_name}_cropped_1024.png"
                            cropped_path = output_dir / cropped_filename
                            cropped_image.save(str(cropped_path), "PNG")
                            cropped_file_size = cropped_path.stat().st_size
                            logger.info(
                                f"Saved cropped image to: {cropped_path} ({cropped_file_size} bytes)"
                            )

                            if debug_enabled:
                                logger.info(
                                    f"Debug mode enabled - retaining canvas capture at {full_absolute_path}"
                                )
                            else:
                                try:
                                    file_path.unlink()
                                    logger.debug(
                                        f"Removed intermediate canvas capture {full_absolute_path}"
                                    )
                                except FileNotFoundError:
                                    logger.debug(
                                        f"Intermediate canvas capture already removed: {full_absolute_path}"
                                    )
                                except Exception as cleanup_error:
                                    logger.warning(
                                        f"Failed to delete intermediate canvas capture {full_absolute_path}: {cleanup_error}"
                                    )

                            # Send image to the configured Azure deployment for image editing
                            logger.info(
                                "Sending center-cropped 1024x1024 image to Azure images/edits endpoint..."
                            )

                            # Use custom prompt if provided, otherwise create default prompt
                            custom_prompt = (
                                self.custom_prompt_input.toPlainText().strip()
                            )
                            color_map = None
                            apply_palette_to_output = False
                            if custom_prompt:
                                prompt = custom_prompt
                                logger.info("Using custom user-provided prompt")
                            else:
                                # Create prompt based on existing classes or use default
                                (
                                    prompt,
                                    color_map,
                                    apply_palette_to_output,
                                ) = create_quick_labels_prompt(classes, symbols)
                                logger.info("Using default generated prompt")
                            color_map_to_apply = (
                                color_map if apply_palette_to_output else None
                            )
                            if color_map and not apply_palette_to_output:
                                logger.info(
                                    "Using labels layer symbology for prompt guidance only; output palette will not be enforced."
                                )
                            logger.info(
                                "Prompt preview (first 200 chars): %s...",
                                prompt[:200],
                            )

                            # Call selected deployment via the configured Azure connection
                            selected_model = self.get_selected_model()
                            self.update_progress(60, f"Calling {selected_model}...")
                            logger.info(f"Calling API with model: {selected_model}")
                            if self.check_cancellation():
                                return
                            result = self.call_image_edits_endpoint(
                                prompt=prompt,
                                input_image=cropped_image,
                                model_name=selected_model,
                            )
                            logger.info(
                                f"API call completed. Result type: {type(result)}"
                            )

                            if result is not None:
                                if isinstance(result, Image.Image):
                                    if debug_enabled:
                                        raw_filename = f"{layer_dir_name}_api_raw.png"
                                        raw_path = output_dir / raw_filename
                                        try:
                                            result.save(str(raw_path), "PNG")
                                            logger.info(
                                                f"Saved raw API output for debugging: {raw_path}"
                                            )
                                        except Exception as raw_error:
                                            logger.warning(
                                                f"Failed to save raw API output: {raw_error}"
                                            )
                                    # Deployment returned an image (segmentation mask)
                                    logger.info(
                                        "Received segmentation mask from deployment response"
                                    )
                                    logger.info(
                                        f"Result image details: mode={result.mode}, size={result.size}"
                                    )

                                    # Check if alignment/vectorization are enabled
                                    alignment_enabled = (
                                        self.alignment_checkbox.isChecked()
                                    )
                                    vectorize_enabled = (
                                        self.vectorize_checkbox.isChecked()
                                    )
                                    logger.info(
                                        f"Alignment {'enabled' if alignment_enabled else 'disabled'} by user"
                                    )
                                    logger.info(
                                        f"Vectorize {'enabled' if vectorize_enabled else 'disabled'} by user"
                                    )

                                    # Perform alignment only if enabled
                                    if alignment_enabled:
                                        logger.info(
                                            "Aligning segmentation result with original image..."
                                        )
                                        aligned_result, warp_matrix, correlation = (
                                            align_images_ecc(cropped_image, result)
                                        )
                                    else:
                                        aligned_result, warp_matrix, correlation = (
                                            None,
                                            None,
                                            0.0,
                                        )
                                        logger.info(
                                            "Skipping alignment as per user preference"
                                        )

                                    # Calculate the extent of the center-cropped area for proper georeferencing
                                    cropped_extent = canvas.calculate_cropped_extent(
                                        map_canvas,
                                        saved_image.size,
                                        cropped_image.size[0],
                                        logger=logger,
                                    )

                                    # Create layer(s) based on alignment preference
                                    self.update_progress(75, "Creating layers...")
                                    layers_created = []

                                    # Create unaligned layer (always create if alignment is disabled)
                                    if not alignment_enabled:
                                        unaligned_filename = f"{layer_dir_name}_segmentation_{selected_model}.tif"
                                        unaligned_path = output_dir / unaligned_filename
                                        unaligned_absolute_path = (
                                            unaligned_path.resolve()
                                        )

                                        layer_name = f"Quick_Labels_{selected_model}_{input_layer.name()}_{timestamp}"

                                        layer_metadata = {
                                            "quick_labels_prompt": prompt,
                                            "quick_labels_timestamp": timestamp,
                                            "quick_labels_input_layer": input_layer.name(),
                                            "quick_labels_model": selected_model,
                                            "quick_labels_aligned": "false",
                                        }

                                        if apply_palette_to_output and color_map:
                                            layer_metadata["quick_labels_colormap"] = (
                                                json.dumps(color_map)
                                            )

                                        vector_layer_name = (
                                            f"{layer_name}_polygons"
                                            if vectorize_enabled
                                            else None
                                        )

                                        canvas.save_georeferenced_result(
                                            result,
                                            unaligned_absolute_path,
                                            map_canvas,
                                            layer_name,
                                            extent=cropped_extent,
                                            is_aligned=False,
                                            metadata=layer_metadata,
                                            vector_layer_name=vector_layer_name,
                                            vectorize=vectorize_enabled,
                                            color_map=color_map_to_apply,
                                            vectorize_fn=self.vectorize_segmentation,
                                            logger=logger,
                                        )
                                        logger.info(
                                            f"Saved segmentation mask to: {unaligned_absolute_path}"
                                        )

                                        # Create unaligned layer
                                        if unaligned_absolute_path.exists():
                                            layer = QgsRasterLayer(
                                                str(unaligned_absolute_path), layer_name
                                            )

                                            if layer.isValid():
                                                # Save metadata for layer
                                                for (
                                                    key,
                                                    value,
                                                ) in layer_metadata.items():
                                                    layer.setCustomProperty(
                                                        key, str(value)
                                                    )
                                                logger.info(
                                                    f"Saved prompt as layer metadata (length: {len(prompt)} chars)"
                                                )

                                                QgsProject.instance().addMapLayer(layer)
                                                layers_created.append(layer_name)
                                                logger.info(
                                                    f"Successfully added layer '{layer_name}' to QGIS project"
                                                )

                                                # Configure segmentation layer styling only when vectorization is enabled
                                                if (
                                                    vectorize_enabled
                                                    and color_map_to_apply
                                                ):
                                                    self.configure_segmentation_layer(
                                                        layer,
                                                        color_map=color_map_to_apply,
                                                        classes_info=classes,
                                                    )

                                    # Create aligned layer if alignment is enabled and successful
                                    elif (
                                        alignment_enabled
                                        and warp_matrix is not None
                                        and aligned_result is not None
                                    ):
                                        logger.info(
                                            f"Alignment successful with correlation: {correlation:.6f}"
                                        )

                                        aligned_filename = f"{layer_dir_name}_segmentation_{selected_model}.tif"
                                        aligned_path = output_dir / aligned_filename
                                        aligned_absolute_path = aligned_path.resolve()

                                        layer_name = f"Quick_Labels_{selected_model}_{input_layer.name()}_{timestamp}"

                                        layer_metadata = {
                                            "quick_labels_prompt": prompt,
                                            "quick_labels_timestamp": timestamp,
                                            "quick_labels_input_layer": input_layer.name(),
                                            "quick_labels_model": selected_model,
                                            "quick_labels_aligned": "true",
                                            "quick_labels_alignment_correlation": str(
                                                correlation
                                            ),
                                            "quick_labels_alignment_matrix": str(
                                                warp_matrix.tolist()
                                            ),
                                        }

                                        if apply_palette_to_output and color_map:
                                            layer_metadata["quick_labels_colormap"] = (
                                                json.dumps(color_map)
                                            )

                                        vector_layer_name = (
                                            f"{layer_name}_polygons"
                                            if vectorize_enabled
                                            else None
                                        )

                                        canvas.save_georeferenced_result(
                                            aligned_result,
                                            aligned_absolute_path,
                                            map_canvas,
                                            layer_name,
                                            extent=cropped_extent,
                                            is_aligned=True,
                                            metadata=layer_metadata,
                                            vector_layer_name=vector_layer_name,
                                            vectorize=vectorize_enabled,
                                            color_map=color_map_to_apply,
                                            vectorize_fn=self.vectorize_segmentation,
                                            logger=logger,
                                        )
                                        logger.info(
                                            f"Saved aligned segmentation mask to: {aligned_absolute_path}"
                                        )

                                        # Create aligned layer
                                        if aligned_absolute_path.exists():
                                            layer = QgsRasterLayer(
                                                str(aligned_absolute_path), layer_name
                                            )

                                            if layer.isValid():
                                                # Save metadata for aligned layer
                                                for (
                                                    key,
                                                    value,
                                                ) in layer_metadata.items():
                                                    layer.setCustomProperty(
                                                        key, str(value)
                                                    )
                                                logger.info(
                                                    f"Saved alignment metadata: correlation={correlation:.6f}"
                                                )
                                                logger.info(
                                                    f"Saved prompt as layer metadata (length: {len(prompt)} chars)"
                                                )

                                                QgsProject.instance().addMapLayer(layer)
                                                layers_created.append(layer_name)
                                                logger.info(
                                                    f"Successfully added aligned layer '{layer_name}' to QGIS project"
                                                )

                                                # Configure segmentation layer styling only when vectorization is enabled
                                                if (
                                                    vectorize_enabled
                                                    and color_map_to_apply
                                                ):
                                                    self.configure_segmentation_layer(
                                                        layer,
                                                        color_map=color_map_to_apply,
                                                        classes_info=classes,
                                                    )

                                                # Configure transparency for RGB(0,0,0) pixels after adding to project
                                                # self.configure_layer_transparency(layer, is_aligned=True)
                                    elif alignment_enabled:
                                        logger.warning(
                                            "Alignment was enabled but failed - no layers created"
                                        )
                                        QMessageBox.warning(
                                            self,
                                            "Alignment Failed",
                                            "Image alignment was enabled but failed to produce a result.\n"
                                            "You may want to disable alignment and try again.",
                                        )
                                        # Cancel the process
                                        self.restore_layer_visibility(
                                            map_canvas, self.original_layer_states
                                        )
                                        if (
                                            hasattr(self, "saved_input_layer")
                                            and self.saved_input_layer
                                        ):
                                            self.input_layer_combo.setLayer(
                                                self.saved_input_layer
                                            )
                                        self.reset_generate_button()
                                        self.hide_progress()
                                        return

                                    # Refresh canvas to show the new layers
                                    if self.iface:
                                        self.iface.mapCanvas().refresh()
                                        logger.info(
                                            "Refreshed map canvas to display new layers"
                                        )

                                    # Restore original layer visibility state
                                    logger.info(
                                        "Restoring original layer visibility state..."
                                    )
                                    self.restore_layer_visibility(
                                        canvas, self.original_layer_states
                                    )

                                    # Restore input layer combo box selection
                                    if (
                                        hasattr(self, "saved_input_layer")
                                        and self.saved_input_layer
                                    ):
                                        logger.info(
                                            "Restoring input layer combo box selection..."
                                        )
                                        self.input_layer_combo.setLayer(
                                            self.saved_input_layer
                                        )

                                    # Complete and re-enable button
                                    self.update_progress(100, "Complete!")
                                    self.hide_progress()
                                    self.reset_generate_button()

                                    logger.info(
                                        f"Successfully created {len(layers_created)} segmentation layers: {', '.join(layers_created)}"
                                    )

                                elif isinstance(result, str):
                                    # Deployment returned text response
                                    logger.info(
                                        "Received text response from deployment"
                                    )
                                    logger.info(f"Deployment response: {result}")
                                else:
                                    logger.warning(
                                        f"Unexpected response type from deployment: {type(result)}"
                                    )
                            else:
                                logger.error(
                                    "No response received from deployment - API call failed"
                                )
                                # Show user-friendly error message for API failure
                                QMessageBox.critical(
                                    self,
                                    "API Call Failed",
                                    "The API call to generate labels failed. This could be due to:\n\n"
                                    "• Server unavailable (404 error)\n"
                                    "• Authentication issues\n"
                                    "• Network connectivity problems\n"
                                    "• API rate limits\n\n"
                                    "Please check the logs and try again.",
                                )
                                # Cancel the process by restoring states and returning
                                self.restore_layer_visibility(
                                    map_canvas, self.original_layer_states
                                )
                                if (
                                    hasattr(self, "saved_input_layer")
                                    and self.saved_input_layer
                                ):
                                    self.input_layer_combo.setLayer(
                                        self.saved_input_layer
                                    )
                                self.reset_generate_button()
                                self.hide_progress()
                                return

                        except Exception as img_check_error:
                            logger.error(
                                f"Could not process saved image: {img_check_error}"
                            )
                    else:
                        logger.error(
                            f"File verification failed: {full_absolute_path} does not exist"
                        )
                else:
                    logger.error("Canvas capture failed using all available methods")
                    # Restore original layer visibility state
                    logger.info(
                        "Restoring original layer visibility state after error..."
                    )
                    self.restore_layer_visibility(
                        map_canvas, self.original_layer_states
                    )

                    # Restore input layer combo box selection
                    if hasattr(self, "saved_input_layer") and self.saved_input_layer:
                        logger.info(
                            "Restoring input layer combo box selection after error..."
                        )
                        self.input_layer_combo.setLayer(self.saved_input_layer)

                    self.hide_progress()
                    self.reset_generate_button()
                    return

            except Exception as save_error:
                logger.error(f"Error during canvas image save: {save_error}")
                raise

        except requests.exceptions.HTTPError as e:
            # Handle API HTTP errors specifically
            error_msg = f"API HTTP Error: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Exception details: {e.__class__.__name__}: {e}")

            # Show specific error message for API issues
            if "404" in str(e):
                QMessageBox.critical(
                    self,
                    "API Endpoint Not Found",
                    "The API endpoint was not found (404 error).\n\n"
                    "This usually means:\n"
                    "• The Azure shim server is not running\n"
                    "• The API endpoint URL is incorrect\n"
                    "• The server configuration has changed\n\n"
                    "Please check the server status and try again.",
                )
            else:
                QMessageBox.critical(
                    self,
                    "API Error",
                    f"The API call failed with an HTTP error:\n\n{str(e)}\n\n"
                    "Please check the server status and try again.",
                )

            # Restore states for HTTP errors
            try:
                if (
                    hasattr(self, "original_layer_states")
                    and self.original_layer_states
                ):
                    logger.info(
                        "HTTP Error handler: Restoring original layer visibility state..."
                    )
                    map_canvas = self.iface.mapCanvas()
                    self.restore_layer_visibility(
                        map_canvas, self.original_layer_states
                    )
            except Exception as restore_error:
                logger.warning(
                    f"Failed to restore layer state in HTTP error handler: {restore_error}"
                )

            try:
                if hasattr(self, "saved_input_layer") and self.saved_input_layer:
                    logger.info(
                        "HTTP Error handler: Restoring input layer combo box selection..."
                    )
                    self.input_layer_combo.setLayer(self.saved_input_layer)
            except Exception as restore_error:
                logger.warning(
                    f"Failed to restore input layer selection in HTTP error handler: {restore_error}"
                )

            # Ensure button is reset
            self.reset_generate_button()
            self.hide_progress()

        except Exception as e:
            error_msg = f"Error generating quick labels: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Exception details: {e.__class__.__name__}: {e}")
            logger.error(f"Full traceback: {traceback.format_exc()}")

            # Restore original layer visibility state if it was saved
            try:
                if (
                    hasattr(self, "original_layer_states")
                    and self.original_layer_states
                ):
                    logger.info(
                        "Error handler: Restoring original layer visibility state..."
                    )
                    map_canvas = self.iface.mapCanvas()
                    self.restore_layer_visibility(
                        map_canvas, self.original_layer_states
                    )
            except Exception as restore_error:
                logger.warning(
                    f"Failed to restore layer state in error handler: {restore_error}"
                )

            # Restore input layer combo box selection
            try:
                if hasattr(self, "saved_input_layer") and self.saved_input_layer:
                    logger.info(
                        "Error handler: Restoring input layer combo box selection..."
                    )
                    self.input_layer_combo.setLayer(self.saved_input_layer)
            except Exception as restore_error:
                logger.warning(
                    f"Failed to restore input layer selection in error handler: {restore_error}"
                )

            # Show user-friendly error message
            QMessageBox.critical(
                self,
                "Quick Labels Generation Failed",
                f"An error occurred while generating quick labels:\n\n{str(e)}\n\nPlease check the logs for more details and try again.",
            )

            # Ensure button remains enabled for retry
            self.reset_generate_button()
            self.hide_progress()

    def restore_layer_visibility(self, map_canvas, original_layer_states):
        """Restore original layer visibility for both canvas and layer tree."""
        try:
            # Restore canvas layer visibility
            original_canvas_layers = [
                state["layer"]
                for state in original_layer_states.values()
                if state["visible_in_canvas"]
            ]
            map_canvas.setLayers(original_canvas_layers)

            # Restore layer tree visibility
            for layer_id, state in original_layer_states.items():
                layer_tree_layer = (
                    QgsProject.instance().layerTreeRoot().findLayer(layer_id)
                )
                if layer_tree_layer:
                    layer_tree_layer.setItemVisibilityChecked(state["visible_in_tree"])
                    logger.debug(
                        f"Restored layer tree visibility for '{state['layer'].name()}': {state['visible_in_tree']}"
                    )

            # Refresh canvas to apply changes
            map_canvas.refresh()
            map_canvas.refreshAllLayers()

            logger.info(
                f"Restored {len(original_canvas_layers)} originally visible layers to canvas"
            )
            logger.info("Restored all layer tree visibility states")

        except Exception as e:
            logger.error(f"Error restoring layer visibility: {e}")
            # Fallback: try simple canvas restoration
            try:
                fallback_layers = [
                    state["layer"]
                    for state in original_layer_states.values()
                    if state.get("visible_in_canvas", state.get("visible", False))
                ]
                map_canvas.setLayers(fallback_layers)
                map_canvas.refresh()
                logger.info(
                    f"Fallback: restored {len(fallback_layers)} layers to canvas"
                )
            except Exception as fallback_error:
                logger.error(
                    f"Fallback layer restoration also failed: {fallback_error}"
                )

    def configure_segmentation_layer(self, layer, color_map=None, classes_info=None):
        """Configure the segmentation layer with symbology that matches the prompt colormap."""
        try:
            logger.info("Configuring segmentation layer styling...")

            if color_map:
                classes_list = []
                for entry in color_map:
                    if not isinstance(entry, dict):
                        continue
                    class_id = int(entry.get("id", 0))
                    rgb = entry.get("rgb")
                    if rgb is None or len(rgb) < 3:
                        continue
                    color = QColor(rgb[0], rgb[1], rgb[2])
                    label = (
                        entry.get("label") or entry.get("key") or f"Class {class_id}"
                    )
                    if class_id == 0:
                        color.setAlpha(0)

                    classes_list.append(
                        QgsPalettedRasterRenderer.Class(class_id, color, label)
                    )

                if classes_list:
                    renderer = QgsPalettedRasterRenderer(
                        layer.dataProvider(), 1, classes_list
                    )
                    layer.setRenderer(renderer)
                    layer.setOpacity(0.7)
                    layer.triggerRepaint()
                    logger.info(
                        f"Applied colormap-driven paletted renderer with {len(classes_list)} classes"
                    )
                    return

            # Create color palette based on classes
            if classes_info and len(classes_info) > 0:
                # Create paletted renderer with class-based colors
                classes_list = []

                for i, class_info in enumerate(classes_info):
                    class_value = (i + 1) * 50  # Grayscale values used in prompt
                    class_label = class_info.get("label", f"Class {i + 1}")

                    # Try to get color from symbology, otherwise use default colors
                    if "value" in class_info and class_info["value"] in (
                        classes_info[i] if isinstance(classes_info, dict) else {}
                    ):
                        symbol_info = classes_info[i].get("symbol_info", {})
                        color_info = symbol_info.get("color", {})
                        if color_info:
                            color = QColor(
                                color_info["red"],
                                color_info["green"],
                                color_info["blue"],
                            )
                        else:
                            color = get_default_class_color(i)
                    else:
                        color = get_default_class_color(i)

                    classes_list.append(
                        QgsPalettedRasterRenderer.Class(class_value, color, class_label)
                    )
                    logger.debug(
                        f"Added class: {class_label} (value: {class_value}, color: {color.name()})"
                    )

                # Add background class (value 0)
                classes_list.insert(
                    0,
                    QgsPalettedRasterRenderer.Class(
                        0, QColor(0, 0, 0, 0), "Background"
                    ),
                )

                # Create paletted renderer
                renderer = QgsPalettedRasterRenderer(
                    layer.dataProvider(), 1, classes_list
                )
                layer.setRenderer(renderer)
                logger.info(
                    f"Applied paletted renderer with {len(classes_list)} classes"
                )

            else:
                # No class information, create default classes matching the RGB color map
                logger.info(
                    "No class information available, creating RGB-based land cover classes"
                )

                # Create classes for RGB-based segmentation using canonical tuple version
                default_classes = []

                # Add background class
                default_classes.append(
                    QgsPalettedRasterRenderer.Class(0, QColor(0, 0, 0, 0), "Background")
                )

                # Create classes from RGB values (using RGB components as class values)
                for class_name, (r, g, b) in DEFAULT_COLOR_MAP_TUPLES.items():
                    # Use a hash of RGB values as unique class identifier
                    class_value = (r << 16) | (g << 8) | b  # Pack RGB into single value
                    color = QColor(r, g, b)
                    default_classes.append(
                        QgsPalettedRasterRenderer.Class(
                            class_value, color, class_name.replace("_", " ").title()
                        )
                    )

                # Create paletted renderer with RGB-based classes
                renderer = QgsPalettedRasterRenderer(
                    layer.dataProvider(), 1, default_classes
                )
                layer.setRenderer(renderer)
                logger.info(
                    f"Applied RGB-based paletted renderer with {len(default_classes)} land cover classes"
                )

            # Set layer transparency
            layer.setOpacity(0.7)  # 70% opacity for better overlay visualization

            # Trigger layer repaint
            layer.triggerRepaint()
            logger.info("Layer styling configuration completed")

        except Exception as e:
            logger.error(f"Error configuring segmentation layer: {e}")
            # Fallback: just set basic transparency
            try:
                layer.setOpacity(0.7)
                layer.triggerRepaint()
            except Exception as fallback_error:
                logger.debug(
                    f"Fallback styling also failed for layer '{layer.name() if layer else 'unknown'}': {fallback_error}"
                )
