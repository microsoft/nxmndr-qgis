# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
Quick Labels Widget for model labeling functionality.
"""

import datetime
import traceback
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtWidgets import (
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
from qgis.core import Qgis, QgsProject
from qgis.gui import QgsCollapsibleGroupBox, QgsMapLayerComboBox

from .. import style
from ..plugin_settings import DEFAULT_GPT_IMAGE_DEPLOYMENT, PluginSettings
from ..qgis_logging import get_qgis_logger
from . import canvas
from .quick_labels_cloud import CloudRequestError, QuickLabelsCloudMixin
from .quick_labels_raster import QuickLabelsRasterMixin

logger = get_qgis_logger(__name__)

CONFIGURE_MODELS_ITEM_TEXT = "Configure..."


class QuickLabelsWidget(QuickLabelsCloudMixin, QuickLabelsRasterMixin, QWidget):
    """Widget for quick labels functionality with layer selectors."""

    def __init__(
        self,
        parent=None,
        iface=None,
        settings=None,
        open_settings_callback=None,
        azure_token_provider: Optional[Callable[[], Optional[str]]] = None,
        worker_supervisor=None,
    ):
        """``worker_supervisor``: the plugin's WorkerSupervisor (or a callable returning
        it). Cloud requests run in that worker; without it Quick Labels explains how to
        configure one."""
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
        self.worker_supervisor = worker_supervisor
        self._model_list_generation = 0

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
        # toggled(bool): stateChanged(int) never equals Qt.Checked in PyQt6 (QT_MIGRATION rule 5).
        self.alignment_checkbox.toggled.connect(
            self._handle_alignment_checkbox_changed
        )
        self.vectorize_checkbox.toggled.connect(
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

    def _handle_alignment_checkbox_changed(self, checked):
        """Persist alignment preference when user toggles the option."""

        self.settings.set_quick_labels_align_output(bool(checked))

    def _handle_vectorize_checkbox_changed(self, checked):
        """Persist vectorization preference when user toggles the option."""

        self.settings.set_quick_labels_vectorize_output(bool(checked))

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
        """Fill the model combo at once from settings; merge a model list when the
        worker answers (asynchronously). Model IDs can also be typed by hand."""

        previous_selection = self.model_combo.currentText()
        if previous_selection == CONFIGURE_MODELS_ITEM_TEXT:
            previous_selection = ""
        self._fill_model_combo([], previous_selection)

        self._model_list_generation += 1
        generation = self._model_list_generation

        def listed(names, _result):
            if generation != self._model_list_generation:
                return  # a newer populate replaced this request
            if names:
                current = self.model_combo.currentText()
                self._fill_model_combo(names, "" if current == CONFIGURE_MODELS_ITEM_TEXT else current)

        self.request_vision_models(listed)

    def _fill_model_combo(self, fetched_models, previous_selection):
        self.model_combo.blockSignals(True)
        self.model_combo.clear()

        logger.info(
            "populate_model_combo: %d listed model(s)",
            len(fetched_models),
        )
        unique_models = []
        for model in fetched_models:
            normalized = (model or "").strip()
            if normalized and normalized not in unique_models:
                unique_models.append(normalized)

        default_model = (
            self.settings.cloud_settings().default_model() or DEFAULT_GPT_IMAGE_DEPLOYMENT
        )
        if default_model and default_model not in unique_models:
            unique_models.insert(0, default_model)

        last_saved_model = self.settings.last_selected_model()
        for manual in (last_saved_model, (previous_selection or "").strip()):
            # Models typed by hand stay available when listing is unavailable.
            if manual and manual != CONFIGURE_MODELS_ITEM_TEXT and manual not in unique_models:
                unique_models.append(manual)

        self.available_models = unique_models

        for model in unique_models:
            self.model_combo.addItem(model)
            logger.debug(f"Added model to combo box: {model}")

        # Append configuration action item at the end
        self.model_combo.addItem(CONFIGURE_MODELS_ITEM_TEXT)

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

        current_text = self.model_combo.currentText().strip()

        if current_text == CONFIGURE_MODELS_ITEM_TEXT or not current_text:
            if 0 <= self.last_valid_model_index < len(self.available_models):
                return self.available_models[self.last_valid_model_index]
            return self.settings.cloud_settings().default_model()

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
        self.input_layer_combo.setFilters(Qgis.LayerFilter.RasterLayer)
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
        self.labels_layer_combo.setFilters(Qgis.LayerFilter.VectorLayer)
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
        # Editable: a model or deployment ID can be typed when listing is unavailable.
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_combo.setToolTip(
            "Choose a listed model or type a model (OpenAI) or deployment (Azure) name."
        )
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
        self.custom_prompt_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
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
        self.progress_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress_bar.setFormat("%p%")
        layout.addWidget(self.progress_bar)

        # Add stretch to push content to top
        layout.addStretch()

    def cancel_generation(self):
        """Cancel the current generation process.

        Generate stays disabled until the run ends: the run may still wait for the
        worker to confirm the cancel, and a run started meanwhile would run inside
        that wait and share the first run's state.
        """
        logger.info("User requested cancellation of generation process")
        self.is_cancelled = True
        self.generate_button.setEnabled(False)
        self.generate_button.setText("Cancelling...")
        self.generate_button.setStyleSheet(style.button_style())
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
        self.generate_button.setEnabled(True)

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

    def set_active_layer(self):
        """Set the input layer to the currently active layer if it's a raster."""
        if self.iface:
            active_layer = self.iface.activeLayer()
            if (
                active_layer
                and hasattr(active_layer, "type")
                and active_layer.type() == Qgis.LayerType.Raster
            ):  # Raster layer
                self.input_layer_combo.setLayer(active_layer)
                logger.debug(f"Set active layer as input: {active_layer.name()}")

    def generate_quick_labels(self):
        """Handle the generate quick labels action with enhanced cancellation support."""
        try:
            self._generate_quick_labels()
        finally:
            # A cancel disables Generate until the run ends, and some exits (no iface, an
            # exception before or inside the error handling) never reset the button: put it
            # back to Generate on every exit. Only one run is active at a time.
            self.reset_generate_button()

    def _generate_quick_labels(self):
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

            (
                file_path,
                full_absolute_path,
            ) = self._prepare_canvas_capture(
                input_layer=input_layer,
                map_canvas=map_canvas,
                output_dir=output_dir,
                layer_dir_name=layer_dir_name,
            )

            try:
                (
                    capture_success,
                    capture_method,
                ) = self._capture_canvas_to_file(
                    map_canvas=map_canvas,
                    file_path=file_path,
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
                            saved_image = self._load_captured_image(
                                full_absolute_path=full_absolute_path,
                                file_size=file_size,
                            )

                            # Extract central 1024x1024 pixels from the canvas image
                            self.update_progress(40, "Processing image...")
                            logger.info("Cropping center 1024x1024 from saved image")
                            if self.check_cancellation():
                                return
                            cropped_image, cropped_path = self._crop_and_store_capture(
                                saved_image=saved_image,
                                output_dir=output_dir,
                                layer_dir_name=layer_dir_name,
                                file_path=file_path,
                                full_absolute_path=full_absolute_path,
                            )

                            (
                                prompt,
                                color_map,
                                apply_palette_to_output,
                                color_map_to_apply,
                            ) = self._build_generation_prompt(
                                classes=classes,
                                symbols=symbols,
                            )

                            # Check if alignment/vectorization are enabled. The worker
                            # aligns (QGIS ships no OpenCV), so read them before the call.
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

                            # Fix the georeferencing at capture time: QGIS keeps
                            # running while the worker calls the cloud, so the canvas
                            # may move before the answer arrives.
                            (
                                _unused_aligned,
                                _unused_matrix,
                                _unused_correlation,
                                cropped_extent,
                            ) = self._align_and_locate_result(
                                alignment_enabled=False,
                                cropped_image=cropped_image,
                                result=None,
                                map_canvas=map_canvas,
                                saved_image=saved_image,
                            )
                            capture_crs = map_canvas.mapSettings().destinationCrs()

                            # Call selected deployment via the configured cloud connection
                            selected_model = self.get_selected_model()
                            self.settings.set_last_selected_model(selected_model)
                            self.update_progress(60, f"Calling {selected_model}...")
                            logger.info(f"Calling API with model: {selected_model}")
                            if self.check_cancellation():
                                return
                            cloud_result = self.call_image_edits_endpoint(
                                prompt=prompt,
                                input_path=cropped_path,
                                model_name=selected_model,
                                output_dir=output_dir,
                                output_stem=layer_dir_name,
                                align=alignment_enabled,
                                crs=capture_crs.authid(),
                                extent=cropped_extent,
                            )
                            if self.check_cancellation():
                                return
                            logger.info(
                                f"API call completed. Result: {cloud_result}"
                            )

                            if cloud_result is not None:
                                if (
                                    map_canvas.mapSettings().destinationCrs()
                                    == capture_crs
                                ):
                                    raw_path = Path(cloud_result.raw_path)
                                    result = self._load_captured_image(
                                        full_absolute_path=raw_path,
                                        file_size=raw_path.stat().st_size,
                                    )
                                    intermediate_paths = [cloud_result.raw_path]
                                    # Deployment returned an image (segmentation mask)
                                    logger.info(
                                        "Received segmentation mask from deployment response"
                                    )
                                    logger.info(
                                        f"Result image size: {cloud_result.size}"
                                    )

                                    aligned_result, warp_matrix, correlation = (
                                        None,
                                        None,
                                        0.0,
                                    )
                                    if alignment_enabled and cloud_result.aligned_path:
                                        aligned_path = Path(cloud_result.aligned_path)
                                        aligned_result = self._load_captured_image(
                                            full_absolute_path=aligned_path,
                                            file_size=aligned_path.stat().st_size,
                                        )
                                        warp_matrix = np.asarray(
                                            cloud_result.matrix, dtype=np.float32
                                        )
                                        correlation = cloud_result.correlation
                                        intermediate_paths.append(cloud_result.aligned_path)
                                    elif alignment_enabled:
                                        logger.warning(
                                            f"Alignment {cloud_result.alignment_status}: "
                                            f"{cloud_result.alignment_reason}"
                                        )

                                    # Create layer(s) based on alignment preference
                                    self.update_progress(75, "Creating layers...")
                                    layers_created = []

                                    # Create unaligned layer (always create if alignment is disabled)
                                    if not alignment_enabled:
                                        self._write_unaligned_result_layer(
                                            result=result,
                                            map_canvas=map_canvas,
                                            cropped_extent=cropped_extent,
                                            output_dir=output_dir,
                                            layer_dir_name=layer_dir_name,
                                            selected_model=selected_model,
                                            input_layer=input_layer,
                                            timestamp=timestamp,
                                            prompt=prompt,
                                            apply_palette_to_output=apply_palette_to_output,
                                            color_map=color_map,
                                            color_map_to_apply=color_map_to_apply,
                                            vectorize_enabled=vectorize_enabled,
                                            classes=classes,
                                            layers_created=layers_created,
                                        )

                                    # Create aligned layer if alignment is enabled and successful
                                    elif (
                                        alignment_enabled
                                        and warp_matrix is not None
                                        and aligned_result is not None
                                    ):
                                        self._write_aligned_result_layer(
                                            aligned_result=aligned_result,
                                            warp_matrix=warp_matrix,
                                            correlation=correlation,
                                            map_canvas=map_canvas,
                                            cropped_extent=cropped_extent,
                                            output_dir=output_dir,
                                            layer_dir_name=layer_dir_name,
                                            selected_model=selected_model,
                                            input_layer=input_layer,
                                            timestamp=timestamp,
                                            prompt=prompt,
                                            apply_palette_to_output=apply_palette_to_output,
                                            color_map=color_map,
                                            color_map_to_apply=color_map_to_apply,
                                            vectorize_enabled=vectorize_enabled,
                                            classes=classes,
                                            layers_created=layers_created,
                                        )
                                    elif alignment_enabled:
                                        logger.warning(
                                            "Alignment was enabled but failed - no layers created"
                                        )
                                        QMessageBox.warning(
                                            self,
                                            "Alignment Failed",
                                            "Image alignment was enabled but failed to produce a result"
                                            f" ({cloud_result.alignment_reason or cloud_result.alignment_status}).\n"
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

                                    for intermediate in intermediate_paths:
                                        self._save_raw_api_output(
                                            raw_path=intermediate,
                                        )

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
                                        map_canvas, self.original_layer_states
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

                                else:
                                    logger.warning(
                                        "The map CRS changed while labels were generated; result not used"
                                    )
                                    QMessageBox.warning(
                                        self,
                                        "Map CRS Changed",
                                        "The map CRS changed while Quick Labels was running, so the "
                                        "result cannot be placed. Please run Quick Labels again.",
                                    )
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

                        except CloudRequestError:
                            raise  # shown by the API error handler below
                        except Exception as img_check_error:
                            logger.error(
                                f"Could not process saved image: {img_check_error}"
                            )
                            QMessageBox.critical(
                                self,
                                "Quick Labels Generation Failed",
                                f"Quick Labels could not process the image:\n\n{img_check_error}\n\n"
                                "Please check the logs for more details and try again.",
                            )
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
                    else:
                        logger.error(
                            f"File verification failed: {full_absolute_path} does not exist"
                        )
                        QMessageBox.critical(
                            self,
                            "Canvas Capture Failed",
                            f"The captured map image was not written:\n\n{full_absolute_path}\n\n"
                            "Please check the project directory and try again.",
                        )
                        self.restore_layer_visibility(
                            map_canvas, self.original_layer_states
                        )
                        if hasattr(self, "saved_input_layer") and self.saved_input_layer:
                            self.input_layer_combo.setLayer(self.saved_input_layer)
                        self.reset_generate_button()
                        self.hide_progress()
                        return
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

        except CloudRequestError as e:
            # Handle cloud API errors reported by the worker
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
                    "• The proxy server is not running\n"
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
