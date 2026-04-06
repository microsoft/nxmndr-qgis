# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
Main segmentation widget with 3 modes: SNIC, Model Head, Interactive.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from qgis.core import QgsProject, QgsRasterLayer, QgsRectangle
from qgis.gui import QgsMapLayerComboBox
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ... import style
from ...plugin_settings import PluginSettings
from ...qgis_logging import get_qgis_logger
from ..inference_worker import InferenceWorker
from .encoding_manager import EncodingManager
from .snic_segmenter import SNICSegmenter

logger = get_qgis_logger(__name__)


class SegmentationWidget(QWidget):
    """Unified segmentation widget supporting 3 modes."""

    back_clicked = pyqtSignal()

    def __init__(
        self,
        model_info: Dict[str, Any],
        parent=None,
        iface=None,
        settings: Optional[PluginSettings] = None,
    ):
        super().__init__(parent)
        self.model_info = model_info
        self.iface = iface
        self.settings = settings or PluginSettings()

        # Managers
        self.encoding_manager = EncodingManager(self.settings)
        self.snic_segmenter = SNICSegmenter()

        # State
        self.cached_embeddings_path = None
        self.current_cache_key = None
        self.worker = None
        self.result_layer = None

        self.init_ui()

    def init_ui(self):
        """Initialize UI components."""
        style.apply_plugin_styles(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Header
        header_layout = QHBoxLayout()
        self.back_button = QPushButton("< Back")
        self.back_button.clicked.connect(self.back_clicked.emit)
        self.back_button.setStyleSheet(style.button_style())
        header_layout.addWidget(self.back_button)
        header_layout.addStretch(1)
        layout.addLayout(header_layout)

        # Model info
        model_name = self.model_info.get("name", "Unknown Model")
        model_label = QLabel(f"Model: {model_name}")
        model_label.setStyleSheet(style.section_title_style())
        layout.addWidget(model_label)

        # Step 1: Input Selection
        input_group = self._create_input_group()
        layout.addWidget(input_group)

        # Step 2: Encoding
        encoding_group = self._create_encoding_group()
        layout.addWidget(encoding_group)

        # Step 3: Mode Selection
        mode_group = self._create_mode_group()
        layout.addWidget(mode_group)

        # Step 4: Results
        results_group = self._create_results_group()
        layout.addWidget(results_group)

        layout.addStretch(1)

        # Initialize state
        self._update_ui_state()

    def _create_input_group(self) -> QGroupBox:
        """Create input selection group."""
        group = QGroupBox("Step 1: Input Layer")
        group.setStyleSheet(f"QGroupBox::title {{ {style.section_title_style()} }}")

        layout = QVBoxLayout()

        # Layer selector
        layer_layout = QHBoxLayout()
        layer_label = QLabel("Layer:")
        self.layer_combo = QgsMapLayerComboBox()
        self.layer_combo.setFilters(QgsMapLayerComboBox.RasterLayer)
        self.layer_combo.layerChanged.connect(self._on_layer_changed)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setStyleSheet(style.button_style())
        self.refresh_button.clicked.connect(self._populate_layers)

        layer_layout.addWidget(layer_label)
        layer_layout.addWidget(self.layer_combo, 1)
        layer_layout.addWidget(self.refresh_button)

        layout.addLayout(layer_layout)

        # Extent selector (simplified - use current viewport)
        extent_layout = QHBoxLayout()
        extent_label = QLabel("Extent:")
        self.extent_display = QLabel("Current viewport")
        extent_layout.addWidget(extent_label)
        extent_layout.addWidget(self.extent_display)
        extent_layout.addStretch(1)

        layout.addLayout(extent_layout)

        group.setLayout(layout)
        return group

    def _create_encoding_group(self) -> QGroupBox:
        """Create encoding control group."""
        group = QGroupBox("Step 2: Generate Embeddings")
        group.setStyleSheet(f"QGroupBox::title {{ {style.section_title_style()} }}")

        layout = QVBoxLayout()

        # Status
        status_layout = QHBoxLayout()
        status_label = QLabel("Status:")
        self.encoding_status = QLabel("○ Not generated")
        status_layout.addWidget(status_label)
        status_layout.addWidget(self.encoding_status)
        status_layout.addStretch(1)
        layout.addLayout(status_layout)

        # Button
        button_layout = QHBoxLayout()
        self.encode_button = QPushButton("Generate Embeddings")
        self.encode_button.setStyleSheet(style.button_style())
        self.encode_button.clicked.connect(self._encode_viewport)
        button_layout.addWidget(self.encode_button)
        button_layout.addStretch(1)
        layout.addLayout(button_layout)

        group.setLayout(layout)
        return group

    def _create_mode_group(self) -> QGroupBox:
        """Create segmentation mode selection group."""
        group = QGroupBox("Step 3: Segmentation Mode")
        group.setStyleSheet(f"QGroupBox::title {{ {style.section_title_style()} }}")

        layout = QVBoxLayout()

        # Radio buttons for modes
        self.mode_group = QButtonGroup()
        self.radio_snic = QRadioButton("● SNIC Auto-Segment (default)")
        self.radio_viewport = QRadioButton("○ Model Head (Full Viewport)")
        self.radio_interactive = QRadioButton("○ Interactive Prompts")

        self.mode_group.addButton(self.radio_snic, 0)
        self.mode_group.addButton(self.radio_viewport, 1)
        self.mode_group.addButton(self.radio_interactive, 2)
        self.radio_snic.setChecked(True)

        layout.addWidget(self.radio_snic)
        layout.addWidget(self.radio_viewport)
        layout.addWidget(self.radio_interactive)

        # Mode-specific panels
        self.snic_panel = self._create_snic_panel()
        self.viewport_panel = self._create_viewport_panel()
        self.interactive_panel = self._create_interactive_panel()

        layout.addWidget(self.snic_panel)
        layout.addWidget(self.viewport_panel)
        layout.addWidget(self.interactive_panel)

        # Connect mode changes
        self.mode_group.buttonClicked.connect(self._on_mode_changed)

        # Initially show only SNIC panel
        self.viewport_panel.setVisible(False)
        self.interactive_panel.setVisible(False)

        group.setLayout(layout)
        return group

    def _create_snic_panel(self) -> QWidget:
        """Create SNIC-specific controls."""
        panel = QWidget()
        layout = QFormLayout(panel)
        layout.setContentsMargins(20, 8, 8, 8)

        self.snic_n_segments = QSpinBox()
        self.snic_n_segments.setRange(10, 10000)
        self.snic_n_segments.setValue(500)
        self.snic_n_segments.setStyleSheet(style.spinbox_style())

        self.snic_compactness = QDoubleSpinBox()
        self.snic_compactness.setRange(0.1, 100.0)
        self.snic_compactness.setValue(10.0)
        self.snic_compactness.setStyleSheet(style.spinbox_style())

        self.snic_use_embeddings = QCheckBox("Use embedding features")
        self.snic_use_embeddings.setChecked(True)
        self.snic_use_embeddings.setToolTip(
            "Use model embeddings for clustering. "
            "Uncheck to use RGB only (faster but less semantic)."
        )

        self.snic_run_button = QPushButton("Generate Segments")
        self.snic_run_button.setStyleSheet(style.button_style())
        self.snic_run_button.clicked.connect(self._run_snic)

        layout.addRow("Number of segments:", self.snic_n_segments)
        layout.addRow("Compactness:", self.snic_compactness)
        layout.addRow("", self.snic_use_embeddings)
        layout.addRow("", self.snic_run_button)

        return panel

    def _create_viewport_panel(self) -> QWidget:
        """Create viewport decoder controls."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 8, 8, 8)

        info = QLabel(
            "Run model decoder on entire viewport using cached embeddings.\n"
            "Note: This mode requires model support for cached embedding inference."
        )
        info.setWordWrap(True)
        info.setStyleSheet(style.control_label_style())

        self.viewport_run_button = QPushButton("Run Model Decoder")
        self.viewport_run_button.setStyleSheet(style.button_style())
        self.viewport_run_button.clicked.connect(self._run_viewport_decode)

        layout.addWidget(info)
        layout.addWidget(self.viewport_run_button)
        layout.addStretch(1)

        return panel

    def _create_interactive_panel(self) -> QWidget:
        """Create interactive prompting controls."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 8, 8, 8)

        info = QLabel(
            "Interactive prompt-based segmentation (Geo-SAM style).\n"
            "Note: This mode is under development and will be available soon."
        )
        info.setWordWrap(True)
        info.setStyleSheet(style.control_label_style())

        # Placeholder for future implementation
        self.interactive_run_button = QPushButton("Coming Soon")
        self.interactive_run_button.setEnabled(False)
        self.interactive_run_button.setStyleSheet(style.button_style())

        layout.addWidget(info)
        layout.addWidget(self.interactive_run_button)
        layout.addStretch(1)

        return panel

    def _create_results_group(self) -> QGroupBox:
        """Create results panel."""
        group = QGroupBox("Step 4: Results")
        group.setStyleSheet(f"QGroupBox::title {{ {style.section_title_style()} }}")

        layout = QVBoxLayout()

        self.results_label = QLabel("No results yet")
        self.results_label.setStyleSheet(style.control_label_style())
        layout.addWidget(self.results_label)

        # Action buttons
        button_layout = QHBoxLayout()

        self.add_to_map_button = QPushButton("Add to Map")
        self.add_to_map_button.setEnabled(False)
        self.add_to_map_button.setStyleSheet(style.button_style())
        self.add_to_map_button.clicked.connect(self._add_result_to_map)

        self.export_button = QPushButton("Export...")
        self.export_button.setEnabled(False)
        self.export_button.setStyleSheet(style.button_style())

        button_layout.addWidget(self.add_to_map_button)
        button_layout.addWidget(self.export_button)
        button_layout.addStretch(1)

        layout.addLayout(button_layout)

        group.setLayout(layout)
        return group

    def _on_mode_changed(self, button):
        """Handle mode selection change."""
        mode = self.mode_group.id(button)

        self.snic_panel.setVisible(mode == 0)
        self.viewport_panel.setVisible(mode == 1)
        self.interactive_panel.setVisible(mode == 2)

    def _on_layer_changed(self, layer):
        """Handle layer selection change."""
        self._check_cached_embeddings()

    def _populate_layers(self):
        """Refresh layer list."""
        self.layer_combo.setLayer(None)
        # Combo box automatically repopulates from QgsProject

    def _get_current_extent(self) -> Optional[QgsRectangle]:
        """Get current viewport extent."""
        if not self.iface:
            return None

        canvas = self.iface.mapCanvas()
        return canvas.extent()

    def _check_cached_embeddings(self):
        """Check if embeddings are cached for current selection."""
        layer = self.layer_combo.currentLayer()
        if not layer:
            self.encoding_status.setText("○ Not generated")
            self.cached_embeddings_path = None
            self._update_ui_state()
            return

        extent = self._get_current_extent()
        if not extent:
            return

        cache_key = self.encoding_manager.get_cache_key(layer, extent, self.model_info)
        self.current_cache_key = cache_key

        if self.encoding_manager.has_cached_embeddings(cache_key):
            self.cached_embeddings_path = self.encoding_manager.get_cached_path(
                cache_key
            )
            self.encoding_status.setText("✓ Cached embeddings available")
            logger.info("Found cached embeddings: %s", self.cached_embeddings_path)
        else:
            self.cached_embeddings_path = None
            self.encoding_status.setText("○ Not generated")

        self._update_ui_state()

    def _update_ui_state(self):
        """Update UI element states based on current state."""
        has_layer = self.layer_combo.currentLayer() is not None
        has_embeddings = self.cached_embeddings_path is not None

        self.encode_button.setEnabled(has_layer and not has_embeddings)
        self.snic_run_button.setEnabled(has_embeddings)
        self.viewport_run_button.setEnabled(has_embeddings)

    def _encode_viewport(self):
        """Generate embeddings for current viewport."""
        layer = self.layer_combo.currentLayer()
        if not layer:
            QMessageBox.warning(self, "Error", "Please select a raster layer")
            return

        extent = self._get_current_extent()
        if not extent:
            QMessageBox.warning(self, "Error", "Cannot determine viewport extent")
            return

        self.encoding_status.setText("⏳ Encoding in progress...")
        self.encode_button.setEnabled(False)

        try:
            # Create payload for embedding generation
            payload = {
                "model_id": self.model_info.get("model_id")
                or self.model_info.get("name"),
                "task_type": "embedding",
                "return_embeddings": True,
            }

            # Create worker
            from ..inference_worker import InferenceWorker

            self.worker = InferenceWorker(
                model_info=self.model_info,
                iface=self.iface,
            )

            # Connect signals
            self.worker.finished.connect(self._on_encoding_complete)
            self.worker.error.connect(self._on_encoding_error)
            self.worker.progress.connect(self._on_encoding_progress)

            # Start encoding
            logger.info("Starting embedding generation for %s", layer.name())
            self.worker.start_task(payload)

        except Exception as exc:
            logger.error("Failed to start encoding: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Error", f"Failed to start encoding:\n{exc}")
            self.encode_button.setEnabled(True)
            self.encoding_status.setText("○ Not generated")

    def _on_encoding_complete(self, result):
        """Handle encoding completion."""
        try:
            # Extract embeddings path from result
            embeddings_path = None

            if isinstance(result, dict):
                embeddings_path = result.get("embeddings_path")

            if embeddings_path:
                # Cache the embeddings
                layer = self.layer_combo.currentLayer()
                extent = self._get_current_extent()

                if layer and extent and self.current_cache_key:
                    self.encoding_manager.cache_embeddings(
                        self.current_cache_key,
                        embeddings_path,
                        metadata={
                            "layer": layer.name(),
                            "model": self.model_info.get("name"),
                        },
                    )

                self.cached_embeddings_path = embeddings_path
                self.encoding_status.setText("✓ Embeddings ready")
                logger.info("Embeddings cached at %s", embeddings_path)
                self._update_ui_state()

            else:
                self.encoding_status.setText("✗ No embeddings returned")
                logger.warning("Encoding completed but no embeddings_path in result")

        except Exception as exc:
            logger.error("Error processing encoding result: %s", exc, exc_info=True)
            self.encoding_status.setText("✗ Encoding failed")

        finally:
            self.encode_button.setEnabled(True)
            self.worker = None

    def _on_encoding_error(self, error_msg):
        """Handle encoding error."""
        logger.error("Encoding error: %s", error_msg)
        self.encoding_status.setText("✗ Encoding failed")
        self.encode_button.setEnabled(True)
        self.worker = None

        QMessageBox.critical(
            self, "Encoding Failed", f"Failed to generate embeddings:\n{error_msg}"
        )

    def _on_encoding_progress(self, message):
        """Handle encoding progress updates."""
        self.encoding_status.setText(f"⏳ {message}")

    def _run_snic(self):
        """Run SNIC segmentation."""
        if not self.cached_embeddings_path:
            QMessageBox.warning(self, "Error", "Please generate embeddings first")
            return

        layer = self.layer_combo.currentLayer()
        extent = self._get_current_extent()

        if not layer or not extent:
            QMessageBox.warning(self, "Error", "Invalid layer or extent")
            return

        # Check if scikit-image is available
        if not self.snic_segmenter.has_skimage:
            QMessageBox.critical(
                self,
                "Missing Dependency",
                "scikit-image is required for SNIC segmentation.\n\n"
                "Please install it:\n"
                "pip install scikit-image",
            )
            return

        n_segments = self.snic_n_segments.value()
        compactness = self.snic_compactness.value()
        use_embeddings = self.snic_use_embeddings.isChecked()

        self.snic_run_button.setEnabled(False)
        self.snic_run_button.setText("Segmenting...")

        try:
            # Run SNIC
            result_layer = self.snic_segmenter.run(
                embeddings_path=self.cached_embeddings_path,
                layer=layer,
                extent=extent,
                n_segments=n_segments,
                compactness=compactness,
                use_embeddings=use_embeddings,
                progress_callback=self._update_progress,
            )

            if result_layer:
                self.result_layer = result_layer
                n_features = result_layer.featureCount()
                self.results_label.setText(
                    f"✓ Segmentation complete: {n_features} segments"
                )
                self.add_to_map_button.setEnabled(True)
                self.export_button.setEnabled(True)
            else:
                self.results_label.setText("✗ Segmentation failed")

        except Exception as exc:
            logger.error("SNIC segmentation error: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Error", f"Segmentation failed:\n{exc}")
            self.results_label.setText("✗ Segmentation failed")

        finally:
            self.snic_run_button.setEnabled(True)
            self.snic_run_button.setText("Generate Segments")

    def _run_viewport_decode(self):
        """Run model decoder on viewport."""
        if not self.cached_embeddings_path:
            QMessageBox.warning(self, "Error", "Please generate embeddings first")
            return

        layer = self.layer_combo.currentLayer()
        extent = self._get_current_extent()

        if not layer or not extent:
            QMessageBox.warning(self, "Error", "Invalid layer or extent")
            return

        self.viewport_run_button.setEnabled(False)
        self.viewport_run_button.setText("Running...")
        self.results_label.setText("⏳ Running model decoder...")

        try:
            # Create payload for decoder inference
            payload = {
                "model_id": self.model_info.get("model_id")
                or self.model_info.get("name"),
                "task_type": "segmentation",
                "use_cached_embeddings": self.cached_embeddings_path,
            }

            # Create worker
            from ..inference_worker import InferenceWorker

            self.worker = InferenceWorker(
                model_info=self.model_info,
                iface=self.iface,
            )

            # Connect signals
            self.worker.finished.connect(self._on_viewport_decode_complete)
            self.worker.error.connect(self._on_viewport_decode_error)
            self.worker.progress.connect(self._update_progress)

            # Start inference
            logger.info("Starting viewport decode with cached embeddings")
            self.worker.start_task(payload)

        except Exception as exc:
            logger.error("Failed to start viewport decode: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Error", f"Failed to start decoder:\n{exc}")
            self.viewport_run_button.setEnabled(True)
            self.viewport_run_button.setText("Run Model Decoder")
            self.results_label.setText("✗ Decoder failed")

    def _on_viewport_decode_complete(self, result):
        """Handle viewport decode completion."""
        try:
            # Result should be a QgsRasterLayer or QgsVectorLayer
            if result and hasattr(result, "isValid") and result.isValid():
                self.result_layer = result
                n_features = (
                    result.featureCount() if hasattr(result, "featureCount") else "N/A"
                )
                self.results_label.setText(
                    f"✓ Decoding complete: {n_features} features"
                )
                self.add_to_map_button.setEnabled(True)
                self.export_button.setEnabled(True)
                logger.info("Viewport decode completed successfully")
            else:
                self.results_label.setText("✗ Decoder returned invalid result")
                logger.warning("Viewport decode returned invalid result")

        except Exception as exc:
            logger.error("Error processing decode result: %s", exc, exc_info=True)
            self.results_label.setText("✗ Decoder failed")

        finally:
            self.viewport_run_button.setEnabled(True)
            self.viewport_run_button.setText("Run Model Decoder")
            self.worker = None

    def _on_viewport_decode_error(self, error_msg):
        """Handle viewport decode error."""
        logger.error("Viewport decode error: %s", error_msg)
        self.results_label.setText("✗ Decoder failed")
        self.viewport_run_button.setEnabled(True)
        self.viewport_run_button.setText("Run Model Decoder")
        self.worker = None

        QMessageBox.critical(
            self, "Decoder Failed", f"Failed to run model decoder:\n{error_msg}"
        )

    def _update_progress(self, message: str):
        """Update progress message."""
        self.results_label.setText(f"⏳ {message}")

    def _add_result_to_map(self):
        """Add result layer to QGIS map."""
        if self.result_layer:
            QgsProject.instance().addMapLayer(self.result_layer)
            QMessageBox.information(
                self, "Success", f"Added '{self.result_layer.name()}' to map"
            )

    def cleanup(self):
        """Cleanup resources."""
        if self.worker:
            self.worker.cancel()
            self.worker = None
