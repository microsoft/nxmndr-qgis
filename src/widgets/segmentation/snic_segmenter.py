# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
SNIC-based superpixel segmentation on model embeddings.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsField,
    QgsGeometry,
    QgsRasterLayer,
    QgsRectangle,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QVariant

from ...qgis_logging import get_qgis_logger

logger = get_qgis_logger(__name__)


class SNICSegmenter:
    """Run SNIC superpixel segmentation on model embeddings."""

    def __init__(self):
        self._check_dependencies()

    def _check_dependencies(self) -> None:
        """Check if scikit-image is available."""
        try:
            import skimage  # noqa: F401

            self.has_skimage = True
        except ImportError:
            self.has_skimage = False
            logger.warning(
                "scikit-image not available. SNIC segmentation will not work. "
                "Install with: pip install scikit-image"
            )

    def run(
        self,
        embeddings_path: str,
        layer: QgsRasterLayer,
        extent: QgsRectangle,
        n_segments: int,
        compactness: float,
        use_embeddings: bool,
        callback: Optional[Callable] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Optional[QgsVectorLayer]:
        """
        Run SNIC segmentation on embeddings.

        Args:
            embeddings_path: Path to cached embeddings file
            layer: QgsRasterLayer
            extent: Geographic extent
            n_segments: Number of superpixels
            compactness: SNIC compactness parameter (higher = more compact/square)
            use_embeddings: If True, use embeddings; else use RGB only
            callback: Optional callback for completion
            progress_callback: Optional callback for progress updates

        Returns:
            QgsVectorLayer with segmented polygons, or None on error
        """
        if not self.has_skimage:
            logger.error("Cannot run SNIC: scikit-image not installed")
            return None

        try:
            if progress_callback:
                progress_callback("Loading embeddings...")

            # Load embeddings
            embeddings = self._load_embeddings(embeddings_path)

            if progress_callback:
                progress_callback("Loading image data...")

            # Load image RGB
            rgb, transform = self._load_image_rgb(layer, extent)

            if progress_callback:
                progress_callback(
                    f"Running SNIC segmentation ({n_segments} segments)..."
                )

            # Run SNIC
            segments = self._run_snic(
                embeddings=embeddings if use_embeddings else None,
                rgb=rgb,
                n_segments=n_segments,
                compactness=compactness,
            )

            if progress_callback:
                progress_callback("Converting segments to polygons...")

            # Convert to polygons
            polygons = self._segments_to_polygons(segments, transform, extent)

            if progress_callback:
                progress_callback("Creating vector layer...")

            # Create vector layer
            vector_layer = self._create_vector_layer(
                polygons, layer.crs(), f"{layer.name()} - SNIC Segments"
            )

            if callback:
                callback(vector_layer)

            return vector_layer

        except Exception as exc:
            logger.error("SNIC segmentation failed: %s", exc, exc_info=True)
            return None

    def _load_embeddings(self, embeddings_path: str) -> np.ndarray:
        """Load embeddings from file."""
        embeddings_file = np.load(embeddings_path)

        # Try different possible keys
        for key in ["features", "embeddings", "arr_0"]:
            if key in embeddings_file:
                embeddings = embeddings_file[key]
                logger.info(
                    "Loaded embeddings with shape %s from key '%s'",
                    embeddings.shape,
                    key,
                )
                return embeddings

        # If no known key, try first array
        arrays = list(embeddings_file.keys())
        if arrays:
            embeddings = embeddings_file[arrays[0]]
            logger.warning(
                "Using first array '%s' with shape %s", arrays[0], embeddings.shape
            )
            return embeddings

        raise ValueError(f"No embeddings found in {embeddings_path}")

    def _load_image_rgb(
        self, layer: QgsRasterLayer, extent: QgsRectangle
    ) -> Tuple[np.ndarray, Any]:
        """Load RGB bands from raster layer."""
        import rasterio
        from rasterio.windows import from_bounds

        with rasterio.open(layer.source()) as src:
            # Get window for extent
            window = from_bounds(
                extent.xMinimum(),
                extent.yMinimum(),
                extent.xMaximum(),
                extent.yMaximum(),
                src.transform,
            )

            # Read RGB bands (assuming bands 1, 2, 3)
            # Handle case where layer might have fewer bands
            n_bands = src.count
            if n_bands >= 3:
                bands = [1, 2, 3]
            elif n_bands == 1:
                # Grayscale - duplicate to 3 channels
                bands = [1, 1, 1]
            else:
                bands = list(range(1, min(n_bands + 1, 4)))

            rgb = src.read(bands, window=window)
            rgb = np.transpose(rgb, (1, 2, 0))  # [H, W, C]

            # Normalize to 0-1 range
            rgb = rgb.astype(np.float32)
            if rgb.max() > 1.0:
                rgb = rgb / 255.0

            return rgb, src.transform

    def _run_snic(
        self,
        embeddings: Optional[np.ndarray],
        rgb: np.ndarray,
        n_segments: int,
        compactness: float,
    ) -> np.ndarray:
        """Run SLIC/SNIC segmentation."""
        from skimage.segmentation import slic

        if embeddings is not None:
            # Use embeddings for clustering
            # Ensure embeddings match RGB spatial dimensions
            h, w = rgb.shape[:2]
            if embeddings.shape[:2] != (h, w):
                # Resize embeddings to match
                from skimage.transform import resize

                embeddings_resized = resize(
                    embeddings, (h, w), order=1, preserve_range=True, anti_aliasing=True
                )
            else:
                embeddings_resized = embeddings

            # Normalize embeddings
            embeddings_norm = (
                embeddings_resized - embeddings_resized.mean()
            ) / embeddings_resized.std()

            # Combine RGB + embeddings
            # Weight embeddings lower since they're high-dimensional
            embedding_weight = 0.3
            combined = np.concatenate(
                [rgb, embeddings_norm * embedding_weight], axis=-1
            )
            slic_input = combined
        else:
            # Pure RGB-based
            slic_input = rgb

        logger.info(
            "Running SLIC on input with shape %s, n_segments=%d, compactness=%.2f",
            slic_input.shape,
            n_segments,
            compactness,
        )

        segments = slic(
            slic_input,
            n_segments=n_segments,
            compactness=compactness,
            start_label=1,
            channel_axis=-1,
        )

        logger.info("SLIC produced %d unique segments", len(np.unique(segments)))
        return segments

    def _segments_to_polygons(
        self, segments: np.ndarray, transform: Any, extent: QgsRectangle
    ) -> List[Dict[str, Any]]:
        """Convert segment labels to polygons."""
        from rasterio import features
        from shapely.geometry import shape

        polygons = []

        # Extract shapes
        for geom, value in features.shapes(
            segments.astype(np.int32), transform=transform
        ):
            try:
                poly = shape(geom)
                if poly.is_valid and poly.area > 0:
                    polygons.append(
                        {"geometry": poly, "segment_id": int(value), "area": poly.area}
                    )
            except Exception as exc:
                logger.warning(
                    "Failed to create polygon for segment %s: %s", value, exc
                )

        logger.info("Created %d polygons from segments", len(polygons))
        return polygons

    def _create_vector_layer(
        self,
        polygons: List[Dict[str, Any]],
        crs: QgsCoordinateReferenceSystem,
        name: str,
    ) -> QgsVectorLayer:
        """Create QgsVectorLayer from polygons."""
        layer = QgsVectorLayer(f"Polygon?crs={crs.authid()}", name, "memory")

        provider = layer.dataProvider()
        provider.addAttributes(
            [
                QgsField("segment_id", QVariant.Int),
                QgsField("area", QVariant.Double),
                QgsField("selected", QVariant.Bool),
            ]
        )
        layer.updateFields()

        features = []
        for poly_data in polygons:
            feature = QgsFeature()
            feature.setGeometry(QgsGeometry.fromWkt(poly_data["geometry"].wkt))
            feature.setAttributes(
                [
                    poly_data["segment_id"],
                    poly_data["area"],
                    False,  # Initially not selected
                ]
            )
            features.append(feature)

        provider.addFeatures(features)
        layer.updateExtents()

        logger.info("Created vector layer '%s' with %d features", name, len(features))
        return layer
