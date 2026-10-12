# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Quick Labels raster and geospatial path split out of ``quick_labels_widget.py``
(owner: chunk 3).

Color maps, polygonize, ECC alignment, canvas capture, symbology, output
directories, pixel reads, georeferenced writes, layer creation and styling.
``QuickLabelsWidget`` inherits ``QuickLabelsRasterMixin``. Moved verbatim; see
docs/rebuild/OWNERSHIP.md, split specification.

Images are NumPy arrays (``[H, W, 3]`` RGB or ``[H, W]`` grayscale ``uint8``), read and
written with QImage (``canvas.load_image``, ``canvas.save_image``); GeoTIFFs and polygons
come from the host GDAL. Quick Labels therefore needs neither Pillow nor rasterio in QGIS
(wave4-chunk-8.md interface request [0]). OpenCV is imported only inside the host ECC
fallback ``align_images_ecc``, which the widget does not call (the worker aligns); without
OpenCV it returns the image unaligned and logs it (CONTRACTS.md 1.4).
"""

import json
from pathlib import Path

import numpy as np
from qgis.PyQt.QtCore import QMetaType
from qgis.PyQt.QtWidgets import QApplication
from qgis.core import (
    QgsCoordinateTransform,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsPalettedRasterRenderer,
    QgsPointXY,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
    QgsVectorFileWriter,
    QgsVectorLayer,
)
from qgis.PyQt.QtGui import QColor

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


def _vector_memory_driver():
    """OGR's in-memory vector driver: ``MEM`` from GDAL 3.11 (where ``Memory`` is deprecated), else ``Memory``."""

    from osgeo import gdal, ogr

    mem = gdal.GetDriverByName("MEM")
    if mem is not None and mem.GetMetadataItem(gdal.DCAP_VECTOR) == "YES":
        return ogr.GetDriverByName("MEM")
    return ogr.GetDriverByName("Memory")


def polygonize_regions(values, geotransform):
    """``[(GeoJSON-like geometry, value), ...]``, one per 4-connected region of equal values.

    The host GDAL's ``Polygonize`` over an in-memory raster with ``geotransform``: the
    algorithm ``rasterio.features.shapes`` wraps, which this replaces (rasterio stays out
    of the QGIS process). ``values`` are non-negative integers below 2**31.
    """

    from osgeo import gdal, ogr

    values = np.asarray(values)
    height, width = values.shape
    if values.size and (values.min() < 0 or int(values.max()) > np.iinfo(np.int32).max):
        raise ValueError("pixel values must be non-negative and fit GDAL's Int32 polygonize")
    raster = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Int32)
    raster.SetGeoTransform(tuple(float(v) for v in geotransform))
    band = raster.GetRasterBand(1)
    data = np.ascontiguousarray(values, dtype=np.int32).tobytes()
    if band.WriteRaster(0, 0, width, height, data, buf_type=gdal.GDT_Int32) != 0:
        raise RuntimeError(f"cannot fill the polygonize raster: {gdal.GetLastErrorMsg()}")
    vector = _vector_memory_driver().CreateDataSource("quick_labels_polygonize")
    layer = vector.CreateLayer("regions", geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("value", ogr.OFTInteger))
    if gdal.Polygonize(band, None, layer, 0, [], callback=None) != 0:
        raise RuntimeError(f"GDAL Polygonize failed: {gdal.GetLastErrorMsg()}")
    layer.ResetReading()
    regions = [(json.loads(feature.GetGeometryRef().ExportToJson()), feature.GetField(0)) for feature in layer]
    layer = vector = band = raster = None
    return regions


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

    if band_count <= 1:
        combined = image_array.astype(np.uint32)
    else:
        combined = np.zeros((height, width), dtype=np.uint64)
        for band_index in range(band_count):
            shift = 8 * (band_count - band_index - 1)
            band_data = image_array[:, :, band_index].astype(np.uint64)
            combined |= band_data << shift

    try:
        geometries_iter = polygonize_regions(combined, geotransform)
    except Exception as e:
        logger.error(f"Failed to polygonize the segmentation: {e}")
        return None

    fields = QgsFields()
    fields.append(QgsField("packed_value", QMetaType.Type.LongLong))
    for band_index in range(band_count):
        fields.append(QgsField(f"band_{band_index + 1}", QMetaType.Type.Int))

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
    save_options.actionOnExistingFile = QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteFile

    # (error, message) on QGIS 3.44; the former three-name unpacking raised here, so
    # vectorization never completed
    error = QgsVectorFileWriter.writeAsVectorFormatV2(
        memory_layer,
        str(output_path),
        QgsProject.instance().transformContext(),
        save_options,
    )[0]

    if error != QgsVectorFileWriter.WriterError.NoError:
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
    """Align target image to reference image using ECC (``[H, W, 3]`` RGB arrays).

    The host fallback of the worker's alignment; the widget does not call it.
    """
    try:
        import cv2

        logger.info("Starting ECC-based image alignment...")

        ref_cv = cv2.cvtColor(np.asarray(reference_image), cv2.COLOR_RGB2GRAY)
        target_cv = cv2.cvtColor(np.asarray(target_image), cv2.COLOR_RGB2GRAY)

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

            target_array = np.asarray(target_image)
            aligned_image = cv2.warpAffine(
                target_array,
                warp_matrix,
                (target_array.shape[1], target_array.shape[0]),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            )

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


class QuickLabelsRasterMixin:
    """Raster, capture and layer methods of ``QuickLabelsWidget``."""

    def crop_center(self, image, method_prefix="", target_size=1024):
        """Delegate to shared center crop helper with configurable size."""

        return canvas.center_crop(
            image,
            target_size=target_size,
            method_prefix=method_prefix,
            logger=logger,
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

    def _prepare_canvas_capture(
        self,
        *,
        input_layer,
        map_canvas,
        output_dir,
        layer_dir_name,
    ):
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
        return (
            file_path,
            full_absolute_path,
        )

    def _capture_canvas_to_file(
        self,
        *,
        map_canvas,
        file_path,
    ):
        file_path_str = str(file_path)

        # Use centralized canvas capture method
        capture_success, capture_method = canvas.capture_canvas_image(
            map_canvas, file_path_str, logger
        )
        return (
            capture_success,
            capture_method,
        )

    def _load_captured_image(
        self,
        *,
        full_absolute_path,
        file_size,
    ):
        """The image file as ``[H, W, 3]`` RGB (alpha dropped) or ``[H, W]`` grayscale ``uint8``."""

        saved_image = canvas.load_image(full_absolute_path)
        logger.info(
            f"Original image details: shape={saved_image.shape}, file_size={file_size} bytes"
        )
        return saved_image

    def _crop_and_store_capture(
        self,
        *,
        saved_image,
        output_dir,
        layer_dir_name,
        file_path,
        full_absolute_path,
    ):
        """Crop the capture's centre, save it as PNG; return ``(cropped_image, cropped_path)``."""
        cropped_image = self.crop_center(saved_image)
        logger.info(
            f"Successfully cropped image. Shape: {cropped_image.shape}"
        )

        # Save the cropped image
        cropped_filename = f"{layer_dir_name}_cropped_1024.png"
        cropped_path = output_dir / cropped_filename
        canvas.save_image(cropped_image, cropped_path)
        cropped_file_size = cropped_path.stat().st_size
        logger.info(
            f"Saved cropped image to: {cropped_path} ({cropped_file_size} bytes)"
        )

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
        return cropped_image, cropped_path

    def _align_and_locate_result(
        self,
        *,
        alignment_enabled,
        cropped_image,
        result,
        map_canvas,
        saved_image,
    ):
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
            (saved_image.shape[1], saved_image.shape[0]),
            cropped_image.shape[1],
            logger=logger,
        )
        return (
            aligned_result,
            warp_matrix,
            correlation,
            cropped_extent,
        )

    def _write_unaligned_result_layer(
        self,
        *,
        result,
        map_canvas,
        cropped_extent,
        output_dir,
        layer_dir_name,
        selected_model,
        input_layer,
        timestamp,
        prompt,
        apply_palette_to_output,
        color_map,
        color_map_to_apply,
        vectorize_enabled,
        classes,
        layers_created,
    ):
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
            vectorize_fn=vectorize_segmentation,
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

    def _write_aligned_result_layer(
        self,
        *,
        aligned_result,
        warp_matrix,
        correlation,
        map_canvas,
        cropped_extent,
        output_dir,
        layer_dir_name,
        selected_model,
        input_layer,
        timestamp,
        prompt,
        apply_palette_to_output,
        color_map,
        color_map_to_apply,
        vectorize_enabled,
        classes,
        layers_created,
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
            vectorize_fn=vectorize_segmentation,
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
