# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Stand-ins for chunk 3's Quick Labels raster modules, for chunk 5 unit tests only.

``widgets/quick_labels_raster.py`` and ``widgets/canvas.py`` (owner 3) import OpenCV,
Pillow and rasterio at module level today, so pristine QGIS cannot import them. These
stand-ins provide the names chunk 5's modules import and record every call the Quick
Labels orchestration makes into the raster phase, with the split's signatures
(OWNERSHIP.md, split specification). The end-to-end test in
tst/integration/cloud/ runs chunk 3's real code instead.
"""

import os
import sys
import types

DEFAULT_COLOR_MAP_TUPLES = {"forest": (34, 139, 34), "water": (0, 100, 200)}
DEFAULT_COLOR_MAP = {name: f"RGB({r},{g},{b})" for name, (r, g, b) in DEFAULT_COLOR_MAP_TUPLES.items()}


class LoadedImage:
    """What the stand-in ``_load_captured_image`` returns: the path it was given."""

    def __init__(self, path):
        self.path = str(path)

    def __repr__(self):
        return f"LoadedImage({os.path.basename(self.path)})"


class QuickLabelsRasterMixin:
    """Records raster-phase calls in ``self.raster_calls`` as ``(name, kwargs)``."""

    capture_extent = None  # a QgsRectangle; what _align_and_locate_result returns (set by the test)
    output_dir = None  # set by the test

    def _record(self, name, **kwargs):
        self.__dict__.setdefault("raster_calls", []).append((name, kwargs))

    def read_layer_symbology(self, layer):
        return None, None

    def prepare_output_directory(self, layer_name, timestamp):
        return self.output_dir

    def _prepare_canvas_capture(self, *, input_layer, map_canvas, output_dir, layer_dir_name):
        path = output_dir / f"{layer_dir_name}_canvas.png"
        return path, path.resolve()

    def _capture_canvas_to_file(self, *, map_canvas, file_path):
        with open(file_path, "wb") as fh:
            fh.write(b"\x89PNG\r\n\x1a\ncanvas")
        return True, "stand-in"

    def _load_captured_image(self, *, full_absolute_path, file_size):
        self._record("_load_captured_image", path=str(full_absolute_path))
        return LoadedImage(full_absolute_path)

    def _crop_and_store_capture(self, *, saved_image, output_dir, layer_dir_name, file_path, full_absolute_path):
        path = output_dir / f"{layer_dir_name}_cropped_1024.png"
        with open(path, "wb") as fh:
            fh.write(b"\x89PNG\r\n\x1a\ncrop")
        self._record("_crop_and_store_capture")
        return LoadedImage(path), path

    def _align_and_locate_result(self, *, alignment_enabled, cropped_image, result, map_canvas, saved_image):
        self._record("_align_and_locate_result", alignment_enabled=alignment_enabled, result=result)
        return None, None, 0.0, self.capture_extent

    def _write_unaligned_result_layer(self, **kwargs):
        self._record("_write_unaligned_result_layer", **kwargs)
        kwargs["layers_created"].append("unaligned")

    def _write_aligned_result_layer(self, **kwargs):
        self._record("_write_aligned_result_layer", **kwargs)
        kwargs["layers_created"].append("aligned")

    def restore_layer_visibility(self, map_canvas, original_layer_states):
        self._record("restore_layer_visibility", map_canvas=map_canvas)


def sanitize_directory_name(name):
    return (name or "layer").replace(" ", "_")


def install(package: str) -> None:
    """Register the stand-ins as ``<package>.widgets.quick_labels_raster`` and ``.canvas``."""

    raster = types.ModuleType(f"{package}.widgets.quick_labels_raster")
    raster.DEFAULT_COLOR_MAP = DEFAULT_COLOR_MAP
    raster.DEFAULT_COLOR_MAP_TUPLES = DEFAULT_COLOR_MAP_TUPLES
    raster.QuickLabelsRasterMixin = QuickLabelsRasterMixin
    canvas = types.ModuleType(f"{package}.widgets.canvas")
    canvas.sanitize_directory_name = sanitize_directory_name
    sys.modules[raster.__name__] = raster
    sys.modules[canvas.__name__] = canvas
