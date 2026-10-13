# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Host dependency contract v1 as data, for installers and import-firewall tests.

See docs/rebuild/CONTRACTS.md section "Host dependency contract" for the evidence
behind each entry. Nothing here imports the packages it names.
"""

from __future__ import annotations

# Exactly what the QGIS interpreter gains, pinned per lane. Only the macOS arm64
# QGIS 3.44.9 lane is verified; other lanes use the same pins until chunk 7
# records wheel availability for their Python.
HOST_REQUIREMENTS = (
    ("grpcio", "1.78.0"),
    ("protobuf", "6.33.6"),
)
# Installed into the same appended directory; used only where the host ships no
# copy (QGIS 3.44.9 ships typing_extensions 4.11.0, which wins because the
# directory is appended to sys.path). grpcio 1.78.0 declares typing-extensions~=4.12.
HOST_FALLBACK_REQUIREMENTS = (
    ("typing-extensions", "4.16.0"),
)
# Floors imposed by the committed generated code (inference_pb2.py gencode 6.31.1,
# inference_pb2_grpc.py GRPC_GENERATED_VERSION 1.76.0). A lane may not go below them.
HOST_REQUIREMENT_FLOORS = (
    ("grpcio", ">=1.76.0"),
    ("protobuf", ">=6.31.1,<7"),
)
# The nxmndr modules the host may import (lazily). Everything else in nxmndr is
# worker-only. nxmndr.tensor_bundle is the PIL-free home chunk 1 creates for
# pack_tensor_bundle / unpack_tensor_bundle. The Hugging Face Hub search helpers and
# the model-file constants joined the nxmndr-wire wheel at backend c104653.
HOST_WIRE_MODULES = (
    "nxmndr",
    "nxmndr.session_protocol",
    "nxmndr.client",
    "nxmndr.inference",
    "nxmndr.inference.inference_pb2",
    "nxmndr.inference.inference_pb2_grpc",
    "nxmndr.tensor_bundle",
    "nxmndr.constants",
    "nxmndr.huggingface",
    "nxmndr.huggingface.search",
)

# Third-party top-level packages the plugin may import while QGIS loads it
# (classFactory, initGui, opening Settings). All ship with QGIS.
LOAD_PATH_ALLOWED_THIRD_PARTY = ("qgis", "numpy", "osgeo", "requests", "urllib3")

# Never imported on the plugin-load path. grpc/protobuf/nxmndr are imported lazily
# at first inference use so a missing host runtime cannot block plugin load.
# PIL/cv2/skimage/rasterio may only be imported lazily behind an availability
# guard (feature degrades) until their owners move or replace them.
LOAD_PATH_FORBIDDEN = (
    "grpc",
    "google.protobuf",
    "nxmndr",
    "PIL",
    "cv2",
    "skimage",
    "rasterio",
    "PyQt5",
    "PyQt6",
)

# Never imported in the QGIS process at all.
HOST_FORBIDDEN = (
    "torch",
    "torchvision",
    "onnxruntime",
    "transformers",
    "ultralytics",
    "huggingface_hub",
    "nxmndr.models",
    "nxmndr.server",
    "nxmndr.inference.inference",
    "nxmndr.inference.image_utils",
)

# Asserted absent from sys.modules after a complete tiled run (plan chunk 7).
FORBIDDEN_AFTER_TILED_RUN = HOST_FORBIDDEN + ("rasterio", "PIL", "cv2")

# Runtime firewall (CONTRACTS.md 1.4). "PyQt5" and "PyQt6" in LOAD_PATH_FORBIDDEN are
# a static-import rule, checked by docs/rebuild/check_host_imports.py. At runtime the
# host's own binding is already in sys.modules (qgis.PyQt imports it; QGIS 3.44.9
# loads PyQt5 and 12 submodules before any plugin code runs), so the runtime lists
# exempt the host binding and keep the other one forbidden. numpy is on no list:
# importing qgis.PyQt.QtCore loads the host's numpy, and the numpy-2 risk is covered
# by checking that the plugin prepends no sys.path entry.
QT_BINDINGS = ("PyQt5", "PyQt6")


def qt_binding_for(pyqt_version: str) -> str:
    """The host's Qt binding for ``qgis.PyQt.QtCore.PYQT_VERSION_STR``."""

    major = str(pyqt_version).split(".", 1)[0]
    if major == "5":
        return "PyQt5"
    if major == "6":
        return "PyQt6"
    raise ValueError(f"unsupported PyQt version {pyqt_version!r}")


def runtime_load_forbidden(host_binding: str) -> tuple:
    """LOAD_PATH_FORBIDDEN + HOST_FORBIDDEN without the host's own Qt binding."""

    return _without_binding(LOAD_PATH_FORBIDDEN + HOST_FORBIDDEN, host_binding)


def runtime_tiled_forbidden(host_binding: str) -> tuple:
    """FORBIDDEN_AFTER_TILED_RUN without the host's own Qt binding."""

    return _without_binding(FORBIDDEN_AFTER_TILED_RUN, host_binding)


def _without_binding(names, host_binding):
    if host_binding not in QT_BINDINGS:
        raise ValueError(f"host_binding must be one of {QT_BINDINGS}, got {host_binding!r}")
    return tuple(name for name in names if name != host_binding)


def forbidden_loaded(modules, forbidden) -> list:
    """Names in ``modules`` (e.g. sys.modules) equal to or under a forbidden name."""

    hits = []
    for name in modules:
        for bad in forbidden:
            if name == bad or name.startswith(bad + "."):
                hits.append(name)
                break
    return sorted(hits)


__all__ = [
    "FORBIDDEN_AFTER_TILED_RUN",
    "HOST_FALLBACK_REQUIREMENTS",
    "HOST_FORBIDDEN",
    "HOST_REQUIREMENTS",
    "HOST_REQUIREMENT_FLOORS",
    "HOST_WIRE_MODULES",
    "LOAD_PATH_ALLOWED_THIRD_PARTY",
    "LOAD_PATH_FORBIDDEN",
    "QT_BINDINGS",
    "forbidden_loaded",
    "qt_binding_for",
    "runtime_load_forbidden",
    "runtime_tiled_forbidden",
]
