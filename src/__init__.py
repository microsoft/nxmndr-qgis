# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from typing import TYPE_CHECKING

from . import host_deps as _host_deps

# Append the grpcio/protobuf host-deps directory before anything imports them.
# Nothing else of the plugin is imported at package import time: the UI module is
# imported by classFactory, so a plain ``import`` of the package loads only
# host_deps (standard library).
_host_deps.activate()

if TYPE_CHECKING:
    from qgis.gui import QgisInterface

    from .ui import NxmndrPlugin


def classFactory(iface: QgisInterface) -> NxmndrPlugin:
    from .ui import NxmndrPlugin

    return NxmndrPlugin(iface)
