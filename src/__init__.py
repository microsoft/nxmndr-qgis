# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from .ui import NxmndrPlugin


def classFactory(iface: QgisInterface) -> NxmndrPlugin:
    return NxmndrPlugin(iface)
