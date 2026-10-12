# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Host tiled-inference pipeline: prompt mapping, gRPC session, orchestration, outputs.

Import the submodules directly (``inference.orchestrator``, ``inference.streaming``,
``inference.io``). This package imports nothing at load time, so it stays off the
plugin-load path's dependency list (CONTRACTS.md 1.4).
"""
