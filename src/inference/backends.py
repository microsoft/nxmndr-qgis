# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Removed: in-process model backends.

The pre-rebuild local backend imported torch, torchvision and onnxruntime into
QGIS and ran models there; the remote backend sent one unary ``Predict`` per tile.
Both are gone (plan chunk 3; CONTRACTS.md goals 1 and 2). Every tiled job, local
or remote, now runs through ``inference.orchestrator.run_tiled_job`` over one
gRPC session: the local case talks to the isolated worker's nxmndr service.
"""

__all__: list = []
