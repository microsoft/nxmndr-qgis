# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""nxmndr QGIS worker: runs the nxmndr gRPC service and helper operations outside QGIS.

Runs in its own Python environment (NumPy 2, torch, grpcio); never imports qgis or
PyQt. QGIS starts it as a child process and talks to it over two channels:

- process control: newline-delimited JSON on stdin/stdout (contracts.worker v1),
  used only for readiness, helper operations, cancellation and shutdown;
- inference: nxmndr gRPC on a loopback port the worker announces in its ready line.

stderr carries logs only. Tiles never travel over the process-control channel.
"""

__version__ = "0.1.0"
