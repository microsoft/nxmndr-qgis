# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Removed: the HTTP session client.

The server's HTTP session routes no longer exist. Tiled sessions use gRPC
``OpenSession`` / ``StreamPredict`` / ``CloseSession`` (``inference.streaming``);
there is no HTTP fallback (CONTRACTS.md goal 2).
"""

__all__: list = []
