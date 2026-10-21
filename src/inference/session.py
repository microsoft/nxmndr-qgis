# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Removed: the client-side tile thread pool.

Tiles are no longer submitted as independent futures; one bounded stream per job
carries them (``inference.orchestrator``). Tile states are produced by
``core.status.TileStateTracker`` and the overlay palette is
``widgets.tile_state.TILE_PALETTE``.
"""

__all__: list = []
