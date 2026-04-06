# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Global debug state for nxmndr
# Avoid importing UI classes inside inference backend (prevents circular imports)

_DEBUG_MODE = False  # default can be adjusted


def set_debug_mode(value: bool):
    global _DEBUG_MODE
    _DEBUG_MODE = bool(value)


def is_debug_mode() -> bool:
    return bool(_DEBUG_MODE)
