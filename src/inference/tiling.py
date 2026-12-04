# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tiling helpers shared across UI and worker paths."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


def resolve_tile_params(
    chip_size: Optional[Tuple[int, int]],
    stride: Optional[Tuple[int, int]],
    default_chip: int = 512,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Fill in missing chip/stride values with safe defaults."""
    chip_h = chip_size[0] if chip_size and chip_size[0] else default_chip
    chip_w = chip_size[1] if chip_size and chip_size[1] else default_chip
    stride_h = stride[0] if stride and stride[0] else chip_h
    stride_w = stride[1] if stride and stride[1] else chip_w
    return (int(chip_h), int(chip_w)), (int(stride_h), int(stride_w))


def parse_int_single(value: Any) -> Optional[int]:
    """Coerce a single int from flexible inputs (int/tuple/dict)."""
    if value is None:
        return None
    if isinstance(value, int):
        return max(1, int(value))
    if isinstance(value, (list, tuple)) and value:
        try:
            return max(1, int(value[0]))
        except (TypeError, ValueError):
            return None
    if isinstance(value, dict):
        first = (
            value.get("height") or value.get("h") or value.get("rows") or value.get("y")
        )
        if first is None:
            return None
        try:
            return max(1, int(first))
        except (TypeError, ValueError):
            return None
    return None


def parse_int_pair(value: Any) -> Optional[Tuple[int, int]]:
    """Coerce a (h, w) pair from flexible inputs (int/list/tuple/dict)."""
    if value is None:
        return None
    if isinstance(value, int):
        coerced = max(1, int(value))
        return coerced, coerced
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return max(1, int(value[0])), max(1, int(value[1]))
        except (TypeError, ValueError):
            return None
    if isinstance(value, dict):
        first = (
            value.get("height") or value.get("h") or value.get("rows") or value.get("y")
        )
        second = (
            value.get("width") or value.get("w") or value.get("cols") or value.get("x")
        )
        if first is None or second is None:
            return None
        try:
            return max(1, int(first)), max(1, int(second))
        except (TypeError, ValueError):
            return None
    return None


def parse_band_mapping(value: Any) -> Optional[Dict[str, int]]:
    """Coerce band mapping to dict with red/green/blue keys."""
    if not value:
        return None
    if isinstance(value, dict):
        parsed: Dict[str, int] = {}
        for channel, fallback in (("red", 1), ("green", 2), ("blue", 3)):
            raw = (
                value.get(channel)
                or value.get(channel[0])
                or value.get(channel.upper())
            )
            if raw is None:
                return None
            try:
                parsed[channel] = max(1, int(raw))
            except (TypeError, ValueError):
                return None
        return parsed if len(parsed) == 3 else None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return {
                "red": max(1, int(value[0])),
                "green": max(1, int(value[1])),
                "blue": max(1, int(value[2])),
            }
        except (TypeError, ValueError):
            return None
    return None


def resolve_chip_stride(
    chip_value: Any,
    stride_value: Any,
    *,
    chip_fallback: int = 512,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Resolve chip/stride pairs from flexible inputs with fallbacks."""
    chip_pair = parse_int_pair(chip_value) or (chip_fallback, chip_fallback)
    stride_pair = parse_int_pair(stride_value) or chip_pair
    return chip_pair, stride_pair
