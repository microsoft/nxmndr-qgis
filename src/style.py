# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Plugin-wide styling helpers and constants."""

from __future__ import annotations

from typing import Iterable

BASE_FONT_PX = 12
SMALL_FONT_PX = 11
CAPTION_FONT_PX = 10
HEADING_FONT_PX = 13
LARGE_FONT_PX = 14
SECTION_TITLE_FONT_PX = 14
BUTTON_FONT_PX = BASE_FONT_PX
COMBO_FONT_PX = BASE_FONT_PX
LABEL_FONT_PX = BASE_FONT_PX

_ROOT_PROPERTY = "nxmndrStyled"
_BASE_STYLE = (
    f'*[{_ROOT_PROPERTY}="true"] {{ font-size: {BASE_FONT_PX}px; }}\n'
    f'*[{_ROOT_PROPERTY}="true"] * {{ font-size: {BASE_FONT_PX}px; }}'
)


def apply_plugin_styles(widget) -> None:
    """Mark the widget as part of the plugin and apply the base font size."""
    widget.setProperty(_ROOT_PROPERTY, True)
    existing = widget.styleSheet() or ""
    base_style = _BASE_STYLE
    if base_style.strip() in existing:
        return
    if existing.strip():
        widget.setStyleSheet(f"{existing}\n{base_style}")
    else:
        widget.setStyleSheet(base_style)


def font_rule(size_px: int | None = None) -> str:
    """Return a CSS rule that sets the font size."""
    if size_px is None:
        size_px = BASE_FONT_PX
    return f"font-size: {size_px}px;"


def button_style(*, emphasis: bool = False) -> str:
    size = LARGE_FONT_PX if emphasis else BUTTON_FONT_PX
    return font_rule(size)


def combo_box_style() -> str:
    return font_rule(COMBO_FONT_PX)


def spinbox_style() -> str:
    return font_rule(BASE_FONT_PX)


def control_label_style() -> str:
    return font_rule(LABEL_FONT_PX)


def section_title_style(weight: str = "600") -> str:
    return compose_styles(weight_rule(weight), font_rule(SECTION_TITLE_FONT_PX))


def caption_style(color: str | None = None) -> str:
    rules: list[str] = [font_rule(CAPTION_FONT_PX)]
    if color:
        rules.append(color_rule(color))
    return compose_styles(*rules)


def color_rule(color: str) -> str:
    return f"color: {color};"


def weight_rule(weight: str = "bold") -> str:
    return f"font-weight: {weight};"


def italic_rule() -> str:
    return "font-style: italic;"


def compose_styles(*rules: Iterable[str]) -> str:
    """Combine individual CSS fragments into a single declaration string."""
    parts: list[str] = []
    for rule in rules:
        if not rule:
            continue
        normalized = str(rule).strip()
        if not normalized:
            continue
        if not normalized.endswith(";"):
            normalized += ";"
        parts.append(normalized)
    return " ".join(parts)
