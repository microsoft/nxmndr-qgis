# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Rendered tile outlines in a real headless QGIS (plan chunk 6 coloring acceptance, render part).

Runs chunk 7's harness (runner script, driver, isolation) with chunk 6's scenario module
``_qt_render_scenarios.py`` added through the driver's ``scenario_modules`` hook: a scripted
stream drives the controller, presenter and
overlay on a 192x192 offscreen canvas, and each checkpoint's canvas grab is saved as a
PNG in the run directory. Asserts, per tile and outer edge, that an outline pixel of the
expected palette color (alpha 220 composited on the capture bound, which lies under the
outer edges, over the black canvas; CONTRACTS.md decision 49) lies within half a pixel of
the expected edge, that its nearest palette state is the expected one, that only
cancelled outlines are dashed, that interiors stay unfilled and that hidden tiles draw
nothing (only the bound stays). On failure the message names the PNG snapshots.

Lane coverage: this runs on the macOS arm64 QGIS 3.44.9 lane here. The Qt6 lane is
chunk 7's to run (no QGIS 4 on this machine).
"""

import os

import pytest

import _harness_qgis

pytestmark = pytest.mark.qgis

HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORT_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "unit", "qt"))
# Researcher dials. TOLERANCE: max per-channel difference from the composited palette
# color. On QGIS 3.44.9 offscreen the outer-edge pixels match exactly (distance 0), so 16
# only absorbs rasterizer differences on other lanes and stays far below the smallest gap
# between two palette composites (pending vs cancelled: 84 per channel). MAX_ACROSS_PX:
# edges are placed on pixel centres, so the line must be on the expected pixel row/column.
TOLERANCE = 16
MAX_ACROSS_PX = 0.5
# A DashLine at width 1 draws 4 of every 6 pixels; solid lines draw all of them.
DASHED_COVERAGE = (0.5, 0.8)
SOLID_COVERAGE = 0.95


@pytest.fixture
def render_run(qgis_run, tmp_path):
    plugins = str(tmp_path / "plugins")
    _harness_qgis.stage_plugin(plugins)
    params = {
        "name": "tile_overlay_render",
        "plugin_dir": plugins,
        "package": _harness_qgis.PLUGIN_PACKAGE,
        "support_dir": SUPPORT_DIR,
    }
    run = qgis_run([params], name="overlay_render", scenario_modules=[os.path.join(HERE, "_qt_render_scenarios.py")])
    return run, run.scenario("tile_overlay_render")


def _snapshots(data):
    return "\n".join(f"  {name}: {cp['snapshot']}" for name, cp in data["checkpoints"].items())


def test_rendered_outline_colors_and_positions(render_run):
    run, data = render_run
    context = f"\nsnapshots:\n{_snapshots(data)}\n{run.describe()}"
    assert data["canvas"]["grab_size"] == [200, 200] and data["canvas"]["device_pixel_ratio"] == 1.0, context
    assert data["canvas"]["map_units_per_pixel"] == 1.0, context
    assert data["reached_submitted"] and data["reached_all_five"] and data["reached_cancelled"], context
    assert data["stream_error"] is None, data["stream_error"]
    problems = []
    for name, cp in data["checkpoints"].items():
        if not cp["visible"]:
            continue
        for tile_id, rec in cp["tiles"].items():
            for edge, probe in rec["edges"].items():
                where = f"{name} {tile_id} {edge} ({rec['state']})"
                if probe["distance"] > TOLERANCE:
                    problems.append(f"{where}: best pixel {probe['rgb']} at ({probe['x']},{probe['y']}), expected {probe['expected_rgb']}")
                if probe["nearest_state"] != rec["state"]:
                    problems.append(f"{where}: pixel {probe['rgb']} is nearest to {probe['nearest_state']}")
                if probe["across_px"] > MAX_ACROSS_PX:
                    problems.append(f"{where}: outline {probe['across_px']} px from the expected edge")
                dashed = rec["state"] == "cancelled"
                if dashed and not DASHED_COVERAGE[0] <= probe["coverage"] <= DASHED_COVERAGE[1]:
                    problems.append(f"{where}: cancelled outline coverage {probe['coverage']:.2f} is not dashed")
                if not dashed and probe["coverage"] < SOLID_COVERAGE:
                    problems.append(f"{where}: solid outline coverage {probe['coverage']:.2f}")
            if list(rec["interior_rgb"]) != [0, 0, 0]:
                problems.append(f"{name} {tile_id}: interior {rec['interior_rgb']} is not the background")
    assert problems == [], "\n".join(problems) + context


def test_all_five_states_rendered_with_counts(render_run):
    run, data = render_run
    five = data["checkpoints"]["all_five"]
    assert {rec["state"] for rec in five["tiles"].values()} == {"pending", "in_flight", "ok", "error", "cancelled"}
    assert five["legend"] == {"pending": 2, "in_flight": 1, "ok": 1, "error": 1, "cancelled": 1}
    # Submission is yellow, never green; the error response is red.
    submitted = data["checkpoints"]["submitted"]["tiles"]
    assert submitted["r0_c0"]["edges"]["top"]["nearest_state"] == "in_flight"
    assert five["tiles"]["r0_c1"]["edges"]["top"]["nearest_state"] == "error"
    cancelled = data["checkpoints"]["cancelled"]
    assert cancelled["legend"] == {"pending": 0, "in_flight": 0, "ok": 1, "error": 1, "cancelled": 4}
    assert data["board_states"]["r0_c0"] == "ok" and data["board_states"]["r0_c1"] == "error"


def test_hidden_tiles_draw_nothing(render_run):
    run, data = render_run
    hidden = data["checkpoints"]["hidden"]
    for tile_id, rec in hidden["tiles"].items():
        for edge, probe in rec["edges"].items():
            assert probe["coverage"] == 0.0, (tile_id, edge, probe, hidden["snapshot"])
            # what stays on the outer edge is the capture bound alone (decision 49)
            assert list(probe["line_rgb"]) == list(data["edge_background"]), (tile_id, edge, probe, hidden["snapshot"])
