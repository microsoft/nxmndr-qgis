# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tile palette and TileStateBoard (standard library and contracts only; runs in the venv)."""

import pytest

from _qt_support import register_plugin_package

register_plugin_package()

from nxmndr_qgis.contracts import TILE_STATES, JobEvent, TileManifest, TilingSpec  # noqa: E402
from nxmndr_qgis.widgets.tile_state import TILE_OUTLINE_ALPHA, TILE_PALETTE, TileStateBoard  # noqa: E402


def manifest(job_id="job-a", width=192, height=128, window=64, gt=(0.0, 1.0, 0.0, 128.0, 0.0, -1.0), crs="EPSG:3857"):
    tiling = TilingSpec(window, window, window, window, window, window)
    return TileManifest.build(job_id=job_id, session_id=f"s-{job_id}", crs=crs, geotransform=gt, width=width, height=height, tiling=tiling)


def ev(seq, tile_id=None, state=None, job="job-a", kind=None, **extra):
    if kind is None:
        kind = "tile_state"
    if kind == "tile_state":
        return JobEvent(job_id=job, seq=seq, kind=kind, tile_id=tile_id, tile_state=state, **extra)
    return JobEvent(job_id=job, seq=seq, kind=kind, **extra)


def test_palette_matches_the_tile_states():
    assert tuple(TILE_PALETTE) == TILE_STATES
    assert {s: p.color for s, p in TILE_PALETTE.items()} == {
        "pending": "#FFFFFF",
        "in_flight": "#FFD700",
        "ok": "#00C853",
        "error": "#DC143C",
        "cancelled": "#9E9E9E",
    }
    assert TILE_OUTLINE_ALPHA == 220
    assert [s for s, p in TILE_PALETTE.items() if p.dashed] == ["cancelled"]
    assert TILE_PALETTE["in_flight"].rgba == (255, 215, 0, 220)
    labels = [p.label for p in TILE_PALETTE.values()]
    assert len(set(labels)) == 5 and all(labels)


def test_board_from_manifest_starts_pending_with_manifest_geometry():
    m = manifest()
    board = TileStateBoard.from_manifest(m)
    assert board.job_id == "job-a" and board.crs == "EPSG:3857" and board.manifest is m
    assert board.tile_ids == ("r0_c0", "r0_c1", "r0_c2", "r1_c0", "r1_c1", "r1_c2")
    assert board.geometry("r1_c2") == m.tile("r1_c2").geometry
    assert set(board.states().values()) == {"pending"}
    assert board.counts() == {"pending": 6, "in_flight": 0, "ok": 0, "error": 0, "cancelled": 0}


def test_accepted_transitions_are_recorded_with_reasons():
    board = TileStateBoard.from_manifest(manifest())
    assert board.apply(ev(1, "r0_c0", "in_flight"))
    assert board.apply(ev(2, "r0_c0", "ok"))
    assert board.apply(ev(3, "r0_c1", "in_flight"))
    assert board.apply(ev(4, "r0_c1", "error", message="inference failed", error_code="inference_failed"))
    assert board.apply(ev(5, "r0_c2", "cancelled", message="cancelled by user"))
    assert board.counts() == {"pending": 3, "in_flight": 0, "ok": 1, "error": 1, "cancelled": 1}
    assert board.reason("r0_c1") == "inference failed" and board.reason("r0_c2") == "cancelled by user"
    assert [(c.tile_id, c.previous, c.state) for c in board.transitions] == [
        ("r0_c0", "pending", "in_flight"),
        ("r0_c0", "in_flight", "ok"),
        ("r0_c1", "pending", "in_flight"),
        ("r0_c1", "in_flight", "error"),
        ("r0_c2", "pending", "cancelled"),
    ]


@pytest.mark.parametrize(
    "event",
    [
        ev(2, "r0_c0", "in_flight"),  # duplicate of the current state
        ev(1, "r0_c1", "in_flight"),  # seq not greater than the last accepted
        ev(9, "r0_c1", "in_flight", job="job-b"),  # another job
        ev(9, "r0_c9", "in_flight"),  # not a tile of this manifest
        ev(9, "r0_c0", "pending"),  # illegal: in_flight -> pending
    ],
    ids=["duplicate", "stale-seq", "other-job", "unknown-tile", "illegal-transition"],
)
def test_rejected_events_change_nothing(event):
    board = TileStateBoard.from_manifest(manifest())
    assert board.apply(ev(2, "r0_c0", "in_flight"))
    before = (board.states(), len(board.transitions))
    assert not board.apply(event)
    assert (board.states(), len(board.transitions)) == before
    assert board.dropped == 1


def test_unknown_tile_does_not_consume_the_sequence():
    board = TileStateBoard.from_manifest(manifest())
    assert not board.apply(ev(5, "r9_c9", "in_flight"))
    assert board.apply(ev(5, "r0_c0", "in_flight"))


def test_nothing_after_the_terminal_event():
    board = TileStateBoard.from_manifest(manifest())
    assert board.apply(ev(1, "r0_c0", "in_flight"))
    assert board.apply(ev(2, kind="cancelled", message="stop"))
    assert board.terminal == "cancelled" and board.terminal_event.message == "stop"
    assert not board.apply(ev(3, "r0_c0", "ok"))
    assert board.state("r0_c0") == "in_flight"


def test_terminal_tile_states_never_change():
    board = TileStateBoard.from_manifest(manifest())
    board.apply(ev(1, "r0_c0", "in_flight"))
    board.apply(ev(2, "r0_c0", "error", message="x"))
    for seq, state in enumerate(("ok", "cancelled", "in_flight", "pending"), start=3):
        assert not board.apply(ev(seq, "r0_c0", state))
    assert board.state("r0_c0") == "error"


def test_board_rejects_duplicate_tile_ids():
    with pytest.raises(ValueError):
        TileStateBoard("j", [("a", ((0, 0), (1, 0), (1, 1), (0, 1))), ("a", ((0, 0), (1, 0), (1, 1), (0, 1)))], "")
