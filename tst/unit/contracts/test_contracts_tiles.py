# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tile plan invariants, including the center-crop placement (CONTRACTS.md 2.2, rule 5)."""

import ast
import math
import os
import unittest

from _contracts_support import SRC

from contracts import (
    ContractError,
    TILE_STATES,
    TILE_TRANSITIONS,
    TileManifest,
    TilingSpec,
    map_to_pixel,
    pixel_to_map,
    plan_tiles,
    tile_id_for,
    tile_transition_allowed,
)

PAD = -1


def _place_identity(width, height, tiling):
    """Read chips with padding, run an identity predictor, write crops. Returns the output."""

    raster = [[r * 1000 + c for c in range(width)] for r in range(height)]
    out = [[None] * width for _ in range(height)]
    writes = [[0] * width for _ in range(height)]
    for tile in plan_tiles(width, height, tiling, (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)):
        chip = [[PAD] * tiling.chip_width for _ in range(tiling.chip_height)]
        rw, (oc, orow) = tile.read_window, tile.read_offset
        for r in range(rw.height):
            for c in range(rw.width):
                chip[orow + r][oc + c] = raster[rw.row_off + r][rw.col_off + c]
        prediction = chip  # identity model: output grid == chip grid
        cc, cr = tile.crop_offset
        dw = tile.dest_window
        for r in range(dw.height):
            for c in range(dw.width):
                out[dw.row_off + r][dw.col_off + c] = prediction[cr + r][cc + c]
                writes[dw.row_off + r][dw.col_off + c] += 1
    return raster, out, writes


class TilePlanTest(unittest.TestCase):
    def test_identity_predictor_lands_on_source_pixels(self):
        cases = [
            (70, 50, TilingSpec(32, 32, 24, 24, 24, 24)),
            (300, 260, TilingSpec(224, 224, 32, 32, 32, 32)),  # a 224 chip, a 32 window
            (33, 17, TilingSpec(9, 8, 4, 3, 4, 3)),  # odd halos
            (10, 10, TilingSpec(16, 16, 16, 16, 16, 16)),  # chip larger than raster
        ]
        for width, height, tiling in cases:
            with self.subTest(width=width, height=height, tiling=tiling):
                raster, out, writes = _place_identity(width, height, tiling)
                self.assertEqual(out, raster)
                self.assertTrue(all(count == 1 for row in writes for count in row))

    def test_crop_offset_equals_left_top_halo(self):
        tiling = TilingSpec(224, 224, 32, 32, 32, 32)
        self.assertEqual((tiling.halo_left, tiling.halo_top, tiling.halo_right, tiling.halo_bottom), (96, 96, 96, 96))
        for tile in plan_tiles(300, 260, tiling, (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)):
            self.assertEqual(tile.crop_offset, (96, 96))
        odd = TilingSpec(9, 8, 4, 3, 4, 3)
        self.assertEqual((odd.halo_left, odd.halo_right, odd.halo_top, odd.halo_bottom), (2, 3, 2, 3))

    def test_ids_are_row_major_and_unique(self):
        tiles = plan_tiles(70, 50, TilingSpec(32, 32, 24, 24, 24, 24), (0.0, 1.0, 0.0, 0.0, 0.0, -1.0))
        self.assertEqual([t.tile_id for t in tiles][:4], ["r0_c0", "r0_c1", "r0_c2", "r1_c0"])
        self.assertEqual([t.index for t in tiles], list(range(len(tiles))))
        self.assertEqual(len({t.tile_id for t in tiles}), len(tiles))
        self.assertEqual(tile_id_for(12, 3), "r12_c3")

    def test_stride_must_equal_window(self):
        with self.assertRaises(ContractError):
            TilingSpec(512, 512, 32, 32, 512, 512)
        with self.assertRaises(ContractError):
            TilingSpec(16, 16, 32, 32, 32, 32)

    def test_rotated_geometry_matches_inverse_transform(self):
        ang = math.radians(30.0)
        gt = (1000.0, 2 * math.cos(ang), -2 * math.sin(ang), 2000.0, -2 * math.sin(ang), -2 * math.cos(ang))
        manifest = TileManifest.build(job_id="j", session_id="s", crs="EPSG:32633", geotransform=gt,
                                      width=40, height=30, tiling=TilingSpec(16, 16, 16, 16, 16, 16))
        for tile in manifest.tiles:
            dw = tile.dest_window
            corners = [(dw.col_off, dw.row_off), (dw.col_off + dw.width, dw.row_off),
                       (dw.col_off + dw.width, dw.row_off + dw.height), (dw.col_off, dw.row_off + dw.height)]
            for (col, row), (x, y) in zip(corners, tile.geometry):
                back = map_to_pixel(gt, x, y)
                self.assertAlmostEqual(back[0], col, places=9)
                self.assertAlmostEqual(back[1], row, places=9)
                self.assertEqual(pixel_to_map(gt, col, row), (x, y))

    def test_manifest_rejects_foreign_plan(self):
        manifest = TileManifest.build(job_id="j", session_id="s", crs="", geotransform=(0, 1, 0, 0, 0, -1),
                                      width=70, height=50, tiling=TilingSpec(32, 32, 24, 24, 24, 24))
        with self.assertRaises(ContractError):
            TileManifest(manifest.job_id, manifest.session_id, manifest.crs, manifest.geotransform,
                         manifest.width, manifest.height, manifest.tiling, manifest.tiles[1:])
        self.assertEqual(manifest.tile("r1_c2").index, 5)


class TileTransitionTest(unittest.TestCase):
    def test_table_matches_core_status_baseline(self):
        # The contract's table is a verbatim copy of core/status.py TileStatusGuard._allowed.
        # If core/status.py changes that table, the contract must change with it.
        path = os.path.join(SRC, "core", "status.py")
        with open(path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        allowed = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "_allowed" for t in node.targets):
                allowed = ast.literal_eval(node.value)
        self.assertIsNotNone(allowed)
        self.assertEqual({k: frozenset(v) for k, v in allowed.items()}, dict(TILE_TRANSITIONS))

    def test_states_match_nxmndr_session_protocol(self):
        # contracts cannot import nxmndr (absent from pristine QGIS); check conformance where it exists.
        try:
            import dataclasses
            import typing

            from nxmndr import session_protocol as sp
        except ImportError:
            self.skipTest("nxmndr.session_protocol not importable in this interpreter")
        self.assertEqual(typing.get_args(sp.TileStatus), TILE_STATES)
        self.assertIn("tile_id", [f.name for f in dataclasses.fields(sp.TileEnvelope)])
        self.assertEqual([f.name for f in dataclasses.fields(sp.TileProgress)][:3], ["tile_id", "status", "error"])

    def test_terminal_states_are_sticky(self):
        for terminal in ("ok", "error", "cancelled"):
            for new in ("pending", "in_flight", "ok", "error", "cancelled"):
                self.assertEqual(tile_transition_allowed(terminal, new), new == terminal)
        self.assertTrue(tile_transition_allowed(None, "in_flight"))
        self.assertFalse(tile_transition_allowed("in_flight", "pending"))


if __name__ == "__main__":
    unittest.main()
