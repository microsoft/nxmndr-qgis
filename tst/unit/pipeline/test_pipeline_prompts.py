# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""SAM prompt mapping into each tile's chip pixels (inference/prompts.py)."""

import json
import unittest

import _pipeline_support as sup

from nxmndr_qgis.contracts import (
    PromptPoint,
    PromptSet,
    TileManifest,
    decode_sam_prompt_options,
    pixel_to_map,
)
from nxmndr_qgis.inference.prompts import SKIP_REASON, plan_tile_prompts, session_prompt_options


def manifest(width=64, height=64, chip=32, window=None, gt=sup.GT_NORTH_UP):
    return TileManifest.build(job_id="j", session_id="s", crs="EPSG:3857", geotransform=gt,
                              width=width, height=height, tiling=sup.tiling(chip, window))


def mapped(gt, col, row, label=1):
    x, y = pixel_to_map(gt, col, row)
    return PromptPoint(x, y, label)


class PromptMappingTest(unittest.TestCase):
    def test_points_land_in_the_tile_that_holds_them_with_labels_paired(self):
        m = manifest()
        prompts = PromptSet(points=(mapped(m.geotransform, 40.5, 10.5, 1), mapped(m.geotransform, 45.25, 12.75, 0)),
                            coordinate_space="map")
        plans = plan_tile_prompts(prompts, m)
        decoded = decode_sam_prompt_options(plans["r0_c1"].options)
        # tile r0_c1: chip origin (32, 0); window == chip, so no halo
        self.assertEqual(decoded.points, ((8.5, 10.5), (13.25, 12.75)))
        self.assertEqual(decoded.labels, (1, 0))
        self.assertTrue(plans["r0_c0"].skipped)
        self.assertEqual(plans["r0_c0"].skip_reason, SKIP_REASON)

    def test_chip_coordinates_include_the_halo_offset(self):
        # 224 chip / 32 window: chip origin = dest origin - 96 on each axis.
        m = manifest(width=128, height=128, chip=224, window=32)
        prompts = PromptSet(points=(PromptPoint(40.0, 40.0, 1),), coordinate_space="pixel", empty_tile_policy="unprompted")
        plans = plan_tile_prompts(prompts, m)
        tile = m.tile("r1_c1")  # dest (32, 32); chip origin (-64, -64)
        self.assertEqual(tile.chip_origin, (-64, -64))
        self.assertEqual(decode_sam_prompt_options(plans["r1_c1"].options).points, ((104.0, 104.0),))
        # every tile whose read window holds the point gets it; the chip sees the halo
        self.assertTrue(all(decode_sam_prompt_options(plans[t.tile_id].options).points for t in m.tiles))

    def test_points_in_padding_are_not_image_content(self):
        m = manifest(width=40, height=40, chip=32)  # r0_c1 reads cols 32..39, pads 40..63
        prompts = PromptSet(points=(PromptPoint(50.0, 5.0, 1),), coordinate_space="pixel")
        plans = plan_tile_prompts(prompts, m)
        self.assertTrue(all(p.skipped for p in plans.values()))

    def test_negative_points_alone_are_not_a_prompt(self):
        m = manifest()
        prompts = PromptSet(points=(PromptPoint(5.0, 5.0, 0), PromptPoint(40.0, 40.0, 1)), coordinate_space="pixel")
        plans = plan_tile_prompts(prompts, m)
        self.assertTrue(plans["r0_c0"].skipped)
        unprompted = plan_tile_prompts(PromptSet(points=prompts.points, coordinate_space="pixel",
                                                 empty_tile_policy="unprompted"), m)
        self.assertEqual(unprompted["r0_c0"].options, {})
        self.assertFalse(unprompted["r0_c0"].skipped)

    def test_box_crossing_tiles_is_clipped_to_each_read_window(self):
        m = manifest()
        prompts = PromptSet(box=(20.0, 10.0, 50.0, 40.0), coordinate_space="pixel")
        plans = plan_tile_prompts(prompts, m)
        boxes = {tid: decode_sam_prompt_options(p.options).box for tid, p in plans.items()}
        self.assertEqual(boxes["r0_c0"], (20.0, 10.0, 32.0, 32.0))
        self.assertEqual(boxes["r0_c1"], (0.0, 10.0, 18.0, 32.0))
        self.assertEqual(boxes["r1_c0"], (20.0, 0.0, 32.0, 8.0))
        self.assertEqual(boxes["r1_c1"], (0.0, 0.0, 18.0, 8.0))

    def test_box_edge_touching_a_tile_gives_no_box(self):
        m = manifest()
        plans = plan_tile_prompts(PromptSet(box=(0.0, 0.0, 32.0, 32.0), coordinate_space="pixel"), m)
        self.assertFalse(plans["r0_c0"].skipped)
        self.assertTrue(plans["r0_c1"].skipped and plans["r1_c0"].skipped)

    def test_rotated_grid_maps_points_and_the_box_through_the_full_affine(self):
        gt = (500.0, 1.5, 0.5, 900.0, 0.4, -1.2)  # rotated and skewed
        m = manifest(width=64, height=64, chip=32, gt=gt)
        point = mapped(gt, 37.25, 5.5)
        x0, y0 = pixel_to_map(gt, 34.0, 2.0)
        x1, y1 = pixel_to_map(gt, 44.0, 12.0)
        box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        plans = plan_tile_prompts(PromptSet(points=(point,), box=box, coordinate_space="map"), m)
        decoded = decode_sam_prompt_options(plans["r0_c1"].options)
        self.assertAlmostEqual(decoded.points[0][0], 5.25, places=9)
        self.assertAlmostEqual(decoded.points[0][1], 5.5, places=9)
        # the map-space box encloses the rotated pixel rectangle, so it covers at least 34..44 x 2..12
        bx0, by0, bx1, by1 = decoded.box
        self.assertLessEqual(bx0, 2.0 + 1e-9)
        self.assertLessEqual(by0, 2.0 + 1e-9)
        self.assertGreaterEqual(bx1, 12.0 - 1e-9)
        self.assertGreaterEqual(by1, 12.0 - 1e-9)

    def test_text_is_a_session_option_and_no_geometry_means_no_per_tile_options(self):
        m = manifest()
        prompts = PromptSet(text="field")
        self.assertEqual(session_prompt_options(prompts), {"sam_text_prompt": "field"})
        self.assertTrue(all(p.options == {} and not p.skipped for p in plan_tile_prompts(prompts, m).values()))
        self.assertTrue(all(p.options == {} for p in plan_tile_prompts(None, m).values()))

    def test_wire_encoding_is_the_flat_v1_form(self):
        m = manifest()
        plans = plan_tile_prompts(PromptSet(points=(PromptPoint(1.5, 2.5, 1),), coordinate_space="pixel"), m)
        opts = plans["r0_c0"].options
        self.assertEqual(json.loads(opts["sam_input_points"]), [[1.5, 2.5]])
        self.assertEqual(json.loads(opts["sam_input_labels"]), [1])
        self.assertNotIn("sam_input_bbox", opts)


if __name__ == "__main__":
    unittest.main()
