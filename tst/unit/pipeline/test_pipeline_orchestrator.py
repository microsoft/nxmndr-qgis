# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The shared tiled pipeline (inference/orchestrator.py) over a scripted transport.

Placement (plan item 11), incremental tile states (plan items 12 and 24), bounded
outstanding tiles (item 10), cancellation, failure policy and prompt routing, with
in-memory raster adapters and writers. The GDAL adapter and writers are covered
in test_pipeline_gdal.py; the real gRPC transport in tst/integration/pipeline.
"""

import json
import threading
import unittest

import _pipeline_support as sup

if sup.HAVE_NUMPY:
    import numpy as np

from nxmndr_qgis.contracts import JobEventGuard, PromptPoint, PromptSet
from nxmndr_qgis.inference.io import INSTANCE_COUNT_KEY, LABEL_VALUES_KEY, instance_hues
from nxmndr_qgis.inference.orchestrator import JobControl, TransportError, run_tiled_job
from nxmndr_qgis.widgets.tile_state import TILE_PALETTE, TileStateBoard, tile_style


def run(width, height, chip, window=None, *, array=None, valid=None, transport=None, prompts=None, dtype="float32",
        bands=(1,), max_inflight=None, control=None, model_class="", nodata=None, outputs=None, options=None,
        timeout_s=30.0):
    desc = sup.descriptor(width, height, bands=bands, dtype=dtype, nodata=nodata)
    req = sup.request(desc, sup.tiling(chip, window), prompts=prompts, model_class=model_class, options=options,
                      timeout_s=timeout_s)
    manifest = sup.build_manifest(req, session_id="sess-test")
    if array is None:
        array = sup.coordinate_code(height, width, dtype)
    adapter = sup.MemoryAdapter(desc, array, valid)
    transport = transport or sup.FakeTransport()
    log = sup.EventLog()
    mem = outputs or sup.MemoryOutputs()
    outcome = run_tiled_job(req, manifest, adapter=adapter, transport=transport, emit=log,
                            control=control or JobControl(), max_inflight=max_inflight,
                            outputs=mem.output_set(req, manifest))
    return outcome, log, mem, transport, manifest, adapter


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class PlacementTest(unittest.TestCase):
    def assert_identity(self, width, height, chip, window=None):
        outcome, log, mem, _, manifest, _ = run(width, height, chip, window)
        self.assertEqual(outcome.kind, "result", outcome.message)
        writer = mem.rasters[next(iter(mem.rasters))]
        expected = sup.coordinate_code(height, width)
        np.testing.assert_array_equal(writer.data[:, :, 0], expected)
        self.assertTrue(writer.valid.all())
        np.testing.assert_array_equal(writer.writes, np.ones((height, width), np.int32))  # a partition
        self.assertTrue(writer.finalized)

    def test_identity_predictor_places_every_pixel_on_its_own_input_pixel(self):
        self.assert_identity(64, 48, 16)            # window == chip
        self.assert_identity(70, 45, 16)            # partial border tiles
        self.assert_identity(100, 90, 224, 32)      # the plan's 224/32 halo case
        self.assert_identity(37, 29, 9, 4)          # odd halo split

    def test_padding_and_nodata_are_invalid_in_the_output(self):
        valid = np.ones((20, 30), bool)
        valid[3, 4] = False
        outcome, _, mem, _, _, _ = run(30, 20, 16, array=sup.coordinate_code(20, 30), valid=valid)
        writer = next(iter(mem.rasters.values()))
        np.testing.assert_array_equal(writer.valid, valid)
        self.assertEqual(outcome.kind, "result")


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class StateAndBoundsTest(unittest.TestCase):
    def test_every_tile_goes_pending_in_flight_ok_and_events_are_guard_clean(self):
        outcome, log, _, transport, manifest, _ = run(64, 64, 16)
        guard = JobEventGuard(manifest.job_id)
        self.assertTrue(all(guard.accept(e) for e in log.events))
        self.assertEqual(guard.tile_states(), {t.tile_id: "ok" for t in manifest.tiles})
        per_tile = {}
        for tile_id, state in log.tile_states():
            per_tile.setdefault(tile_id, []).append(state)
        self.assertEqual(set(map(tuple, per_tile.values())), {("in_flight", "ok")})
        self.assertEqual(log.events[0].kind, "started")
        self.assertEqual(log.terminal().kind, "result")
        self.assertEqual(transport.events[-1], "close")
        self.assertEqual(outcome.close_status, "closed")

    def test_an_ok_is_published_while_another_tile_is_still_pending(self):
        # plan item 24: states are incremental, not deferred to the end of the job
        outcome, log, _, _, manifest, _ = run(64, 64, 16, max_inflight=1)
        states = {t.tile_id: "pending" for t in manifest.tiles}
        seen = False
        for event in log.events:
            if event.kind != "tile_state":
                continue
            if event.tile_state == "ok" and any(s == "pending" for tid, s in states.items() if tid != event.tile_id):
                seen = True
                break
            states[event.tile_id] = event.tile_state
        self.assertTrue(seen)
        self.assertEqual(outcome.kind, "result")

    def test_outstanding_tiles_never_exceed_the_window_and_reads_are_lazy(self):
        held = threading.Event()
        reads_when_blocked = []
        adapter_box = {}

        def before_response(tile_id):
            if tile_id == "r0_c0" and not held.is_set():
                held.wait(0.3)  # the sender keeps going while this answer is delayed
                reads_when_blocked.append(adapter_box["a"].reads)

        transport = sup.FakeTransport(max_inflight=8, before_response=before_response)
        desc = sup.descriptor(160, 160)
        req = sup.request(desc, sup.tiling(16))
        manifest = sup.build_manifest(req, session_id="sess-test")
        adapter = sup.MemoryAdapter(desc, sup.coordinate_code(160, 160))
        adapter_box["a"] = adapter
        mem = sup.MemoryOutputs()
        outcome = run_tiled_job(req, manifest, adapter=adapter, transport=transport, emit=sup.EventLog(),
                                max_inflight=3, outputs=mem.output_set(req, manifest))
        self.assertEqual(outcome.kind, "result")
        self.assertEqual(outcome.limits.max_inflight, 3)
        self.assertLessEqual(transport.peak_outstanding, 3)
        # while the first answer was held, at most `window` chips had been read (not the 100 tiles)
        self.assertLessEqual(reads_when_blocked[0], 3)
        self.assertEqual(adapter.reads, 100)
        self.assertTrue(adapter.closed)

    def test_tile_scope_errors_are_masked_and_the_job_still_returns_a_result(self):
        def server(chip, tile_id, options):
            if tile_id == "r1_c1":
                return {"metadata": {"error": "model blew up", "error_code": "inference_failed",
                                     "error_scope": "tile"}}
            return sup.identity_server(chip, tile_id, options)

        outcome, log, mem, _, manifest, _ = run(32, 32, 16, transport=sup.FakeTransport(server))
        self.assertEqual(outcome.kind, "result")
        self.assertEqual(outcome.counts["error"], 1)
        err = [e for e in log.events if e.kind == "tile_state" and e.tile_state == "error"]
        self.assertEqual((err[0].tile_id, err[0].error_code, err[0].message), ("r1_c1", "inference_failed", "model blew up"))
        writer = next(iter(mem.rasters.values()))
        self.assertFalse(writer.valid[16:, 16:].any())   # the failed tile stays invalid
        self.assertTrue(writer.valid[:16, :].all())
        self.assertIn("1 failed", log.terminal().message)

    def test_decode_failure_is_that_tiles_error(self):
        def server(chip, tile_id, options):
            if tile_id == "r0_c1":
                bad = np.zeros((3, 3), np.float32)
                return {"output": bad.tobytes(), "shape": bad.shape, "dtype": "float32",
                        "metadata": {"payload_format": "raw", "result_type": "raw"}}
            return sup.identity_server(chip, tile_id, options)

        outcome, log, _, _, _, _ = run(32, 16, 16, transport=sup.FakeTransport(server))
        codes = {e.tile_id: e.error_code for e in log.events if e.kind == "tile_state" and e.tile_state == "error"}
        self.assertEqual(codes, {"r0_c1": "decode_failed"})
        self.assertEqual(outcome.kind, "result")

    def test_all_tiles_failing_is_a_job_error_with_no_outputs(self):
        def server(chip, tile_id, options):
            return {"metadata": {"error": "nope", "error_code": "inference_failed", "error_scope": "tile"}}

        outcome, log, mem, _, _, _ = run(32, 32, 16, transport=sup.FakeTransport(server))
        self.assertEqual((outcome.kind, log.terminal().error_code), ("error", "no_result"))
        self.assertEqual(outcome.outputs, ())

    def test_a_job_without_a_result_names_the_first_tile_error_and_the_count(self):
        reason = ("ultralytics_yolo models return instance masks only; embeddings and confidence "
                  "are not available")

        def server(chip, tile_id, options):
            if tile_id == "r0_c0":
                return {"metadata": {"error": reason, "error_code": "malformed_options", "error_scope": "tile"}}
            bad = np.zeros((3, 3), np.float32)
            return {"output": bad.tobytes(), "shape": bad.shape, "dtype": "float32",
                    "metadata": {"payload_format": "raw", "result_type": "raw"}}

        outcome, log, _, _, _, _ = run(32, 32, 16, transport=sup.FakeTransport(server))
        self.assertEqual((outcome.kind, log.terminal().error_code), ("error", "no_result"))
        self.assertEqual(log.terminal().message,
                         f"no tile produced a result (4 of 4 tiles failed); first tile error: {reason}")
        self.assertEqual(outcome.message, log.terminal().message)


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class TransactionalWriteTest(unittest.TestCase):
    """A tile is ok only when every output took it (rebuild-wave5 review W1; CONTRACTS.md decision 40).

    Two 2x2 tiles (r0_c0 cols 0-1, r0_c1 cols 2-3) whose responses carry a mask and its
    confidence; one writer fails after the tile reached the writers before it. The injected
    write lands and then raises, so the failing writer's own window must be invalidated too.
    Tile states go through the overlay's consumer (TileStateBoard) and its palette.
    """

    def run_two_tiles(self, *, embeddings=False, **faults):
        mem = sup.MemoryOutputs(**faults)
        outcome, log, _, _, manifest, _ = run(4, 2, 2, transport=sup.FakeTransport(sup.bundle_server(embeddings=embeddings)),
                                              outputs=mem)
        board = TileStateBoard.from_manifest(manifest)
        for event in log.events:
            self.assertTrue(board.apply(event), event)
        return outcome, log, mem, board

    def errors(self, log):
        return {e.tile_id: (e.error_code, e.message) for e in log.events if e.kind == "tile_state" and e.tile_state == "error"}

    def assert_tile_invalid(self, writer, failed, kept):
        self.assertTrue(writer.finalized and not writer.aborted)
        self.assertFalse(writer.valid[:, failed].any())    # the failed tile: no valid pixel
        self.assertFalse(writer.data[:, failed].any())     # and back to never written (0)
        self.assertTrue(writer.valid[:, kept].all())       # the tile that succeeded

    def test_second_writer_failing_on_the_first_tile_invalidates_it_in_every_output(self):
        # The review's reproduction: the confidence writer fails on the first tile after the
        # prediction writer took it. Before the fix the prediction kept that tile valid.
        outcome, log, mem, board = self.run_two_tiles(fail_write={"confidence": ["r0_c0"]})
        self.assertEqual(outcome.kind, "result")
        self.assertEqual(outcome.message, "1 of 2 tiles succeeded; 1 failed; 0 skipped")
        self.assertEqual((log.terminal().kind, log.terminal().message), ("result", outcome.message))
        pred, conf = mem.raster_named("prediction"), mem.raster_named("confidence")
        self.assert_tile_invalid(pred, slice(0, 2), slice(2, 4))
        self.assert_tile_invalid(conf, slice(0, 2), slice(2, 4))
        np.testing.assert_array_equal(pred.data[:, 2:, 0], 2)
        np.testing.assert_allclose(conf.data[:, 2:, 0], 0.75)
        self.assertEqual(pred.metadata[LABEL_VALUES_KEY], "2")   # the failed tile's class is not listed
        errors = self.errors(log)
        self.assertEqual(list(errors), ["r0_c0"])
        self.assertEqual(errors["r0_c0"][0], "write_failed")
        self.assertIn("injected confidence write failure on tile r0_c0", errors["r0_c0"][1])
        self.assertEqual(board.states(), {"r0_c0": "error", "r0_c1": "ok"})
        self.assertEqual(board.terminal, "result")
        self.assertEqual(tile_style(board.state("r0_c0")).color, TILE_PALETTE["error"].color)
        self.assertEqual(TILE_PALETTE["error"].color, "#DC143C")   # red, not green
        self.assertEqual(tile_style(board.state("r0_c1")).color, "#00C853")

    def test_second_writer_failing_on_the_last_tile(self):
        outcome, log, mem, board = self.run_two_tiles(fail_write={"confidence": ["r0_c1"]})
        self.assertEqual((outcome.kind, outcome.message), ("result", "1 of 2 tiles succeeded; 1 failed; 0 skipped"))
        self.assert_tile_invalid(mem.raster_named("prediction"), slice(2, 4), slice(0, 2))
        self.assert_tile_invalid(mem.raster_named("confidence"), slice(2, 4), slice(0, 2))
        self.assertEqual(mem.raster_named("prediction").metadata[LABEL_VALUES_KEY], "1")
        self.assertEqual({t: c for t, (c, _) in self.errors(log).items()}, {"r0_c1": "write_failed"})
        self.assertEqual(board.states(), {"r0_c0": "ok", "r0_c1": "error"})
        self.assertEqual(tile_style(board.state("r0_c1")).color, TILE_PALETTE["error"].color)

    def test_embeddings_writer_failing_invalidates_the_tile_in_both_rasters(self):
        outcome, log, mem, board = self.run_two_tiles(embeddings=True, fail_write={"embeddings": ["r0_c0"]})
        self.assertEqual((outcome.kind, outcome.message), ("result", "1 of 2 tiles succeeded; 1 failed; 0 skipped"))
        self.assertEqual([o.role for o in outcome.outputs], ["prediction", "confidence", "embedding"])
        self.assert_tile_invalid(mem.raster_named("prediction"), slice(0, 2), slice(2, 4))
        self.assert_tile_invalid(mem.raster_named("confidence"), slice(0, 2), slice(2, 4))
        self.assertEqual(sorted(next(iter(mem.embeddings.values())).tiles), ["r0_c1"])
        self.assertEqual(board.states(), {"r0_c0": "error", "r0_c1": "ok"})

    def test_a_failed_invalidation_fails_the_job_and_deletes_every_output(self):
        outcome, log, mem, board = self.run_two_tiles(fail_write={"confidence": ["r0_c0"]},
                                                      fail_invalidate=("prediction",))
        terminal = log.terminal()
        self.assertEqual((outcome.kind, terminal.kind, terminal.error_code), ("error", "error", "write_failed"))
        self.assertIn("could not be invalidated", terminal.message)
        self.assertIn("injected prediction invalidation failure on tile r0_c0", terminal.message)
        self.assertEqual(outcome.outputs, ())
        self.assertTrue(mem.rasters and all(w.aborted and not w.finalized for w in mem.rasters.values()))
        self.assertEqual({t: c for t, (c, _) in self.errors(log).items()}, {"r0_c0": "write_failed", "r0_c1": "write_failed"})
        self.assertEqual(board.states(), {"r0_c0": "error", "r0_c1": "error"})
        self.assertEqual(board.terminal, "error")


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class OutputProgressTest(unittest.TestCase):
    """After each written tile, one output_progress event per raster output (CONTRACTS.md 2.7, decision 51)."""

    def progress_after_each_ok(self, log, manifest):
        """``[(tile_id, [(role, info), ...])]`` in event order; fails on an output_progress not after an ok."""

        guard = JobEventGuard(manifest.job_id)
        out, current = [], None
        for event in log.events:
            self.assertTrue(guard.accept(event), event)
            if event.kind == "tile_state":
                current = event.tile_id if event.tile_state == "ok" else None
                if current:
                    out.append((current, []))
            elif event.kind == "output_progress":
                self.assertIsNotNone(current, "output_progress after a tile that was not written")
                (output,) = event.outputs
                out[-1][1].append((output.role, output.path, json.loads(event.message)))
        return out

    def test_labels_and_confidence_follow_every_written_tile(self):
        outcome, log, _, _, manifest, _ = run(8, 2, 2, transport=sup.FakeTransport(sup.bundle_server()), max_inflight=1)
        self.assertEqual(outcome.kind, "result")
        paths = {ref.role: ref.path for ref in outcome.outputs}
        seen = self.progress_after_each_ok(log, manifest)
        self.assertEqual([tile for tile, _ in seen], ["r0_c0", "r0_c1", "r0_c2", "r0_c3"])
        for n, (tile, events) in enumerate(seen, start=1):
            self.assertEqual(events, [
                ("prediction", paths["prediction"], {"kind": "labels", "tiles_written": n, "label_values": list(range(1, n + 1))}),
                ("confidence", paths["confidence"], {"kind": "confidence", "tiles_written": n}),
            ], tile)
        self.assertEqual(log.events[-1].kind, "result")

    def test_instance_count_grows_with_each_written_tile(self):
        def server(chip, tile_id, options):
            stack = np.zeros((2, 16, 16), np.uint16)
            stack[0, 1:4, 1:4] = 1
            stack[1, 10:12, 10:12] = 1
            return {"output": stack.tobytes(), "shape": stack.shape, "dtype": "uint16",
                    "metadata": {"payload_format": "raw", "result_type": "segmentation_mask", "sam_prompt": "none"}}

        outcome, log, _, _, manifest, _ = run(32, 32, 16, transport=sup.FakeTransport(server), max_inflight=1)
        seen = self.progress_after_each_ok(log, manifest)
        self.assertEqual([[(role, info) for role, _, info in events] for _, events in seen],
                         [[("instances", {"kind": "instances", "tiles_written": n, "instance_count": 2 * n})]
                          for n in range(1, 5)])
        self.assertEqual({path for _, events in seen for _, path, _ in events}, {outcome.outputs[0].path})

    def test_a_tile_that_wrote_nothing_has_no_output_progress(self):
        bundle = sup.bundle_server()

        def server(chip, tile_id, options):
            if tile_id == "r0_c1":
                return {"metadata": {"error": "model blew up", "error_code": "inference_failed", "error_scope": "tile"}}
            return bundle(chip, tile_id, options)

        # r0_c1: the server fails it; r0_c2: the confidence writer fails after the prediction took it
        mem = sup.MemoryOutputs(fail_write={"confidence": ["r0_c2"]})
        outcome, log, _, _, manifest, _ = run(8, 2, 2, transport=sup.FakeTransport(server), max_inflight=1, outputs=mem)
        self.assertEqual(outcome.message, "2 of 4 tiles succeeded; 2 failed; 0 skipped")
        seen = self.progress_after_each_ok(log, manifest)
        self.assertEqual([(tile, [info for _, _, info in events]) for tile, events in seen], [
            ("r0_c0", [{"kind": "labels", "tiles_written": 1, "label_values": [1]},
                       {"kind": "confidence", "tiles_written": 1}]),
            ("r0_c3", [{"kind": "labels", "tiles_written": 2, "label_values": [1, 4]},
                       {"kind": "confidence", "tiles_written": 2}]),
        ])

    def test_values_and_detections(self):
        # A float value map (the identity model) is kind "values"; a detection job's GeoPackage has none.
        outcome, log, _, _, manifest, _ = run(32, 16, 16)
        self.assertEqual([[info["kind"] for _, _, info in events] for _, events in self.progress_after_each_ok(log, manifest)],
                         [["values"], ["values"]])

        def boxes(chip, tile_id, options):
            det = np.array([[0, 1, 2, 2, 5, 5]], np.float32)
            return {"output": det.tobytes(), "shape": det.shape, "dtype": "float32",
                    "metadata": {"payload_format": "raw", "result_type": "bounding_boxes"}}

        outcome, log, _, _, _, _ = run(32, 16, 16, transport=sup.FakeTransport(boxes))
        self.assertEqual([ref.role for ref in outcome.outputs], ["vector"])
        self.assertEqual([e for e in log.events if e.kind == "output_progress"], [])


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class FailureAndCancelTest(unittest.TestCase):
    def test_stream_scope_error_fails_unresolved_tiles_and_deletes_outputs(self):
        outcome, log, mem, _, manifest, _ = run(64, 64, 16, transport=sup.FakeTransport(stream_error_after=3),
                                                max_inflight=1)
        self.assertEqual(outcome.kind, "error")
        states = JobEventGuard(manifest.job_id)
        for e in log.events:
            states.accept(e)
        self.assertEqual(list(states.tile_states().values()).count("ok"), 3)
        self.assertEqual(list(states.tile_states().values()).count("error"), 13)
        self.assertTrue(all(w.aborted for w in mem.rasters.values()))
        self.assertEqual(log.terminal().kind, "error")

    def test_transport_failure_while_streaming(self):
        class Broken(sup.FakeTransport):
            def stream(self, requests, **kw):
                yield from super().stream(requests, **kw)
                raise TransportError("StreamPredict failed: worker exited", code="transport_failed")

        outcome, log, mem, _, _, _ = run(32, 32, 16, transport=Broken())
        self.assertEqual((outcome.kind, log.terminal().error_code), ("error", "transport_failed"))

    def test_open_failure_is_one_terminal_error(self):
        outcome, log, _, transport, _, _ = run(
            32, 32, 16, transport=sup.FakeTransport(open_error=TransportError("no server", code="transport_failed")))
        self.assertEqual(outcome.kind, "error")
        self.assertEqual([e.tile_state for e in log.events if e.kind == "tile_state"], ["error"] * 4)
        self.assertNotIn("close", transport.events)

    def test_cancel_mid_stream_cancels_the_session_and_leaves_no_outputs(self):
        control = JobControl()
        answered = []

        def before_response(tile_id):
            answered.append(tile_id)
            if len(answered) == 3:
                control.cancel("user pressed cancel")

        transport = sup.FakeTransport(before_response=before_response, max_inflight=2)
        outcome, log, mem, transport, manifest, _ = run(64, 64, 16, transport=transport, control=control)
        self.assertEqual(outcome.kind, "cancelled")
        terminal = log.terminal()
        self.assertEqual((terminal.kind, terminal.message), ("cancelled", "user pressed cancel"))
        self.assertIn("cancel", transport.events)
        self.assertEqual(transport.events[-1], "close")
        guard = JobEventGuard(manifest.job_id)
        for e in log.events:
            guard.accept(e)
        states = list(guard.tile_states().values())
        self.assertEqual(states.count("ok"), 2)
        self.assertEqual(states.count("cancelled"), 14)
        self.assertTrue(all(w.aborted and not w.finalized for w in mem.rasters.values()))
        self.assertEqual(outcome.outputs, ())

    def test_cancel_before_start_opens_nothing(self):
        control = JobControl()
        control.cancel()
        outcome, log, _, transport, _, _ = run(32, 32, 16, control=control)
        self.assertEqual(outcome.kind, "cancelled")
        self.assertEqual(transport.events, [])

    def test_no_response_within_the_timeout_is_a_stream_failure(self):
        def before_response(tile_id):
            threading.Event().wait(0.5)

        outcome, log, _, _, _, _ = run(32, 16, 16, transport=sup.FakeTransport(before_response=before_response),
                                       timeout_s=0.1)
        self.assertEqual((outcome.kind, log.terminal().error_code), ("error", "timeout"))

    def test_responses_for_another_session_or_unknown_tiles_are_ignored(self):
        def server(chip, tile_id, options):
            resp = sup.identity_server(chip, tile_id, options)
            if tile_id == "r0_c0":
                resp["metadata"]["session_id"] = "stale-session"
            return resp

        outcome, log, _, _, _, _ = run(32, 16, 16, transport=sup.FakeTransport(server))
        states = {e.tile_id: e.tile_state for e in log.events if e.kind == "tile_state"}
        self.assertEqual(states["r0_c0"], "error")   # never answered for this session
        self.assertEqual(states["r0_c1"], "ok")
        err = [e for e in log.events if e.kind == "tile_state" and e.tile_id == "r0_c0" and e.tile_state == "error"]
        self.assertEqual(err[0].error_code, "no_response")

    def test_chip_larger_than_the_servers_tile_limit_is_refused_before_streaming(self):
        outcome, log, _, transport, _, _ = run(32, 32, 16, transport=sup.FakeTransport(max_tile_bytes=100))
        self.assertEqual((outcome.kind, log.terminal().error_code), ("error", "invalid_job"))
        self.assertNotIn("stream", transport.events)
        self.assertIn("close", transport.events)


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class ResultFamiliesTest(unittest.TestCase):
    def test_instances_get_unique_ids_across_tiles(self):
        def server(chip, tile_id, options):
            stack = np.zeros((2, 16, 16), np.uint16)
            stack[0, 1:4, 1:4] = 1
            stack[1, 10:12, 10:12] = 1
            return {"output": stack.tobytes(), "shape": stack.shape, "dtype": "uint16",
                    "metadata": {"payload_format": "raw", "result_type": "segmentation_mask", "sam_prompt": "none"}}

        outcome, _, mem, _, _, _ = run(32, 32, 16, transport=sup.FakeTransport(server), max_inflight=1)
        writer = next(iter(mem.rasters.values()))
        ids = sorted(set(np.unique(writer.data)) - {0})
        self.assertEqual(ids, list(range(1, 9)))           # 4 tiles x 2 instances, all distinct
        self.assertEqual(writer.data.dtype, np.uint32)
        self.assertEqual(outcome.outputs[0].role, "instances")
        # The instance palette's input (decision 49): the map records how many IDs the job assigned.
        self.assertEqual(writer.metadata[INSTANCE_COUNT_KEY], "8")

    def test_instance_hues_are_seeded_by_the_job_and_stable_per_id(self):
        hues = instance_hues("job-a", 8)
        self.assertEqual(len(hues), 8)
        self.assertTrue(all(isinstance(h, int) and 0 <= h < 360 for h in hues))
        self.assertEqual(instance_hues("job-a", 8), hues)       # the same job, the same colours
        self.assertEqual(instance_hues("job-a", 3), hues[:3])   # an ID's colour does not depend on the count
        self.assertNotEqual(instance_hues("job-b", 8), hues)    # another job, other colours
        self.assertEqual(instance_hues("job-a", 0), [])

    def test_classification_fills_each_window(self):
        def server(chip, tile_id, options):
            scores = np.zeros((1, 5), np.float32)
            scores[0, int(tile_id[1]) + 2 * int(tile_id[-1])] = 1.0
            return {"output": scores.tobytes(), "shape": scores.shape, "dtype": "float32",
                    "metadata": {"payload_format": "raw", "result_type": "raw"}}

        outcome, _, mem, _, _, _ = run(32, 32, 32, 16, transport=sup.FakeTransport(server))
        data = next(iter(mem.rasters.values())).data[:, :, 0]
        self.assertEqual(int(data[0, 0]), 0)
        self.assertEqual(int(data[0, 20]), 2)
        self.assertEqual(int(data[20, 0]), 1)
        self.assertEqual(int(data[20, 20]), 3)

    def test_confidence_embeddings_and_boxes_become_separate_outputs(self):
        def server(chip, tile_id, options):
            mask = np.ones((16, 16), np.uint16)
            conf = np.full((16, 16), 0.5, np.float32)
            emb = np.ones((1, 4), np.float32)
            payload = np.frombuffer(sup.pack_npz(mask=mask, confidence=conf, embeddings=emb), np.uint8)
            return {"output": payload.tobytes(), "shape": payload.shape, "dtype": "uint8",
                    "metadata": {"payload_format": "npz", "result_type": "segmentation_mask",
                                 "bundle_keys": "confidence,embeddings,mask"}}

        outcome, _, mem, _, _, _ = run(32, 16, 16, transport=sup.FakeTransport(server))
        roles = [o.role for o in outcome.outputs]
        self.assertEqual(roles, ["prediction", "confidence", "embedding"])
        conf_writer = [w for name, w in mem.rasters.items() if name.endswith("_confidence.tif")][0]
        self.assertTrue(np.allclose(conf_writer.data, 0.5))
        self.assertEqual(sorted(next(iter(mem.embeddings.values())).tiles), ["r0_c0", "r0_c1"])
        self.assertEqual(set(outcome.outputs[0].metadata), {
            "job_id", "provider_id", "model_locator", "model_format", "task", "input_mode", "created_utc"})

    def test_boxes_are_written_once_by_the_tile_that_owns_their_centre(self):
        # One object at input pixels cols 6..9, rows 2..3. With chip 16 / window 8 the
        # halo is 4, so chips r0_c0 (origin col -4) and r0_c1 (origin col 4) both see
        # it; its centre (col 8) lies in r0_c1's window only.
        def server(chip, tile_id, options):
            origin = 8 * int(tile_id.split("_c")[1]) - 4
            x0, x1 = 6 - origin, 9 - origin
            rows = (2 + 4, 3 + 4)
            boxes = np.zeros((0, 6), np.float32)
            if x0 >= 0 and x1 < 16:
                boxes = np.array([[0, 7, x0, rows[0], x1, rows[1]]], np.float32)
            return {"output": boxes.tobytes(), "shape": boxes.shape, "dtype": "float32",
                    "metadata": {"payload_format": "raw", "result_type": "bounding_boxes"}}

        outcome, _, mem, _, _, _ = run(24, 8, 16, 8, transport=sup.FakeTransport(server))
        features = next(iter(mem.vectors.values())).features
        self.assertEqual([f[0] for f in features], ["r0_c1"])
        tile_id, ring, class_id, batch = features[0]
        # pixel edges cols 6..10, rows 2..4 through GT_NORTH_UP (x0 1000, y0 5000, 2 m pixels)
        self.assertEqual(ring[0], (1012.0, 4996.0))
        self.assertEqual(ring[2], (1020.0, 4992.0))
        self.assertEqual((class_id, batch), (7, 0))
        self.assertEqual(outcome.outputs[-1].role, "vector")


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class PromptRoutingTest(unittest.TestCase):
    def test_tiles_without_a_prompt_are_skipped_and_prompted_tiles_get_chip_coordinates(self):
        prompts = PromptSet(text="tree", points=(PromptPoint(20.0, 5.0, 1),), coordinate_space="pixel")
        array = np.zeros((32, 32, 3), np.uint8)
        outcome, log, _, transport, _, _ = run(32, 32, 16, array=array, prompts=prompts, dtype="uint8",
                                               bands=(1, 2, 3))
        self.assertEqual(transport.sent, ["r0_c1"])
        self.assertEqual(transport.options_seen["r0_c1"]["sam_input_points"], "[[4.0,5.0]]")
        skipped = [e for e in log.events if e.kind == "tile_state" and e.tile_state == "cancelled"]
        self.assertEqual(sorted(e.tile_id for e in skipped), ["r0_c0", "r1_c0", "r1_c1"])
        self.assertTrue(all("no geometric prompt" in e.message for e in skipped))
        manifest, req, _ = transport.opened
        self.assertEqual(req.prompts.text, "tree")
        self.assertEqual(outcome.kind, "result")

    def test_prompts_need_8_bit_rgb_chips(self):
        prompts = PromptSet(text="tree")
        outcome, log, _, transport, _, _ = run(32, 32, 16, prompts=prompts)
        self.assertEqual((outcome.kind, log.terminal().error_code), ("error", "invalid_job"))
        self.assertEqual(transport.events, [])


if __name__ == "__main__":
    unittest.main()
