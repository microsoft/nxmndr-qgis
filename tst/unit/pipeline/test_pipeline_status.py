# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tile-state producer (core/status.py): identity, transitions, ordering, reconciliation."""

import threading
import unittest

import _pipeline_support  # noqa: F401  (registers nxmndr_qgis)

from nxmndr_qgis.contracts import JobEventGuard, TILE_TRANSITIONS
from nxmndr_qgis.core.status import TileStateTracker


def tracker(tile_ids=("r0_c0", "r0_c1", "r1_c0"), job="job-1", session="sess-1"):
    events = []
    return TileStateTracker(job_id=job, session_id=session, tile_ids=list(tile_ids), emit=events.append), events


class TrackerTest(unittest.TestCase):
    def test_table_is_the_frozen_contract_table(self):
        self.assertEqual({k: frozenset(v) for k, v in TileStateTracker._allowed.items()}, dict(TILE_TRANSITIONS))

    def test_tiles_start_pending_and_events_carry_job_session_and_string_tile_id(self):
        t, events = tracker()
        self.assertEqual(set(t.states().values()), {"pending"})
        t.started()
        self.assertTrue(t.set_state("r0_c1", "in_flight"))
        ev = events[-1]
        self.assertEqual((ev.kind, ev.job_id, ev.session_id, ev.tile_id, ev.tile_state),
                         ("tile_state", "job-1", "sess-1", "r0_c1", "in_flight"))
        self.assertIsInstance(ev.tile_id, str)

    def test_seq_strictly_increases_and_guard_accepts_everything_published(self):
        t, events = tracker()
        t.started()
        for tile in ("r0_c0", "r0_c1", "r1_c0"):
            t.set_state(tile, "in_flight")
        t.set_state("r0_c0", "ok")
        t.set_state("r0_c1", "error", reason="boom", error_code="inference_failed")
        t.set_state("r1_c0", "ok")
        t.finish_result((), "done")
        self.assertEqual([e.seq for e in events], list(range(len(events))))
        guard = JobEventGuard("job-1")
        self.assertTrue(all(guard.accept(e) for e in events))
        self.assertEqual(guard.tile_states(), {"r0_c0": "ok", "r0_c1": "error", "r1_c0": "ok"})

    def test_duplicates_illegal_transitions_unknown_tiles_and_stale_sessions_are_dropped(self):
        t, events = tracker()
        t.set_state("r0_c0", "in_flight")
        n = len(events)
        self.assertFalse(t.set_state("r0_c0", "in_flight"))              # repeat
        self.assertFalse(t.set_state("r0_c0", "pending"))                # illegal
        self.assertFalse(t.set_state("r9_c9", "ok"))                     # unknown tile
        self.assertFalse(t.set_state("r0_c0", "ok", session_id="old"))   # stale session
        self.assertEqual(len(events), n)
        self.assertTrue(t.set_state("r0_c0", "ok", session_id="sess-1"))
        self.assertFalse(t.set_state("r0_c0", "error"))                  # terminal is sticky
        self.assertEqual(t.state("r0_c0"), "ok")

    def test_progress_follows_each_terminal_tile(self):
        t, events = tracker(("a", "b"))
        t.set_state("a", "in_flight")
        t.set_state("a", "ok")
        progress = [e.progress for e in events if e.kind == "progress"]
        self.assertEqual(progress, [0.5])

    def test_reconcile_keeps_terminal_states_and_resolves_the_rest(self):
        t, _ = tracker()
        t.set_state("r0_c0", "in_flight")
        t.set_state("r0_c0", "ok")
        t.set_state("r0_c1", "in_flight")
        moved = t.reconcile("cancelled", reason="user")
        self.assertEqual(moved, ["r0_c1", "r1_c0"])
        self.assertEqual(t.states(), {"r0_c0": "ok", "r0_c1": "cancelled", "r1_c0": "cancelled"})
        self.assertEqual(t.reason("r1_c0"), "user")

    def test_exactly_one_terminal_and_nothing_after_it(self):
        t, events = tracker(("a",))
        with self.assertRaises(RuntimeError):
            t.finish_result((), "")  # "a" is unresolved
        t.reconcile("error", reason="stream ended", error_code="no_response")
        self.assertTrue(t.finish_error("stream ended", "no_response"))
        self.assertFalse(t.finish_cancelled("late"))
        self.assertFalse(t.set_state("a", "error"))
        self.assertEqual([e.kind for e in events].count("error"), 1)
        self.assertEqual(t.terminal.kind, "error")

    def test_concurrent_producers_publish_in_seq_order(self):
        ids = [f"r{i}_c0" for i in range(200)]
        received = []
        t = TileStateTracker(job_id="j", session_id="s", tile_ids=ids, emit=received.append)

        def work(chunk):
            for tile in chunk:
                t.set_state(tile, "in_flight")
                t.set_state(tile, "ok")

        threads = [threading.Thread(target=work, args=(ids[i::4],)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual([e.seq for e in received], list(range(len(received))))
        guard = JobEventGuard("j")
        self.assertTrue(all(guard.accept(e) for e in received))
        self.assertEqual(set(t.states().values()), {"ok"})


if __name__ == "__main__":
    unittest.main()
