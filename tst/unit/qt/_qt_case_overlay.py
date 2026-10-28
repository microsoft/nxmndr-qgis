# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tile coloring acceptance tests on a live, offscreen QgsMapCanvas.

Runs in QGIS's own Python through test_qt_cases.py. The path under test is
fake stream -> producer tracker (CONTRACTS.md 2.7 rules, _qt_fake_stream.py) ->
InferenceController.post_event (any thread, queued to the main thread) ->
TileStateBoard/JobEventGuard -> TileStatusPresenter -> TilingOverlay rubber bands and
TileStatusLegend, wired as InferenceWidget wires them. The stream is scripted with
gates, so the test inspects the overlay while the stream waits: that makes "yellow is
visible before completion" and "an ok while another tile is still pending"
deterministic. The real gRPC stream drives this overlay in
tst/integration/required/test_required_scenarios.py.
"""

import os
import sys
import tempfile
import threading
import time
import unittest

from _qt_support import register_plugin_package

register_plugin_package()

from qgis.testing import start_app  # noqa: E402

APP = start_app()

from qgis.core import (  # noqa: E402
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsPointXY,
    QgsProject,
    QgsRectangle,
)
from qgis.gui import QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication, QEvent, QPointF, Qt  # noqa: E402
from qgis.PyQt.QtGui import QColor, QMouseEvent  # noqa: E402
from qgis.PyQt.QtWidgets import QApplication, QFrame  # noqa: E402

from _qt_fake_stream import FakeTileStream  # noqa: E402
from nxmndr_qgis.contracts import JobEvent, OutputRef, TileManifest, TilingSpec  # noqa: E402
from nxmndr_qgis.inference.io import attach_job_outputs  # noqa: E402
from nxmndr_qgis.widgets.inference_controller import InferenceController  # noqa: E402
from nxmndr_qgis.widgets.tile_state import TILE_PALETTE, TileStateBoard  # noqa: E402
from nxmndr_qgis.widgets.tiling import TileStatusLegend, TileStatusPresenter, TilingOverlay  # noqa: E402

GT = (0.0, 1.0, 0.0, 128.0, 0.0, -1.0)


def manifest(job_id="job-a", width=192, height=128, window=64, gt=GT, crs="EPSG:3857"):
    tiling = TilingSpec(window, window, window, window, window, window)
    return TileManifest.build(job_id=job_id, session_id=f"s-{job_id}", crs=crs, geotransform=gt, width=width, height=height, tiling=tiling)


def pump(seconds=0.0):
    end = time.monotonic() + seconds
    while True:
        QCoreApplication.processEvents()
        if time.monotonic() >= end:
            return
        time.sleep(0.002)


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


def make_canvas(width=192, height=128, crs="EPSG:3857", extent=None):
    canvas = QgsMapCanvas()
    canvas.setFrameStyle(QFrame.Shape.NoFrame)
    canvas.setStyleSheet("QAbstractScrollArea { border: 0px; padding: 0px; margin: 0px; }")
    canvas.setCanvasColor(QColor(0, 0, 0))
    canvas.setDestinationCrs(QgsCoordinateReferenceSystem(crs))
    canvas.resize(width, height)
    canvas.show()
    QApplication.processEvents()
    canvas.setExtent(extent or QgsRectangle(0, 0, width, height))
    QApplication.processEvents()
    return canvas


class Rig:
    """Controller, overlay, legend and presenter, wired as InferenceWidget does."""

    def __init__(self, canvas, **controller_kwargs):
        self.canvas = canvas
        self.controller = InferenceController(**controller_kwargs)
        self.overlay = TilingOverlay(canvas)
        self.legend = TileStatusLegend()
        self.presenter = TileStatusPresenter(lambda: self.overlay, self.legend)
        self.presenter.bind(self.controller)
        self.changes = []  # (job_id, tile_id, state, thread ident) as the consumer saw them
        self.finished = []
        self.controller.tile_state_changed.connect(
            lambda job, tile, state: self.changes.append((job, tile, state, threading.get_ident()))
        )
        self.controller.job_finished.connect(lambda *args: self.finished.append(args))

    def painted(self):
        board = self.overlay.job_board
        return {tid: self.overlay.painted_state(tid) for tid in board.tile_ids}

    def settled(self, expected):
        """Board and overlay both show ``expected`` (tile_id -> state) for the listed tiles."""

        board = self.presenter.board
        return all(board.state(t) == s and self.overlay.painted_state(t) == s for t, s in expected.items())

    def observed(self, tile_id):
        return [s for _, t, s, _ in self.changes if t == tile_id]

    def close(self):
        self.controller.shutdown()
        self.overlay.deleteLater()


class OverlayTestCase(unittest.TestCase):
    def setUp(self):
        self.canvas = make_canvas()
        self.rig = Rig(self.canvas)
        self.addCleanup(self.rig.close)

    def assertBand(self, tile_id, state, visible=True):
        color, pen, shown = self.rig.overlay.band_style(tile_id)
        self.assertEqual(self.rig.overlay.painted_state(tile_id), state, tile_id)
        self.assertEqual((color.red(), color.green(), color.blue(), color.alpha()), TILE_PALETTE[state].rgba, tile_id)
        expected_pen = Qt.PenStyle.DashLine if state == "cancelled" else Qt.PenStyle.SolidLine
        self.assertEqual(pen, expected_pen, tile_id)
        self.assertEqual(shown, visible, tile_id)

    def start(self, script, m=None):
        stream = FakeTileStream(m or manifest(), script, JobEvent)
        board = self.rig.controller.start_job(stream.manifest, stream)
        self.addCleanup(stream.cancel)
        return stream, board


class StaggeredStreamTest(OverlayTestCase):
    SCRIPT = [
        ("submit", "r0_c0"),
        ("submit", "r0_c1"),
        ("gate", "submitted"),
        ("respond", "r0_c0", "ok"),
        ("gate", "first_ok"),
        ("submit", "r0_c2"),
        ("respond", "r0_c1", "error"),
        ("gate", "first_error"),
        ("submit", "r1_c0"),
        ("submit", "r1_c1"),
        ("respond", "r1_c1", "ok"),  # out of order: r1_c1 answers before r1_c0
        ("respond", "r0_c2", "ok"),
        ("respond", "r1_c0", "ok"),
        ("submit", "r1_c2"),
        ("respond", "r1_c2", "decode_error"),
        ("end",),
    ]

    def test_staggered_real_events_all_colors_and_incremental_delivery(self):
        stream, board = self.start(self.SCRIPT)
        pending = {t: "pending" for t in board.tile_ids}
        self.assertEqual(self.rig.painted(), pending)
        self.assertEqual(self.rig.legend.counts(), {"pending": 6, "in_flight": 0, "ok": 0, "error": 0, "cancelled": 0})

        # Submission: yellow, never green.
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "in_flight", "r0_c1": "in_flight"})))
        self.assertBand("r0_c0", "in_flight")
        self.assertBand("r0_c1", "in_flight")
        for tid in ("r0_c2", "r1_c0", "r1_c1", "r1_c2"):
            self.assertBand(tid, "pending")
        self.assertNotIn("ok", self.rig.painted().values())
        stream.open("submitted")

        # One ok observed while other tiles are still pending.
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "ok"})))
        self.assertBand("r0_c0", "ok")
        self.assertBand("r0_c1", "in_flight")
        self.assertEqual([t for t, s in self.rig.painted().items() if s == "pending"], ["r0_c2", "r1_c0", "r1_c1", "r1_c2"])
        self.assertEqual(self.rig.legend.counts()["ok"], 1)
        stream.open("first_ok")

        # An error response is red and never green.
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c1": "error", "r0_c2": "in_flight"})))
        self.assertBand("r0_c1", "error")
        stream.open("first_error")

        final = {"r0_c0": "ok", "r0_c1": "error", "r0_c2": "ok", "r1_c0": "ok", "r1_c1": "ok", "r1_c2": "error"}
        self.assertTrue(wait_until(lambda: self.rig.finished and self.rig.settled(final)), self.rig.painted())
        self.assertTrue(stream.join())
        self.assertIsNone(stream.error, stream.error)
        for tid, state in final.items():
            self.assertBand(tid, state)
        self.assertEqual(self.rig.finished, [(board.job_id, "result", "")])
        self.assertEqual(self.rig.legend.counts(), {"pending": 0, "in_flight": 0, "ok": 4, "error": 2, "cancelled": 0})
        # Consumer-side history: every tile went pending -> in_flight -> terminal; none green before a response.
        for tid in board.tile_ids:
            self.assertEqual(self.rig.observed(tid), ["in_flight", final[tid]], tid)
        self.assertNotIn("ok", self.rig.observed("r0_c1"))
        self.assertNotIn("ok", self.rig.observed("r1_c2"))
        self.assertEqual(board.dropped, 0)

    def test_events_arrive_on_the_main_thread(self):
        stream, board = self.start([("gate", "go"), ("submit", "r0_c0"), ("respond", "r0_c0", "ok"), ("end",)])
        applied_in = []
        original = board.apply

        def recording_apply(event):
            applied_in.append(threading.get_ident())
            return original(event)

        board.apply = recording_apply
        stream.open("go")
        self.assertTrue(wait_until(lambda: self.rig.finished))
        self.assertEqual(set(applied_in), {threading.get_ident()})
        self.assertEqual({ident for *_, ident in self.rig.changes}, {threading.get_ident()})
        # The producer emitted from its own thread.
        self.assertNotEqual(stream._thread.ident, threading.get_ident())


class CancellationTest(OverlayTestCase):
    def test_cancel_before_transmission(self):
        stream, board = self.start([("gate", "hold"), ("submit", "r0_c0"), ("respond", "r0_c0", "ok"), ("end",)])
        self.rig.controller.cancel()
        self.assertTrue(wait_until(lambda: self.rig.finished))
        self.assertTrue(wait_until(lambda: self.rig.settled({t: "cancelled" for t in board.tile_ids})))
        for tid in board.tile_ids:
            self.assertBand(tid, "cancelled")
            self.assertEqual(board.reason(tid), "cancelled by user")
            self.assertEqual(self.rig.observed(tid), ["cancelled"])
        self.assertEqual(self.rig.finished, [(board.job_id, "cancelled", "cancelled by user")])
        self.assertEqual(self.rig.legend.counts()["cancelled"], 6)

    def test_cancel_during_transmission_keeps_finished_tiles_and_drops_late_responses(self):
        script = [
            ("submit", "r0_c0"),
            ("submit", "r0_c1"),
            ("respond", "r0_c0", "ok"),
            ("gate", "mid"),
            ("respond", "r0_c1", "ok"),  # skipped: the stream stopped
            ("raw", {"kind": "tile_state", "tile_id": "r0_c1", "tile_state": "ok"}),  # a late response anyway
        ]
        stream, board = self.start(script)
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "ok", "r0_c1": "in_flight"})))
        self.rig.controller.cancel()
        self.assertTrue(stream.join())
        expected = {"r0_c0": "ok", "r0_c1": "cancelled", "r0_c2": "cancelled", "r1_c0": "cancelled", "r1_c1": "cancelled", "r1_c2": "cancelled"}
        self.assertTrue(wait_until(lambda: self.rig.settled(expected)), self.rig.painted())
        pump(0.1)
        self.assertEqual(board.states(), expected)
        self.assertBand("r0_c0", "ok")
        self.assertBand("r0_c1", "cancelled")
        self.assertEqual(board.terminal, "cancelled")
        self.assertEqual(board.dropped, 1)  # the late ok after the terminal event


class FilteringTest(OverlayTestCase):
    def test_stale_duplicate_foreign_and_unknown_events_change_nothing(self):
        script = [
            ("submit", "r0_c0"),
            ("raw", {"kind": "tile_state", "tile_id": "r0_c0", "tile_state": "in_flight"}),  # duplicate state
            ("respond", "r0_c0", "ok"),
            ("raw", {"seq": 1, "kind": "tile_state", "tile_id": "r0_c1", "tile_state": "in_flight"}),  # stale seq
            ("raw", {"job_id": "job-other", "kind": "tile_state", "tile_id": "r0_c1", "tile_state": "ok"}),  # other job
            ("raw", {"kind": "tile_state", "tile_id": "r7_c7", "tile_state": "ok"}),  # not in the manifest
            ("raw", {"kind": "tile_state", "tile_id": "r0_c0", "tile_state": "in_flight"}),  # illegal: ok -> in_flight
            ("end",),
        ]
        stream, board = self.start(script)
        self.assertTrue(wait_until(lambda: self.rig.finished))
        self.assertTrue(stream.join())
        self.assertEqual(board.dropped, 5)
        self.assertEqual(self.rig.observed("r0_c0"), ["in_flight", "ok"])
        self.assertEqual(self.rig.observed("r0_c1"), ["error"])  # reconciled at stream end, never ok
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "ok", "r0_c1": "error"})))
        self.assertBand("r0_c0", "ok")

    def test_new_job_resets_and_ignores_late_events_of_the_old_job(self):
        old_stream, old_board = self.start([("submit", "r0_c0"), ("gate", "a"), ("respond", "r0_c0", "ok"), ("end",)])
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "in_flight"})))
        new_manifest = manifest("job-b", width=128, height=128)
        new_stream, new_board = self.start([("gate", "b")], m=new_manifest)
        # start_job cancelled the old runner; its cancellation events and any late ones are for job-a.
        self.assertTrue(old_stream.join())
        old_stream.tracker.emit(kind="tile_state", tile_id="r0_c0", tile_state="ok")  # a late response
        pump(0.15)
        self.assertIs(self.rig.presenter.board, new_board)
        self.assertIs(self.rig.overlay.job_board, new_board)
        self.assertEqual(new_board.tile_ids, ("r0_c0", "r0_c1", "r1_c0", "r1_c1"))
        self.assertEqual(set(self.rig.painted().values()), {"pending"})
        self.assertEqual(self.rig.legend.counts()["pending"], 4)
        self.assertGreaterEqual(new_board.dropped, 1)
        self.assertEqual([c for c in self.rig.changes if c[0] == "job-b"], [])


class VisibilityHoverRecreationTest(OverlayTestCase):
    def test_a_new_job_shows_its_tiles_even_when_the_preview_grid_was_hidden(self):
        # The Tiling options toggle hides the preview grid; a job display starts visible anyway,
        # so a run never shows only the capture bound.
        self.rig.overlay.set_tiles_visible(False)
        self.assertFalse(self.rig.overlay.tiles_visible)
        stream, board = self.start([("submit", "r0_c0"), ("gate", "g")])
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "in_flight"})))
        self.assertTrue(self.rig.overlay.tiles_visible)
        self.assertBand("r0_c0", "in_flight")
        self.assertBand("r1_c2", "pending")
        self.assertTrue(all(self.rig.overlay.band_style(t)[2] for t in board.tile_ids))
        # Hiding afterwards still works (the capture context relies on it).
        self.rig.overlay.set_tiles_visible(False)
        self.assertBand("r0_c0", "in_flight", visible=False)

    def test_updates_while_hidden_never_show_the_tiles(self):
        # Hidden after the display started (a display always starts visible): state updates
        # recolour the outlines but never show them.
        stream, board = self.start([("submit", "r0_c0"), ("respond", "r0_c0", "ok"), ("submit", "r0_c1"), ("gate", "g")])
        self.rig.overlay.set_tiles_visible(False)
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "ok", "r0_c1": "in_flight"})))
        self.assertBand("r0_c0", "ok", visible=False)
        self.assertBand("r0_c1", "in_flight", visible=False)
        self.assertFalse(any(self.rig.overlay.band_style(t)[2] for t in board.tile_ids))
        self.rig.overlay.set_tiles_visible(True)
        self.assertBand("r0_c0", "ok")
        self.assertBand("r0_c1", "in_flight")
        self.assertBand("r1_c2", "pending")
        with self.rig.overlay.suspended():
            self.assertFalse(self.rig.overlay.band_style("r0_c0")[2])
        self.assertTrue(self.rig.overlay.band_style("r0_c0")[2])

    def _move_to(self, x, y):
        pixel = self.canvas.getCoordinateTransform().transform(QgsPointXY(x, y))
        event = QMouseEvent(
            QEvent.Type.MouseMove, QPointF(pixel.x(), pixel.y()), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier
        )
        QCoreApplication.sendEvent(self.canvas.viewport(), event)

    def test_hover_highlights_without_touching_state(self):
        stream, board = self.start([("submit", "r0_c1"), ("gate", "g")])
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c1": "in_flight"})))
        self._move_to(96, 96)  # center of r0_c1 (columns 64..128, rows 0..64 -> y 128..64)
        self.assertEqual(self.rig.overlay.hovered_tile_id, "r0_c1")
        self.assertTrue(self.rig.overlay._highlight_band.isVisible())
        self.assertBand("r0_c1", "in_flight")
        self.assertEqual(board.state("r0_c1"), "in_flight")
        self._move_to(32, 32)  # r1_c0
        self.assertEqual(self.rig.overlay.hovered_tile_id, "r1_c0")
        self.assertBand("r0_c1", "in_flight")
        self.assertBand("r1_c0", "pending")
        self._move_to(500, 500)  # outside every tile
        self.assertIsNone(self.rig.overlay.hovered_tile_id)
        self.assertFalse(self.rig.overlay._highlight_band.isVisible())

    def test_overlay_recreation_restores_current_states(self):
        stream, board = self.start([("submit", "r0_c0"), ("gate", "g1"), ("respond", "r0_c0", "ok"), ("submit", "r1_c1"), ("gate", "g2")])
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "in_flight"})))
        old = self.rig.overlay
        old.deleteLater()
        self.rig.overlay = None  # the widget disposes its overlay on hideEvent
        stream.open("g1")
        self.assertTrue(wait_until(lambda: board.state("r1_c1") == "in_flight"))
        self.rig.overlay = TilingOverlay(self.canvas)
        self.rig.presenter.attach_overlay(self.rig.overlay)
        self.assertEqual(self.rig.painted(), board.states())
        self.assertBand("r0_c0", "ok")
        self.assertBand("r1_c1", "in_flight")
        # The old overlay is inert: calls after deleteLater do nothing.
        old.mark_dirty("r0_c0")
        old.flush()
        old.set_tiles_visible(True)

    def test_canvas_crs_change_rebuilds_with_states(self):
        stream, board = self.start([("submit", "r0_c0"), ("respond", "r0_c0", "ok"), ("gate", "g")])
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "ok"})))
        self.canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
        pump(0.05)
        self.assertBand("r0_c0", "ok")
        vertex = self.rig.overlay._job_bands["r0_c0"].asGeometry().vertexAt(0)
        expected = QgsCoordinateTransform(
            QgsCoordinateReferenceSystem("EPSG:3857"), QgsCoordinateReferenceSystem("EPSG:4326"), QgsProject.instance()
        ).transform(QgsPointXY(*board.geometry("r0_c0")[0]))
        self.assertAlmostEqual(vertex.x(), expected.x(), places=9)
        self.assertAlmostEqual(vertex.y(), expected.y(), places=9)


class GeometryTest(OverlayTestCase):
    def _band_vertices(self, tile_id):
        geom = self.rig.overlay._job_bands[tile_id].asGeometry()
        return [(p.x(), p.y()) for p in geom.vertices()]

    def test_manifest_geometry_is_transformed_into_the_canvas_crs(self):
        gt = (13.0, 0.001, 0.0, 52.0, 0.0, -0.001)  # EPSG:4326 degrees
        m = manifest("job-geo", gt=gt, crs="EPSG:4326")
        stream, board = self.start([("gate", "g")], m=m)
        transform = QgsCoordinateTransform(
            QgsCoordinateReferenceSystem("EPSG:4326"), QgsCoordinateReferenceSystem("EPSG:3857"), QgsProject.instance()
        )
        for tile in m.tiles:
            expected = [transform.transform(QgsPointXY(x, y)) for x, y in tile.geometry]
            got = self._band_vertices(tile.tile_id)[:4]
            for (gx, gy), e in zip(got, expected):
                self.assertAlmostEqual(gx, e.x(), delta=1e-6)
                self.assertAlmostEqual(gy, e.y(), delta=1e-6)

    def test_rotated_grid_outlines_follow_the_affine(self):
        gt = (100.0, 0.8, 0.3, 200.0, 0.3, -0.8)  # rotated and skewed
        m = manifest("job-rot", gt=gt)
        stream, board = self.start([("gate", "g")], m=m)
        for tile in m.tiles:
            got = self._band_vertices(tile.tile_id)
            self.assertEqual(len(got), 5)
            for (gx, gy), (ex, ey) in zip(got[:4], tile.geometry):
                self.assertAlmostEqual(gx, ex, places=9)
                self.assertAlmostEqual(gy, ey, places=9)


class CaptureBoundTest(OverlayTestCase):
    """The capture bound outline stays on the canvas while and after a job is shown."""

    def bound(self):
        band = self.rig.overlay._capture_band
        geom = band.asGeometry()  # held: vertices() iterates over it
        return band.isVisible(), [(round(p.x(), 9), round(p.y(), 9)) for p in geom.vertices()]

    def test_the_capture_bound_stays_drawn_during_and_after_a_job(self):
        m = manifest("job-bound")
        grid = [(0.0, 128.0), (192.0, 128.0), (192.0, 0.0), (0.0, 0.0), (0.0, 128.0)]  # the input grid (GT, 192 x 128)
        self.rig.overlay.show_preview(m)
        self.assertEqual(self.bound(), (True, grid))
        stream, board = self.start([("submit", "r0_c0"), ("gate", "mid"), ("respond", "r0_c0", "ok"), ("end",)], m=m)
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "in_flight"})))
        self.assertEqual(self.bound(), (True, grid))  # while the job runs
        stream.open("mid")
        self.assertTrue(wait_until(lambda: self.rig.finished))
        self.assertEqual(self.bound(), (True, grid))  # after it ended
        self.rig.overlay.rebuild()  # a canvas CRS change redraws the job display, bound included
        self.assertEqual(self.bound(), (True, grid))


class BurstAndThreadingTest(OverlayTestCase):
    def test_bursts_are_coalesced_without_losing_transitions(self):
        m = manifest("job-burst", width=320, height=256)  # 5 x 4 = 20 tiles
        board = self.rig.controller.begin_job(m)
        flushes_before = self.rig.overlay.flush_count

        def produce():
            seq = 0
            for state in ("in_flight", "ok"):
                for tile in m.tiles:
                    seq += 1
                    self.rig.controller.post_event(JobEvent(job_id=m.job_id, seq=seq, kind="tile_state", tile_id=tile.tile_id, tile_state=state))
            self.rig.controller.post_event(JobEvent(job_id=m.job_id, seq=seq + 1, kind="result"))

        worker = threading.Thread(target=produce)
        worker.start()
        worker.join()
        self.assertTrue(wait_until(lambda: self.rig.finished and self.rig.settled({t: "ok" for t in board.tile_ids})))
        self.assertEqual(len(board.transitions), 40)
        self.assertLessEqual(self.rig.overlay.flush_count - flushes_before, 3)
        for tid in board.tile_ids:
            self.assertBand(tid, "ok")

    def test_overlay_refuses_calls_off_the_main_thread(self):
        self.rig.controller.begin_job(manifest("job-thread"))
        caught = []

        def call():
            try:
                self.rig.overlay.mark_dirty("r0_c0")
            except RuntimeError as exc:
                caught.append(str(exc))

        worker = threading.Thread(target=call)
        worker.start()
        worker.join()
        self.assertEqual(len(caught), 1)
        self.assertIn("main thread", caught[0])

    def test_overlay_is_inert_after_its_canvas_is_destroyed(self):
        canvas = make_canvas()
        overlay = TilingOverlay(canvas)
        overlay.show_job(TileStateBoard.from_manifest(manifest("job-gone")))
        canvas.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        overlay.mark_dirty("r0_c0")
        overlay.flush()
        overlay.set_tiles_visible(False)
        overlay.deactivate()
        overlay.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_shutdown_ignores_queued_and_later_events(self):
        m = manifest("job-late")
        board = self.rig.controller.begin_job(m)
        self.rig.controller.post_event(JobEvent(job_id=m.job_id, seq=1, kind="tile_state", tile_id="r0_c0", tile_state="in_flight"))
        self.rig.controller.shutdown()  # before the queued event is delivered
        self.rig.controller.post_event(JobEvent(job_id=m.job_id, seq=2, kind="tile_state", tile_id="r0_c0", tile_state="ok"))
        pump(0.1)
        self.assertEqual(self.rig.changes, [])
        self.assertEqual(board.state("r0_c0"), "pending")


class LegendTest(unittest.TestCase):
    def test_rows_labels_and_swatches(self):
        legend = TileStatusLegend()
        legend.set_counts({"pending": 3, "ok": 2})
        self.assertEqual(legend.counts(), {"pending": 3, "in_flight": 0, "ok": 2, "error": 0, "cancelled": 0})
        border = QColor(TileStatusLegend.SWATCH_BORDER)
        width, height = TileStatusLegend.SWATCH_WIDTH, TileStatusLegend.SWATCH_HEIGHT
        for state, style in TILE_PALETTE.items():
            # The chip label is pinned to the pixmap's size and shields itself from
            # application-wide QLabel padding and borders (QGIS UI themes set them).
            label = legend._swatches[state]
            self.assertEqual((label.width(), label.height()), (width, height), state)
            for prop in ("padding: 0", "margin: 0", "border: none"):
                self.assertIn(prop, label.styleSheet(), state)
            image = legend.swatch(state).toImage()
            r, g, b, _alpha = style.rgba
            # The chip is filled with the state colour (the map draws its outline in it).
            self.assertEqual(QColor(image.pixel(width // 2, height // 2)), QColor(r, g, b), state)
            # The border runs along the top edge between the rounded corners; the cancelled
            # chip's border is dashed like its map outline, so it has gaps there.
            top = [QColor(image.pixel(x, 0)) == border for x in range(3, width - 3)]
            self.assertTrue(any(top), state)
            if style.dashed:
                self.assertFalse(all(top), state)
            else:
                self.assertTrue(all(top), state)


class WriteFailureOverlayTest(OverlayTestCase):
    """A tile whose second output failed is red and invalid in every output.

    The real pipeline (``run_tiled_job`` with GDAL GeoTIFF writers) on this scenario:
    two 2x2 tiles whose responses carry a mask and its confidence, the confidence writer
    failing on the first tile after the prediction writer took it. Its events drive the
    controller, presenter and overlay as a job does; the controller attaches the outputs.
    """

    def test_the_failed_tile_is_red_and_invalid_in_the_attached_geotiffs(self):
        sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
        import numpy as np
        import _pipeline_support as sup
        from osgeo import gdal, osr

        from nxmndr_qgis.core.tiling import GdalRasterWriter
        from nxmndr_qgis.inference.io import OutputSet
        from nxmndr_qgis.inference.orchestrator import JobControl, run_tiled_job

        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)
        desc = sup.descriptor(4, 2, gt=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), crs=srs.ExportToWkt())
        out_dir = os.path.join(os.environ.get("NXMNDR_TEST_ARTIFACT_DIR") or tempfile.mkdtemp(prefix="nxmndr-qt-transactional-"),
                               "transactional-out")
        req = sup.request(desc, sup.tiling(2), output_dir=out_dir, job_id="job-transactional-overlay")
        m = sup.build_manifest(req, session_id="sess-transactional")
        outputs = OutputSet(req, m, raster_writer=sup.faulty(GdalRasterWriter, fail_write={"confidence": ["r0_c0"]}))

        class Runner:
            outcome = None

            def __init__(self):
                self.control = JobControl()
                self.thread = None

            def start(self, emit):
                def work():
                    self.outcome = run_tiled_job(
                        req, m, adapter=sup.MemoryAdapter(desc, np.zeros((2, 4), np.float32)),
                        transport=sup.FakeTransport(sup.bundle_server()), emit=emit, control=self.control,
                        outputs=outputs)

                self.thread = threading.Thread(target=work)
                self.thread.start()

            def cancel(self):
                self.control.cancel()

        layers = []
        self.rig.controller.finished.connect(layers.append)
        self.addCleanup(lambda: [QgsProject.instance().removeMapLayer(lyr.id()) for batch in layers for lyr in batch])
        runner = Runner()
        board = self.rig.controller.start_job(m, runner)
        self.assertTrue(wait_until(lambda: self.rig.finished and layers), self.rig.painted())
        runner.thread.join(10)
        message = "1 of 2 tiles succeeded; 1 failed; 0 skipped"
        self.assertEqual(self.rig.finished, [(m.job_id, "result", message)])
        self.assertEqual(runner.outcome.message, message)
        self.assertTrue(wait_until(lambda: self.rig.settled({"r0_c0": "error", "r0_c1": "ok"})), self.rig.painted())
        self.assertBand("r0_c0", "error")   # red outline
        self.assertBand("r0_c1", "ok")
        self.assertEqual(self.rig.legend.counts(), {"pending": 0, "in_flight": 0, "ok": 1, "error": 1, "cancelled": 0})
        (change,) = [c for c in board.transitions if c.tile_id == "r0_c0" and c.state == "error"]
        self.assertEqual(change.error_code, "write_failed")
        self.assertNotIn("ok", self.rig.observed("r0_c0"))
        # The attached GeoTIFFs: no valid pixel of the red tile in either output.
        self.assertEqual(sorted(lyr.customProperty("nxmndr_job_id") for lyr in layers[0]), [m.job_id, m.job_id])
        paths = {ref.role: ref.path for ref in runner.outcome.outputs}
        self.assertEqual(sorted(paths), ["confidence", "prediction"])
        for role in ("prediction", "confidence"):
            ds = gdal.Open(paths[role])
            band = ds.GetRasterBand(1)
            mask = np.frombuffer(band.GetMaskBand().ReadRaster(0, 0, 4, 2), np.uint8).reshape(2, 4) > 0
            ds = None
            self.assertFalse(mask[:, :2].any(), role)
            self.assertTrue(mask[:, 2:].all(), role)


class CompletionTest(unittest.TestCase):
    def setUp(self):
        self.canvas = make_canvas()
        self.rig = Rig(self.canvas)
        self.addCleanup(self.rig.close)

    def test_result_outputs_are_attached_on_the_main_thread(self):
        from osgeo import gdal

        attached_in = []

        def attacher(outputs):
            attached_in.append(threading.get_ident())
            return attach_job_outputs(outputs)

        controller = InferenceController(layer_attacher=attacher)
        layers = []
        controller.finished.connect(layers.append)
        self.addCleanup(controller.shutdown)
        m = manifest("job-out")
        path = os.path.join(os.environ.get("NXMNDR_TEST_ARTIFACT_DIR") or tempfile.mkdtemp(prefix="nxmndr-qt-out-"), "job-out-prediction.tif")

        class Runner:
            def start(self, emit):
                def work():
                    ds = gdal.GetDriverByName("GTiff").Create(path, 4, 4, 1, gdal.GDT_Byte)
                    ds.SetGeoTransform(GT)
                    ds = None
                    ref = OutputRef(path=path, role="prediction", metadata={"job_id": m.job_id, "task": "segmentation"})
                    emit(JobEvent(job_id=m.job_id, seq=1, kind="result", outputs=(ref,)))

                threading.Thread(target=work).start()

            def cancel(self):
                pass

        before = len(QgsProject.instance().mapLayers())
        controller.start_job(m, Runner())
        self.assertTrue(wait_until(lambda: layers))
        self.assertEqual(attached_in, [threading.get_ident()])
        (layer,) = layers[0]
        self.assertTrue(layer.isValid())
        self.assertEqual(layer.customProperty("nxmndr_job_id"), m.job_id)
        self.assertEqual(len(QgsProject.instance().mapLayers()), before + 1)
        QgsProject.instance().removeMapLayer(layer.id())

    def test_attaching_off_the_main_thread_is_refused(self):
        caught = []
        worker = threading.Thread(target=lambda: caught.append(self._try_attach()))
        worker.start()
        worker.join()
        self.assertEqual(caught, ["refused"])

    @staticmethod
    def _try_attach():
        try:
            attach_job_outputs([])
        except RuntimeError:
            return "refused"
        return "attached"


if __name__ == "__main__":
    unittest.main()
