# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Scripted fake tile stream and producer-side state tracker (test support, standard library only).

Stands in for the pipeline's client -> state tracker (the real gRPC path drives the overlay
in tst/integration/required/test_required_scenarios.py). ``FakeTileStream`` implements
the runner protocol of ``InferenceController.start_job``: ``start(emit)`` returns at once
and a thread plays a script of submissions and responses; ``cancel()`` cancels like a user
would.
``ProducerTracker`` applies the producer rules of CONTRACTS.md 2.7: pending at start,
``in_flight`` when submission starts, ``ok`` only after a response is decoded, validated
and written, ``error`` for an error response or a failed decode, ``cancelled`` for every
unfinished tile on cancel, reconciliation at stream end, one terminal event, and
strictly increasing ``seq``.

Script steps (tuples):

- ``("submit", tile_id)``;
- ``("respond", tile_id, "ok" | "error" | "decode_error")``;
- ``("gate", name)``: block until the test calls ``open(name)`` (deterministic staggering:
  the test inspects the overlay while the stream waits);
- ``("raw", fields)``: emit a hand-made event (``fields`` for ``JobEvent``; ``seq`` may be
  given to replay an old one) to test consumer-side filtering;
- ``("end",)``: reconcile and emit the terminal ``result``.
"""

from __future__ import annotations

import threading
import traceback
from typing import Callable, Dict, Iterable, Optional, Sequence


class ProducerTracker:
    def __init__(self, job_id: str, tile_ids: Sequence[str], emit: Callable, JobEvent):
        self.job_id = job_id
        self._emit_fn = emit
        self._JobEvent = JobEvent
        self._lock = threading.Lock()
        self._seq = 0
        self.states: Dict[str, str] = {tile_id: "pending" for tile_id in tile_ids}
        self.terminal: Optional[str] = None
        self.written = []

    def emit(self, **fields) -> int:
        with self._lock:
            if "seq" not in fields:
                self._seq += 1
                fields["seq"] = self._seq
            self._emit_fn(self._JobEvent(job_id=fields.pop("job_id", self.job_id), **fields))
            return fields["seq"]

    def _tile(self, tile_id, state, message="", error_code=""):
        self.states[tile_id] = state
        self.emit(kind="tile_state", tile_id=tile_id, tile_state=state, message=message, error_code=error_code)

    def submitted(self, tile_id):
        if self.terminal is None and self.states[tile_id] == "pending":
            self._tile(tile_id, "in_flight")

    def response(self, tile_id, outcome):
        if self.terminal is not None or self.states[tile_id] != "in_flight":
            return  # a faithful producer ignores responses for finished tiles
        if outcome == "ok":
            self.written.append(tile_id)  # decode, validate and write happen before ok
            self._tile(tile_id, "ok")
        elif outcome == "decode_error":
            self._tile(tile_id, "error", "response could not be decoded", "malformed_payload")
        else:
            self._tile(tile_id, "error", "inference failed on this tile", "inference_failed")

    def cancel(self, reason="cancelled by user"):
        if self.terminal is not None:
            return
        for tile_id, state in list(self.states.items()):
            if state in ("pending", "in_flight"):
                self._tile(tile_id, "cancelled", reason)
        self.terminal = "cancelled"
        self.emit(kind="cancelled", message=reason)

    def end(self):
        if self.terminal is not None:
            return
        for tile_id, state in list(self.states.items()):
            if state in ("pending", "in_flight"):
                self._tile(tile_id, "error", "no response before the stream ended", "internal")
        self.terminal = "result"
        self.emit(kind="result")


class FakeTileStream:
    GATE_TIMEOUT_S = 30.0

    def __init__(self, manifest, script: Iterable[tuple], JobEvent):
        self.manifest = manifest
        self.script = list(script)
        self._JobEvent = JobEvent
        self.tracker: Optional[ProducerTracker] = None
        self._gates: Dict[str, threading.Event] = {}
        self._cancelled = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None
        for step in self.script:
            if step[0] == "gate":
                self._gates[step[1]] = threading.Event()

    # runner protocol
    def start(self, emit):
        self.tracker = ProducerTracker(self.manifest.job_id, [t.tile_id for t in self.manifest.tiles], emit, self._JobEvent)
        self._thread = threading.Thread(target=self._play, name="fake-tile-stream", daemon=True)
        self._thread.start()

    def cancel(self):
        self._cancelled.set()
        if self.tracker is not None:
            self.tracker.cancel()
        for gate in self._gates.values():
            gate.set()

    # test controls
    def open(self, name):
        self._gates[name].set()

    def join(self, timeout=10.0):
        if self._thread is not None:
            self._thread.join(timeout)
        return self._thread is None or not self._thread.is_alive()

    def _play(self):
        try:
            for step in self.script:
                kind = step[0]
                if kind == "gate":
                    if not self._gates[step[1]].wait(self.GATE_TIMEOUT_S):
                        raise TimeoutError(f"gate {step[1]!r} never opened")
                    continue
                if kind == "raw":
                    self.tracker.emit(**dict(step[1]))
                    continue
                if self._cancelled.is_set():
                    continue  # the stream stops sending; raw steps above still model late traffic
                if kind == "submit":
                    self.tracker.submitted(step[1])
                elif kind == "respond":
                    self.tracker.response(step[1], step[2])
                elif kind == "end":
                    self.tracker.end()
                else:
                    raise ValueError(f"unknown step {step!r}")
        except BaseException:  # noqa: BLE001 - surfaced to the test
            self.error = traceback.format_exc()
