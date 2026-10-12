# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Producer-side tile state for one job: validated transitions, job events in order.

CONTRACTS.md 2.1 and 2.7. Tiles are keyed by their string ``tile_id``; the job
and its gRPC session are part of the tracker's identity, so an update that names
another session is ignored. Every accepted change becomes one ``contracts.JobEvent``
with a strictly increasing ``seq``. Events are handed to ``emit`` while the lock is
held, so a consumer that queues them (for example a Qt signal to the main thread)
receives them in ``seq`` order even when two threads report at the same time.

Producer rules (plan chunk 3): every manifest tile starts ``pending``;
``in_flight`` when its submission to the stream starts; ``ok`` only after the
response is decoded, validated and written; ``error`` for metadata, decode or
write failures and for transport failures; ``cancelled`` for user cancellation
and skipped tiles. Terminal states are kept. ``reconcile`` resolves every tile
that is still unresolved when the stream ends.
"""

from __future__ import annotations

import threading
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from ..contracts import JobEvent, OutputRef, TILE_STATES, TILE_TRANSITIONS
from ..contracts.tiles import TERMINAL_TILE_STATES

EventSink = Callable[[JobEvent], None]


class TileStateTracker:
    """Validates, deduplicates and publishes tile states for one job."""

    # Frozen transition table (CONTRACTS.md 2.7, contracts.TILE_TRANSITIONS). Kept
    # verbatim here because tst/unit/contracts checks this file against the contract.
    _allowed = {
        "pending": {"pending", "in_flight", "cancelled", "error", "ok"},
        "in_flight": {"in_flight", "ok", "error", "cancelled"},
        "ok": {"ok"},
        "error": {"error"},
        "cancelled": {"cancelled"},
    }

    def __init__(
        self,
        *,
        job_id: str,
        session_id: str,
        tile_ids: Sequence[str],
        emit: Optional[EventSink] = None,
    ) -> None:
        self.job_id = job_id
        self.session_id = session_id
        self._emit = emit
        self._lock = threading.RLock()
        self._seq = 0
        self._order: List[str] = list(tile_ids)
        self._states: Dict[str, str] = {tile_id: "pending" for tile_id in self._order}
        if len(self._states) != len(self._order):
            raise ValueError("tile ids must be unique within a job")
        self._reasons: Dict[str, str] = {}
        self._terminal: Optional[JobEvent] = None
        self._started = False

    # ------------------------------------------------------------------ queries

    @property
    def terminal(self) -> Optional[JobEvent]:
        return self._terminal

    def state(self, tile_id: str) -> str:
        with self._lock:
            return self._states[tile_id]

    def states(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._states)

    def reason(self, tile_id: str) -> str:
        with self._lock:
            return self._reasons.get(tile_id, "")

    def counts(self) -> Dict[str, int]:
        with self._lock:
            out = {state: 0 for state in TILE_STATES}
            for state in self._states.values():
                out[state] += 1
            return out

    def unresolved(self) -> List[str]:
        with self._lock:
            return [t for t in self._order if self._states[t] not in TERMINAL_TILE_STATES]

    # ------------------------------------------------------------------ producer API

    def started(self, message: str = "") -> bool:
        with self._lock:
            if self._started or self._terminal is not None:
                return False
            self._started = True
            self._publish(kind="started", session_id=self.session_id, message=message)
            return True

    def set_state(
        self,
        tile_id: str,
        state: str,
        *,
        reason: str = "",
        error_code: str = "",
        session_id: Optional[str] = None,
    ) -> bool:
        """Apply one transition; False (nothing published) when it is not accepted.

        Rejected: another session's update, an unknown tile, anything after the job's
        terminal event, a repeat of the current state, an illegal transition.
        """

        if state not in TILE_STATES:
            raise ValueError(f"unknown tile state {state!r}")
        with self._lock:
            if session_id is not None and session_id != self.session_id:
                return False
            if self._terminal is not None:
                return False
            previous = self._states.get(tile_id)
            if previous is None or previous == state or state not in self._allowed[previous]:
                return False
            self._states[tile_id] = state
            if reason:
                self._reasons[tile_id] = reason
            self._publish(
                kind="tile_state",
                session_id=self.session_id,
                tile_id=tile_id,
                tile_state=state,
                message=reason,
                error_code=error_code,
            )
            if state in TERMINAL_TILE_STATES:
                done = sum(1 for s in self._states.values() if s in TERMINAL_TILE_STATES)
                self._publish(kind="progress", session_id=self.session_id, progress=done / len(self._states))
            return True

    def reconcile(self, state: str, *, reason: str, error_code: str = "") -> List[str]:
        """Move every unresolved tile to ``state`` (``error`` or ``cancelled``)."""

        if state not in ("error", "cancelled"):
            raise ValueError("reconcile resolves tiles to 'error' or 'cancelled'")
        with self._lock:
            moved = []
            for tile_id in self._order:
                if self.set_state(tile_id, state, reason=reason, error_code=error_code):
                    moved.append(tile_id)
            return moved

    def output_progress(self, output: OutputRef, message: str) -> bool:
        """Publish that a written tile reached ``output`` (CONTRACTS.md decision 51); False after the terminal event."""

        with self._lock:
            if self._terminal is not None:
                return False
            self._publish(kind="output_progress", session_id=self.session_id, outputs=(output,), message=message)
            return True

    def finish_result(self, outputs: Iterable[OutputRef], message: str = "") -> bool:
        return self._finish(kind="result", outputs=tuple(outputs), message=message)

    def finish_error(self, message: str, error_code: str = "") -> bool:
        return self._finish(kind="error", message=message or "job failed", error_code=error_code)

    def finish_cancelled(self, message: str = "") -> bool:
        return self._finish(kind="cancelled", message=message)

    # ------------------------------------------------------------------ internals

    def _finish(self, **fields) -> bool:
        with self._lock:
            if self._terminal is not None:
                return False
            unresolved = self.unresolved()
            if unresolved:
                raise RuntimeError(f"cannot finish job {self.job_id}: tiles not resolved: {unresolved[:5]}")
            self._terminal = self._publish(session_id=self.session_id, **fields)
            return True

    def _publish(self, **fields) -> JobEvent:
        event = JobEvent(job_id=self.job_id, seq=self._seq, **fields)
        self._seq += 1
        if self._emit is not None:
            self._emit(event)
        return event


assert {k: frozenset(v) for k, v in TileStateTracker._allowed.items()} == dict(TILE_TRANSITIONS)

__all__ = ["EventSink", "TileStateTracker"]
