# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The host tiled-inference pipeline, shared by local and remote jobs (plan chunk 3).

``run_tiled_job`` reads chips lazily through a ``RasterSourceAdapter``, streams them
over one session of a ``TileTransport`` (``inference.streaming.GrpcTileSession``:
OpenSession, one StreamPredict, CloseSession; CancelSession on cancel), decodes each
response and writes it into the job's outputs as soon as it arrives. Local and
remote jobs differ only in the endpoint the transport talks to.

Bounds (plan item 10): at most ``window`` tiles are read and not yet answered,
where ``window`` is the server's negotiated ``max_inflight`` (optionally lowered by
the caller). A tile's chip is released once it is sent; only its dest-window valid
mask waits for the response. So host memory is about ``window`` chips plus the
writers' own buffers, whatever the raster size. The same window is passed to the
wire client, which enforces it too.

Tile states (CONTRACTS.md 2.7) go through ``core.status.TileStateTracker``:
``pending`` at start, ``in_flight`` when the tile's first message is about to be
sent, ``ok`` after its result is decoded, validated and written, ``error`` for a
tile-scope server error or a host failure, ``cancelled`` for user cancellation and
for tiles skipped by the prompt policy. Events are published as they happen.
After each tile that was written, one ``output_progress`` event per raster output
names the file and what it holds so far (CONTRACTS.md 2.7 and decision 51): the
GeoTIFFs live at their final path from the first tile on, so the main thread can
show them while the job runs.

Host-side error codes on tile and job events (the server's codes pass through
unchanged): ``input_read_failed``, ``decode_failed``, ``write_failed``,
``no_response`` (the stream ended without an answer for the tile), ``timeout`` (no
response for ``ProviderConfig.timeout_s`` while tiles were outstanding),
``transport_failed`` (gRPC or process failure), ``invalid_job``, ``no_result``,
``internal``.

Job outcome policy: user cancellation ends ``cancelled`` and deletes every partial
output; a stream-scope failure (server stream error, transport failure, timeout)
ends ``error`` and deletes partial outputs; a stream that completes ends
``result`` when at least one tile succeeded, with failed tiles masked invalid in
the outputs and counted in the message, and ``error`` otherwise (``no_result``; the
message counts the failed tiles and gives the first failed tile's reason).

A tile is ``ok`` only when every output took it (CONTRACTS.md decision 40). When
one writer fails, ``OutputSet.write`` invalidates the tile in every output it
touched and the tile is ``error`` (``write_failed``); when that invalidation fails
too, the outputs cannot be trusted and the job ends ``error`` (``write_failed``)
like a stream-scope failure: the stream is closed and partial outputs are deleted.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, Mapping, Optional, Protocol, Tuple

from ..contracts import JobRequest, TileManifest
from ..core.decode import DecodeError, ResultDecoder
from ..core.logging import get_logger
from ..core.status import EventSink, TileStateTracker
from ..core.tiling import chip_nbytes, crop_to_dest
from .io import OutputInvalidationError, OutputSet
from .prompts import has_geometry, plan_tile_prompts


@dataclass(frozen=True)
class StreamLimits:
    """Negotiated at OpenSession (CONTRACTS.md 2.8)."""

    max_inflight: int
    chunk_bytes: int
    max_tile_bytes: int
    model_cache_hit: bool = False


@dataclass
class TileRequest:
    tile_id: str
    chip: Any
    options: Dict[str, str] = field(default_factory=dict)


@dataclass
class TileResponse:
    tile_id: str
    session_id: str
    output: bytes
    shape: Tuple[int, ...]
    dtype: str
    metadata: Dict[str, str]


class TransportError(RuntimeError):
    """The session or stream failed (gRPC status, server refusal or process failure)."""

    def __init__(self, message: str, *, code: str = "") -> None:
        super().__init__(message)
        self.code = code


class JobConfigError(ValueError):
    """The job cannot run as configured; nothing was sent."""


class TileTransport(Protocol):
    unpack_bundle: Callable[[bytes], Mapping[str, Any]]

    def open(self, manifest: TileManifest, request: JobRequest, *, max_inflight: Optional[int] = None) -> StreamLimits: ...

    def stream(
        self,
        requests: Iterable[TileRequest],
        *,
        on_tile_start: Callable[[str], None],
        cancel_fn: Callable[[], bool],
    ) -> Iterator[TileResponse]: ...

    def interrupt(self) -> None: ...  # any thread: end the active stream now, no session RPC

    def cancel(self, reason: str) -> None: ...  # the job's thread only: interrupt, then CancelSession once

    def close(self) -> str: ...


class JobControl:
    """Cancellation handle shared by the job thread and the UI."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._transport: Optional[TileTransport] = None
        self.reason = ""
        self.outcome: Optional["JobOutcome"] = None  # set by the job's runner when it ends

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def bind(self, transport: TileTransport) -> None:
        with self._lock:
            self._transport = transport
            cancelled = self._event.is_set()
        if cancelled:
            transport.interrupt()

    def cancel(self, reason: str = "cancelled by user") -> None:
        """Mark the job cancelled and end its active stream at once; any thread, no network wait.

        The job's own thread then publishes the terminal event and sends CancelSession and
        CloseSession, in that order (CONTRACTS.md decision 47).
        """

        with self._lock:
            if not self._event.is_set():
                self.reason = reason
                self._event.set()
            transport = self._transport
        if transport is not None:
            transport.interrupt()


@dataclass
class JobOutcome:
    kind: str                      # result | error | cancelled
    outputs: Tuple[Any, ...]
    message: str
    counts: Dict[str, int]
    limits: Optional[StreamLimits]
    close_status: str


def _check_job(request: JobRequest, manifest: TileManifest) -> None:
    if request.operation != "tiled_inference":
        raise JobConfigError(f"operation {request.operation!r} is not a tiled job")
    inp = request.input
    if (manifest.width, manifest.height) != (inp.width, inp.height) or manifest.tiling != request.tiling:
        raise JobConfigError("the tile manifest was not built from this request's input grid and tiling")
    if manifest.geotransform != inp.geotransform:
        raise JobConfigError("the tile manifest geotransform differs from the input grid")
    prompts = request.prompts
    if prompts is not None and (has_geometry(prompts) or prompts.text):
        if inp.dtype != "uint8" or len(inp.bands) != 3:
            raise JobConfigError(
                "SAM prompts need 3-band uint8 chips (rendered RGB, or a native 8-bit RGB raster); "
                f"this input is {len(inp.bands)} band(s) of {inp.dtype}"
            )


def run_tiled_job(
    request: JobRequest,
    manifest: TileManifest,
    *,
    adapter,
    transport: TileTransport,
    emit: Optional[EventSink] = None,
    control: Optional[JobControl] = None,
    max_inflight: Optional[int] = None,
    outputs: Optional[OutputSet] = None,
    clock: Callable[[], float] = time.monotonic,
    logger=None,
) -> JobOutcome:
    """Run one tiled job to its single terminal event. Blocking; call it off the UI thread."""

    log = logger or get_logger(__name__)
    control = control or JobControl()
    tiling = manifest.tiling
    tiles = {t.tile_id: t for t in manifest.tiles}
    tracker = TileStateTracker(
        job_id=manifest.job_id, session_id=manifest.session_id, tile_ids=list(tiles), emit=emit
    )
    tracker.started()
    outputs = outputs or OutputSet(request, manifest)
    limits: Optional[StreamLimits] = None
    stream_error: Optional[Tuple[str, str]] = None
    opened = False
    stream_done = threading.Event()  # releases a request generator still waiting for a slot
    read_lock = threading.Lock()  # the adapter is closed only while no chip read is running

    try:
        _check_job(request, manifest)
        plans = plan_tile_prompts(request.prompts, manifest)
        for tile in manifest.tiles:
            if plans[tile.tile_id].skipped:
                tracker.set_state(tile.tile_id, "cancelled", reason=plans[tile.tile_id].skip_reason)
        to_send = [t for t in manifest.tiles if not plans[t.tile_id].skipped]
        if not to_send:
            raise JobConfigError("no tile has anything to run (every tile was skipped by the prompt policy)")
        if control.cancelled:
            raise _Cancelled()

        limits = transport.open(manifest, request, max_inflight=max_inflight)
        opened = True
        control.bind(transport)
        if control.cancelled:
            raise _Cancelled()
        nbytes = chip_nbytes(tiling, len(request.input.bands), request.input.dtype)
        if limits.max_tile_bytes and nbytes > limits.max_tile_bytes:
            raise JobConfigError(
                f"a {tiling.chip_width}x{tiling.chip_height} chip is {nbytes} bytes, above the server's "
                f"max_tile_bytes {limits.max_tile_bytes}; choose a smaller chip size"
            )
        window = max(1, min(limits.max_inflight or 1, max_inflight or limits.max_inflight or 1))
        decoder = ResultDecoder(
            chip_height=tiling.chip_height,
            chip_width=tiling.chip_width,
            instance_model=request.model.model_class == "ultralytics_yolo",
            unpack_bundle=transport.unpack_bundle,
        )
        slots = threading.Semaphore(window)
        lock = threading.Lock()
        outstanding: Dict[str, Any] = {}
        activity = {"last": clock(), "timed_out": False}
        timeout_s = float(request.provider.timeout_s)

        def generate() -> Iterator[TileRequest]:
            for tile in to_send:
                while not slots.acquire(timeout=0.05):
                    if control.cancelled or stream_done.is_set():
                        return
                with read_lock:
                    if control.cancelled or stream_done.is_set():
                        slots.release()
                        return
                    try:
                        chip, valid = adapter.read_chip(tile, tiling)
                        valid_dest = crop_to_dest(tile, tiling, valid).copy()
                    except Exception as exc:  # noqa: BLE001 - becomes this tile's error
                        slots.release()
                        tracker.set_state(tile.tile_id, "error", reason=f"input read failed: {exc}",
                                          error_code="input_read_failed")
                        continue
                with lock:
                    outstanding[tile.tile_id] = valid_dest
                yield TileRequest(tile.tile_id, chip, dict(plans[tile.tile_id].options))

        def on_tile_start(tile_id: str) -> None:
            with lock:
                if len(outstanding) <= 1:
                    activity["last"] = clock()
            tracker.set_state(tile_id, "in_flight")

        def cancel_fn() -> bool:
            if control.cancelled:
                return True
            with lock:
                if outstanding and clock() - activity["last"] > timeout_s:
                    activity["timed_out"] = True
                    return True
            return False

        responses = transport.stream(generate(), on_tile_start=on_tile_start, cancel_fn=cancel_fn)
        for resp in responses:
            with lock:
                activity["last"] = clock()
            meta = resp.metadata
            if resp.session_id and resp.session_id != manifest.session_id:
                log.warning("ignoring a response for session %s (job session %s)", resp.session_id, manifest.session_id)
                continue
            tile_id = resp.tile_id
            error = meta.get("error")
            if error:
                scope = meta.get("error_scope") or ("tile" if tile_id else "stream")
                code = meta.get("error_code", "")
                if scope == "stream" or not tile_id:
                    stream_error = (f"the server ended the stream: {error}", code or "internal")
                    break
                with lock:
                    known = outstanding.pop(tile_id, None) is not None
                if known:
                    tracker.set_state(tile_id, "error", reason=error, error_code=code)
                    slots.release()
                continue
            with lock:
                valid_dest = outstanding.pop(tile_id, None)
            if valid_dest is None:
                log.warning("ignoring a response for tile %r that is not outstanding", tile_id)
                continue
            try:
                decoded = decoder.decode(output=resp.output, shape=resp.shape, dtype=resp.dtype, metadata=meta)
                outputs.write(tiles[tile_id], decoded, valid_dest)
            except OutputInvalidationError as exc:  # the outputs are inconsistent: the job fails
                tracker.set_state(tile_id, "error", reason=str(exc), error_code="write_failed")
                stream_error = (f"outputs could not be kept consistent: {exc}", "write_failed")
                break
            except DecodeError as exc:
                tracker.set_state(tile_id, "error", reason=f"result not decoded: {exc}", error_code="decode_failed")
            except Exception as exc:  # noqa: BLE001 - writer failure for this tile
                tracker.set_state(tile_id, "error", reason=f"result not written: {exc}", error_code="write_failed")
            else:
                tracker.set_state(tile_id, "ok")
                for output, info in outputs.progress():  # the raster files now hold this tile (decision 51)
                    tracker.output_progress(output, json.dumps(info, sort_keys=True))
            finally:
                slots.release()
        close_stream = getattr(responses, "close", None)
        if close_stream is not None:
            close_stream()  # after a break: end the RPC now, not at garbage collection
        if activity["timed_out"] and not control.cancelled:
            stream_error = (f"no response within {timeout_s:g} s while tiles were outstanding", "timeout")
    except _Cancelled:
        pass
    except JobConfigError as exc:
        stream_error = (str(exc), "invalid_job")
    except TransportError as exc:
        stream_error = (str(exc), exc.code or "transport_failed")
    except Exception as exc:  # noqa: BLE001 - the job still ends with one terminal event
        log.exception("tiled job %s failed", manifest.job_id)
        stream_error = (f"{type(exc).__name__}: {exc}", "internal")
    finally:
        stream_done.set()
        with read_lock:
            try:
                adapter.close()
            except Exception:  # noqa: BLE001
                pass

    close_status = ""
    if control.cancelled:
        reason = control.reason or "cancelled by user"
        tracker.reconcile("cancelled", reason=reason)
        outputs.abort()
        tracker.finish_cancelled(reason)  # the terminal event first: the session calls may wait for a busy server
        if opened:
            transport.cancel(reason)  # CancelSession, then CloseSession: this thread only (decision 47)
        close_status = _close(transport, opened, log)
        return JobOutcome("cancelled", (), reason, tracker.counts(), limits, close_status)
    if stream_error is not None:
        message, code = stream_error
        tracker.reconcile("error", reason=message, error_code=code)
        outputs.abort()
        close_status = _close(transport, opened, log)
        tracker.finish_error(message, code)
        return JobOutcome("error", (), message, tracker.counts(), limits, close_status)

    tracker.reconcile("error", reason="the stream ended without a response for this tile", error_code="no_response")
    close_status = _close(transport, opened, log)
    counts = tracker.counts()
    if counts["ok"] == 0:
        outputs.abort()
        # The tiles' own reasons say why (a refused option, a failed decode); name the first one.
        failed = [tile_id for tile_id in tiles if tracker.state(tile_id) == "error"]
        message = (f"no tile produced a result ({len(failed)} of {len(tiles)} tiles failed); "
                   f"first tile error: {tracker.reason(failed[0])}")
        tracker.finish_error(message, "no_result")
        return JobOutcome("error", (), message, counts, limits, close_status)
    try:
        refs = outputs.finalize()
    except Exception as exc:  # noqa: BLE001
        outputs.abort()
        message = f"outputs could not be finalized: {exc}"
        tracker.finish_error(message, "write_failed")
        return JobOutcome("error", (), message, counts, limits, close_status)
    message = (
        f"{counts['ok']} of {len(tiles)} tiles succeeded; {counts['error']} failed; "
        f"{counts['cancelled']} skipped"
    )
    tracker.finish_result(refs, message)
    return JobOutcome("result", refs, message, counts, limits, close_status)


class _Cancelled(Exception):
    pass


def build_manifest(request: JobRequest, *, session_id: str) -> TileManifest:
    """The authoritative tile manifest of a tiled request (CONTRACTS.md 2.2)."""

    inp = request.input
    return TileManifest.build(
        job_id=request.job_id,
        session_id=session_id,
        crs=inp.crs,
        geotransform=inp.geotransform,
        width=inp.width,
        height=inp.height,
        tiling=request.tiling,
    )


def fail_job(manifest: TileManifest, message: str, *, error_code: str, emit: Optional[EventSink]) -> JobOutcome:
    """Publish a job that could not start: started, every tile error, one terminal error."""

    tracker = TileStateTracker(
        job_id=manifest.job_id, session_id=manifest.session_id,
        tile_ids=[t.tile_id for t in manifest.tiles], emit=emit,
    )
    tracker.started()
    tracker.reconcile("error", reason=message, error_code=error_code)
    tracker.finish_error(message, error_code)
    return JobOutcome("error", (), message, tracker.counts(), None, "")


def cancel_job(manifest: TileManifest, reason: str, *, emit: Optional[EventSink]) -> JobOutcome:
    """Publish a job cancelled before it started: started, every tile cancelled, one terminal cancelled."""

    tracker = TileStateTracker(
        job_id=manifest.job_id, session_id=manifest.session_id,
        tile_ids=[t.tile_id for t in manifest.tiles], emit=emit,
    )
    tracker.started()
    tracker.reconcile("cancelled", reason=reason)
    tracker.finish_cancelled(reason)
    return JobOutcome("cancelled", (), reason, tracker.counts(), None, "")


def _close(transport: TileTransport, opened: bool, log) -> str:
    if not opened:
        return ""
    try:
        return transport.close()
    except Exception as exc:  # noqa: BLE001 - closing is best effort after the stream ended
        log.warning("CloseSession failed: %s", exc)
        return "close_failed"


__all__ = [
    "build_manifest",
    "cancel_job",
    "fail_job",
    "JobConfigError",
    "JobControl",
    "JobOutcome",
    "StreamLimits",
    "TileRequest",
    "TileResponse",
    "TileTransport",
    "TransportError",
    "run_tiled_job",
]
