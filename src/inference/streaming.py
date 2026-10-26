# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""One tiled gRPC session with an nxmndr server (the local worker or a remote host).

Lifecycle (CONTRACTS.md 2.3 and 2.8): ``Capabilities`` (the server
must advertise ``stream_context_version = "1"``; the host refuses older servers
rather than sending options they would drop), ``OpenSession`` with the caller's
session ID, the model spec, the wire manifest, the requested chunk size and the
session options, then one ``StreamPredict`` for the whole job, then
``CloseSession``. ``interrupt`` cancels the active stream from any thread and
sends nothing; ``cancel``, from the job's thread only, interrupts and then sends
``CancelSession``, before ``close`` sends ``CloseSession``. Sent in that order from one
thread, ``CancelSession`` is served first, so a cancelled session never ends ``closed``.
A failed ``OpenSession`` is followed by one short ``CloseSession`` for its session ID.
There is no unary ``Predict`` fallback and no HTTP session route.

The wire client (``nxmndr.client``, the generated stubs and ``nxmndr.tensor_bundle``)
comes from the ``nxmndr-wire`` distribution in the host-deps directory. It is
imported here, at first use, never on the plugin-load path (CONTRACTS.md 1.4, 1.5).

Chunk size: the host requests exactly the server's ``stream_default_chunk_bytes``
and sends chunks of that size; OpenSession does not echo it (CONTRACTS.md 2.8).
Outstanding tiles: the server's negotiated ``max_inflight``, optionally lowered
by the caller. Control calls use ``ProviderConfig.timeout_s`` as their deadline
(OpenSession, which may wait for a cold load, gets up to ``OPEN_SESSION_ATTEMPTS``
of them); the stream itself has no overall deadline (a large job may run for
hours), and the pipeline cancels it after ``timeout_s`` without a response instead.

Transport: the configured endpoint goes to both
wire clients (control and stream) unchanged, and its scheme selects the transport
there: ``https://`` is TLS with the default root certificates, ``http://``,
``grpc://`` and a bare ``host:port`` (the local worker's loopback endpoint, or a
remote provider saved without a scheme) are plaintext. This module has no TLS
logic of its own; it only refuses an https endpoint when the installed wire
client predates that rule, since such a client would dial it in plaintext.
"""

from __future__ import annotations

import collections
import os
import threading
from typing import Any, Callable, Dict, Iterable, Iterator, Optional

from ..contracts import JobRequest, ModelSelection, TileManifest
from ..contracts.tiles import STREAM_CONTEXT_CAPABILITY, STREAM_CONTEXT_VERSION
from .orchestrator import StreamLimits, TileRequest, TileResponse, TransportError
from .prompts import session_prompt_options


class HostRuntimeMissing(RuntimeError):
    """grpcio, protobuf or the nxmndr wire client is not importable in QGIS."""


INSTALL_HINT = (
    "Install the host dependencies (grpcio, protobuf and the nxmndr-wire client) with "
    "scripts/install_host_deps.py using QGIS's own Python, then restart QGIS."
)

# OpenSession attempts while its deadline (ProviderConfig.timeout_s) passes. A cold load on the
# server (a model download, a large checkpoint on slow storage) can outlast the deadline and goes
# on after it. OpenSession is idempotent: the same session ID joins the running load, so another
# attempt waits for that load instead of failing the job. 3 is the wire client's max_attempts
# default, as many attempts as the client made itself while it still retried DEADLINE_EXCEEDED
# (it now retries only UNAVAILABLE).
OPEN_SESSION_ATTEMPTS = 3
# Deadline of the one CloseSession sent for a session whose OpenSession failed. The call is
# bookkeeping on the server and answers at once when the server is reachable; the bound only limits
# how long an unreachable server delays the job's error. 5 s is a fixed allowance, not a measured need.
ABANDONED_SESSION_CLOSE_TIMEOUT_S = 5.0
# OpenSession outcomes that are not the server's answer: the call may have reached the server and
# its load may still create the session. Any other status is the server saying it opened nothing
# (a refused model, a reserved session ID, a failed load), so there is no session to close.
OPEN_SESSION_NO_ANSWER_CODES = frozenset({"DEADLINE_EXCEEDED", "UNAVAILABLE", "CANCELLED", "UNKNOWN", "ABORTED"})


def load_wire_client():
    """``(nxmndr.client, nxmndr.tensor_bundle)``, after appending the host-deps directory."""

    from .. import host_deps

    host_deps.activate()
    try:
        from nxmndr import client, tensor_bundle
    except ImportError as exc:
        raise HostRuntimeMissing(f"The nxmndr gRPC client is not available in QGIS ({exc}). {INSTALL_HINT}") from exc
    return client, tensor_bundle


_FORMATS = ("", "pytorch", "onnx", "huggingface", "torchhub")
_TASKS = {
    "": "TASK_TYPE_UNSPECIFIED",
    "classification": "CLASSIFICATION",
    "segmentation": "SEGMENTATION",
    "object_detection": "OBJECT_DETECTION",
    "embedding": "EMBEDDING",
    "custom": "CUSTOM",
}


def model_spec(pb2, selection: ModelSelection, *, token: str = ""):
    """``inference_pb2.ModelSpec`` for a ModelSelection (the server loads and pins it at OpenSession)."""

    fmt = {
        "": pb2.MODEL_FORMAT_UNSPECIFIED,
        "pytorch": pb2.PYTORCH,
        "onnx": pb2.ONNX,
        "huggingface": pb2.HUGGINGFACE,
        "torchhub": pb2.TORCHHUB,
    }[selection.format]
    spec = pb2.ModelSpec(
        format=fmt,
        name=os.path.basename(selection.locator.rstrip("/\\")) or selection.locator,
        source=selection.locator,
        model_class=selection.model_class,
        task=pb2.TaskType.Value(_TASKS[selection.task]),
        version=selection.revision,
    )
    for key, value in sorted(selection.source_metadata.items()):
        spec.metadata.add(key=key, value=value)
    if token:
        spec.token = token
    return spec


def session_options(request: JobRequest) -> Dict[str, str]:
    """``OpenSessionRequest.options``: the request options, the task and the text prompt."""

    options = dict(request.options)
    if "task_type" not in options and request.model is not None and request.model.task:
        options["task_type"] = request.model.task
    options.update(session_prompt_options(request.prompts))
    return options


class _AlignedTiles:
    """Feeds ``stream_predict``'s three aligned iterables from one TileRequest iterator.

    The wire client pulls one sample, then its tile id, then its options
    (``StreamPredictCall._requests``); the id is read without consuming and the
    options consume the pending request.
    """

    def __init__(self, requests: Iterable[TileRequest]) -> None:
        self._requests = iter(requests)
        self._pending: collections.deque = collections.deque()

    def samples(self) -> Iterator[Any]:
        for request in self._requests:
            self._pending.append(request)
            yield request.chip
            request.chip = None  # the client holds its own reference until the tile is sent

    def tile_ids(self) -> Iterator[str]:
        while True:
            yield self._pending[0].tile_id

    def tile_options(self) -> Iterator[Dict[str, str]]:
        while True:
            yield self._pending.popleft().options


class GrpcTileSession:
    """``TileTransport`` over nxmndr gRPC (see the module docstring)."""

    def __init__(
        self,
        endpoint: str,
        *,
        timeout_s: float,
        model_token: Optional[Callable[[], str]] = None,
        wire: Optional[tuple] = None,
    ) -> None:
        if not endpoint:
            raise TransportError("no gRPC endpoint for this provider", code="transport_failed")
        self.endpoint = endpoint
        self._timeout_s = float(timeout_s)
        self._model_token = model_token
        client_module, tensor_bundle = wire or load_wire_client()
        if endpoint.strip().lower().startswith("https://") and not hasattr(client_module, "parse_endpoint"):
            raise TransportError(
                f"The installed nxmndr wire client predates TLS endpoints and would contact {endpoint} "
                f"without TLS. {INSTALL_HINT}",
                code="transport_failed",
            )
        self._client_module = client_module
        self.unpack_bundle = tensor_bundle.unpack_tensor_bundle
        self._control = client_module.InferenceGrpcClient(endpoint, timeout=self._timeout_s)
        self._streamer = None
        self._call = None
        self._lock = threading.Lock()
        self._session_id = ""
        self._open_refused = False  # the server answered OpenSession with a refusal: it opened nothing
        self._cancelled = False
        self._cancel_sent = False
        self._closed = False
        self._limits: Optional[StreamLimits] = None
        self.capabilities: Dict[str, str] = {}

    # ------------------------------------------------------------------ TileTransport

    def open(self, manifest: TileManifest, request: JobRequest, *, max_inflight: Optional[int] = None) -> StreamLimits:
        try:
            return self._open(manifest, request, max_inflight)
        except BaseException:
            self._close_abandoned_session()
            self._control.close()  # close() is not called after a failed open; release the channel now
            raise

    def _open(self, manifest: TileManifest, request: JobRequest, max_inflight: Optional[int]) -> StreamLimits:
        client = self._client_module
        pb2 = client.inference_pb2
        caps = self._rpc(self._control.capabilities)
        self.capabilities = dict(caps)
        if caps.get(STREAM_CONTEXT_CAPABILITY) != STREAM_CONTEXT_VERSION:
            raise TransportError(
                f"The nxmndr server at {self.endpoint} does not implement tiled sessions v1 "
                f"(Capabilities {STREAM_CONTEXT_CAPABILITY}={caps.get(STREAM_CONTEXT_CAPABILITY)!r}); "
                "update the server to the matching nxmndr version.",
                code="server_incompatible",
            )
        try:
            chunk_bytes = int(caps["stream_default_chunk_bytes"])
        except (KeyError, ValueError) as exc:
            raise TransportError("the server did not publish stream_default_chunk_bytes", code="server_incompatible") from exc
        token = self._model_token() if self._model_token else ""
        self._session_id = manifest.session_id
        self._open_refused = False
        response = self._rpc(
            lambda: self._open_session(
                session_id=manifest.session_id,
                spec=model_spec(pb2, request.model, token=token),
                manifest=pb2.TileManifest(**manifest.to_wire_manifest()),
                transport=pb2.TransportCaps(streaming=True, max_inflight=int(max_inflight or 0),
                                            chunk_bytes=chunk_bytes),
                options=session_options(request),
            )
        )
        if response.status != "ok":
            self._open_refused = True  # the server answered: it opened nothing
            raise TransportError(f"OpenSession failed: {response.error or response.status}", code="transport_failed")
        self._limits = StreamLimits(
            max_inflight=int(response.max_inflight),
            chunk_bytes=chunk_bytes,
            max_tile_bytes=int(response.max_tile_bytes),
            model_cache_hit=bool(response.model_cache_hit),
        )
        return self._limits

    def stream(
        self,
        requests: Iterable[TileRequest],
        *,
        on_tile_start: Callable[[str], None],
        cancel_fn: Callable[[], bool],
    ) -> Iterator[TileResponse]:
        if self._limits is None:
            raise TransportError("stream() before open()", code="internal")
        client = self._client_module
        aligned = _AlignedTiles(requests)
        with self._lock:
            if self._cancelled:
                return
            # No deadline on the stream (see the module docstring); one attempt only.
            self._streamer = client.InferenceGrpcClient(self.endpoint, timeout=None, max_attempts=1)
            self._call = self._streamer.stream_predict(
                session_id=self._session_id,
                samples=aligned.samples(),
                tile_ids=aligned.tile_ids(),
                tile_options=aligned.tile_options(),
                chunk_bytes=self._limits.chunk_bytes,
                max_inflight=self._limits.max_inflight,
                cancel_fn=cancel_fn,
                on_tile_start=on_tile_start,
            )
            call = self._call
        try:
            for resp in call:
                meta = dict(resp.metadata)
                yield TileResponse(
                    tile_id=meta.get("tile_id", ""),
                    session_id=meta.get("session_id", ""),
                    output=bytes(resp.output),
                    shape=tuple(int(d) for d in resp.shape),
                    dtype=resp.dtype,
                    metadata=meta,
                )
        except client.InferenceGrpcError as exc:
            raise TransportError(f"StreamPredict failed: {exc}", code="transport_failed") from exc

    def interrupt(self) -> None:
        """End the active stream now, from any thread; no RPC. A later ``stream`` yields nothing."""

        with self._lock:
            self._cancelled = True
            call = self._call
        if call is not None:
            call.cancel()  # ends the stream here at once, even when open streams hold every server handler thread

    def cancel(self, reason: str) -> None:
        """``interrupt``, then ``CancelSession`` once. The job's thread only, before ``close``.

        A second thread's CancelSession could reach the server after this thread's
        CloseSession and the session would end ``closed``.
        """

        self.interrupt()
        with self._lock:
            first = not self._cancel_sent
            self._cancel_sent = True
        if first and self._session_id:
            try:
                self._control.cancel_session(self._session_id, reason=reason)
            except Exception:  # noqa: BLE001 - best effort; the stream is already cancelled
                pass

    def close(self) -> str:
        """CloseSession (its status: ``closed``, or ``cancelled``/``disconnected``/``failed``) and channels."""

        with self._lock:
            if self._closed:
                return ""
            self._closed = True
        status = ""
        try:
            if self._session_id:
                status = self._control.close_session(self._session_id).status
        except self._client_module.InferenceGrpcError as exc:
            status = f"close_failed: {exc}"
        finally:
            for c in (self._control, self._streamer):
                if c is not None:
                    c.close()
        return status

    # ------------------------------------------------------------------ helpers

    def _close_abandoned_session(self) -> None:
        """CloseSession for a session ID sent in an OpenSession that failed.

        The server goes on with a load after the client's deadline and then keeps the session,
        with its model pinned, until its idle expiry; this releases it now. Nothing is sent when
        the server refused the OpenSession (OPEN_SESSION_NO_ANSWER_CODES): it opened nothing. One attempt on a
        channel of its own with a short deadline (the control channel's deadline is the provider
        timeout, and it retries UNAVAILABLE); any failure is ignored, so the open's error stays
        the job's error. A load that is still running when this call arrives binds the session
        afterwards: the server keeps no record of a close for a session it has not bound yet.
        """

        if not self._session_id or self._open_refused:
            return
        cleanup = None
        try:
            cleanup = self._client_module.InferenceGrpcClient(
                self.endpoint, timeout=ABANDONED_SESSION_CLOSE_TIMEOUT_S, max_attempts=1
            )
            cleanup.close_session(self._session_id)
        except Exception:  # noqa: BLE001 - best effort; the open's error is the one reported
            pass
        finally:
            if cleanup is not None:
                cleanup.close()

    def _open_session(self, **fields):
        """OpenSession; sent again with the same fields while its deadline passes (OPEN_SESSION_ATTEMPTS)."""

        for attempt in range(1, OPEN_SESSION_ATTEMPTS + 1):
            try:
                return self._control.open_session(**fields)
            except self._client_module.InferenceGrpcError as exc:
                code = getattr(getattr(exc, "code", None), "name", "")
                if code != "DEADLINE_EXCEEDED" or attempt == OPEN_SESSION_ATTEMPTS:
                    self._open_refused = bool(code) and code not in OPEN_SESSION_NO_ANSWER_CODES
                    raise

    def _rpc(self, fn):
        try:
            return fn()
        except self._client_module.InferenceGrpcError as exc:
            raise TransportError(f"{exc} (gRPC {getattr(exc, 'code', '')})", code="transport_failed") from exc


__all__ = [
    "GrpcTileSession",
    "HostRuntimeMissing",
    "INSTALL_HINT",
    "load_wire_client",
    "model_spec",
    "session_options",
]
