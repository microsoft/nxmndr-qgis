# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The gRPC session wrapper (inference/streaming.py) against a fake wire-client module.

What the host sends and when: the capability gate, OpenSession fields (caller's
session ID, model spec, wire manifest, requested chunk size, session options),
one StreamPredict with tiles, ids and options aligned, the stream cancelled before
CancelSession, CloseSession at the end, and never a unary Predict. The real
client and server are exercised in tst/integration/pipeline. ``CancelOrderTest``
runs a whole job over this wrapper and forces the race between a cancel on another
thread and the job's own CloseSession.
"""

import threading
import types
import unittest

import _pipeline_support as sup

from nxmndr_qgis.contracts import PromptPoint, PromptSet
from nxmndr_qgis.inference.orchestrator import JobControl, TileRequest, TransportError, run_tiled_job
from nxmndr_qgis.inference.streaming import OPEN_SESSION_ATTEMPTS, GrpcTileSession, model_spec, session_options


class _Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Spec(_Msg):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.metadata = types.SimpleNamespace(items=[], add=lambda **e: self.metadata.items.append(e))
        self.token = ""


FAKE_PB2 = types.SimpleNamespace(
    MODEL_FORMAT_UNSPECIFIED=0, PYTORCH=1, ONNX=2, HUGGINGFACE=3, TORCHHUB=4,
    TaskType=types.SimpleNamespace(Value=lambda name: {"TASK_TYPE_UNSPECIFIED": 0, "CLASSIFICATION": 1,
                                                        "SEGMENTATION": 2, "OBJECT_DETECTION": 3, "EMBEDDING": 4,
                                                        "CUSTOM": 100}[name]),
    ModelSpec=_Spec, TileManifest=_Msg, TransportCaps=_Msg,
)


class FakeError(RuntimeError):
    pass


class FakeCall:
    def __init__(self, log, kw):
        self.log, self.kw = log, kw
        self.cancelled = False

    def cancel(self):
        self.log.append("call.cancel")
        self.cancelled = True

    def __iter__(self):
        ids, opts = iter(self.kw["tile_ids"]), iter(self.kw["tile_options"])
        for sample in self.kw["samples"]:  # the real client's pull order: sample, id, options
            tile_id, options = next(ids), next(opts)
            self.kw["on_tile_start"](tile_id)
            self.log.append(("tile", tile_id, dict(options), float(sample[0, 0, 0])))
            yield _Msg(metadata={"tile_id": tile_id, "session_id": self.kw["session_id"]}, output=b"\x00\x00",
                       shape=[1, 1], dtype="uint16")


def fake_wire(caps=None, open_status="ok"):
    log = []

    class Client:
        instances = []

        def __init__(self, endpoint, timeout=None, max_attempts=3):
            self.endpoint, self.timeout, self.max_attempts = endpoint, timeout, max_attempts
            Client.instances.append(self)

        def capabilities(self):
            log.append("capabilities")
            return dict(caps if caps is not None else {"stream_context_version": "1", "stream_default_chunk_bytes": "4096"})

        def open_session(self, **kw):
            log.append(("open", kw))
            return _Msg(status=open_status, error="nope" if open_status != "ok" else "", max_inflight=3,
                        max_tile_bytes=1 << 20, model_cache_hit=True)

        def stream_predict(self, **kw):
            log.append(("stream", {k: kw[k] for k in ("session_id", "chunk_bytes", "max_inflight")}, self.timeout))
            return FakeCall(log, kw)

        def cancel_session(self, session_id, reason=""):
            log.append(("cancel_session", session_id, reason))

        def close_session(self, session_id, force=False):
            log.append(("close_session", session_id))
            return _Msg(status="closed")

        def predict(self, *a, **k):  # pragma: no cover - must never be called
            raise AssertionError("unary Predict must not be used for tiles")

        def close(self):
            log.append("channel.close")

    client = types.SimpleNamespace(InferenceGrpcClient=Client, InferenceGrpcError=FakeError, inference_pb2=FAKE_PB2)
    bundle = types.SimpleNamespace(unpack_tensor_bundle=lambda b: {})
    return (client, bundle), log, Client


def job(prompts=None, options=None):
    desc = sup.descriptor(32, 32, bands=(1, 2, 3), dtype="uint8")
    req = sup.request(desc, sup.tiling(16), prompts=prompts, options=options)
    return req, sup.build_manifest(req, session_id="sess-42")


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class GrpcTileSessionTest(unittest.TestCase):
    def test_refuses_a_server_without_stream_context_v1(self):
        wire, log, _ = fake_wire(caps={"stream_default_chunk_bytes": "8"})
        session = GrpcTileSession("127.0.0.1:1", timeout_s=5.0, wire=wire)
        req, manifest = job()
        with self.assertRaises(TransportError) as ctx:
            session.open(manifest, req)
        self.assertEqual(ctx.exception.code, "server_incompatible")
        self.assertNotIn("open", [e[0] for e in log if isinstance(e, tuple)])
        self.assertNotIn("close_session", [e[0] for e in log if isinstance(e, tuple)])  # no session ID sent
        self.assertIn("channel.close", log)

    def test_open_sends_the_session_id_spec_manifest_chunk_size_and_options(self):
        wire, log, _ = fake_wire()
        session = GrpcTileSession("127.0.0.1:1", timeout_s=5.0, wire=wire, model_token=lambda: "tok")
        req, manifest = job(prompts=PromptSet(text="roof"), options={"return_confidence": "true"})
        limits = session.open(manifest, req, max_inflight=2)
        _, kw = next(e for e in log if isinstance(e, tuple) and e[0] == "open")
        self.assertEqual(kw["session_id"], "sess-42")
        self.assertEqual((kw["transport"].chunk_bytes, kw["transport"].max_inflight), (4096, 2))
        self.assertEqual(kw["manifest"].total_tiles, 4)
        self.assertEqual((kw["manifest"].tile_w, kw["manifest"].window_w), (16, 16))
        self.assertEqual(kw["options"], {"return_confidence": "true", "task_type": "segmentation",
                                         "sam_text_prompt": "roof"})
        spec = kw["spec"]
        self.assertEqual((spec.format, spec.source, spec.task, spec.token), (2, "/models/identity.onnx", 2, "tok"))
        self.assertEqual((limits.max_inflight, limits.chunk_bytes, limits.max_tile_bytes), (3, 4096, 1 << 20))

    def test_one_stream_with_aligned_tiles_then_cancel_and_close_in_order(self):
        import numpy as np

        wire, log, Client = fake_wire()
        session = GrpcTileSession("127.0.0.1:1", timeout_s=5.0, wire=wire)
        req, manifest = job()
        session.open(manifest, req)
        started = []
        reqs = [TileRequest(f"t{i}", np.full((2, 2, 3), i, np.uint8), {"sam_input_bbox": f"[{i},0,1,1]"})
                for i in range(3)]
        responses = list(session.stream(iter(reqs), on_tile_start=started.append, cancel_fn=lambda: False))
        self.assertEqual([r.tile_id for r in responses], ["t0", "t1", "t2"])
        self.assertEqual(started, ["t0", "t1", "t2"])
        tiles = [e for e in log if isinstance(e, tuple) and e[0] == "tile"]
        self.assertEqual([(t[1], t[2]["sam_input_bbox"], t[3]) for t in tiles],
                         [("t0", "[0,0,1,1]", 0.0), ("t1", "[1,0,1,1]", 1.0), ("t2", "[2,0,1,1]", 2.0)])
        stream = next(e for e in log if isinstance(e, tuple) and e[0] == "stream")
        self.assertEqual(stream[1], {"session_id": "sess-42", "chunk_bytes": 4096, "max_inflight": 3})
        self.assertIsNone(stream[2])                   # the stream has no overall deadline
        self.assertEqual(Client.instances[1].max_attempts, 1)
        session.cancel("user")
        session.cancel("again")                        # idempotent: one CancelSession
        cancels = [e for e in log if e == "call.cancel" or (isinstance(e, tuple) and e[0] == "cancel_session")]
        self.assertEqual(cancels, ["call.cancel", ("cancel_session", "sess-42", "user"), "call.cancel"])
        self.assertEqual(session.close(), "closed")
        self.assertEqual(session.close(), "")
        self.assertEqual(log.count("channel.close"), 2)

    def test_open_failure_is_a_transport_error(self):
        wire, log, _ = fake_wire(open_status="error")
        session = GrpcTileSession("127.0.0.1:1", timeout_s=5.0, wire=wire)
        req, manifest = job()
        with self.assertRaises(TransportError):
            session.open(manifest, req)
        # the server answered OpenSession: it opened nothing, so there is no session to close
        self.assertNotIn(("close_session", "sess-42"), log)

    def test_model_spec_and_session_options_mapping(self):
        req, _ = job(prompts=PromptSet(points=(PromptPoint(1.0, 2.0, 1),)))
        spec = model_spec(FAKE_PB2, req.model)
        self.assertEqual((spec.name, spec.model_class, spec.version), ("identity.onnx", "", ""))
        # geometric prompts are per tile, never session options
        self.assertEqual(session_options(req), {"task_type": "segmentation"})


JOB_THREAD = "nxmndr-job"
HOLD_LIMIT_S = 10.0  # bound on every wait below, so a regression fails instead of hanging


class _SessionServer:
    """The backend's close rule for one session (backend ``server.py`` CancelSession and
    CloseSession, ``model_cache.close_session``): the first close of an open session records its
    reason, and every later CancelSession or CloseSession answers that reason."""

    def __init__(self, events):
        self._lock = threading.Lock()
        self._events = events
        self.state = {}
        self.served = []  # (rpc, sending thread, terminal event already published), in serving order
        self.close_served = threading.Event()

    def serve(self, rpc, session_id, reason):
        terminal = any(e.kind in ("result", "error", "cancelled") for e in self._events.events)
        with self._lock:
            self.served.append((rpc, threading.current_thread().name, terminal))
            state = self.state.get(session_id, "unknown")
            if state == "open":
                self.state[session_id] = reason
            return self.state.get(session_id, "unknown")


def racing_wire(server):
    """A wire client whose server holds the first tile, and whose network delivers a CancelSession
    sent by any thread but the job's only after the job's CloseSession was served: the order the
    case study recorded when the canceller and the job each sent one of the two."""

    entered = threading.Event()

    class Call:
        def __init__(self, kw):
            self.kw = kw
            self.cancelled = threading.Event()

        def cancel(self):
            self.cancelled.set()

        def __iter__(self):
            next(iter(self.kw["samples"]))  # the client's pull order: sample, then id
            self.kw["on_tile_start"](next(iter(self.kw["tile_ids"])))
            entered.set()
            self.cancelled.wait(HOLD_LIMIT_S)  # no response until the call is cancelled
            return
            yield

    class Client:
        def __init__(self, endpoint, timeout=None, max_attempts=3):
            pass

        def capabilities(self):
            return {"stream_context_version": "1", "stream_default_chunk_bytes": "4096"}

        def open_session(self, *, session_id, **kw):
            server.state[session_id] = "open"
            return _Msg(status="ok", error="", max_inflight=3, max_tile_bytes=1 << 20, model_cache_hit=False)

        def stream_predict(self, **kw):
            return Call(kw)

        def cancel_session(self, session_id, reason=""):
            if threading.current_thread().name != JOB_THREAD:
                server.close_served.wait(HOLD_LIMIT_S)  # in transit until the job's CloseSession is served
            return _Msg(status=server.serve("CancelSession", session_id, "cancelled"))

        def close_session(self, session_id, force=False):
            try:
                return _Msg(status=server.serve("CloseSession", session_id, "closed"))
            finally:
                server.close_served.set()

        def close(self):
            pass

    client = types.SimpleNamespace(InferenceGrpcClient=Client, InferenceGrpcError=FakeError, inference_pb2=FAKE_PB2)
    bundle = types.SimpleNamespace(unpack_tensor_bundle=lambda b: {})
    return (client, bundle), entered


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class CancelOrderTest(unittest.TestCase):
    """After a user cancel only the job's thread talks to the session, CancelSession
    before CloseSession, so the session always ends ``cancelled``. Before this ordering, the
    canceller's thread sent CancelSession while the job's thread sent CloseSession, and when the
    server served CloseSession first the session ended ``closed`` (case study case (c), 3 in 400
    loops)."""

    def test_a_cancel_from_another_thread_still_ends_the_session_cancelled(self):
        import numpy as np

        events = sup.EventLog()
        server = _SessionServer(events)
        wire, entered = racing_wire(server)
        session = GrpcTileSession("127.0.0.1:1", timeout_s=5.0, wire=wire)
        req, manifest = job()
        control, result = JobControl(), {}

        def work():
            result["outcome"] = run_tiled_job(
                req, manifest, adapter=sup.MemoryAdapter(req.input, np.zeros((32, 32, 3), np.uint8)),
                transport=session, emit=events, control=control, outputs=sup.MemoryOutputs().output_set(req, manifest))

        worker = threading.Thread(target=work, name=JOB_THREAD)
        worker.start()
        self.assertTrue(entered.wait(HOLD_LIMIT_S))
        control.cancel("user pressed cancel")  # from this thread, like JobRunner's cancel thread
        worker.join(HOLD_LIMIT_S)
        self.assertFalse(worker.is_alive())
        outcome = result["outcome"]
        self.assertEqual((outcome.kind, outcome.close_status), ("cancelled", "cancelled"))
        self.assertEqual(events.terminal().kind, "cancelled")
        # the terminal event is published before either call, which may wait for a busy server
        self.assertEqual(server.served, [("CancelSession", JOB_THREAD, True), ("CloseSession", JOB_THREAD, True)])


DEADLINE_EXCEEDED = types.SimpleNamespace(name="DEADLINE_EXCEEDED")  # stands in for grpc.StatusCode.DEADLINE_EXCEEDED


class CodedError(FakeError):
    """The wire client's InferenceGrpcError: the message and the gRPC status code."""

    def __init__(self, message, *, code=None):
        super().__init__(message)
        self.code = code


def deadline_wire(deadlines):
    """fake_wire whose first ``deadlines`` OpenSession calls fail with DEADLINE_EXCEEDED, as a server
    load slower than the provider timeout makes them fail."""

    (client, bundle), log, Client = fake_wire()

    class SlowOpenClient(Client):
        def open_session(self, **kw):
            if sum(1 for e in log if isinstance(e, tuple) and e[0] == "open") < deadlines:
                log.append(("open", kw))
                raise CodedError("Deadline Exceeded", code=DEADLINE_EXCEEDED)
            return super().open_session(**kw)

    client.InferenceGrpcClient = SlowOpenClient
    return (client, bundle), log


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class OpenSessionDeadlineTest(unittest.TestCase):
    """The wire client retries only UNAVAILABLE, so the session sends OpenSession again itself when
    its deadline passes: the server goes on loading after the deadline, and OpenSession with the same
    session ID joins that load. When the open fails, the host sends CloseSession for that ID."""

    def test_a_deadline_then_success_opens_the_session_with_the_same_id(self):
        wire, log = deadline_wire(1)
        session = GrpcTileSession("127.0.0.1:1", timeout_s=5.0, wire=wire)
        req, manifest = job()
        limits = session.open(manifest, req)
        opens = [e[1] for e in log if isinstance(e, tuple) and e[0] == "open"]
        self.assertEqual([kw["session_id"] for kw in opens], ["sess-42", "sess-42"])
        self.assertEqual(opens[0], opens[1])
        self.assertEqual((limits.max_inflight, limits.max_tile_bytes), (3, 1 << 20))

    def test_a_third_deadline_fails_the_job(self):
        import numpy as np

        self.assertEqual(OPEN_SESSION_ATTEMPTS, 3)
        wire, log = deadline_wire(3)
        session = GrpcTileSession("127.0.0.1:1", timeout_s=5.0, wire=wire)
        req, manifest = job()
        events = sup.EventLog()
        outcome = run_tiled_job(
            req, manifest, adapter=sup.MemoryAdapter(req.input, np.zeros((32, 32, 3), np.uint8)),
            transport=session, emit=events, outputs=sup.MemoryOutputs().output_set(req, manifest))
        self.assertEqual((outcome.kind, events.terminal().error_code), ("error", "transport_failed"))
        self.assertIn("Deadline Exceeded", outcome.message)
        opens = [e[1] for e in log if isinstance(e, tuple) and e[0] == "open"]
        self.assertEqual([kw["session_id"] for kw in opens], ["sess-42"] * 3)
        self.assertNotIn("stream", [e[0] for e in log if isinstance(e, tuple)])
        self.assertEqual([e for e in log if isinstance(e, tuple) and e[0] == "close_session"],
                         [("close_session", "sess-42")])

    def test_a_failed_open_closes_its_session_with_one_short_call(self):
        # A session the server bound after the client's last deadline keeps its model pinned until
        # the server's idle expiry unless the host closes it.
        wire, log = deadline_wire(3)
        session = GrpcTileSession("127.0.0.1:1", timeout_s=60.0, wire=wire)
        req, manifest = job()
        with self.assertRaises(TransportError) as ctx:
            session.open(manifest, req)
        self.assertIn("Deadline Exceeded", str(ctx.exception))
        self.assertEqual(log[-3:], [("close_session", "sess-42"), "channel.close", "channel.close"])
        control, cleanup = wire[0].InferenceGrpcClient.instances
        self.assertEqual(control.timeout, 60.0)
        self.assertIsNotNone(cleanup.timeout)
        self.assertLess(cleanup.timeout, control.timeout)
        self.assertEqual(cleanup.max_attempts, 1)

    def test_a_refused_open_sends_no_close(self):
        # A refusal (here INVALID_ARGUMENT, as for a model class the chip size does not fit) is the
        # server's answer that it opened nothing; only a call without an answer may leave a session.
        (client, bundle), log, Client = fake_wire()

        class RefusingClient(Client):
            def open_session(self, **kw):
                log.append(("open", kw))
                raise CodedError("does not fit", code=types.SimpleNamespace(name="INVALID_ARGUMENT"))

        client.InferenceGrpcClient = RefusingClient
        session = GrpcTileSession("127.0.0.1:1", timeout_s=60.0, wire=(client, bundle))
        req, manifest = job()
        with self.assertRaises(TransportError) as ctx:
            session.open(manifest, req)
        self.assertIn("does not fit", str(ctx.exception))
        self.assertEqual(len([e for e in log if isinstance(e, tuple) and e[0] == "open"]), 1)
        self.assertNotIn("close_session", [e[0] for e in log if isinstance(e, tuple)])

    def test_a_failing_close_keeps_the_open_error(self):
        wire, log = deadline_wire(3)

        def unreachable(client, session_id, force=False):
            log.append(("close_session", session_id))
            raise CodedError("failed to connect", code=types.SimpleNamespace(name="UNAVAILABLE"))

        wire[0].InferenceGrpcClient.close_session = unreachable
        session = GrpcTileSession("127.0.0.1:1", timeout_s=60.0, wire=wire)
        req, manifest = job()
        with self.assertRaises(TransportError) as ctx:
            session.open(manifest, req)
        self.assertIn("Deadline Exceeded", str(ctx.exception))
        self.assertIn(("close_session", "sess-42"), log)
        self.assertEqual(log.count("channel.close"), 2)


if __name__ == "__main__":
    unittest.main()
