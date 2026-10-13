# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared helpers for the pipeline tests (chunk 3). Runs under the dev venv and under
QGIS's own Python.

Registers the plugin's ``src/`` as package ``nxmndr_qgis`` without executing
``src/__init__.py`` (which imports the UI), the same way the runtime tests do, so
relative imports resolve exactly as inside QGIS.

``FakeTransport`` plays the wire client and the server: the request iterator is
consumed on its own thread (as gRPC does), tiles are "sent" through a window of
``max_inflight`` outstanding tiles with ``on_tile_start`` before each, and a
scripted server answers each tile, by default with an identity model (the chip's
first band). Test doubles only; they never import grpc or nxmndr.
"""

import os
import queue
import sys
import threading
import types

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")
PKG = "nxmndr_qgis"
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if PKG not in sys.modules:
    _pkg = types.ModuleType(PKG)
    _pkg.__path__ = [SRC]
    sys.modules[PKG] = _pkg

import importlib.util  # noqa: E402

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
HAVE_GDAL = importlib.util.find_spec("osgeo") is not None
HAVE_RASTERIO = importlib.util.find_spec("rasterio") is not None

from nxmndr_qgis.contracts import (  # noqa: E402
    InputDescriptor,
    JobRequest,
    ModelSelection,
    ProviderConfig,
    TilingSpec,
)
from nxmndr_qgis.inference.orchestrator import (  # noqa: E402
    StreamLimits,
    TileResponse,
    TransportError,
    build_manifest,
)

GT_NORTH_UP = (1000.0, 2.0, 0.0, 5000.0, 0.0, -2.0)


def coordinate_code(height, width, dtype="float32"):
    """Band values that name their own pixel: row * width + col."""

    import numpy as np

    rows, cols = np.mgrid[0:height, 0:width]
    return (rows * width + cols).astype(dtype)


def descriptor(width, height, *, bands=(1,), dtype="float32", gt=GT_NORTH_UP, nodata=None, mode="native",
               uri="memory://synthetic", crs="EPSG:3857"):
    return InputDescriptor(
        mode=mode, source_uri=uri, provider_key="gdal", crs=crs, geotransform=gt,
        width=width, height=height, bands=bands, dtype=dtype, nodata=nodata,
    )


def request(input_desc, tiling, *, output_dir="/tmp/nxmndr-test-out", prompts=None, options=None,
            timeout_s=30.0, model_class="", job_id="job0001abcd"):
    return JobRequest(
        job_id=job_id,
        operation="tiled_inference",
        output_dir=output_dir,
        model=ModelSelection(source_kind="local", locator="/models/identity.onnx", format="onnx",
                             task="segmentation", model_class=model_class),
        provider=ProviderConfig(provider_id="remote-test", compute_kind="remote", timeout_s=timeout_s,
                                endpoint="127.0.0.1:1"),
        input=input_desc,
        tiling=tiling,
        prompts=prompts,
        options=dict(options or {"task_type": "segmentation"}),
    )


def tiling(chip, window=None):
    w = window or chip
    return TilingSpec(chip_width=chip, chip_height=chip, window_width=w, window_height=w, stride_x=w, stride_y=w)


class MemoryAdapter:
    """RasterSourceAdapter over an in-memory ``[H, W, bands]`` array (same padding rules)."""

    def __init__(self, desc, array, valid=None):
        import numpy as np

        self.desc = desc
        self.array = array if array.ndim == 3 else array[:, :, None]
        self.valid = valid if valid is not None else np.ones(self.array.shape[:2], dtype=bool)
        self.reads = 0
        self.closed = False
        self.read_threads = set()

    def describe(self):
        return self.desc

    def read_chip(self, tile, tiling):
        import numpy as np

        from nxmndr_qgis.core.adapters import fill_value

        self.reads += 1
        self.read_threads.add(threading.get_ident())
        chip = np.full((tiling.chip_height, tiling.chip_width, self.array.shape[2]), fill_value(self.desc),
                       dtype=self.desc.dtype)
        mask = np.zeros((tiling.chip_height, tiling.chip_width), dtype=bool)
        rw = tile.read_window
        oc, orow = tile.read_offset
        chip[orow:orow + rw.height, oc:oc + rw.width] = self.array[rw.row_off:rw.row_off + rw.height,
                                                                   rw.col_off:rw.col_off + rw.width]
        mask[orow:orow + rw.height, oc:oc + rw.width] = self.valid[rw.row_off:rw.row_off + rw.height,
                                                                   rw.col_off:rw.col_off + rw.width]
        return chip, mask

    def close(self):
        self.closed = True


def identity_server(chip, tile_id, options):
    """Default scripted server: a float32 segmentation 'mask' equal to the chip's first band."""

    import numpy as np

    out = np.ascontiguousarray(chip[:, :, 0].astype(np.float32))
    return {"output": out.tobytes(), "shape": out.shape, "dtype": "float32",
            "metadata": {"result_type": "raw", "payload_format": "raw"}}


def bundle_server(*, embeddings=False):
    """Scripted server for the output-consistency tests (W1): an NPZ bundle per tile with a ``mask``
    (class = tile column + 1), its ``confidence`` (0.25 + 0.5 x column) and, when asked, ``embeddings``."""

    import numpy as np

    def server(chip, tile_id, options):
        col = int(tile_id.split("_c")[1])
        shape = chip.shape[:2]
        arrays = {"mask": np.full(shape, col + 1, np.uint16), "confidence": np.full(shape, 0.25 + 0.5 * col, np.float32)}
        if embeddings:
            arrays["embeddings"] = np.full((1, 4), col, np.float32)
        payload = np.frombuffer(pack_npz(**arrays), np.uint8)
        return {"output": payload.tobytes(), "shape": payload.shape, "dtype": "uint8",
                "metadata": {"payload_format": "npz", "result_type": "segmentation_mask",
                             "bundle_keys": ",".join(sorted(arrays))}}

    return server


class FakeTransport:
    """Scripted TileTransport; see the module docstring."""

    def __init__(self, server=identity_server, *, max_inflight=4, max_tile_bytes=0, session_status="closed",
                 open_error=None, stream_error_after=None, before_response=None, unpack_bundle=None,
                 session_id=None):
        self.server = server
        self.limits = StreamLimits(max_inflight=max_inflight, chunk_bytes=1 << 20, max_tile_bytes=max_tile_bytes)
        self.session_status = session_status
        self.open_error = open_error
        self.stream_error_after = stream_error_after
        self.before_response = before_response
        self.unpack_bundle = unpack_bundle or _unpack_npz
        self.events = []
        self.sent = []
        self.options_seen = {}
        self.peak_outstanding = 0
        self.cancel_reasons = []
        self.opened = None
        self.closed = False
        self._session_id = session_id
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def open(self, manifest, request, *, max_inflight=None):
        self.events.append("open")
        if self.open_error:
            raise self.open_error
        self.opened = (manifest, request, max_inflight)
        self._session_id = self._session_id or manifest.session_id
        limit = min(self.limits.max_inflight, max_inflight or self.limits.max_inflight)
        self.limits = StreamLimits(limit, self.limits.chunk_bytes, self.limits.max_tile_bytes)
        return self.limits

    def stream(self, requests, *, on_tile_start, cancel_fn):
        self.events.append("stream")
        window = threading.Semaphore(self.limits.max_inflight)
        responses = queue.Queue()
        outstanding = [0]
        stop = threading.Event()

        def sender():
            try:
                for req in requests:
                    while not window.acquire(timeout=0.01):
                        if self._cancel.is_set() or stop.is_set():
                            return
                    if self._cancel.is_set() or stop.is_set():
                        return
                    on_tile_start(req.tile_id)
                    with self._lock:
                        outstanding[0] += 1
                        self.peak_outstanding = max(self.peak_outstanding, outstanding[0])
                        self.sent.append(req.tile_id)
                        self.options_seen[req.tile_id] = dict(req.options)
                    responses.put(("tile", req))
            except BaseException as exc:  # noqa: BLE001 - surfaced from iteration like the real client
                responses.put(("error", exc))
            finally:
                responses.put(("end", None))

        threading.Thread(target=sender, daemon=True).start()
        answered = 0
        try:
            while True:
                if cancel_fn():
                    self._cancel.set()
                    return
                try:
                    kind, item = responses.get(timeout=0.01)
                except queue.Empty:
                    continue
                if kind == "error":
                    raise item
                if kind == "end":  # every tile queued before it has been answered
                    return
                req = item
                if self.before_response:
                    self.before_response(req.tile_id)
                if cancel_fn():
                    self._cancel.set()
                    return
                if self.stream_error_after is not None and answered >= self.stream_error_after:
                    yield TileResponse("", self._session_id, b"", (), "", {
                        "error": "scripted stream failure", "error_scope": "stream", "error_code": "internal",
                        "session_id": self._session_id})
                    return
                result = self.server(req.chip, req.tile_id, req.options)
                meta = dict(result.get("metadata") or {})
                meta.setdefault("tile_id", req.tile_id)
                meta.setdefault("session_id", self._session_id)
                with self._lock:
                    outstanding[0] -= 1
                window.release()
                answered += 1
                yield TileResponse(meta.get("tile_id", ""), meta.get("session_id", ""), result.get("output", b""),
                                   tuple(result.get("shape", ())), result.get("dtype", ""), meta)
        finally:
            stop.set()

    def interrupt(self):
        self.events.append("interrupt")
        self._cancel.set()

    def cancel(self, reason):
        self.events.append("cancel")
        self.cancel_reasons.append(reason)
        self._cancel.set()

    def close(self):
        self.events.append("close")
        self.closed = True
        return "cancelled" if self._cancel.is_set() else self.session_status


def _unpack_npz(payload):
    import io

    import numpy as np

    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def pack_npz(**arrays):
    import io

    import numpy as np

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def output_name(path):
    """``prediction``, ``confidence``, ``detections`` or ``embeddings``: the output an OutputSet path is for."""

    return os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[-1]


def inject_faults(writer, name, *, fail_write=None, fail_invalidate=()):
    """Make one output writer fail on purpose (W1 regression tests; any writer: memory, GDAL, OGR).

    ``fail_write`` maps an output name to tile IDs: that writer's first ``write``/``add``
    of each of those tiles lands and then raises ``OSError``, like a writer that fails half
    way, so its own window needs invalidating too (a later write of the tile, such as
    GdalRasterWriter's invalidation, succeeds). ``fail_invalidate`` names outputs whose
    ``invalidate`` raises.
    """

    tiles = set((fail_write or {}).get(name, ()))
    if tiles:
        method = "write" if hasattr(writer, "write") else "add"
        original = getattr(writer, method)

        def failing(tile, *args, **kwargs):
            original(tile, *args, **kwargs)
            tile_id = getattr(tile, "tile_id", tile)
            if tile_id in tiles:
                tiles.discard(tile_id)
                raise OSError(f"injected {name} write failure on tile {tile_id}")

        setattr(writer, method, failing)
    if name in fail_invalidate:
        def broken(tile):
            raise OSError(f"injected {name} invalidation failure on tile {tile.tile_id}")

        writer.invalidate = broken
    return writer


def faulty(factory, **faults):
    """A writer factory whose writers get ``inject_faults(writer, output_name(path), **faults)``."""

    def make(path, **kwargs):
        return inject_faults(factory(path, **kwargs), output_name(path), **faults)

    return make


class MemoryOutputs:
    """Writer factories for OutputSet that keep everything in memory; ``faults`` go to ``inject_faults``."""

    def __init__(self, **faults):
        self.rasters = {}
        self.vectors = {}
        self.embeddings = {}
        self.faults = faults

    def raster(self, path, **kwargs):
        from nxmndr_qgis.core.tiling import MemoryRasterWriter

        writer = inject_faults(MemoryRasterWriter(path, **kwargs), output_name(path), **self.faults)
        self.rasters[os.path.basename(path)] = writer
        return writer

    def vector(self, path, **kwargs):
        writer = inject_faults(_MemoryVector(path), output_name(path), **self.faults)
        self.vectors[os.path.basename(path)] = writer
        return writer

    def embedding(self, path, **kwargs):
        writer = inject_faults(_MemoryEmbeddings(path), output_name(path), **self.faults)
        self.embeddings[os.path.basename(path)] = writer
        return writer

    def raster_named(self, name):
        """The raster writer of output ``name`` (``prediction``, ``confidence``)."""

        (writer,) = [w for path, w in self.rasters.items() if output_name(path) == name]
        return writer

    def output_set(self, req, manifest):
        from nxmndr_qgis.inference.io import OutputSet

        return OutputSet(req, manifest, raster_writer=self.raster, vector_writer=self.vector,
                         embedding_writer=self.embedding)


class _MemoryVector:
    def __init__(self, path):
        self.path = path
        self.features = []
        self.finalized = self.aborted = False

    def add(self, tile_id, polygons):
        self.features.extend((tile_id,) + tuple(p) for p in polygons)

    def invalidate(self, tile):
        self.features = [f for f in self.features if f[0] != tile.tile_id]

    def finalize(self):
        self.finalized = True
        return self.path

    def abort(self):
        self.aborted = True


class _MemoryEmbeddings:
    def __init__(self, path):
        self.path = path
        self.tiles = {}
        self.finalized = self.aborted = False

    def add(self, tile, embeddings):
        self.tiles[tile.tile_id] = embeddings

    def invalidate(self, tile):
        self.tiles.pop(tile.tile_id, None)

    def finalize(self):
        self.finalized = True
        return self.path

    def abort(self):
        self.aborted = True


class EventLog:
    """Collects JobEvents; checks seq order on the fly."""

    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def __call__(self, event):
        with self.lock:
            if self.events:
                assert event.seq == self.events[-1].seq + 1, (self.events[-1].seq, event.seq)
            self.events.append(event)

    def tile_states(self):
        return [(e.tile_id, e.tile_state) for e in self.events if e.kind == "tile_state"]

    def terminal(self):
        terminals = [e for e in self.events if e.kind in ("result", "error", "cancelled")]
        assert len(terminals) == 1, [e.kind for e in terminals]
        return terminals[0]


__all__ = [
    "EventLog",
    "FakeTransport",
    "GT_NORTH_UP",
    "HAVE_GDAL",
    "HAVE_NUMPY",
    "HAVE_RASTERIO",
    "MemoryAdapter",
    "MemoryOutputs",
    "TransportError",
    "build_manifest",
    "bundle_server",
    "coordinate_code",
    "descriptor",
    "faulty",
    "identity_server",
    "inject_faults",
    "output_name",
    "pack_npz",
    "request",
    "tiling",
]
