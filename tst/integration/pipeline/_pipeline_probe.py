# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""In-QGIS probe for the tiled pipeline (chunk 3). Standard library only at import.

Staged by test_pipeline_qgis_app.py as the ``__init__.py`` of a copy of the plugin's
``src/`` (package ``nxmndr_pipeline_probe``) and run inside the QGIS application by
chunk 7's ``import_firewall`` scenario: the ``import`` phase imports this module,
the ``tiled_run`` phase calls ``run()``, and the scenario then records which
forbidden modules are loaded (``contracts.host.runtime_tiled_forbidden``). The
staged copy replaces only the plugin's own ``src/__init__.py`` (with this probe);
``src/widgets/__init__.py`` and every pipeline module are the real ones.

``run()`` reads the job named by ``NXMNDR_PIPELINE_PROBE_JOB``, runs the requested
cases through the production code (JobRunner, the QGIS task, the GDAL adapter, the
gRPC session, the output writers, the main-thread layer attach) and writes facts to
``job["result"]``. pytest makes the assertions.
"""

import json
import os
import sys
import threading
import time
import traceback

_PKG = __name__


def run():
    with open(os.environ["NXMNDR_PIPELINE_PROBE_JOB"]) as fh:
        job = json.load(fh)
    result = {"cases": {}}

    def save():
        tmp = job["result"] + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        os.replace(tmp, job["result"])

    try:
        result["environment"] = _environment()
        save()
        for case in job["cases"]:
            t0 = time.time()
            try:
                result["cases"][case] = {"ok": True, "data": CASES[case](job)}
            except Exception as exc:  # noqa: BLE001 - recorded for pytest
                result["cases"][case] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                                         "traceback": traceback.format_exc()[-6000:]}
            result["cases"][case]["seconds"] = round(time.time() - t0, 2)
            save()
        result["after"] = _after_modules()
    finally:
        save()


# --------------------------------------------------------------------------- helpers

def _mod(name):
    import importlib

    return importlib.import_module(f"{_PKG}.{name}")


def _environment():
    import numpy

    host_deps = _mod("host_deps")
    host_deps.activate()
    import grpc
    from google import protobuf

    import nxmndr
    from qgis.core import Qgis

    return {
        "qgis_version": Qgis.QGIS_VERSION,
        "numpy_version": numpy.__version__,
        "numpy_file": numpy.__file__,
        "grpc_version": grpc.__version__,
        "grpc_file": grpc.__file__,
        "protobuf_version": protobuf.__version__,
        "nxmndr_file": nxmndr.__file__,
        "host_deps": host_deps.status(),
        "sys_executable": sys.executable,
    }


def _after_modules():
    contracts_host = _mod("contracts.host")
    from qgis.PyQt.QtCore import PYQT_VERSION_STR

    binding = contracts_host.qt_binding_for(PYQT_VERSION_STR)
    return {
        "forbidden_after_tiled_run": contracts_host.forbidden_loaded(sys.modules, contracts_host.runtime_tiled_forbidden(binding)),
        "rasterio_loaded": "rasterio" in sys.modules,
        "PIL_loaded": "PIL" in sys.modules,
        "numpy_version": sys.modules["numpy"].__version__,
    }


def _pump(predicate, timeout_s):
    from qgis.PyQt.QtCore import QCoreApplication

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    QCoreApplication.processEvents()
    return predicate()


def _write_coordinate_raster(path, width, height, gt, *, bands=1, dtype="float32"):
    import numpy as np
    from osgeo import gdal, osr

    rows, cols = np.mgrid[0:height, 0:width]
    code = (rows * width + cols).astype(dtype)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    gtype = {"float32": gdal.GDT_Float32, "uint8": gdal.GDT_Byte}[dtype]
    ds = gdal.GetDriverByName("GTiff").Create(path, width, height, bands, gtype, options=["TILED=YES"])
    ds.SetGeoTransform(gt)
    ds.SetProjection(srs.ExportToWkt())
    for b in range(bands):
        ds.GetRasterBand(b + 1).WriteRaster(0, 0, width, height, np.ascontiguousarray(code).tobytes())
    ds = None
    return code


def _read_band(path, band=1):
    import numpy as np
    from osgeo import gdal

    ds = gdal.Open(path)
    b = ds.GetRasterBand(band)
    dtype = {gdal.GDT_Float32: np.float32, gdal.GDT_UInt16: np.uint16, gdal.GDT_Byte: np.uint8,
             gdal.GDT_UInt32: np.uint32}[b.DataType]
    w, h = ds.RasterXSize, ds.RasterYSize
    data = np.frombuffer(b.ReadRaster(0, 0, w, h), dtype=dtype).reshape(h, w)
    mask = np.frombuffer(b.GetMaskBand().ReadRaster(0, 0, w, h), dtype=np.uint8).reshape(h, w) > 0
    info = {"gt": list(ds.GetGeoTransform()), "size": [w, h], "wkt_equal": None}
    ds = None
    return data, mask, info


def _request(job, desc, tiling, *, provider, model_path, job_id, prompts=None):
    contracts = _mod("contracts")
    return contracts.JobRequest(
        job_id=job_id,
        operation="tiled_inference",
        output_dir=os.path.join(job["work_dir"], job_id),
        model=contracts.ModelSelection(source_kind="local", locator=model_path, format="onnx", task="segmentation"),
        provider=provider,
        input=desc,
        tiling=tiling,
        prompts=prompts,
        options={},  # no task_type: the identity output comes back raw (float32 values)
    )


class _Recorder:
    """Main-thread slot for JobRunner.job_event; notes what the main thread saw and when."""

    def __init__(self, runner, *, on_event=None):
        self.runner = runner
        self.events = []
        self.terminal = None
        self.on_event = on_event
        self.layers = []
        self.attach_error = None
        self.provisional = {}  # output path -> layer shown while the job ran (decision 51)
        contracts = _mod("contracts")
        self.guard = contracts.JobEventGuard(runner.manifest.job_id)
        self.accepted = 0
        runner.job_event.connect(self.slot)

    def slot(self, event):
        from qgis.PyQt.QtCore import QThread
        from qgis.core import QgsApplication

        accepted = self.guard.accept(event)
        self.accepted += int(accepted)
        self.events.append({
            "seq": event.seq, "kind": event.kind, "tile_id": event.tile_id, "tile_state": event.tile_state,
            "message": event.message, "error_code": event.error_code, "t": time.time(), "accepted": accepted,
            "main_thread": QThread.currentThread() is QgsApplication.instance().thread(),
            "task_outcome_set": self.runner.control.outcome is not None,
        })
        if event.is_terminal and accepted:
            self.terminal = event
            if event.kind == "result":
                try:
                    io = _mod("inference.io")
                    self.layers = io.attach_job_outputs(event.outputs, name_prefix=f"probe {event.job_id[:6]}",
                                                        provisional=self.provisional)
                except Exception as exc:  # noqa: BLE001
                    self.attach_error = f"{type(exc).__name__}: {exc}"
        if self.on_event is not None:
            self.on_event(event)


def _show_progressively(holder, facts, window):
    """``(on_event, hold)``: ``on_event`` does on the main thread what the inference view does with the first
    output_progress (decision 51): it adds the layer while the job runs and notes what a fresh GDAL handle
    reads from the file then. ``hold``, the runner's job-thread ``emit``, pauses the job (and so the stream)
    after it published that event until ``on_event`` is done: a loopback job outruns the main thread."""

    released = threading.Event()

    def hold(event):
        if event.kind == "output_progress" and not facts.get("held"):
            facts["held"] = True
            facts["released_in_time"] = released.wait(30.0)

    def on_event(event):
        if event.kind != "output_progress" or "layer" in facts:
            return
        try:
            _note(event)
        finally:
            released.set()

    def _note(event):
        import numpy as np
        from osgeo import gdal

        io = _mod("inference.io")
        rec = holder["rec"]
        task_running = rec.runner.control.outcome is None
        (output,) = event.outputs
        layer = io.attach_provisional_output(output, json.loads(event.message), name_prefix=f"probe {event.job_id[:6]}")
        rec.provisional[output.path] = layer
        data, mask, _ = _read_band(output.path)
        ds = gdal.Open(output.path)
        partial = ds.GetMetadataItem("NXMNDR_PARTIAL")
        ds = None
        col, row, code = window
        h, w = code.shape
        facts.update(
            layer=layer,
            task_running=task_running,
            message=json.loads(event.message),
            first_tile_values=sorted(int(v) for v in np.unique(code)),
            role=output.role,
            layer_source_is_output=layer.source() == output.path,
            layer_valid=layer.isValid(),
            partial=partial,
            first_tile_equal=bool(np.array_equal(data[row:row + h, col:col + w], code)),
            first_tile_valid=bool(mask[row:row + h, col:col + w].all()),
            valid_fraction=float(mask.mean()),
        )

    return on_event, hold


def _run_job(request, *, endpoint_resolver, timeout_s=120.0, max_inflight=None, on_event=None, holder=None, emit=None):
    worker = _mod("widgets.inference_worker")
    runner = worker.JobRunner(request, endpoint_resolver=endpoint_resolver, max_inflight=max_inflight)
    rec = _Recorder(runner, on_event=on_event)
    if holder is not None:
        holder["rec"] = rec
    runner.start(emit)
    finished = _pump(lambda: rec.terminal is not None and runner.outcome is not None, timeout_s)
    _pump(lambda: False, 0.2)  # anything late would arrive now
    return runner, rec, finished


def _summarize(runner, rec, finished):
    outcome = runner.outcome
    first_ok = next((i for i, e in enumerate(rec.events) if e["tile_state"] == "ok"), None)
    states = {}
    pending_at_first_ok = None
    for i, e in enumerate(rec.events):
        if i == first_ok:
            pending_at_first_ok = sum(1 for tid in (t.tile_id for t in runner.manifest.tiles)
                                      if states.get(tid, "pending") == "pending" and tid != e["tile_id"])
        if e["kind"] == "tile_state":
            states[e["tile_id"]] = e["tile_state"]
    return {
        "finished": finished,
        "kind": outcome.kind if outcome else None,
        "message": outcome.message if outcome else None,
        "counts": outcome.counts if outcome else None,
        "close_status": outcome.close_status if outcome else None,
        "limits": vars(outcome.limits) if outcome and outcome.limits else None,
        "outputs": [{"path": o.path, "role": o.role, "metadata": dict(o.metadata)} for o in (outcome.outputs if outcome else ())],
        "terminal_kind": rec.terminal.kind if rec.terminal else None,
        "events": len(rec.events),
        "events_accepted": rec.accepted,
        "late_events": sum(1 for e in rec.events if not e["accepted"]),
        "all_on_main_thread": all(e["main_thread"] for e in rec.events),
        "first_ok_index": first_ok,
        "pending_when_first_ok_delivered": pending_at_first_ok,
        "first_ok_delivered_before_task_finished": (
            first_ok is not None and not rec.events[first_ok]["task_outcome_set"]),
        "final_states": states,
        "layers": [{"name": lyr.name(), "valid": lyr.isValid(), "crs": lyr.crs().authid(),
                    "props": {k: lyr.customProperty(k) for k in ("nxmndr_job_id", "nxmndr_input_mode")}}
                   for lyr in rec.layers],
        "attach_error": rec.attach_error,
        "tiles": len(runner.manifest.tiles),
    }


# --------------------------------------------------------------------------- cases

def case_streaming(job):
    """Remote and local runs of one coordinate-coded job, incremental delivery, cancellation."""

    import numpy as np
    from qgis.core import QgsProject

    adapters = _mod("core.adapters")
    contracts = _mod("contracts")
    worker = _mod("widgets.inference_worker")
    runtime = _mod("runtime")

    out = {}
    width, height = 90, 70
    gt = (440720.0, 60.0, 8.0, 3751320.0, 5.0, -60.0)  # rotated and skewed
    raster = os.path.join(job["work_dir"], "coded.tif")
    code = _write_coordinate_raster(raster, width, height, gt)
    desc = adapters.describe_gdal_source(raster)
    tiling = contracts.TilingSpec(chip_width=32, chip_height=32, window_width=16, window_height=16,
                                  stride_x=16, stride_y=16)
    remote = contracts.ProviderConfig(provider_id="remote-test", compute_kind="remote", timeout_s=120.0,
                                      endpoint=job["remote_endpoint"])
    model = job["models"]["float32"]

    def check_output(summary):
        path = summary["outputs"][0]["path"]
        data, mask, info = _read_band(path)
        return {"identity": bool(np.array_equal(data, code)), "mask_all_valid": bool(mask.all()),
                "gt_equal": info["gt"] == list(gt), "size": info["size"]}, data

    layers_before = len(QgsProject.instance().mapLayers())
    # remote, one tile at a time so delivery order is observable; the result layer is shown from the
    # first output_progress on, as the inference view does (decision 51)
    req = _request(job, desc, tiling, provider=remote, model_path=model, job_id="remote0001")
    holder, progressive = {}, {}
    show, hold = _show_progressively(holder, progressive, (0, 0, code[:16, :16]))
    runner, rec, finished = _run_job(req, endpoint_resolver=worker.resolve_endpoint, max_inflight=1, holder=holder,
                                     on_event=show, emit=hold)
    out["remote"] = _summarize(runner, rec, finished)
    out["remote"]["check"], remote_data = check_output(out["remote"])
    out["layers_added_by_remote"] = len(QgsProject.instance().mapLayers()) - layers_before
    layer = progressive.pop("layer", None)
    progressive["same_layer_at_end"] = bool(rec.layers) and layer is not None and rec.layers[0] is layer
    progressive["output_progress_events"] = sum(1 for e in rec.events if e["kind"] == "output_progress")
    out["remote"]["progressive"] = progressive

    # cancellation after the first ok reaches the main thread
    layers_before = len(QgsProject.instance().mapLayers())
    req = _request(job, desc, tiling, provider=remote, model_path=model, job_id="cancel0001")
    holder = {}

    def cancel_on_first_ok(event):
        if event.kind == "tile_state" and event.tile_state == "ok" and "done" not in holder:
            holder["done"] = True
            holder["runner"].cancel("probe cancel")

    worker_mod = worker
    runner = worker_mod.JobRunner(req, endpoint_resolver=worker.resolve_endpoint, max_inflight=1)
    holder["runner"] = runner
    rec = _Recorder(runner, on_event=cancel_on_first_ok)
    runner.start()
    finished = _pump(lambda: rec.terminal is not None and runner.outcome is not None, 120.0)
    _pump(lambda: False, 0.5)
    out["cancel"] = _summarize(runner, rec, finished)
    out["cancel"]["output_dir_files"] = sorted(os.listdir(req.output_dir)) if os.path.isdir(req.output_dir) else []
    out["layers_added_by_cancel"] = len(QgsProject.instance().mapLayers()) - layers_before

    # local: chunk 2's supervisor starts the isolated worker; same pipeline, its endpoint
    settings = runtime.RuntimeSettings(worker_python=job["worker_python"], worker_source_dir=job["worker_source_dir"],
                                       model_cache_dir=os.path.join(job["work_dir"], "models"), max_cores=1)
    from qgis.PyQt.QtCore import QCoreApplication  # noqa: F401  (Qt transport needs the app)

    qt = _mod("runtime.qt")
    signals = qt.SupervisorSignals()
    spec_dir = os.path.join(job["work_dir"], "worker-work")
    # nxmndr's registry and caches stay in the test dir (NXMNDR_* reaches the worker's scrubbed environment)
    worker_env = dict(os.environ, HOME=job["worker_home"], NXMNDR_CACHE_DIR=job["worker_cache_dir"])
    supervisor = runtime.WorkerSupervisor(
        lambda: runtime.build_launch_spec(settings, work_dir=spec_dir, parent_env=worker_env)[0],
        qt.QProcessTransport, qt.QtScheduler(), listener=signals,
        timeouts=runtime.Timeouts(startup_s=180.0),
    )
    supervisor.start()
    ready = _pump(lambda: supervisor.state in (runtime.READY, runtime.FAILED), 200.0)
    out["local_worker_state"] = supervisor.state
    out["local_worker_error"] = str(supervisor.error) if supervisor.error else None
    try:
        if ready and supervisor.state == runtime.READY:
            out["local_worker_numpy"] = supervisor.ready_info.numpy_version
            out["local_worker_caps"] = dict(supervisor.ready_info.capabilities)
            local = contracts.ProviderConfig(provider_id="local", compute_kind="local", timeout_s=120.0)
            req = _request(job, desc, tiling, provider=local, model_path=model, job_id="local00001")
            runner, rec, finished = _run_job(
                req, endpoint_resolver=lambda p: worker.resolve_endpoint(p, supervisor))
            out["local"] = _summarize(runner, rec, finished)
            out["local"]["check"], local_data = check_output(out["local"])
            out["local_equals_remote"] = bool(np.array_equal(local_data, remote_data))
        # local job while no worker is ready: an actionable error, no silent fallback
        idle = contracts.ProviderConfig(provider_id="local", compute_kind="local", timeout_s=5.0)
        req = _request(job, desc, tiling, provider=idle, model_path=model, job_id="nolocal001")
        runner, rec, finished = _run_job(req, endpoint_resolver=lambda p: worker.resolve_endpoint(p, None))
        out["no_worker"] = _summarize(runner, rec, finished)
    finally:
        out["local_worker_stopped"] = supervisor.stop(60.0) if hasattr(supervisor, "stop") else None
        _pump(lambda: supervisor.state in (runtime.IDLE, runtime.FAILED), 30.0)
        out["local_worker_final_state"] = supervisor.state
    return out


def case_capture(job):
    """Rendered input: capture georeferencing (plan item 20) and the display path within one pixel."""

    import numpy as np
    from osgeo import gdal, osr
    from qgis.core import QgsCoordinateReferenceSystem, QgsMultiBandColorRenderer, QgsRasterLayer
    from qgis.gui import QgsMapCanvas
    from qgis.PyQt.QtGui import QColor
    from qgis.PyQt.QtWidgets import QApplication

    canvas_mod = _mod("widgets.canvas")
    adapters = _mod("core.adapters")
    contracts = _mod("contracts")
    worker = _mod("widgets.inference_worker")

    out = {}
    size = 200
    path = os.path.join(job["work_dir"], "rgb.tif")
    rows, cols = np.mgrid[0:size, 0:size]
    source = np.stack([cols.astype(np.uint8), rows.astype(np.uint8), ((rows // 16 + cols // 16) % 256).astype(np.uint8)], -1)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(3857)
    src_gt = (1000000.0, 10.0, 0.0, 5000000.0, 0.0, -10.0)
    ds = gdal.GetDriverByName("GTiff").Create(path, size, size, 3, gdal.GDT_Byte)
    ds.SetGeoTransform(src_gt)
    ds.SetProjection(srs.ExportToWkt())
    for b in range(3):
        ds.GetRasterBand(b + 1).WriteRaster(0, 0, size, size, np.ascontiguousarray(source[..., b]).tobytes())
    ds = None
    layer = QgsRasterLayer(path, "probe_rgb")
    layer.setRenderer(QgsMultiBandColorRenderer(layer.dataProvider(), 1, 2, 3))

    # A canvas with its default frame (the plan item 20 case): the widget grab is
    # larger than the map output size.
    canvas = QgsMapCanvas()
    canvas.setPreviewJobsEnabled(False)
    canvas.setParallelRenderingEnabled(False)
    canvas.setCanvasColor(QColor(255, 255, 255))
    canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
    canvas.resize(size + 40, size + 20)
    canvas.show()
    QApplication.processEvents()
    canvas.setLayers([layer])
    canvas.setExtent(layer.extent())
    canvas.refresh()
    _pump(lambda: not canvas.isDrawing(), 10.0)
    ms = canvas.mapSettings()
    out["output_size"] = [ms.outputSize().width(), ms.outputSize().height()]
    out["grab_size"] = [canvas.grab().size().width(), canvas.grab().size().height()]
    out["widget_size"] = [canvas.width(), canvas.height()]

    def compare(capture):
        data, _, info = _read_band(capture["path"])
        cds = gdal.Open(capture["path"])
        w, h = cds.RasterXSize, cds.RasterYSize
        rgb = np.stack([np.frombuffer(cds.GetRasterBand(b).ReadRaster(0, 0, w, h), np.uint8).reshape(h, w)
                        for b in (1, 2, 3)], -1)
        gt = cds.GetGeoTransform()
        cds = None
        # map each capture pixel centre to its source pixel through both geotransforms
        rr, cc = np.mgrid[0:h, 0:w]
        x = gt[0] + (cc + 0.5) * gt[1]
        y = gt[3] + (rr + 0.5) * gt[5]
        scol = np.floor((x - src_gt[0]) / src_gt[1]).astype(int)
        srow = np.floor((y - src_gt[3]) / src_gt[5]).astype(int)
        inside = (scol >= 1) & (scol < size - 1) & (srow >= 1) & (srow < size - 1)
        dc = rgb[..., 0].astype(int) - scol
        dr = rgb[..., 1].astype(int) - srow
        return {
            "size": [w, h], "gt": list(gt), "pixels_compared": int(inside.sum()),
            "max_col_error_px": int(np.abs(dc[inside]).max()) if inside.any() else None,
            "max_row_error_px": int(np.abs(dr[inside]).max()) if inside.any() else None,
            "pixel_size": [gt[1], -gt[5]],
        }, rgb

    cap = canvas_mod.render_capture(canvas, os.path.join(job["work_dir"], "viewport.tif"), "viewport_full")
    out["viewport"], _ = compare(cap)
    extent = ms.visibleExtent()
    out["expected_pixel_size"] = [extent.width() / ms.outputSize().width(), extent.height() / ms.outputSize().height()]
    # the pre-rebuild georeferencing: extent divided by the widget grab size
    out["grab_pixel_size"] = [extent.width() / out["grab_size"][0], extent.height() / out["grab_size"][1]]

    ok, method = canvas_mod.capture_canvas_image(canvas, os.path.join(job["work_dir"], "legacy_api.png"))
    from qgis.PyQt.QtGui import QImage

    img = QImage(os.path.join(job["work_dir"], "legacy_api.png"))
    out["capture_canvas_image"] = {"ok": ok, "method": method, "size": [img.width(), img.height()]}

    cap1024 = canvas_mod.render_capture(canvas, os.path.join(job["work_dir"], "center.tif"), "center_1024", size=256)
    out["center"], _ = compare(cap1024)

    # a rendered-input job: the u8 identity model returns the red channel (source column)
    desc = adapters.describe_gdal_source(cap["path"], mode="rendered", bands=(1, 2, 3), dtype="uint8")
    tiling = contracts.TilingSpec(chip_width=64, chip_height=64, window_width=64, window_height=64,
                                  stride_x=64, stride_y=64)
    remote = contracts.ProviderConfig(provider_id="remote-test", compute_kind="remote", timeout_s=120.0,
                                      endpoint=job["remote_endpoint"])
    req = _request(job, desc, tiling, provider=remote, model_path=job["models"]["uint8"], job_id="render0001")
    runner, rec, finished = _run_job(req, endpoint_resolver=worker.resolve_endpoint)
    out["rendered_job"] = _summarize(runner, rec, finished)
    if out["rendered_job"]["outputs"]:
        pred, mask, info = _read_band(out["rendered_job"]["outputs"][0]["path"])
        _, rgb = compare(cap)
        out["rendered_job"]["prediction_equals_red_channel"] = bool(np.array_equal(pred, rgb[..., 0].astype(pred.dtype)))
        out["rendered_job"]["gt_equals_capture"] = info["gt"] == list(cap["geotransform"])
    return out


def case_families(job):
    """Result families over the real server: labels + confidence, detections, embeddings."""

    import numpy as np
    from osgeo import gdal, osr
    from qgis.core import QgsProject

    adapters = _mod("core.adapters")
    contracts = _mod("contracts")
    worker = _mod("widgets.inference_worker")

    size, block = 64, 16
    rows, cols = np.mgrid[0:size, 0:size]
    labels = ((rows // block) % 2 + 2 * ((cols // block) % 2)).astype(np.uint8)
    path = os.path.join(job["work_dir"], "blocks.tif")
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    ds = gdal.GetDriverByName("GTiff").Create(path, size, size, 3, gdal.GDT_Byte)
    ds.SetGeoTransform((500000.0, 1.0, 0.0, 4000000.0, 0.0, -1.0))
    ds.SetProjection(srs.ExportToWkt())
    for b in range(3):
        ds.GetRasterBand(b + 1).WriteRaster(0, 0, size, size, labels.tobytes())
    ds = None
    desc = adapters.describe_gdal_source(path)
    tiling = contracts.TilingSpec(chip_width=32, chip_height=32, window_width=32, window_height=32, stride_x=32, stride_y=32)
    remote = contracts.ProviderConfig(provider_id="remote-test", compute_kind="remote", timeout_s=120.0,
                                      endpoint=job["remote_endpoint"])
    out = {}
    for name, options in (
        ("segmentation", {"task_type": "segmentation", "return_confidence": "true"}),
        ("detection", {"task_type": "object_detection"}),
        ("embedding", {"task_type": "embedding"}),
    ):
        req = _request(job, desc, tiling, provider=remote, model_path=job["models"]["uint8"], job_id=f"{name[:6]}0001")
        req = contracts.JobRequest.from_dict(dict(req.to_dict(), options=options))
        before = len(QgsProject.instance().mapLayers())
        runner, rec, finished = _run_job(req, endpoint_resolver=worker.resolve_endpoint)
        summary = _summarize(runner, rec, finished)
        summary["layers_added"] = len(QgsProject.instance().mapLayers()) - before
        summary["layer_types"] = [type(lyr).__name__ for lyr in rec.layers]
        summary["renderers"] = [lyr.renderer().type() if hasattr(lyr, "renderer") and lyr.renderer() else None
                                for lyr in rec.layers]
        if name == "segmentation" and summary["outputs"]:
            pred, mask, info = _read_band(summary["outputs"][0]["path"])
            conf, cmask, _ = _read_band(summary["outputs"][1]["path"])
            summary["labels_equal"] = bool(np.array_equal(pred, labels))
            summary["pred_dtype"] = str(pred.dtype)
            summary["confidence_range"] = [float(conf.min()), float(conf.max())]
        if name == "detection":
            summary["feature_counts"] = [lyr.featureCount() for lyr in rec.layers]
        if name == "embedding" and summary["outputs"]:
            summary["embedding_files"] = sorted(os.listdir(summary["outputs"][0]["path"]))
        out[name] = summary

    # The DelineateAnything stand-in (the backend's YOLO double): one instance per non-zero block.
    from qgis.PyQt.QtGui import QColor

    io = _mod("inference.io")
    yolo = contracts.ModelSelection(source_kind="local", locator=job["models"]["yolo"], format="pytorch",
                                    task="segmentation", model_class="ultralytics_yolo")
    req = _request(job, desc, tiling, provider=remote, model_path=job["models"]["yolo"], job_id="instan0001")
    req = contracts.JobRequest.from_dict(dict(req.to_dict(), model=yolo.to_dict(), options={"task_type": "segmentation"}))
    before = len(QgsProject.instance().mapLayers())
    runner, rec, finished = _run_job(req, endpoint_resolver=worker.resolve_endpoint)
    summary = _summarize(runner, rec, finished)
    summary["layers_added"] = len(QgsProject.instance().mapLayers()) - before
    summary["renderers"] = [lyr.renderer().type() if lyr.renderer() else None for lyr in rec.layers]
    if summary["outputs"]:
        pred, _mask, _info = _read_band(summary["outputs"][0]["path"])
        summary["instance_ids"] = sorted(int(v) for v in np.unique(pred) if v)
    if rec.layers and summary["renderers"][0] == "paletted":
        summary["classes"] = [[int(c.value), list(c.color.getRgb())] for c in rec.layers[0].renderer().classes()]
        hues = io.instance_hues(req.job_id, len(summary["classes"]) - 1)
        summary["expected_classes"] = [[value, list(QColor.fromHsv(hue, 166, 242).getRgb())]
                                       for value, hue in enumerate(hues, start=1)]
    out["instances"] = summary
    return out


class _FakeToolbar:
    """The SAM toolbar's data surface (point/box storage in canvas map coordinates)."""

    class _Text:
        def __init__(self, text):
            self._text = text

        def text(self):
            return self._text

    class _Points:
        def __init__(self, points, labels):
            self._points, self._labels = points, labels

        def get_points_and_labels(self):
            import numpy as np

            return np.array(self._points, dtype=float), np.array(self._labels, dtype=np.uint8)

    class _Box:
        def __init__(self, box):
            self._box = box

        def get_bbox(self):
            return self._box

    def __init__(self, text, points, labels, box):
        self.text_input = self._Text(text)
        self.point_storage = self._Points(points, labels)
        self.bbox_storage = self._Box(box)


class _Checked:
    def __init__(self, checked):
        self._checked = checked

    def isChecked(self):
        return self._checked


def case_builder(job):
    """InferenceJobMixin.build_job_request on real layers and a real canvas (native and rendered input)."""

    import logging

    import numpy as np
    from osgeo import gdal, osr
    from qgis.core import (QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsPointXY, QgsProject,
                           QgsRasterLayer, QgsRectangle)
    from qgis.gui import QgsMapCanvas
    from qgis.PyQt.QtWidgets import QApplication

    contracts = _mod("contracts")
    job_mixin = _mod("widgets.inference_job")
    orchestrator = _mod("inference.orchestrator")
    registry = _mod("provider_registry")
    # The builder takes ProviderConfig from the provider registry (chunk 5's provider_config).
    registry.set_provider_registry(registry.ProviderRegistry([
        registry.ProviderRecord(id="remote-a", label="A", is_remote=True, endpoint="127.0.0.1:65000"),
    ]))

    def raster(name, bands, dtype):
        path = os.path.join(job["work_dir"], name)
        w, h = 300, 200
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(32611)
        gtype = {"uint8": gdal.GDT_Byte, "uint16": gdal.GDT_UInt16}[dtype]
        ds = gdal.GetDriverByName("GTiff").Create(path, w, h, bands, gtype)
        ds.SetGeoTransform((500000.0, 10.0, 0.0, 4000000.0, 0.0, -10.0))
        ds.SetProjection(srs.ExportToWkt())
        data = (np.arange(w * h).reshape(h, w) % 200).astype(dtype)
        for b in range(bands):
            ds.GetRasterBand(b + 1).WriteRaster(0, 0, w, h, data.tobytes())
        ds = None
        layer = QgsRasterLayer(path, name)
        QgsProject.instance().addMapLayer(layer)
        return layer

    ms16 = raster("ms16.tif", 4, "uint16")
    rgb8 = raster("rgb8.tif", 3, "uint8")
    canvas = QgsMapCanvas()
    canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
    canvas.resize(320, 240)
    canvas.show()
    QApplication.processEvents()
    canvas.setLayers([ms16])
    to3857 = QgsCoordinateTransform(ms16.crs(), canvas.mapSettings().destinationCrs(), QgsProject.instance())
    view = to3857.transformBoundingBox(QgsRectangle(500400.0, 3998800.0, 501200.0, 3999600.0))
    canvas.setExtent(view)
    canvas.refresh()
    _pump(lambda: not canvas.isDrawing(), 10.0)

    class Iface:
        def mapCanvas(self):
            return canvas

    class View(job_mixin.InferenceJobMixin):
        def __init__(self, provider_id, model_info):
            self.iface = Iface()
            self.logger = logging.getLogger("probe.builder")
            self.inference_settings = {"task_type": "segmentation", "run_timestamp": "20260927_000000"}
            self.model_info = model_info
            self.settings = None
            self.chip_spin = self.stride_spin = None
            self._chip_size_default, self._stride_default = 64, 32
            self.sam_style_checkbox = _Checked(False)
            self.sam_toolbar_widget = None
            self.provider_id = provider_id

    out = {}
    onnx_info = {"path": "/models/m.onnx", "task_type": "segmentation"}
    view = View("remote-a", onnx_info)
    for mode in ("layer_full", "viewport_full", "center_1024"):
        req = view.build_job_request(layer=ms16, capture_mode=mode, provider_id="remote-a")
        inp = req.input
        manifest = orchestrator.build_manifest(req, session_id="s")
        preview = view.preview_manifest(ms16, mode)
        # every corner of the view must fall inside the native window
        corners_inside = None
        if mode == "viewport_full":
            to_layer = QgsCoordinateTransform(canvas.mapSettings().destinationCrs(), ms16.crs(), QgsProject.instance())
            ext = canvas.extent()
            pts = [to_layer.transform(QgsPointXY(x, y)) for x, y in ((ext.xMinimum(), ext.yMinimum()),
                   (ext.xMaximum(), ext.yMaximum()), (ext.xMinimum(), ext.yMaximum()), (ext.xMaximum(), ext.yMinimum()))]
            px = [contracts.map_to_pixel(inp.geotransform, p.x(), p.y()) for p in pts]
            corners_inside = all(-1e-6 <= c <= inp.width + 1e-6 and -1e-6 <= r <= inp.height + 1e-6 for c, r in px)
        out[mode] = {
            "mode": inp.mode, "size": [inp.width, inp.height], "gt": list(inp.geotransform), "bands": list(inp.bands),
            "dtype": inp.dtype, "tiling": req.tiling.to_dict(), "provider": req.provider.to_dict(),
            "model": req.model.to_dict(), "options": dict(req.options), "prompts": req.prompts,
            "preview_matches": preview is not None and preview.tiles == manifest.tiles,
            "corners_inside": corners_inside, "output_dir_exists": os.path.isdir(req.output_dir),
        }
    local = View(None, {"path": "/models/yolo.pt", "model_class": "ultralytics_yolo", "task_type": "segmentation"})
    req = local.build_job_request(layer=ms16, capture_mode="layer_full", provider_id=None)
    out["local_yolo"] = {"provider": req.provider.to_dict(), "tiling": req.tiling.to_dict(), "model": req.model.to_dict()}

    # SAM prompts on an 8-bit RGB raster: native input, prompts moved into the layer CRS
    click = canvas.extent().center()
    sam = View("remote-a", onnx_info)
    sam.sam_style_checkbox = _Checked(True)
    sam.sam_toolbar_widget = _FakeToolbar("field", [[click.x(), click.y()], [click.x() + 50.0, click.y()]], [1, 0], None)
    canvas.setLayers([rgb8])
    out["sam_native_needs_render"] = sam._layer_needs_rendered_input(rgb8)
    req = sam.build_job_request(layer=rgb8, capture_mode="layer_full", provider_id="remote-a")
    to_layer = QgsCoordinateTransform(canvas.mapSettings().destinationCrs(), rgb8.crs(), QgsProject.instance())
    expect = to_layer.transform(QgsPointXY(click))
    got = req.prompts.points[0]
    out["sam_native"] = {"mode": req.input.mode, "bands": list(req.input.bands), "dtype": req.input.dtype,
                         "text": req.prompts.text, "labels": [p.label for p in req.prompts.points],
                         "point_error": abs(got.x - expect.x()) + abs(got.y - expect.y())}

    # SAM prompts on a 16-bit multiband raster: rendered input on the canvas grid
    canvas.setLayers([ms16])
    canvas.refresh()
    _pump(lambda: not canvas.isDrawing(), 10.0)
    sam.inference_settings.pop("capture_layer_source", None)
    out["sam_ms16_needs_render"] = sam._layer_needs_rendered_input(ms16)
    capture = sam._capture_canvas_for_remote(ms16, "viewport_full")
    sam._apply_capture_settings(capture)
    req = sam.build_job_request(layer=ms16, capture_mode="viewport_full", provider_id="remote-a")
    col, row = contracts.map_to_pixel(req.input.geotransform, req.prompts.points[0].x, req.prompts.points[0].y)
    ms = canvas.mapSettings()
    out["sam_rendered"] = {"mode": req.input.mode, "bands": list(req.input.bands), "dtype": req.input.dtype,
                           "size": [req.input.width, req.input.height],
                           "output_size": [ms.outputSize().width(), ms.outputSize().height()],
                           "click_pixel": [col, row],
                           "canvas_center_pixel": [ms.outputSize().width() / 2.0, ms.outputSize().height() / 2.0]}
    return out


def case_controller(job):
    """Chunk 6's InferenceController runs chunk 3's JobRunner: start_job(manifest, runner), real server."""

    from qgis.PyQt.QtCore import QThread
    from qgis.core import QgsApplication, QgsProject

    adapters = _mod("core.adapters")
    contracts = _mod("contracts")
    controller_mod = _mod("widgets.inference_controller")
    worker = _mod("widgets.inference_worker")

    width, height = 40, 30
    raster = os.path.join(job["work_dir"], "ctl.tif")
    _write_coordinate_raster(raster, width, height, (0.0, 1.0, 0.0, 0.0, 0.0, -1.0))
    desc = adapters.describe_gdal_source(raster)
    tiling = contracts.TilingSpec(chip_width=16, chip_height=16, window_width=16, window_height=16, stride_x=16, stride_y=16)
    remote = contracts.ProviderConfig(provider_id="remote-test", compute_kind="remote", timeout_s=120.0,
                                      endpoint=job["remote_endpoint"])
    req = _request(job, desc, tiling, provider=remote, model_path=job["models"]["float32"], job_id="ctl0000001")
    seen = {"finished": None, "error": None, "tile_states": [], "progress": [], "job_finished": [], "main": []}

    def on_tile(job_id, tile_id, state):
        seen["tile_states"].append([job_id, tile_id, state])
        seen["main"].append(QThread.currentThread() is QgsApplication.instance().thread())

    controller = controller_mod.InferenceController(iface=None)
    controller.tile_state_changed.connect(on_tile)
    controller.finished.connect(lambda layers: seen.__setitem__("finished", layers))
    controller.error.connect(lambda msg: seen.__setitem__("error", msg))
    controller.progress.connect(lambda value: seen["progress"].append(value))
    controller.job_finished.connect(lambda job_id, kind, msg: seen["job_finished"].append([job_id, kind, msg]))
    runner = worker.JobRunner(req, endpoint_resolver=worker.resolve_endpoint)
    before = len(QgsProject.instance().mapLayers())
    board = controller.start_job(runner.manifest, runner)
    done = _pump(lambda: bool(seen["job_finished"]), 60.0)
    _pump(lambda: False, 0.2)  # anything late would arrive now
    layers = seen["finished"] or []
    result = {
        "done": done, "error": seen["error"], "layers": len(layers),
        "layers_added": len(QgsProject.instance().mapLayers()) - before,
        "layer_job_ids": [lyr.customProperty("nxmndr_job_id") for lyr in layers],
        "board_job_id": board.job_id, "manifest_job_id": runner.manifest.job_id,
        "tile_ids": list(board.tile_ids), "final_states": board.states(), "terminal": board.terminal,
        "dropped": board.dropped, "transition_seqs": [t.seq for t in board.transitions],
        "tile_states": seen["tile_states"], "all_on_main_thread": bool(seen["main"]) and all(seen["main"]),
        "job_finished": seen["job_finished"], "progress_last": seen["progress"][-1] if seen["progress"] else None,
        "runner_outcome": runner.outcome.kind if runner.outcome else None,
    }
    controller.shutdown()
    return result


def case_bands(job):
    """The inference view's band choices reach the model: Run Inference in the real view, on a 3-band
    uint8 raster whose bands differ, with the first-band model on the remote server. The model returns
    its first input channel, so the output names the band the job read for red. A rendered input (a
    SAM-style model on a 16-bit raster) disables the choices and takes the bands the map draws."""

    import dataclasses
    from unittest import mock

    import numpy as np
    from osgeo import gdal, osr
    from qgis.core import QgsProject, QgsRasterLayer
    from qgis.gui import QgisInterface, QgsMapCanvas
    from qgis.PyQt.QtWidgets import QMainWindow

    contracts = _mod("contracts")
    worker = _mod("widgets.inference_worker")
    widget_mod = _mod("widgets.inference_widget")

    width, height = 64, 48
    rows, cols = np.mgrid[0:height, 0:width]
    data = {b: ((rows * 7 + cols * 3 + 80 * (b - 1)) % 256).astype(np.uint8) for b in (1, 2, 3)}
    path = os.path.join(job["work_dir"], "three_bands.tif")
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    ds = gdal.GetDriverByName("GTiff").Create(path, width, height, 3, gdal.GDT_Byte)
    ds.SetGeoTransform((500000.0, 10.0, 0.0, 4000000.0, 0.0, -10.0))
    ds.SetProjection(srs.ExportToWkt())
    for b in (1, 2, 3):
        ds.GetRasterBand(b).WriteRaster(0, 0, width, height, data[b].tobytes())
    ds = None
    layer = QgsRasterLayer(path, "three bands")
    QgsProject.instance().addMapLayer(layer)

    window = QMainWindow()
    canvas = QgsMapCanvas(window)
    canvas.resize(300, 300)
    canvas.setDestinationCrs(layer.crs())
    canvas.setLayers([layer])
    canvas.setExtent(layer.extent())
    iface = mock.Mock(spec=QgisInterface)
    iface.mainWindow.return_value = window
    iface.mapCanvas.return_value = canvas
    iface.activeLayer.return_value = layer
    iface.addToolBar.side_effect = window.addToolBar
    view = widget_mod.InferenceWidget({"name": "first band", "path": job["models"]["uint8"], "source": "local"},
                                      iface=iface)
    # The view lists local compute for a model file; the job runs on the remote server of the matched
    # backend instead (the band choice is in the request's input, whatever the provider).
    remote = contracts.ProviderConfig(provider_id="remote-test", compute_kind="remote", timeout_s=120.0,
                                      endpoint=job["remote_endpoint"])
    runners = []

    def create(request):
        os.rmdir(request.output_dir)  # the view's own temporary directory, still empty
        request = dataclasses.replace(request, provider=remote,
                                      output_dir=os.path.join(job["work_dir"], f"bands_{len(runners)}"))
        runner = worker.JobRunner(request, endpoint_resolver=worker.resolve_endpoint)
        runners.append(runner)
        return runner

    view._create_job_runner = create
    view._populate_layer_combo()
    view.layer_combo.setCurrentIndex(view.layer_combo.findData(layer.id()))
    view.capture_mode_combo.setCurrentIndex(view.capture_mode_combo.findData("layer_full"))
    view.chip_spin.setValue(32)
    view.stride_spin.setValue(32)
    combos = (view.band_r_combo, view.band_g_combo, view.band_b_combo)
    out = {}
    try:
        # None: the channel left at its default
        for name, choice in (("defaults", (None, None, None)), ("red_only", (3, None, None)), ("swap", (2, 3, 1))):
            for combo, band in zip(combos, choice):
                combo.setCurrentIndex(0 if band is None else combo.findData(band))
            count = len(runners)
            view.infer_button.click()
            finished = _pump(lambda: len(runners) > count and not view._running, 120.0)
            runner = runners[count] if len(runners) > count else None
            outcome = runner.outcome if runner is not None else None
            facts = {"finished": finished, "status": view.status_label.text(),
                     "kind": outcome.kind if outcome else None,
                     "bands": list(runner.request.input.bands) if runner is not None else None}
            if outcome is not None and outcome.outputs:
                pred, mask, _ = _read_band(outcome.outputs[0].path)
                facts["mask_all_valid"] = bool(mask.all())
                facts["equals_band"] = [b for b in (1, 2, 3) if np.array_equal(pred.astype(np.int64), data[b])]
            out[name] = facts

        # SAM-style on a 16-bit raster runs on the map as drawn: the selectors, holding an explicit choice,
        # are disabled; the job reads the capture's three bands with no band mapping, so the first-band
        # model returns the capture's red channel, the one the layer's symbology draws.
        path16 = os.path.join(job["work_dir"], "sixteen_bit.tif")
        ds = gdal.GetDriverByName("GTiff").Create(path16, width, height, 3, gdal.GDT_UInt16)
        ds.SetGeoTransform((500000.0, 10.0, 0.0, 4000000.0, 0.0, -10.0))
        ds.SetProjection(srs.ExportToWkt())
        for b in (1, 2, 3):
            ds.GetRasterBand(b).WriteRaster(0, 0, width, height, (data[b].astype(np.uint16) * 200).tobytes())
        ds = None
        layer16 = QgsRasterLayer(path16, "sixteen bit")
        QgsProject.instance().addMapLayer(layer16)
        canvas.setLayers([layer16])
        canvas.setExtent(layer16.extent())
        view._populate_layer_combo()
        view.layer_combo.setCurrentIndex(view.layer_combo.findData(layer16.id()))
        for combo, band in zip(combos, (3, 2, 1)):
            combo.setCurrentIndex(combo.findData(band))
        view.sam_style_checkbox.setChecked(True)
        note = getattr(view, "band_mapping_note", None)  # absent before 2026-10-13: the facts still record the run
        facts = {"enabled": [c.isEnabled() for c in combos], "choice": [c.currentData() for c in combos],
                 "note": note.text() if note is not None and not note.isHidden() else ""}
        count = len(runners)
        view.infer_button.click()
        facts["finished"] = _pump(lambda: len(runners) > count and not view._running, 120.0)
        runner = runners[count] if len(runners) > count else None
        outcome = runner.outcome if runner is not None else None
        facts.update(status=view.status_label.text(), kind=outcome.kind if outcome else None,
                     mode=runner.request.input.mode if runner is not None else None,
                     bands=list(runner.request.input.bands) if runner is not None else None,
                     stored_mapping=view.inference_settings.get("band_mapping"))
        capture = view.inference_settings.get("capture_layer_source")
        if outcome is not None and outcome.outputs and capture:
            pred, mask, _ = _read_band(outcome.outputs[0].path)
            red, _, _ = _read_band(capture)
            facts["valid_pixels"] = int(mask.sum())
            facts["equals_capture_red"] = bool(np.array_equal(pred[mask].astype(np.int64), red[mask].astype(np.int64)))
        view.sam_style_checkbox.setChecked(False)  # read from the file: the choice applies again
        facts["enabled_native"] = [c.isEnabled() for c in combos]
        out["rendered"] = facts
    finally:
        view.cleanup()
        view.deleteLater()
        window.deleteLater()
    return out


CASES = {
    "streaming": case_streaming,
    "capture": case_capture,
    "families": case_families,
    "builder": case_builder,
    "controller": case_controller,
    "bands": case_bands,
}
