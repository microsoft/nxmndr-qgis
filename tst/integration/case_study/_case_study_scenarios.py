# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Case-study scenarios for the headless driver: the paper's three workflows inside QGIS.app.

Loaded through the driver's ``scenario_modules`` hook. The scenario structure and values (the
Figure-4 extent ``DEFAULT_EXTENT`` in EPSG:3857, the ``CAPTURE_SIZE`` 1024 capture, ``CHIP_SIZE``
512 chips, the three paths gpt / sam3 / dam) follow the original case-study harness. That harness
runs without QGIS, calls SAM with one unary Predict per chip and runs YOLO in process; here every
path is the plugin's production code:

- input: a seeded GeoTIFF at the original extent (no Bing); the job builder
  (``InferenceJobMixin.build_job_request``, capture mode ``center_1024``) reads it natively;
- remote SAM3: ``JobRunner`` -> one OpenSession / StreamPredict / CloseSession per job against
  a real nxmndr server in the matched worker environment with the backend's SAM 3 double;
- local DelineateAnything: the canonical selector's Local tab -> the plugin's WorkerSupervisor
  starts the matched worker (QProcess) with the backend's YOLO double -> the same stream;
  plus the tiny exported ONNX classifier as a real onnxruntime model;
- Quick Labels: ``QuickLabelsWidget.generate_quick_labels`` -> the worker's cloud_image_edit
  helper -> a loopback HTTP stub playing OpenAI (the upstream cloud boundary is the stub).

Scenarios record facts and write result arrays to ``RUN_DIR/arrays``; pytest asserts. Small
diagnostic panels and a manifest go to ``RUN_DIR/diagnostics``; the tests keep them only
when they fail.
"""

import json
import os
import sys
import time

# The original case-study harness's DEFAULT_EXTENT, CAPTURE_SIZE, CHIP_SIZE.
EXTENT = (2238831.0, -4063768.0, 2248162.0, -4054438.0)
SIZE = 1024
CHIP = 512
SAM_REPO = "nxmndr-test/sam3-double"  # backend tst/support/worker_doubles.SAM_DOUBLE_REPO
REMOTE_ID = "remote-sam"


# --------------------------------------------------------------------------- helpers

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


def _mod(pkg, name):
    import importlib

    return importlib.import_module(f"{pkg}.{name}")


def write_geotiff(path, array, extent, epsg=3857, nodata=None):
    """(H, W, C) array -> GeoTIFF with the extent's (possibly non-square) pixels, GDAL only."""

    import numpy as np
    from osgeo import gdal, osr

    gdal.UseExceptions()
    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape
    gtype = {"uint8": gdal.GDT_Byte, "uint16": gdal.GDT_UInt16, "float32": gdal.GDT_Float32}[str(arr.dtype)]
    xmin, ymin, xmax, ymax = extent
    ds = gdal.GetDriverByName("GTiff").Create(path, w, h, c, gtype)
    ds.SetGeoTransform((xmin, (xmax - xmin) / w, 0.0, ymax, 0.0, -(ymax - ymin) / h))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    ds.SetProjection(srs.ExportToWkt())
    for b in range(c):
        band = ds.GetRasterBand(b + 1)
        band.WriteArray(np.ascontiguousarray(arr[:, :, b]))
        if nodata is not None:
            band.SetNoDataValue(float(nodata))
    ds = None
    return path


def layer_record(layer, arrays_dir, name):
    """Georeferencing, size, dtype, mask and provenance of a raster layer; band 1 and mask saved as .npy."""

    import numpy as np
    from osgeo import gdal

    path = layer.source().split("|")[0]
    ds = gdal.Open(path)
    band = ds.GetRasterBand(1)
    data = band.ReadAsArray()
    mask = band.GetMaskBand().ReadAsArray() > 0
    os.makedirs(arrays_dir, exist_ok=True)
    np.save(os.path.join(arrays_dir, f"{name}.npy"), data)
    np.save(os.path.join(arrays_dir, f"{name}_mask.npy"), mask)
    ext = layer.extent()
    rec = {
        "name": layer.name(),
        "path": path,
        "valid": layer.isValid(),
        "crs": layer.crs().authid(),
        "extent": [ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum()],
        "size": [ds.RasterXSize, ds.RasterYSize],
        "bands": ds.RasterCount,
        "geotransform": list(ds.GetGeoTransform()),
        "dtype": gdal.GetDataTypeName(band.DataType),
        "nodata": band.GetNoDataValue(),
        "mask_valid_pixels": int(mask.sum()),
        "properties": {k: layer.customProperty(k) for k in layer.customPropertyKeys()},
        "renderer": layer.renderer().type() if layer.renderer() else None,
    }
    ds = None
    return rec


class _Checked:
    def __init__(self, checked):
        self._checked = checked

    def isChecked(self):
        return self._checked


class SamToolbar:
    """The SAM toolbar's data surface (text, points with labels, box) in canvas map coordinates."""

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

            if not self._points:
                return None, None
            return np.array(self._points, dtype=float), np.array(self._labels, dtype=np.uint8)

    class _Box:
        def __init__(self, box):
            self._box = box

        def get_bbox(self):
            return self._box

    def __init__(self, text="", points=(), labels=(), box=None):
        self.text_input = self._Text(text)
        self.point_storage = self._Points(list(points), list(labels))
        self.bbox_storage = self._Box(box)


def make_view(pkg, canvas, model_info, *, chip, provider_id, sam=None, settings=None, task="segmentation"):
    """InferenceJobMixin on a minimal view: the production request builder without the panel widgets."""

    import logging

    job_mixin = _mod(pkg, "widgets.inference_job")

    class Iface:
        def mapCanvas(self):
            return canvas

    class View(job_mixin.InferenceJobMixin):
        def __init__(self):
            self.iface = Iface()
            self.logger = logging.getLogger("case_study.view")
            self.inference_settings = {"task_type": task, "capture_mode": "center_1024"}
            self.model_info = model_info
            self.settings = settings
            self.chip_spin = self.stride_spin = None
            self._chip_size_default, self._stride_default = chip, chip
            self.sam_style_checkbox = _Checked(sam is not None)
            self.sam_toolbar_widget = sam
            self.provider_id = provider_id

    return View()


def worker_capabilities_of(pkg, supervisor):
    """``ModelBrowserUI.worker_capabilities`` for ``supervisor``: the ready worker's Capabilities, else None."""

    runtime = _mod(pkg, "runtime")

    def worker_capabilities():
        info = supervisor.ready_info if supervisor.state == runtime.READY else None
        return dict(info.capabilities) if info is not None else None

    return worker_capabilities


def selector_payload(pkg, settings, path, model_class, worker_capabilities=None):
    """Select a local model file through the canonical selector's Local tab; return the one payload.

    ``worker_capabilities``: as the plugin passes it (``worker_capabilities_of``). The Local tab offers
    Ultralytics YOLO only when the ready worker lists it or the worker environment has ultralytics.
    """

    selector_mod = _mod(pkg, "widgets.model_source_selector")
    # its own registry, from the settings
    selector = selector_mod.ModelSourceSelector(settings=settings, worker_capabilities=worker_capabilities)
    emitted = []
    selector.model_selected.connect(emitted.append)
    selector.local_widget.file_path.setText(path)
    selector.local_widget.model_class_selector.set_selected_class(model_class)
    selector.local_widget.select_button.setEnabled(True)
    selector.local_widget.select_button.click()
    _pump(lambda: bool(emitted), 5.0)
    selector.cleanup()
    return emitted, selector


class JobRecorder:
    """Main-thread slot for JobRunner.job_event with the contract's guard (and optionally a TileStateBoard)."""

    def __init__(self, pkg, runner, on_event=None, board=False):
        contracts = _mod(pkg, "contracts")
        self.pkg = pkg
        self.runner = runner
        self.guard = contracts.JobEventGuard(runner.manifest.job_id)
        self.board = _mod(pkg, "widgets.tile_state").TileStateBoard.from_manifest(runner.manifest) if board else None
        self.events = []
        self.terminal = None
        self.layers = []
        self.attach_error = None
        self.on_event = on_event
        self.name_prefix = "nxmndr"
        runner.job_event.connect(self.slot)

    def slot(self, event):
        accepted = self.guard.accept(event)
        if self.board is not None:
            self.board.apply(event)
        self.events.append({"seq": event.seq, "kind": event.kind, "tile_id": event.tile_id,
                            "tile_state": event.tile_state, "message": event.message,
                            "error_code": event.error_code, "accepted": accepted, "t": time.time()})
        if event.is_terminal and accepted:
            self.terminal = event
            if event.kind == "result":
                try:
                    io = _mod(self.pkg, "inference.io")
                    self.layers = io.attach_job_outputs(event.outputs, name_prefix=self.name_prefix)
                except Exception as exc:  # noqa: BLE001 - recorded
                    self.attach_error = f"{type(exc).__name__}: {exc}"
        if self.on_event is not None:
            self.on_event(event)

    def state(self, tile_id):
        """The tile's last accepted state ('pending' before any event)."""

        for e in reversed(self.events):
            if e["kind"] == "tile_state" and e["tile_id"] == tile_id and e["accepted"]:
                return e["tile_state"]
        return "pending"


def start_job(pkg, request, *, name_prefix, supervisor=None, max_inflight=None, on_event=None, board=False):
    """Queue one job through JobRunner (non-blocking); returns ``(runner, recorder)``."""

    worker = _mod(pkg, "widgets.inference_worker")
    runner = worker.JobRunner(request, worker_supervisor=supervisor, max_inflight=max_inflight)
    rec = JobRecorder(pkg, runner, on_event=on_event, board=board)
    rec.name_prefix = name_prefix
    rec.t0 = time.time()
    runner.start()
    return runner, rec


def finish_job(pkg, runner, rec, request, *, timeout_s=240.0):
    """Pump until the job's terminal event; returns ``(summary, attached layers)``."""

    finished = _pump(lambda: rec.terminal is not None and runner.outcome is not None, timeout_s)
    _pump(lambda: False, 0.2)  # anything late would arrive now
    outcome = runner.outcome
    states = {}
    for e in rec.events:
        if e["kind"] == "tile_state" and e["accepted"]:
            states.setdefault(e["tile_id"], []).append(e["tile_state"])
    summary = {
        "finished": finished,
        "seconds": round(time.time() - rec.t0, 2),
        "job_id": request.job_id,
        "session_id": runner.manifest.session_id,
        "kind": outcome.kind if outcome else None,
        "message": outcome.message if outcome else None,
        "counts": outcome.counts if outcome else None,
        "close_status": outcome.close_status if outcome else None,
        "limits": vars(outcome.limits) if outcome and outcome.limits else None,
        "terminal_kind": rec.terminal.kind if rec.terminal else None,
        "terminal_error_code": rec.terminal.error_code if rec.terminal else None,
        "terminal_message": rec.terminal.message if rec.terminal else None,
        "tile_ids": [t.tile_id for t in runner.manifest.tiles],
        "tile_state_sequences": states,
        "final_states": {t: seq[-1] for t, seq in states.items()},
        "tile_errors": {e["tile_id"]: [e["error_code"], e["message"]] for e in rec.events
                        if e["kind"] == "tile_state" and e["tile_state"] in ("error", "cancelled")},
        "late_or_dropped": sum(1 for e in rec.events if not e["accepted"]),
        "attach_error": rec.attach_error,
        # this job's files only: jobs on the same layer in the same second share an output directory
        "output_dir_files": sorted(n for n in os.listdir(request.output_dir) if request.job_id[:8] in n)
        if os.path.isdir(request.output_dir) else [],
    }
    if rec.board is not None:
        palette = _mod(pkg, "widgets.tile_state").TILE_PALETTE
        summary["board_states"] = rec.board.states()
        summary["board_terminal"] = rec.board.terminal
        summary["board_colors"] = {t: [list(palette[s].rgba), palette[s].dashed] for t, s in rec.board.states().items()}
    return summary, rec.layers


def run_job(pkg, request, *, name_prefix, supervisor=None, max_inflight=None, on_event=None, timeout_s=240.0,
            board=False):
    runner, rec = start_job(pkg, request, name_prefix=name_prefix, supervisor=supervisor, max_inflight=max_inflight,
                            on_event=on_event, board=board)
    summary, layers = finish_job(pkg, runner, rec, request, timeout_s=timeout_s)
    return summary, layers, runner


def make_supervisor(pkg, *, python, launcher_dir, work_dir, cache_dir, home):
    """The plugin's WorkerSupervisor (QProcess) for the matched worker started through the launcher."""

    runtime = _mod(pkg, "runtime")
    qt = _mod(pkg, "runtime.qt")
    settings = runtime.RuntimeSettings(worker_python=python, worker_source_dir=launcher_dir,
                                       model_cache_dir=os.path.join(cache_dir, "models"), max_cores=1)
    signals = qt.SupervisorSignals()
    log_lines = []
    signals.logLine.connect(log_lines.append)
    # NXMNDR_* passes the worker's environment allowlist: the registry and caches stay in the test dir.
    parent_env = dict(os.environ, HOME=home, NXMNDR_CACHE_DIR=cache_dir)
    supervisor = runtime.WorkerSupervisor(
        lambda: runtime.build_launch_spec(settings, work_dir=work_dir, parent_env=parent_env)[0],
        qt.QProcessTransport, qt.QtScheduler(), listener=signals,
        timeouts=runtime.Timeouts(startup_s=180.0),
    )
    supervisor._harness_log = log_lines
    supervisor._harness_signals = signals
    return supervisor


def start_worker(pkg, supervisor, timeout_s=200.0):
    runtime = _mod(pkg, "runtime")
    supervisor.start()
    _pump(lambda: supervisor.state in (runtime.READY, runtime.FAILED), timeout_s)
    info = supervisor.ready_info
    return {"state": supervisor.state, "error": str(supervisor.error) if supervisor.error else None,
            "pid": supervisor.pid, "numpy": info.numpy_version if info else None,
            "capabilities": dict(info.capabilities) if info else {}}


def stop_worker(pkg, supervisor, timeout_s=60.0):
    runtime = _mod(pkg, "runtime")
    stopped = supervisor.stop(timeout_s)
    _pump(lambda: supervisor.state in (runtime.IDLE, runtime.FAILED), 30.0)
    return {"stopped": stopped, "final_state": supervisor.state}


def worker_stats(stats_dir):
    out = {}
    if stats_dir and os.path.isdir(stats_dir):
        for name in sorted(os.listdir(stats_dir)):
            if name.startswith("worker-") and name.endswith(".json"):
                with open(os.path.join(stats_dir, name)) as fh:
                    out[name] = json.load(fh)
    return out


def setup_project(h, pkg, params):
    """Input GeoTIFF, project file and an offscreen 1024 canvas at the case-study extent."""

    import numpy as np
    from qgis.core import QgsCoordinateReferenceSystem, QgsMultiBandColorRenderer, QgsProject, QgsRasterLayer

    project = QgsProject.instance()
    project.clear()
    project_dir = os.path.join(h.run_dir, "project")
    os.makedirs(project_dir, exist_ok=True)
    project.setFileName(os.path.join(project_dir, "case_study.qgz"))
    fields = np.load(params["input_npy"])
    input_path = write_geotiff(os.path.join(project_dir, "case_study_input.tif"), fields, EXTENT)
    layer = QgsRasterLayer(input_path, "Input (synthetic fields)")
    if not layer.isValid():
        raise RuntimeError(f"input raster did not load: {input_path}")
    layer.setRenderer(QgsMultiBandColorRenderer(layer.dataProvider(), 1, 2, 3))
    project.addMapLayer(layer)
    if not project.write():
        raise RuntimeError("project could not be saved")
    canvas, facts = h.offscreen_canvas(SIZE, QgsCoordinateReferenceSystem("EPSG:3857"))
    canvas.setLayers([layer])
    canvas.setExtent(layer.extent())
    h.render_canvas(canvas)
    ext = canvas.extent()
    facts["canvas_extent"] = [ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum()]
    return project, layer, canvas, facts


def load_plugin(params):
    plugin_dir = params["plugin_dir"]
    if plugin_dir not in sys.path:
        sys.path.insert(0, plugin_dir)
    if params.get("host_lib") and params["host_lib"] not in sys.path:
        sys.path.append(params["host_lib"])  # the cv2 assertion stub, appended
    import importlib

    return importlib.import_module(params["package"]).__name__


# --------------------------------------------------------------------------- workflows

def quick_labels_step(h, pkg, params, *, layer, canvas, supervisor, arrays_dir):
    """Cloud Quick Labels (OpenAI, direct, base64) through the production widget and worker helper."""

    import base64

    sys.path.insert(0, params["cloud_tests"])
    import _cloud_support as support
    from qgis.core import QgsProject

    plugin_settings = _mod(pkg, "plugin_settings")
    quick_labels_widget = _mod(pkg, "widgets.quick_labels_widget")

    stub = support.CloudStub()
    received = {}
    answer_png = support.mask_png(SIZE, SIZE)

    def edit_route(rec):
        received["fields"] = dict(rec.fields)
        received["files"] = {k: (v[0], v[1], len(v[2])) for k, v in rec.files.items()}
        received["authorization"] = rec.headers.get("authorization", "")
        return 200, {"data": [{"b64_json": base64.b64encode(answer_png).decode()}]}, "application/json"

    stub.routes[("POST", "/v1/images/edits")] = edit_route
    # The real QGIS authentication database (the harness set a known master password first).
    settings = plugin_settings.PluginSettings()
    settings.set_quick_labels_cloud_provider("openai")
    settings.set_quick_labels_connection_mode("direct")
    settings.set_openai_base_url(f"{stub.url}/v1")
    settings.set_openai_api_key(support.OPENAI_KEY)
    settings.set_quick_labels_timeout_s(60)

    class Iface:
        def mapCanvas(self):
            return canvas

        def activeLayer(self):
            return layer

    project = QgsProject.instance()
    before = set(project.mapLayers())
    widget = quick_labels_widget.QuickLabelsWidget(iface=Iface(), settings=settings, worker_supervisor=supervisor)
    widget.input_layer_combo.setLayer(layer)
    widget.alignment_checkbox.setChecked(False)
    widget.vectorize_checkbox.setChecked(False)
    t0 = time.time()
    widget.generate_quick_labels()
    seconds = round(time.time() - t0, 2)
    new = [project.mapLayer(i) for i in set(project.mapLayers()) - before]
    stub.close()
    out = {"seconds": seconds, "requests": [{"method": r.method, "path": r.path} for r in stub.requests],
           "received": received, "layers": []}
    import numpy as np
    from qgis.PyQt.QtGui import QImage

    out["answer_rgb_npy"] = os.path.join(arrays_dir, "quick_labels_answer_rgb.npy")
    np.save(out["answer_rgb_npy"], h.qimage_to_array(QImage.fromData(answer_png))[..., :3])
    out["pil_loaded"] = "PIL" in sys.modules  # Quick Labels' host path is Pillow- and rasterio-free
    out["rasterio_loaded"] = "rasterio" in sys.modules
    for lyr in new:
        rec = layer_record(lyr, arrays_dir, "quick_labels")
        out["layers"].append(rec)
    out["key_in_settings_file"] = _secret_in_settings(support.OPENAI_KEY)
    return out, new


def _secret_in_settings(secret):
    from qgis.core import QgsSettings

    path = QgsSettings().fileName()
    if not os.path.exists(path):
        return False
    with open(path, errors="replace") as fh:
        return secret in fh.read()


def sam_step(h, pkg, params, *, layer, canvas, variant, arrays_dir):
    """Remote SAM3 over the plugin's stream: variant 'unprompted' (the paper), 'text' or 'geometry'."""

    sam = None
    prompt_pixels = None
    if variant == "text":
        sam = SamToolbar(text="field")
    elif variant == "geometry":
        # prompt in capture pixels -> map coordinates on the input grid (the view converts back)
        from osgeo import gdal

        gt = gdal.Open(layer.source()).GetGeoTransform()
        box_px = params["geometry_box_px"]
        points_px = params["geometry_points_px"]

        def to_map(c, r):
            return gt[0] + c * gt[1] + r * gt[2], gt[3] + c * gt[4] + r * gt[5]

        x0, y1 = to_map(box_px[0], box_px[1])
        x1, y0 = to_map(box_px[2], box_px[3])
        points = [to_map(c, r) for c, r, _ in points_px]
        sam = SamToolbar(points=points, labels=[lab for _, _, lab in points_px], box=(x0, y0, x1, y1))
        prompt_pixels = {"box": box_px, "points": points_px}
    contracts = _mod(pkg, "contracts")
    model_selection = _mod(pkg, "model_selection")
    selection = contracts.ModelSelection(source_kind="huggingface", locator=SAM_REPO, format="huggingface",
                                         task="segmentation", preferred_provider_id=REMOTE_ID)
    payload = {model_selection.SELECTION_KEY: selection.to_dict()}
    view = make_view(pkg, canvas, payload, chip=CHIP, provider_id=REMOTE_ID, sam=sam)
    request = view.build_job_request(layer=layer, capture_mode="center_1024", provider_id=REMOTE_ID)
    summary, layers, _runner = run_job(pkg, request, name_prefix=f"SAM3 {variant}")
    summary["request"] = {"input_mode": request.input.mode, "size": [request.input.width, request.input.height],
                          "tiling": request.tiling.to_dict(), "provider": request.provider.to_dict(),
                          "prompts": request.prompts.to_dict() if request.prompts else None,
                          "options": dict(request.options), "model": request.model.to_dict()}
    summary["prompt_pixels"] = prompt_pixels
    summary["layers"] = [layer_record(lyr, arrays_dir, f"sam3_{variant}") for lyr in layers]
    return summary, layers


def local_step(h, pkg, params, *, layer, canvas, supervisor, path, model_class, chip, name, arrays_dir,
               max_inflight=None, task="segmentation"):
    """A local model chosen in the canonical selector, run on the plugin-supervised worker."""

    plugin_settings = _mod(pkg, "plugin_settings")
    emitted, _selector = selector_payload(pkg, plugin_settings.PluginSettings(), path, model_class,
                                          worker_capabilities=worker_capabilities_of(pkg, supervisor))
    out = {"selector_emissions": len(emitted)}
    if len(emitted) != 1:
        raise RuntimeError(f"the selector emitted {len(emitted)} payloads for one selection")
    payload = emitted[0]
    out["selection"] = payload.get("model_selection")
    view = make_view(pkg, canvas, payload, chip=chip, provider_id=None, task=task)
    request = view.build_job_request(layer=layer, capture_mode="center_1024", provider_id=None)
    summary, layers, _runner = run_job(pkg, request, name_prefix=name, supervisor=supervisor,
                                       max_inflight=max_inflight)
    summary["request"] = {"input_mode": request.input.mode, "size": [request.input.width, request.input.height],
                          "tiling": request.tiling.to_dict(), "provider": request.provider.to_dict(),
                          "model": request.model.to_dict(), "options": dict(request.options)}
    summary["layers"] = [layer_record(lyr, arrays_dir, name) for lyr in layers]
    out.update(summary)
    return out, layers


def render_panels(h, layers_by_key, input_layer, out_dir):
    """Small diagnostic panels (input and each result over the input), rendered by QGIS."""

    from qgis.core import QgsCoordinateReferenceSystem

    os.makedirs(out_dir, exist_ok=True)
    crs = QgsCoordinateReferenceSystem("EPSG:3857")
    panels = {}
    _, errors = h.render_job([input_layer], input_layer.extent(), 256, crs, os.path.join(out_dir, "panel_input.png"))
    panels["input"] = {"file": "panel_input.png", "errors": errors}
    for key, lyr in layers_by_key.items():
        if lyr is None:
            continue
        lyr.setOpacity(0.8)
        _, errors = h.render_job([lyr, input_layer], input_layer.extent(), 256, crs,
                                 os.path.join(out_dir, f"panel_{key}.png"))
        panels[key] = {"file": f"panel_{key}.png", "errors": errors}
    return panels


def _versions():
    import numpy
    from osgeo import gdal
    from qgis.core import Qgis
    from qgis.PyQt.QtCore import PYQT_VERSION_STR, QT_VERSION_STR

    return {"qgis": Qgis.QGIS_VERSION, "qt": QT_VERSION_STR, "pyqt": PYQT_VERSION_STR,
            "python": sys.version.split()[0], "numpy": numpy.__version__, "numpy_origin": numpy.__file__,
            "gdal": gdal.VersionInfo("RELEASE_NAME")}


def scenario_case_study(h, params):
    """Quick Labels, remote SAM3 (unprompted, text, geometry), local DelineateAnything and the tiny
    ONNX model, sequentially in one QgsProject; then the combined project record."""

    from qgis.core import QgsProject, QgsRasterLayer

    pkg = load_plugin(params)
    registry = _mod(pkg, "provider_registry")
    registry.set_provider_registry(registry.ProviderRegistry([
        registry.ProviderRecord(id=REMOTE_ID, label="Remote SAM3 (harness)", is_remote=True,
                                endpoint=params["remote_endpoint"]),
    ]))
    arrays_dir = os.path.join(h.run_dir, "arrays")
    diagnostics = os.path.join(h.run_dir, "diagnostics")
    out = {"versions": _versions()}
    project, input_layer, canvas, out["canvas"] = setup_project(h, pkg, params)
    out["input"] = layer_record(input_layer, arrays_dir, "input")
    supervisor = make_supervisor(pkg, python=params["worker_python"], launcher_dir=params["launcher_dir"],
                                 work_dir=os.path.join(h.run_dir, "worker-work"),
                                 cache_dir=os.path.join(h.run_dir, "worker-nxmndr-cache"),
                                 home=os.path.join(h.run_dir, "worker-home"))
    os.makedirs(os.path.join(h.run_dir, "worker-home"), exist_ok=True)
    result_layers = {}
    try:
        out["worker"] = start_worker(pkg, supervisor)
        if out["worker"]["state"] != "ready":
            raise RuntimeError(f"local worker did not start: {out['worker']}\n" + "\n".join(supervisor._harness_log[-30:]))

        out["quick_labels"], ql_layers = quick_labels_step(h, pkg, params, layer=input_layer, canvas=canvas,
                                                           supervisor=supervisor, arrays_dir=arrays_dir)
        result_layers["quick_labels"] = ql_layers[0] if ql_layers else None

        out["sam3"] = {}
        for variant in ("unprompted", "text", "geometry"):
            out["sam3"][variant], layers = sam_step(h, pkg, params, layer=input_layer, canvas=canvas,
                                                    variant=variant, arrays_dir=arrays_dir)
            if variant == "unprompted":
                result_layers["sam3"] = layers[0] if layers else None

        out["dam"], layers = local_step(h, pkg, params, layer=input_layer, canvas=canvas, supervisor=supervisor,
                                        path=params["yolo_checkpoint"], model_class="ultralytics_yolo", chip=CHIP,
                                        name="delineate_anything", arrays_dir=arrays_dir)
        result_layers["dam"] = layers[0] if layers else None

        # the real runtime model: the seeded ExampleModel export (ONNX) on a small float raster
        import numpy as np

        tiny = np.load(params["tiny_input_npy"])
        tiny_extent = (EXTENT[0], EXTENT[3] - tiny.shape[0] * 10.0, EXTENT[0] + tiny.shape[1] * 10.0, EXTENT[3])
        tiny_path = write_geotiff(os.path.join(h.run_dir, "project", "tiny_input.tif"), tiny, tiny_extent)
        tiny_layer = QgsRasterLayer(tiny_path, "Tiny ONNX input")
        project.addMapLayer(tiny_layer)
        canvas.setExtent(tiny_layer.extent())
        h.render_canvas(canvas)
        out["tiny_onnx"], _ = local_step(h, pkg, params, layer=tiny_layer, canvas=canvas, supervisor=supervisor,
                                         path=params["tiny_onnx"], model_class="", chip=32, name="tiny_onnx",
                                         arrays_dir=arrays_dir, task="classification")
    finally:
        out["worker_stop"] = stop_worker(pkg, supervisor)
        out["worker_log_tail"] = supervisor._harness_log[-20:]
    out["worker_stats"] = worker_stats(params.get("worker_stats_dir"))

    # the combined project: input plus the three paper results in one QgsProject
    if not project.write():
        raise RuntimeError("the combined project could not be saved")
    out["project"] = {
        "file": project.fileName(),
        "layers": sorted(lyr.name() for lyr in project.mapLayers().values()),
        "paper_layers": {k: (v.name() if v is not None else None) for k, v in result_layers.items()},
    }
    reread = QgsProject()
    out["project"]["reread_ok"] = reread.read(project.fileName())
    out["project"]["reread_valid_layers"] = sorted(lyr.name() for lyr in reread.mapLayers().values() if lyr.isValid())
    from contracts import host
    from qgis.PyQt.QtCore import PYQT_VERSION_STR

    out["forbidden_after"] = host.forbidden_loaded(sys.modules, host.runtime_tiled_forbidden(
        host.qt_binding_for(PYQT_VERSION_STR)))
    out["rasterio_loaded_after"] = "rasterio" in sys.modules
    out["panels"] = render_panels(h, result_layers, input_layer, diagnostics)
    with open(os.path.join(diagnostics, "manifest.json"), "w") as fh:
        json.dump({k: out[k] for k in ("versions", "project", "panels")}, fh, indent=2, default=str)
    return out


def _touch(path):
    with open(path, "w"):
        pass


def yolo_request(pkg, canvas, layer, checkpoint, provider_id):
    """A DelineateAnything-style (YOLO double) job on the case-study input, local or remote."""

    contracts = _mod(pkg, "contracts")
    model_selection = _mod(pkg, "model_selection")
    selection = contracts.ModelSelection(source_kind="local", locator=checkpoint, format="pytorch",
                                         task="segmentation", model_class="ultralytics_yolo")
    view = make_view(pkg, canvas, {model_selection.SELECTION_KEY: selection.to_dict()}, chip=CHIP,
                     provider_id=provider_id)
    return view.build_job_request(layer=layer, capture_mode="center_1024", provider_id=provider_id)


def scenario_case_study_failures(h, params):
    """Tile error, delayed tile, cancellation before the first response, worker crash and restart,
    then successful runs."""

    import signal

    from qgis.core import QgsProject

    pkg = load_plugin(params)
    registry = _mod(pkg, "provider_registry")
    registry.set_provider_registry(registry.ProviderRegistry([
        registry.ProviderRecord(id="remote-faulty", label="faulty", is_remote=True, endpoint=params["faulty_endpoint"]),
        registry.ProviderRecord(id="remote-gated", label="gated", is_remote=True, endpoint=params["gated_endpoint"]),
        registry.ProviderRecord(id="remote-single", label="single thread", is_remote=True,
                                endpoint=params["single_endpoint"]),
    ]))
    arrays_dir = os.path.join(h.run_dir, "arrays")
    out = {}
    project, layer, canvas, out["canvas"] = setup_project(h, pkg, params)
    checkpoint = params["yolo_checkpoint"]
    gate, local_gate = params["gate_dir"], params["local_gate_dir"]
    tiles = ["r0_c0", "r0_c1", "r1_c0", "r1_c1"]

    def layers_now():
        return len(QgsProject.instance().mapLayers())

    # (a) one tile error: the server fails r0_c1; the job keeps the other tiles (partial result)
    before = layers_now()
    req = yolo_request(pkg, canvas, layer, checkpoint, "remote-faulty")
    out["tile_error"], layers, _ = run_job(pkg, req, name_prefix="partial", board=True)
    out["tile_error"]["layers_added"] = layers_now() - before
    out["tile_error"]["layers"] = [layer_record(lyr, arrays_dir, "tile_error") for lyr in layers]

    # (b) delayed response: r1_c1 is held at the server until the other three are ok
    _touch(os.path.join(gate, "hold-r1_c1"))
    req = yolo_request(pkg, canvas, layer, checkpoint, "remote-gated")
    runner, rec = start_job(pkg, req, name_prefix="delayed", board=True)
    reached = _pump(lambda: all(rec.state(t) == "ok" for t in tiles[:3])
                    and os.path.exists(os.path.join(gate, "entered-r1_c1")), 120.0)
    out["delayed_snapshot"] = {"reached": reached, "states": {t: rec.state(t) for t in tiles},
                               "terminal_before_release": rec.terminal is not None,
                               "board_colors": {t: list(_mod(pkg, "widgets.tile_state").TILE_PALETTE[rec.state(t)].rgba)
                                                for t in tiles}}
    _touch(os.path.join(gate, "release-r1_c1"))
    out["delayed"], _ = finish_job(pkg, runner, rec, req)
    os.remove(os.path.join(gate, "hold-r1_c1"))

    # (c) cancellation while waiting for the first response: every tile held at the server
    for t in tiles:
        _touch(os.path.join(gate, f"hold-{t}"))
    before = layers_now()
    req = yolo_request(pkg, canvas, layer, checkpoint, "remote-gated")
    runner, rec = start_job(pkg, req, name_prefix="cancelled", board=True)
    reached = _pump(lambda: os.path.exists(os.path.join(gate, "entered-r0_c0")), 120.0)
    out["cancel_snapshot"] = {"reached": reached, "states": {t: rec.state(t) for t in tiles}}
    cancelled_at = time.time()
    runner.cancel("harness: cancel before the first tile")
    _pump(lambda: rec.terminal is not None, 300.0)
    out["cancel_to_terminal_s"] = round(time.time() - cancelled_at, 2)
    out["cancelled"], _ = finish_job(pkg, runner, rec, req)
    out["cancelled"]["layers_added"] = layers_now() - before
    for t in tiles:  # let the held server threads finish, then stop gating new jobs
        _touch(os.path.join(gate, f"release-{t}"))
        os.remove(os.path.join(gate, f"hold-{t}"))

    # (c2) the same cancellation against a server with one gRPC handler thread (handler_threads=1,
    # busy with the held stream), with a 10 s provider timeout: how long until the job's terminal
    # event?
    single_gate = params["single_gate_dir"]
    for t in tiles:
        _touch(os.path.join(single_gate, f"hold-{t}"))
    contracts = _mod(pkg, "contracts")
    req = yolo_request(pkg, canvas, layer, checkpoint, "remote-single")
    req = contracts.JobRequest.from_dict(dict(req.to_dict(), provider=dict(req.provider.to_dict(), timeout_s=10.0)))
    runner, rec = start_job(pkg, req, name_prefix="cancelled single thread")
    reached = _pump(lambda: os.path.exists(os.path.join(single_gate, "entered-r0_c0")), 120.0)
    cancelled_at = time.time()
    runner.cancel("harness: cancel with a busy single-thread server")
    _pump(lambda: rec.terminal is not None, 300.0)
    out["single_thread_cancel"] = {"reached": reached, "cancel_to_terminal_s": round(time.time() - cancelled_at, 2)}
    out["single_thread_cancel"].update(finish_job(pkg, runner, rec, req)[0])
    for t in tiles:
        _touch(os.path.join(single_gate, f"release-{t}"))
        os.remove(os.path.join(single_gate, f"hold-{t}"))

    # (d) worker crash while a tile is in flight, automatic restart, (e) a successful run after it
    supervisor = make_supervisor(pkg, python=params["worker_python"], launcher_dir=params["launcher_dir"],
                                 work_dir=os.path.join(h.run_dir, "worker-work"),
                                 cache_dir=os.path.join(h.run_dir, "worker-nxmndr-cache"),
                                 home=os.path.join(h.run_dir, "worker-home"))
    os.makedirs(os.path.join(h.run_dir, "worker-home"), exist_ok=True)
    runtime = _mod(pkg, "runtime")
    try:
        out["worker"] = start_worker(pkg, supervisor)
        first_pid = supervisor.pid
        _touch(os.path.join(local_gate, "hold-r0_c0"))
        before = layers_now()
        req = yolo_request(pkg, canvas, layer, checkpoint, None)
        runner, rec = start_job(pkg, req, name_prefix="crash", supervisor=supervisor, board=True)
        reached = _pump(lambda: os.path.exists(os.path.join(local_gate, "entered-r0_c0")), 120.0)
        out["crash_snapshot"] = {"reached": reached, "pid": first_pid, "states": {t: rec.state(t) for t in tiles}}
        os.kill(first_pid, signal.SIGKILL)  # the worker this scenario's supervisor started
        out["crash"], _ = finish_job(pkg, runner, rec, req)
        out["crash"]["layers_added"] = layers_now() - before
        os.remove(os.path.join(local_gate, "hold-r0_c0"))
        restarted = _pump(lambda: supervisor.state == runtime.READY and supervisor.pid not in (None, first_pid), 200.0)
        out["restart"] = {"ready": restarted, "state": supervisor.state, "pid": supervisor.pid,
                          "new_pid": supervisor.pid != first_pid}
        before = layers_now()
        req = yolo_request(pkg, canvas, layer, checkpoint, None)
        out["after_restart"], layers, _ = run_job(pkg, req, name_prefix="after restart", supervisor=supervisor,
                                                  board=True)
        out["after_restart"]["layers_added"] = layers_now() - before
        out["after_restart"]["layers"] = [layer_record(lyr, arrays_dir, "after_restart") for lyr in layers]
    finally:
        out["worker_stop"] = stop_worker(pkg, supervisor)
        out["worker_log_tail"] = supervisor._harness_log[-20:]

    # (f) the gated remote server serves a normal job again
    req = yolo_request(pkg, canvas, layer, checkpoint, "remote-gated")
    out["remote_after"], layers, _ = run_job(pkg, req, name_prefix="remote after", board=True)
    out["remote_after"]["layers"] = [layer_record(lyr, arrays_dir, "remote_after") for lyr in layers]
    out["worker_stats"] = worker_stats(params.get("worker_stats_dir"))
    return out


# --------------------------------------------------------------------------- model catalog

def _type_and_pick(classes, typed, pick):
    """Type ``typed`` into the Local tab's class combo with key clicks, as a user does; return the
    labels of the filtered list, then pick ``pick`` from it with Enter (nothing when it is absent)."""

    from qgis.PyQt.QtCore import Qt
    from qgis.PyQt.QtTest import QTest

    edit = classes.combo.lineEdit()
    edit.setFocus()
    edit.selectAll()
    QTest.keyClick(edit, Qt.Key.Key_Backspace)
    QTest.keyClicks(edit, typed)
    _pump(lambda: False, 0.05)
    model = classes.completer.completionModel()
    rows = [model.index(row, 0).data() for row in range(model.rowCount())]
    if pick in rows:
        popup = classes.completer.popup()
        popup.setCurrentIndex(model.index(rows.index(pick), 0))
        QTest.keyClick(popup, Qt.Key.Key_Return)
        _pump(lambda: False, 0.05)
    return rows


def catalog_step(h, pkg, *, selector, layer, canvas, supervisor, path, typed, pick, arguments, chip, name,
                 arrays_dir):
    """A catalog class typed and picked on the Local tab, its constructor fields filled, Select Model,
    then the job on the plugin-supervised worker."""

    local = selector.local_widget
    classes = local.model_class_selector
    out = {"filtered": _type_and_pick(classes, typed, pick), "picked": classes.get_selected_class(),
           "class_error": classes.class_error(),
           "argument_fields": {k: not e.isHidden() for k, e in classes.argument_edits.items()}}
    for key, value in arguments.items():
        classes.argument_edits[key].setText(str(value))
    emitted = []
    selector.model_selected.connect(emitted.append)  # the canonical payload, with the ModelSelection
    local.file_path.setText(path)
    local.select_button.setEnabled(True)
    local.select_button.click()
    _pump(lambda: bool(emitted), 5.0)
    selector.model_selected.disconnect(emitted.append)
    out["selector_emissions"] = len(emitted)
    if len(emitted) != 1:
        raise RuntimeError(f"the selector emitted {len(emitted)} payloads for one selection")
    payload = emitted[0]
    out["selection"] = payload.get("model_selection")
    canvas.setExtent(layer.extent())
    h.render_canvas(canvas)
    view = make_view(pkg, canvas, payload, chip=chip, provider_id=None)
    request = view.build_job_request(layer=layer, capture_mode="center_1024", provider_id=None)
    summary, layers, _runner = run_job(pkg, request, name_prefix=name, supervisor=supervisor)
    summary["request"] = {"input_mode": request.input.mode, "size": [request.input.width, request.input.height],
                          "bands": list(request.input.bands), "tiling": request.tiling.to_dict(),
                          "provider": request.provider.to_dict(), "model": request.model.to_dict(),
                          "options": dict(request.options)}
    summary["layers"] = [layer_record(lyr, arrays_dir, name) for lyr in layers]
    out.update(summary)
    return out


def view_step(h, pkg, ui, *, layer, typed, pick, path, arguments=None, chip=None, name, arrays_dir,
              timeout_s=240.0):
    """A class typed and picked on the Local tab of the plugin's Model Browser, its constructor fields
    filled, Select Model, then Run Inference in the inference view that opens, as a user does: the
    view's own request builder, JobRunner and controller run the job on the plugin-managed worker.
    Records the view's chip size lock, what the view shows at the end (status line, message boxes,
    message bar) and the job's outcome."""

    from unittest import mock

    ui.show_panel()
    workflow = ui.workflow_manager
    if workflow.inference_widget is not None:
        workflow.inference_widget.back_button.click()
        _pump(lambda: workflow.inference_widget is None, 5.0)
    selector = workflow.model_selector
    selector.tabs.setCurrentIndex(selector.tabs.indexOf(selector.local_widget))
    local = selector.local_widget
    classes = local.model_class_selector
    out = {"filtered": _type_and_pick(classes, typed, pick), "picked": classes.get_selected_class(),
           "class_error": classes.class_error()}
    for key, value in (arguments or {}).items():
        classes.argument_edits[key].setText(str(value))
    local.file_path.setText(path)
    local.select_button.setEnabled(True)
    local.select_button.click()
    _pump(lambda: workflow.inference_widget is not None, 5.0)
    view = workflow.inference_widget
    if view is None:
        raise RuntimeError(f"no inference view after selecting {pick}")
    out["selection"] = view.model_info.get("model_selection")
    note = getattr(view, "chip_size_note", None)  # absent without the chip-size lock: the run shows what that gives
    out["chip_lock"] = {"value": view.chip_spin.value(), "read_only": view.chip_spin.isReadOnly(),
                        "note": note.text() if note is not None and not note.isHidden() else ""}
    view._populate_layer_combo()
    view.layer_combo.setCurrentIndex(view.layer_combo.findData(layer.id()))
    view.capture_mode_combo.setCurrentIndex(view.capture_mode_combo.findData("layer_full"))
    if chip is not None:
        view.chip_spin.setValue(chip)
        view.stride_spin.setValue(chip)
    requests, runners, layers, boxes = [], [], [], []
    create, attach = view._create_job_runner, view._attach_job_outputs

    def create_recorded(request):
        runner = create(request)
        requests.append(request)
        runners.append(runner)
        return runner

    def attach_recorded(outputs):
        attached = attach(outputs)
        layers.extend(attached)
        return attached

    view._create_job_runner, view._attach_job_outputs = create_recorded, attach_recorded
    bar = ui.iface.messageBar.return_value.pushMessage
    bar_before = len(bar.call_args_list)
    widget_mod = _mod(pkg, "widgets.inference_widget")
    with mock.patch.object(widget_mod.QMessageBox, "warning", side_effect=lambda *a, **k: boxes.append(a[1:3])):
        t0 = time.time()
        view.infer_button.click()
        _pump(lambda: bool(requests) and not view._running, timeout_s)
    out["seconds"] = round(time.time() - t0, 2)
    out["running"] = view._running
    out["status"] = view.status_label.text() if not view.status_label.isHidden() else ""
    out["message_boxes"] = [list(b) for b in boxes]
    out["message_bar"] = [str(c.args[1]) if len(c.args) > 1 else str(c) for c in bar.call_args_list[bar_before:]]
    if requests:
        request, runner = requests[0], runners[0]
        out["request"] = {"size": [request.input.width, request.input.height], "bands": list(request.input.bands),
                          "tiling": request.tiling.to_dict(), "provider": request.provider.to_dict(),
                          "model": request.model.to_dict()}
        outcome = runner.outcome
        out.update({"kind": outcome.kind if outcome else None, "message": outcome.message if outcome else None,
                    "counts": outcome.counts if outcome else None,
                    "close_status": outcome.close_status if outcome else None,
                    "tile_ids": [t.tile_id for t in runner.manifest.tiles]})
    out["layers"] = [layer_record(lyr, arrays_dir, name) for lyr in layers]
    return out


def scenario_case_study_catalog(h, params):
    """The PyTorch model catalog on the Local tab: the class list
    before and after the plugin's worker is ready, then a torchvision resnet18 (class vector:
    constant tiles) and a torchgeo unet (label map) typed, picked and run on that worker. Then
    through the plugin's Model Browser and inference view: a torchvision vit_b_16, whose view locks
    the chip size at 224, and the unet with a class count its weights do not have (the field's value
    reaches the server, which refuses the load; the view shows why)."""

    from qgis.core import QgsCoordinateReferenceSystem, QgsProject, QgsRasterLayer

    import numpy as np

    pkg = load_plugin(params)
    selector_mod = _mod(pkg, "widgets.model_source_selector")
    plugin_settings = _mod(pkg, "plugin_settings")
    arrays_dir = os.path.join(h.run_dir, "arrays")
    project = QgsProject.instance()
    project.clear()
    project_dir = os.path.join(h.run_dir, "project")
    os.makedirs(project_dir, exist_ok=True)
    layers = {}
    for key in ("rgb", "bands4", "rgb448"):
        arr = np.load(params[f"{key}_npy"])
        extent = (EXTENT[0], EXTENT[3] - arr.shape[0] * 10.0, EXTENT[0] + arr.shape[1] * 10.0, EXTENT[3])
        layer = QgsRasterLayer(write_geotiff(os.path.join(project_dir, f"{key}.tif"), arr, extent), key)
        if not layer.isValid():
            raise RuntimeError(f"input raster {key} did not load")
        project.addMapLayer(layer)
        layers[key] = layer
    canvas, _facts = h.offscreen_canvas(256, QgsCoordinateReferenceSystem("EPSG:3857"))
    canvas.setLayers(list(layers.values()))
    supervisor = make_supervisor(pkg, python=params["worker_python"], launcher_dir=params["launcher_dir"],
                                 work_dir=os.path.join(h.run_dir, "worker-work"),
                                 cache_dir=os.path.join(h.run_dir, "worker-nxmndr-cache"),
                                 home=os.path.join(h.run_dir, "worker-home"))
    os.makedirs(os.path.join(h.run_dir, "worker-home"), exist_ok=True)

    selector = selector_mod.ModelSourceSelector(settings=plugin_settings.PluginSettings(),
                                                worker_capabilities=worker_capabilities_of(pkg, supervisor))
    selector.show()
    local_index = selector.tabs.indexOf(selector.local_widget)
    selector.tabs.setCurrentIndex(local_index)
    classes = selector.local_widget.model_class_selector
    out = {"offered_before_ready": list(classes.offered_classes())}
    try:
        out["worker"] = start_worker(pkg, supervisor)
        if out["worker"]["state"] != "ready":
            raise RuntimeError(f"local worker did not start: {out['worker']}\n" + "\n".join(supervisor._harness_log[-30:]))
        selector.tabs.setCurrentIndex(0)
        selector.tabs.setCurrentIndex(local_index)  # the tab refreshes its list when it is shown
        out["offered_after_ready"] = list(classes.offered_classes())
        out["resnet18"] = catalog_step(h, pkg, selector=selector, layer=layers["rgb"], canvas=canvas,
                                       supervisor=supervisor, path=params["resnet18_weights"], typed="resnet18",
                                       pick="torchvision / resnet18", arguments={}, chip=params["chip"],
                                       name="catalog_resnet18", arrays_dir=arrays_dir)
        out["unet"] = catalog_step(h, pkg, selector=selector, layer=layers["bands4"], canvas=canvas,
                                   supervisor=supervisor, path=params["unet_weights"], typed="UNET",
                                   pick="torchgeo / unet", arguments=params["unet_fields"], chip=params["chip"],
                                   name="catalog_unet", arrays_dir=arrays_dir)
        selector.cleanup()
        # The plugin's Model Browser on a stand-in QGIS interface, with the worker started above as its
        # local worker (what ModelBrowserUI.worker_supervisor creates on first use).
        iface = h.make_iface(canvas)
        ui = _mod(pkg, "ui").ModelBrowserUI(iface.mainWindow(), iface)
        ui._worker_supervisor = supervisor
        out["capabilities_seen_by_the_plugin"] = ui.worker_capabilities()
        out["vit_b_16"] = view_step(h, pkg, ui, layer=layers["rgb448"], typed="vit_b_16", pick="torchvision / vit_b_16",
                                    path=params["vit_b_16_weights"], name="catalog_vit_b_16", arrays_dir=arrays_dir)
        out["unet_wrong_classes"] = view_step(h, pkg, ui, layer=layers["bands4"], typed="unet", pick="torchgeo / unet",
                                              path=params["unet_weights"], arguments=params["unet_wrong_fields"],
                                              chip=params["chip"], name="catalog_unet_wrong", arrays_dir=arrays_dir)
        ui._worker_supervisor = None  # the worker is stopped below, with its record
        ui.unload()
    finally:
        selector.cleanup()
        out["worker_stop"] = stop_worker(pkg, supervisor)
        out["worker_log_tail"] = supervisor._harness_log[-20:]
    out["worker_stats"] = worker_stats(params.get("worker_stats_dir"))
    from contracts import host
    from qgis.PyQt.QtCore import PYQT_VERSION_STR

    out["forbidden_after"] = host.forbidden_loaded(sys.modules, host.runtime_tiled_forbidden(
        host.qt_binding_for(PYQT_VERSION_STR)))
    out["ml_modules_in_qgis"] = sorted(m for m in ("torch", "torchvision", "torchgeo", "timm") if m in sys.modules)
    return out


class XyzTileServer:
    """Loopback XYZ tiles (EPSG:3857 global grid, 256 px PNG) cut from an array on the case-study extent.

    Stands in for the Bing Maps XYZ layer of the original case study (no Bing access). Tiles are
    nearest-sampled from ``array`` (H, W, 3 uint8) with its extent's geotransform; outside the
    extent they are transparent.
    """

    HALF = 20037508.342789244

    def __init__(self, array, extent):
        import http.server
        import socketserver
        import threading

        self.array, self.extent, self.requests = array, extent, []
        server_self = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    z, x, y = (int(v) for v in self.path.strip("/").split(".")[0].split("/"))
                    body = server_self.tile_png(z, x, y)
                    server_self.requests.append([z, x, y])
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                except Exception:  # noqa: BLE001 - a bad path is a 404
                    body = b""
                    self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

            def server_bind(self):  # skip HTTPServer's reverse DNS lookup
                socketserver.TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address[:2]

        self.server = Server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tile_png(self, z, x, y):
        import numpy as np
        from qgis.PyQt.QtCore import QBuffer, QByteArray, QIODevice
        from qgis.PyQt.QtGui import QImage

        n, size = 2 ** z, 256
        res = 2 * self.HALF / (size * n)
        j, i = np.meshgrid(np.arange(size), np.arange(size))
        mx = -self.HALF + (x * size + j + 0.5) * res
        my = self.HALF - (y * size + i + 0.5) * res
        xmin, ymin, xmax, ymax = self.extent
        h, w = self.array.shape[:2]
        col = np.floor((mx - xmin) / ((xmax - xmin) / w)).astype(int)
        row = np.floor((ymax - my) / ((ymax - ymin) / h)).astype(int)
        inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        rgba = np.zeros((size, size, 4), np.uint8)
        rgba[inside, :3] = self.array[row[inside], col[inside]]
        rgba[inside, 3] = 255
        fmt = QImage.Format.Format_RGBA8888 if hasattr(QImage, "Format") else QImage.Format_RGBA8888
        image = QImage(np.ascontiguousarray(rgba).tobytes(), size, size, 4 * size, fmt).copy()
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly if hasattr(QIODevice, "OpenModeFlag") else QIODevice.WriteOnly)
        image.save(buffer, "PNG")
        return bytes(data)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def scenario_case_study_xyz(h, params):
    """The service-layer variant: a loopback XYZ layer, rendered by QGIS (capture), then tiled over the stream."""

    import numpy as np
    from osgeo import gdal
    from qgis.core import QgsCoordinateReferenceSystem, QgsProject, QgsRasterLayer

    pkg = load_plugin(params)
    registry = _mod(pkg, "provider_registry")
    registry.set_provider_registry(registry.ProviderRegistry([
        registry.ProviderRecord(id=REMOTE_ID, label="remote", is_remote=True, endpoint=params["remote_endpoint"]),
    ]))
    project = QgsProject.instance()
    project.clear()
    project_dir = os.path.join(h.run_dir, "project")
    os.makedirs(project_dir, exist_ok=True)
    project.setFileName(os.path.join(project_dir, "case_study_xyz.qgz"))
    fields = np.load(params["input_npy"])
    tiles = XyzTileServer(fields, EXTENT)
    out = {}
    try:
        uri = f"type=xyz&url=http://127.0.0.1:{tiles.port}/%7Bz%7D/%7Bx%7D/%7By%7D.png&zmin=0&zmax=19"
        layer = QgsRasterLayer(uri, "Synthetic XYZ (loopback)", "wms")
        if not layer.isValid():
            raise RuntimeError(f"XYZ layer did not load: {layer.error().summary()}")
        project.addMapLayer(layer)
        project.write()
        canvas, out["canvas"] = h.offscreen_canvas(SIZE, QgsCoordinateReferenceSystem("EPSG:3857"))
        canvas.setLayers([layer])
        from qgis.core import QgsRectangle

        canvas.setExtent(QgsRectangle(*EXTENT))
        h.render_canvas(canvas)
        ext = canvas.extent()
        out["canvas"]["canvas_extent"] = [ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum()]
        contracts = _mod(pkg, "contracts")
        model_selection = _mod(pkg, "model_selection")
        selection = contracts.ModelSelection(source_kind="local", locator=params["yolo_checkpoint"], format="pytorch",
                                             task="segmentation", model_class="ultralytics_yolo")
        view = make_view(pkg, canvas, {model_selection.SELECTION_KEY: selection.to_dict()}, chip=CHIP,
                         provider_id=REMOTE_ID)
        out["needs_rendered_input"] = view._layer_needs_rendered_input(layer)
        capture = view._capture_canvas_for_remote(layer, "center_1024")
        view._apply_capture_settings(capture)
        request = view.build_job_request(layer=layer, capture_mode="center_1024", provider_id=REMOTE_ID)
        out["request"] = {"input_mode": request.input.mode, "size": [request.input.width, request.input.height],
                          "geotransform": list(request.input.geotransform), "bands": list(request.input.bands),
                          "dtype": request.input.dtype}
        ds = gdal.Open(capture["path"])
        cap = np.stack([ds.GetRasterBand(b + 1).ReadAsArray() for b in range(3)], -1)
        out["capture"] = {"path": capture["path"], "size": [ds.RasterXSize, ds.RasterYSize],
                          "geotransform": list(ds.GetGeoTransform())}
        ds = None
        arrays_dir = os.path.join(h.run_dir, "arrays")
        os.makedirs(arrays_dir, exist_ok=True)
        np.save(os.path.join(arrays_dir, "xyz_capture_band0.npy"), cap[..., 0])
        out["job"], layers, _ = run_job(pkg, request, name_prefix="XYZ DelineateAnything")
        out["job"]["layers"] = [layer_record(lyr, arrays_dir, "xyz_dam") for lyr in layers]
    finally:
        tiles.close()
    out["tile_requests"] = len(tiles.requests)
    out["zooms"] = sorted({z for z, _, _ in tiles.requests})
    return out


SCENARIOS = {"case_study": scenario_case_study, "case_study_failures": scenario_case_study_failures,
             "case_study_xyz": scenario_case_study_xyz, "case_study_catalog": scenario_case_study_catalog}
