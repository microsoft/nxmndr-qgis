# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Required scenarios beyond the case study (a scenario module for ``headless/pyqgis_driver.py``).

Loaded through the driver's ``scenario_modules`` hook; reuses the case-study helpers
(``tst/integration/case_study/_case_study_scenarios.py``: the production builder view, JobRunner
start/finish with the contract's guard, layer records). Each scenario records facts; pytest
asserts:

- ``plugin_package``: the packaged plugin (zip from ``src/`` plus ``metadata.txt``, extracted into
  the isolated profile before launch) loaded through QGIS's own plugin machinery
  (``qgis.utils``: metadata, loadPlugin, startPlugin = classFactory + initGui, unloadPlugin);
- ``model_browser``: browse the selector's tabs, select two local models, restore one from the
  Saved tab of a new selector (same settings);
- ``remote_registry``: the Saved tab's remote provider lists a loopback server's model registry
  (ListModelRegistry), restores one entry with that provider and removes another
  (EvictModelRegistryEntry), all through the real wire client;
- ``native_vs_rendered``: 16-bit native samples reach the model unchanged; the rendered path
  gives the renderer's 8-bit RGB;
- ``crs_nodata_edges``: rotated/skewed UTM grid, nodata (a number and NaN), edge tiles and a
  halo (center-crop placement) with a coordinate-coded identity model;
- ``memory_and_responsiveness``: a 2048 x 2048 float job with the incremental writer (outstanding
  tiles and traced host memory bounded), the main thread's event loop responsive meanwhile,
  and a cancellation during host processing;
- ``sam_parity``: unary Predict and StreamPredict give identical SAM results for the same chip
  and options (the SAM 3 double over real gRPC, host wire client);
- ``overlay_grpc``: the real stream drives the overlay through pending -> in_flight -> ok/error,
  then a cancelled run, then a new run that receives a late event of the old job; the canvas
  is grabbed at each checkpoint and outline colors and positions are measured.
"""

import json
import os
import sys
import time


def _cs(params):
    if params["case_study_dir"] not in sys.path:
        sys.path.insert(0, params["case_study_dir"])
    import _case_study_scenarios as cs

    return cs


def _identity_request(pkg, desc, tiling, *, model_path, provider, job_id, output_dir):
    """A job for a first-band identity model. No task: the output stays raw float32 values. With
    task 'segmentation' the backend casts a 2-D output to uint16 labels (image_utils.
    prepare_segmentation_mask); a value that is not a whole label in [0, 65535] comes back raw
    with a task_warning instead of wrapping."""

    contracts = sys.modules[f"{pkg}.contracts"]
    return contracts.JobRequest(
        job_id=job_id, operation="tiled_inference", output_dir=output_dir,
        model=contracts.ModelSelection(source_kind="local", locator=model_path, format="onnx", task=""),
        provider=provider, input=desc, tiling=tiling, prompts=None, options={},
    )


def _remote(pkg, endpoint, timeout_s=120.0):
    contracts = sys.modules[f"{pkg}.contracts"]
    return contracts.ProviderConfig(provider_id="remote-test", compute_kind="remote", timeout_s=timeout_s,
                                    endpoint=endpoint)


def _read_band(path, band=1):
    from osgeo import gdal

    ds = gdal.Open(path)
    b = ds.GetRasterBand(band)
    data = b.ReadAsArray()
    mask = b.GetMaskBand().ReadAsArray() > 0
    info = {"gt": list(ds.GetGeoTransform()), "size": [ds.RasterXSize, ds.RasterYSize], "wkt": ds.GetProjection()}
    ds = None
    return data, mask, info


# --------------------------------------------------------------------------- packaged plugin

def scenario_plugin_package(h, params):
    """Load the installed plugin through qgis.utils (the path QGIS uses for installed plugins)."""

    import qgis.utils as utils
    from contracts import host
    from qgis.core import QgsApplication
    from qgis.PyQt.QtCore import PYQT_VERSION_STR

    name = params["package"]
    out = {"iface_available": utils.iface is not None, "plugin_paths_at_startup": list(utils.plugin_paths)}
    if utils.iface is None:
        utils.iface = h.make_iface()  # PYQGIS_STARTUP runs before QGIS sets qgis.utils.iface
        out["iface_source"] = "harness Mock(spec=QgisInterface)"
    else:
        out["iface_source"] = type(utils.iface).__name__
    # PYQGIS_STARTUP also runs before QGIS fills the plugin paths; set the profile's own plugin
    # directory the way QGIS does (qgisSettingsDirPath()/python/plugins, first on sys.path).
    home = os.path.join(QgsApplication.qgisSettingsDirPath(), "python", "plugins")
    if not utils.plugin_paths:
        utils.plugin_paths = [home]
    if home not in sys.path:
        sys.path.insert(0, home)
    out["plugin_paths"] = list(utils.plugin_paths)
    out["home_plugins_path"] = home
    utils.updateAvailablePlugins()
    out["available"] = name in utils.available_plugins
    out["metadata"] = {k: utils.pluginMetadata(name, k) for k in (
        "name", "version", "qgisMinimumVersion", "qgisMaximumVersion", "author", "description")}
    out["loaded"] = bool(utils.loadPlugin(name))
    module = sys.modules.get(name)
    out["module_file"] = getattr(module, "__file__", None)
    binding = host.qt_binding_for(PYQT_VERSION_STR)
    out["started"] = bool(utils.startPlugin(name))
    plugin = utils.plugins.get(name)
    out["plugin_class"] = type(plugin).__name__ if plugin is not None else None
    out["forbidden_after_start"] = host.forbidden_loaded(sys.modules, host.runtime_load_forbidden(binding))
    actions = []
    main = utils.iface.mainWindow()
    if main is not None:
        from qgis.PyQt.QtWidgets import QAction

        actions = sorted({a.text() for a in main.findChildren(QAction) if a.text()})
    out["actions_after_start"] = actions
    out["unloaded"] = bool(utils.unloadPlugin(name))
    out["still_registered"] = name in utils.plugins
    out["modules_left"] = sorted(m for m in sys.modules if m == name or m.startswith(name + "."))
    out["forbidden_after_unload"] = host.forbidden_loaded(sys.modules, host.runtime_load_forbidden(binding))
    out["errors_reported"] = [d["text"] for d in h.dialogs if d["kind"] == "qgis.utils.showException"]
    return out


# --------------------------------------------------------------------------- model browser

def scenario_model_browser(h, params):
    cs = _cs(params)
    pkg = cs.load_plugin(params)
    from qgis.PyQt.QtWidgets import QApplication

    plugin_settings = cs._mod(pkg, "plugin_settings")
    selector_mod = cs._mod(pkg, "widgets.model_source_selector")
    search_result = cs._mod(pkg, "widgets.search_result")
    model_selection = cs._mod(pkg, "model_selection")
    settings = plugin_settings.PluginSettings()
    out = {}

    first = selector_mod.ModelSourceSelector(settings=settings)
    out["tabs"] = [first.tabs.tabText(i) for i in range(first.tabs.count())]
    classes = first.local_widget.model_class_selector.combo
    out["local_classes"] = [classes.itemText(i) for i in range(classes.count())]
    # A worker environment that has the ultralytics package: only its directory layout, which is all
    # the Local tab reads before a worker is ready (runtime.launch.environment_has_module).
    from qgis.core import QgsSettings

    runtime_settings = cs._mod(pkg, "runtime.settings")
    worker_python_key = f"{runtime_settings.SETTINGS_PREFIX}/{runtime_settings.SETTINGS_KEYS['worker_python']}"
    out["worker_python_before"] = str(QgsSettings().value(worker_python_key, "") or "")
    env_dir = os.path.join(h.run_dir, "worker-env-with-ultralytics")
    package = os.path.join(env_dir, "lib", "python3.12", "site-packages", "ultralytics")
    os.makedirs(os.path.join(env_dir, "bin"))
    os.makedirs(package)
    for path in (os.path.join(env_dir, "bin", "python"), os.path.join(package, "__init__.py")):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("")
    QgsSettings().setValue(worker_python_key, os.path.join(env_dir, "bin", "python"))
    first.local_widget.on_tab_activated()  # the tab reads the environment when it is shown
    out["local_classes_with_ultralytics"] = [classes.itemText(i) for i in range(classes.count())]
    emitted = []
    first.model_selected.connect(emitted.append)
    for path, model_class in ((params["onnx_model"], ""), (params["yolo_checkpoint"], "ultralytics_yolo")):
        before = len(emitted)
        first.local_widget.file_path.setText(path)
        first.local_widget.model_class_selector.set_selected_class(model_class)
        first.local_widget.select_button.setEnabled(True)
        first.local_widget.select_button.click()
        cs._pump(lambda: len(emitted) > before, 5.0)
    out["first_emissions"] = len(emitted)
    out["selections"] = [p.get(model_selection.SELECTION_KEY) for p in emitted]
    QgsSettings().setValue(worker_python_key, out["worker_python_before"])
    first.cleanup()
    first.deleteLater()
    QApplication.processEvents()

    second = selector_mod.ModelSourceSelector(settings=settings)
    restored = []
    second.model_selected.connect(restored.append)
    saved = second.previous_widget
    out["saved_providers"] = [saved.provider_combo.itemData(i) for i in range(saved.provider_combo.count())]
    cards = saved.result_list.content.findChildren(search_result.SearchResultWidget)
    out["saved_cards"] = len(cards)
    target = next((c for c in cards if params["onnx_model"] in json.dumps(c.model_info, default=str)), None)
    out["restore_card_found"] = target is not None
    if target is not None:
        target.select_button.click()
        cs._pump(lambda: bool(restored), 5.0)
    out["restore_emissions"] = len(restored)
    out["restored"] = restored[0].get(model_selection.SELECTION_KEY) if restored else None
    registry_blob = json.dumps(settings.model_registry() if hasattr(settings, "model_registry") else {}, default=str)
    out["registry_mentions_onnx"] = params["onnx_model"] in registry_blob
    out["registry_has_secret_like_key"] = any(k in registry_blob.lower() for k in ('"token"', "api_key", "password"))
    second.cleanup()
    return out


# --------------------------------------------------------------------------- remote model registry

def scenario_remote_registry(h, params):
    """The Saved tab on a remote provider: list, restore and remove over the real wire client."""

    cs = _cs(params)
    pkg = cs.load_plugin(params)
    from qgis.PyQt.QtWidgets import QApplication

    streaming = cs._mod(pkg, "inference.streaming")
    plugin_settings = cs._mod(pkg, "plugin_settings")
    provider_registry = cs._mod(pkg, "provider_registry")
    selector_mod = cs._mod(pkg, "widgets.model_source_selector")
    search_result = cs._mod(pkg, "widgets.search_result")
    model_selection = cs._mod(pkg, "model_selection")
    client_mod, _bundle = streaming.load_wire_client()
    pb2 = client_mod.inference_pb2
    models = [params["models"]["float32"], params["models"]["uint8"]]

    def server_sources():
        client = client_mod.InferenceGrpcClient(params["endpoint"], timeout=60, max_attempts=1)
        try:
            return sorted(entry.source for entry in client.list_model_registry())
        finally:
            client.close()

    # The server records a registry entry for every model it loads.
    client = client_mod.InferenceGrpcClient(params["endpoint"], timeout=60, max_attempts=1)
    try:
        for path in models:
            client.load_model_result("", pb2.ModelSpec(format=pb2.ONNX, source=path, task=pb2.SEGMENTATION))
    finally:
        client.close()
    out = {"server_before": server_sources()}

    settings = plugin_settings.PluginSettings()
    settings.set_remote_inference_providers([{"name": "Registry box", "url": params["endpoint"]}])
    provider_registry.initialize_provider_registry(settings)
    selector = selector_mod.ModelSourceSelector(settings=settings)
    saved = selector.previous_widget
    out["providers"] = [saved.provider_combo.itemData(i) for i in range(saved.provider_combo.count())]

    def cards():
        """The Saved cards on screen: the list's layout (a replaced list's cards are deleted later)."""

        QApplication.processEvents()
        layout = saved.result_list.content_layout
        shown = [layout.itemAt(i).widget() for i in range(layout.count())]
        return {card.model_info.get("source"): card for card in shown
                if isinstance(card, search_result.SearchResultWidget)}

    saved.provider_combo.setCurrentIndex(saved.provider_combo.findData("remote-0"))
    listed = cards()
    out["listed"] = sorted(listed)
    restored = []
    selector.model_selected.connect(restored.append)
    if models[0] in listed:
        listed[models[0]].select_button.click()
        cs._pump(lambda: bool(restored), 5.0)
    if restored:
        payload = restored[0]
        out["restored"] = dict(payload.get(model_selection.SELECTION_KEY) or {})
        out["restored_preferred_provider"] = payload.get("preferred_provider_id")
        out["default_provider"] = model_selection.prepare_model_info(payload, settings=settings)["default_provider"]
    if models[1] in listed:
        listed[models[1]].remove_button.click()
    out["listed_after_remove"] = sorted(cards())
    out["server_after"] = server_sources()
    selector.cleanup()
    return out


# --------------------------------------------------------------------------- native versus rendered

def scenario_native_vs_rendered(h, params):
    import numpy as np
    from osgeo import gdal, osr
    from qgis.core import QgsCoordinateReferenceSystem, QgsProject, QgsRasterLayer

    cs = _cs(params)
    pkg = cs.load_plugin(params)
    contracts = cs._mod(pkg, "contracts")
    adapters = cs._mod(pkg, "core.adapters")
    canvas_mod = cs._mod(pkg, "widgets.canvas")
    size = 256
    rows, cols = np.mgrid[0:size, 0:size]
    band1 = (rows * 250 + cols).astype(np.uint16)  # up to 64005: well outside the 8-bit range
    path = os.path.join(h.run_dir, "ms16.tif")
    ds = gdal.GetDriverByName("GTiff").Create(path, size, size, 4, gdal.GDT_UInt16)
    ds.SetGeoTransform((500000.0, 10.0, 0.0, 4000000.0, 0.0, -10.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    ds.SetProjection(srs.ExportToWkt())
    for b in range(4):
        ds.GetRasterBand(b + 1).WriteArray((band1 // (b + 1)).astype(np.uint16))
    ds = None
    layer = QgsRasterLayer(path, "ms16")
    QgsProject.instance().addMapLayer(layer)
    tiling = contracts.TilingSpec(chip_width=64, chip_height=64, window_width=64, window_height=64, stride_x=64,
                                  stride_y=64)
    remote = _remote(pkg, params["endpoint"])
    out = {}
    desc = adapters.describe_gdal_source(path, dtype="float32")  # uint16 samples cast exactly for the model
    req = _identity_request(pkg, desc, tiling, model_path=params["models"]["float32"], provider=remote,
                            job_id="native00001", output_dir=os.path.join(h.run_dir, "native"))
    out["native"], _layers, _ = cs.run_job(pkg, req, name_prefix="native")
    out["native"]["descriptor"] = {"mode": desc.mode, "dtype": desc.dtype, "bands": list(desc.bands)}
    if out["native"]["kind"] == "result":
        pred, mask, _ = _read_band(os.path.join(req.output_dir, out["native"]["output_dir_files"][0]))
        out["native"]["equals_band1"] = bool(np.array_equal(pred, band1.astype(np.float32)))
        out["native"]["max_value"] = float(pred.max())
    canvas, _facts = h.offscreen_canvas(size, QgsCoordinateReferenceSystem("EPSG:32611"))
    canvas.setLayers([layer])
    canvas.setExtent(layer.extent())
    h.render_canvas(canvas)
    cap = canvas_mod.render_capture(canvas, os.path.join(h.run_dir, "rendered.tif"), "viewport_full", size=size)
    rdesc = adapters.describe_gdal_source(cap["path"], mode="rendered", bands=(1, 2, 3), dtype="uint8")
    req = _identity_request(pkg, rdesc, tiling, model_path=params["models"]["uint8"], provider=remote,
                            job_id="rendered001", output_dir=os.path.join(h.run_dir, "rendered"))
    out["rendered"], _layers, _ = cs.run_job(pkg, req, name_prefix="rendered")
    out["rendered"]["descriptor"] = {"mode": rdesc.mode, "dtype": rdesc.dtype, "bands": list(rdesc.bands)}
    if out["rendered"]["kind"] == "result":
        pred, _mask, _ = _read_band(os.path.join(req.output_dir, out["rendered"]["output_dir_files"][0]))
        red, _m, _ = _read_band(cap["path"], 1)
        out["rendered"]["equals_capture_red"] = bool(np.array_equal(pred, red.astype(np.float32)))
        out["rendered"]["max_value"] = float(pred.max())
        same = pred.shape == band1.shape and float((pred == band1.astype(np.float32)).mean())
        out["rendered"]["fraction_equal_to_native_band1"] = same
    return out


# --------------------------------------------------------------------------- CRS, nodata, edges, halo

def scenario_crs_nodata_edges(h, params):
    import numpy as np
    from osgeo import gdal, osr

    cs = _cs(params)
    pkg = cs.load_plugin(params)
    contracts = cs._mod(pkg, "contracts")
    adapters = cs._mod(pkg, "core.adapters")
    width, height = 150, 110  # not multiples of the 16-pixel window: partial edge tiles
    gt = (440720.0, 30.0, 5.0, 3751320.0, 4.0, -30.0)  # rotated and skewed
    rows, cols = np.mgrid[0:height, 0:width]
    code = (rows * width + cols).astype(np.float32)
    tiling = contracts.TilingSpec(chip_width=32, chip_height=32, window_width=16, window_height=16, stride_x=16,
                                  stride_y=16)  # halo 8: the center-crop placement case
    out = {}
    for key, nodata in (("number", -9999.0), ("nan", float("nan"))):
        data = code.copy()
        data[40:60, 70:95] = nodata  # an interior nodata block
        data[:, :3] = nodata  # and a strip on the raster edge
        path = os.path.join(h.run_dir, f"coded_{key}.tif")
        ds = gdal.GetDriverByName("GTiff").Create(path, width, height, 1, gdal.GDT_Float32)
        ds.SetGeoTransform(gt)
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(32611)
        ds.SetProjection(srs.ExportToWkt())
        ds.GetRasterBand(1).SetNoDataValue(nodata)
        ds.GetRasterBand(1).WriteArray(data)
        ds = None
        desc = adapters.describe_gdal_source(path)
        req = _identity_request(pkg, desc, tiling, model_path=params["models"]["float32"],
                                provider=_remote(pkg, params["endpoint"]), job_id=f"nodata{key[:3]}01",
                                output_dir=os.path.join(h.run_dir, f"out_{key}"))
        summary, _layers, runner = cs.run_job(pkg, req, name_prefix=f"nodata {key}")
        rec = {"kind": summary["kind"], "message": summary["message"], "tiles": len(summary["tile_ids"]),
               "descriptor_nodata": desc.nodata, "final_states": set(summary["final_states"].values()),
               "tile_errors": dict(list(summary["tile_errors"].items())[:3])}
        if summary["kind"] == "result":
            pred, mask, info = _read_band(os.path.join(req.output_dir, summary["output_dir_files"][0]))
            valid_in = ~np.isnan(data) if key == "nan" else data != nodata
            rec.update({
                "gt_equal": info["gt"] == list(gt), "size": info["size"],
                "crs_equal": osr.SpatialReference(wkt=info["wkt"]).IsSame(srs) == 1,
                "values_equal_where_valid": bool(np.array_equal(pred[valid_in], code[valid_in])),
                "mask_equals_input_validity": bool(np.array_equal(mask, valid_in)),
                "edge_tile_ids": [t.tile_id for t in runner.manifest.tiles
                                  if t.dest_window.width < 16 or t.dest_window.height < 16][:4],
                "edge_tiles": sum(1 for t in runner.manifest.tiles
                                  if t.dest_window.width < 16 or t.dest_window.height < 16),
            })
        rec["final_states"] = sorted(rec["final_states"])
        out[key] = rec
    return out


# --------------------------------------------------------------------------- memory and responsiveness

def scenario_memory_and_responsiveness(h, params):
    import functools
    import threading
    import tracemalloc

    import numpy as np
    from osgeo import gdal, osr
    from qgis.PyQt.QtCore import QTimer

    cs = _cs(params)
    pkg = cs.load_plugin(params)
    contracts = cs._mod(pkg, "contracts")
    adapters = cs._mod(pkg, "core.adapters")
    worker = cs._mod(pkg, "widgets.inference_worker")
    size = int(params.get("size", 2048))
    chip = int(params.get("chip", 64))
    window = int(params.get("max_inflight", 4))
    path = os.path.join(h.run_dir, "large.tif")
    ds = gdal.GetDriverByName("GTiff").Create(path, size, size, 1, gdal.GDT_Float32, options=["TILED=YES"])
    ds.SetGeoTransform((0.0, 1.0, 0.0, float(size), 0.0, -1.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(3857)
    ds.SetProjection(srs.ExportToWkt())
    band = ds.GetRasterBand(1)
    for r0 in range(0, size, 256):  # written in strips: the host never holds the whole raster
        rows, cols = np.mgrid[r0:r0 + 256, 0:size]
        band.WriteArray((rows * size + cols).astype(np.float32), 0, r0)
    ds = None
    raster_bytes = size * size * 4
    tiling = contracts.TilingSpec(chip_width=chip, chip_height=chip, window_width=chip, window_height=chip,
                                  stride_x=chip, stride_y=chip)
    counters = {"reads": 0, "responses": 0, "max_outstanding": 0}
    lock = threading.Lock()

    def counting_adapter(descriptor):
        inner = adapters.open_adapter(descriptor)
        read = inner.read_chip

        def read_chip(tile, spec):
            with lock:
                counters["reads"] += 1
                counters["max_outstanding"] = max(counters["max_outstanding"], counters["reads"] - counters["responses"])
            return read(tile, spec)

        inner.read_chip = read_chip
        return inner

    def counting_transport(endpoint, **kwargs):
        from importlib import import_module

        transport = import_module(f"{pkg}.inference.streaming").GrpcTileSession(endpoint, **kwargs)
        stream = transport.stream

        def counted(requests, **kw):
            for resp in stream(requests, **kw):
                with lock:
                    counters["responses"] += 1
                yield resp

        transport.stream = counted
        return transport

    task_factory = functools.partial(worker.TiledInferenceTask, adapter_factory=counting_adapter,
                                     transport_factory=counting_transport)
    desc = adapters.describe_gdal_source(path)
    req = _identity_request(pkg, desc, tiling, model_path=params["models"]["float32"],
                            provider=_remote(pkg, params["endpoint"]), job_id="large00001",
                            output_dir=os.path.join(h.run_dir, "large_out"))
    ticks = []
    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    tracemalloc.start()
    tracemalloc.reset_peak()
    base, _ = tracemalloc.get_traced_memory()
    runner = worker.JobRunner(req, max_inflight=window, task_factory=task_factory)
    rec = cs.JobRecorder(pkg, runner)
    rec.t0 = time.time()
    timer.start()
    runner.start()
    summary, _layers = cs.finish_job(pkg, runner, rec, req, timeout_s=600.0)
    timer.stop()
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    out = {
        "raster_bytes": raster_bytes, "chip_bytes": chip * chip * 4, "tiles": len(runner.manifest.tiles),
        "window": window, "counters": dict(counters), "traced_peak_bytes": peak - base,
        "job": {k: summary[k] for k in ("kind", "message", "seconds", "limits")},
        "timer_ticks": len(ticks), "max_tick_gap_s": round(max(gaps), 3) if gaps else None,
    }
    if summary["kind"] == "result":
        pred, _mask, _ = _read_band(os.path.join(req.output_dir, summary["output_dir_files"][0]))
        rows, cols = np.mgrid[0:size, 0:size]
        out["identity"] = bool(np.array_equal(pred, (rows * size + cols).astype(np.float32)))
        del pred, rows, cols

    # cancellation while the host is reading and writing tiles
    req = _identity_request(pkg, desc, tiling, model_path=params["models"]["float32"],
                            provider=_remote(pkg, params["endpoint"]), job_id="large00002",
                            output_dir=os.path.join(h.run_dir, "large_cancel"))
    runner, rec = cs.start_job(pkg, req, name_prefix="large cancel", max_inflight=window)
    cs._pump(lambda: sum(1 for e in rec.events if e["tile_state"] == "ok") >= 20, 120.0)
    ok_at_cancel = sum(1 for e in rec.events if e["tile_state"] == "ok")
    cancelled_at = time.time()
    runner.cancel("harness: cancel during host processing")
    cs._pump(lambda: rec.terminal is not None, 120.0)
    out["cancel_to_terminal_s"] = round(time.time() - cancelled_at, 3)
    summary, _ = cs.finish_job(pkg, runner, rec, req)
    out["cancel"] = {"kind": summary["kind"], "ok_at_cancel": ok_at_cancel, "tiles": len(summary["tile_ids"]),
                     "final_state_counts": {s: list(summary["final_states"].values()).count(s)
                                            for s in set(summary["final_states"].values())},
                     "output_dir_files": summary["output_dir_files"]}
    return out


# --------------------------------------------------------------------------- SAM unary / streaming parity

def scenario_sam_parity(h, params):
    import numpy as np

    cs = _cs(params)
    pkg = cs.load_plugin(params)
    streaming = cs._mod(pkg, "inference.streaming")
    client_mod, _bundle = streaming.load_wire_client()
    pb2 = client_mod.inference_pb2
    client = client_mod.InferenceGrpcClient(params["endpoint"], timeout=60, max_attempts=1)
    spec = pb2.ModelSpec(format=pb2.HUGGINGFACE, source=params["sam_repo"], task=pb2.SEGMENTATION)
    model_id = client.load_model_result("", spec).model_id
    rng = np.random.default_rng(3)
    chip = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    cases = {
        "unprompted": {},
        "text": {"sam_text_prompt": "field"},
        "box": {"sam_input_bbox": "[8, 10, 40, 30]"},
        "points": {"sam_input_points": "[[20, 20], [30, 25]]", "sam_input_labels": "[1, 0]"},
        "box_and_text": {"sam_input_bbox": "[8, 10, 40, 30]", "sam_text_prompt": "field"},
    }
    keys = ("result_type", "payload_format", "sam_prompt")
    out = {}
    try:
        for name, options in cases.items():
            unary = client.predict(model_id=model_id, tensor=chip, options={"task_type": "segmentation", **options})
            session = f"parity-{name}"
            client.open_session(session_id=session, spec=spec, options={"task_type": "segmentation"})
            (stream,) = list(client.stream_predict(session_id=session, tiles=[("t0", chip, options or None)]))
            client.close_session(session)
            smeta = dict(stream.metadata)
            out[name] = {
                "equal_bytes": bytes(unary.output) == bytes(stream.output),
                "equal_shape": list(unary.shape) == list(stream.shape),
                "equal_dtype": unary.dtype == stream.dtype,
                "unary_meta": {k: unary.metadata.get(k) for k in keys},
                "stream_meta": {k: smeta.get(k) for k in keys},
                "shape": list(stream.shape),
                "nonzero": int(np.count_nonzero(np.frombuffer(bytes(stream.output), dtype=np.dtype(stream.dtype)))),
            }
    finally:
        client.close()
    return out


# --------------------------------------------------------------------------- the overlay over real gRPC

BLACK = (0, 0, 0)
OVERLAY_SIZE, OVERLAY_EXTENT = 200, (-4.5, -67.5, 195.5, 132.5)  # 1 map unit per pixel, edges on pixel centres
EDGES = {"top": (0, 1), "right": (1, 2), "bottom": (3, 2), "left": (3, 0)}
OUTER = {"r0_c0": ("top", "left"), "r0_c1": ("top", "right"), "r1_c0": ("bottom", "left"), "r1_c1": ("bottom", "right")}


def scenario_overlay_grpc(h, params):
    import numpy as np
    from osgeo import gdal, osr
    from qgis.core import QgsCoordinateReferenceSystem, QgsPointXY, QgsRectangle
    from qgis.PyQt.QtCore import QCoreApplication
    from qgis.PyQt.QtGui import QColor

    cs = _cs(params)
    pkg = cs.load_plugin(params)
    contracts = cs._mod(pkg, "contracts")
    adapters = cs._mod(pkg, "core.adapters")
    controller_mod = cs._mod(pkg, "widgets.inference_controller")
    tiling_mod = cs._mod(pkg, "widgets.tiling")
    worker = cs._mod(pkg, "widgets.inference_worker")
    palette = cs._mod(pkg, "widgets.tile_state").TILE_PALETTE
    gate = params["gate_dir"]

    def composite(rgba, background=BLACK):
        r, g, b, a = rgba
        return tuple(round(c * a / 255 + bc * (1 - a / 255)) for c, bc in zip((r, g, b), background))

    path = os.path.join(h.run_dir, "overlay_input.tif")
    ds = gdal.GetDriverByName("GTiff").Create(path, 128, 128, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((0.0, 1.0, 0.0, 128.0, 0.0, -1.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(3857)
    ds.SetProjection(srs.ExportToWkt())
    rows, cols = np.mgrid[0:128, 0:128]
    ds.GetRasterBand(1).WriteArray((rows * 128 + cols).astype(np.float32))
    ds = None
    desc = adapters.describe_gdal_source(path)
    tiling = contracts.TilingSpec(chip_width=64, chip_height=64, window_width=64, window_height=64, stride_x=64,
                                  stride_y=64)
    canvas, facts = h.offscreen_canvas(OVERLAY_SIZE, QgsCoordinateReferenceSystem("EPSG:3857"))
    canvas.setCanvasColor(QColor(*BLACK))
    canvas.setExtent(QgsRectangle(*OVERLAY_EXTENT))
    QCoreApplication.processEvents()
    controller = controller_mod.InferenceController()
    overlay = tiling_mod.TilingOverlay(canvas)
    legend = tiling_mod.TileStatusLegend()
    presenter = tiling_mod.TileStatusPresenter(lambda: overlay, legend)
    presenter.bind(controller)
    h._keep.extend([controller, overlay, legend, presenter])
    # The probed (outer) edges lie on the input grid's outline, the capture bound, which the overlay
    # draws under the tiles during a job: the expected colours are
    # composited on the bound over the black canvas.
    bound = overlay._capture_band.strokeColor()
    edge_background = composite((bound.red(), bound.green(), bound.blue(), bound.alpha()))
    expected_rgb = {state: composite(style.rgba, edge_background) for state, style in palette.items()}
    finished = []
    controller.job_finished.connect(lambda job_id, kind, msg: finished.append([job_id, kind]))

    def to_pixel(x, y):
        p = canvas.getCoordinateTransform().transform(QgsPointXY(x, y))
        return p.x(), p.y()

    def probe(image, tile, which, state):
        first, second = EDGES[which]
        (x0, y0), (x1, y1) = tile.geometry[first], tile.geometry[second]
        mx, my = to_pixel((x0 + x1) / 2, (y0 + y1) / 2)
        horizontal = which in ("top", "bottom")
        want = expected_rgb[state]
        best = None
        for a in range(-8, 9):
            for c in range(-2, 3):
                px = int(round(mx - 0.5 + (a if horizontal else c)))
                py = int(round(my - 0.5 + (c if horizontal else a)))
                col = QColor(image.pixel(px, py))
                rgb = (col.red(), col.green(), col.blue())
                dist = max(abs(p - q) for p, q in zip(rgb, want))
                across = abs((py + 0.5 - my) if horizontal else (px + 0.5 - mx))
                if best is None or (dist, across) < (best["distance"], best["across_px"]):
                    best = {"rgb": rgb, "distance": dist, "across_px": across}
        best["nearest_state"] = min(expected_rgb, key=lambda s: sum(abs(a - b) for a, b in zip(best["rgb"], expected_rgb[s])))
        return best

    def checkpoint(name, board):
        canvas.refresh()
        QCoreApplication.processEvents()
        image = canvas.grab().toImage()
        snapshot = h.artifact(f"overlay_grpc_{name}.png")
        image.save(snapshot, "PNG")
        tiles = {}
        for tile in board_manifest[0].tiles:
            state = board.state(tile.tile_id)
            tiles[tile.tile_id] = {"state": state, "painted": overlay.painted_state(tile.tile_id),
                                   "edges": {e: probe(image, tile, e, state) for e in OUTER[tile.tile_id]}}
        return {"snapshot": snapshot, "tiles": tiles, "legend": legend.counts()}

    board_manifest = []

    def start(job_id, **kwargs):
        req = _identity_request(pkg, desc, tiling, model_path=params["models"]["float32"],
                                provider=_remote(pkg, params["endpoint"]), job_id=job_id,
                                output_dir=os.path.join(h.run_dir, job_id))
        runner = worker.JobRunner(req, max_inflight=1)
        board = controller.start_job(runner.manifest, runner)
        board_manifest[:] = [runner.manifest]
        return runner, board

    def wait_states(board, expected, timeout=60.0):
        return cs._pump(lambda: all(board.state(t) == s and overlay.painted_state(t) == s for t, s in expected.items()),
                        timeout)

    touch = cs._touch
    out = {"canvas": facts, "expected_rgb": expected_rgb, "checkpoints": {}}
    # job 1: in flight while the rest wait, then ok, error (the server fails r0_c1), in flight, pending
    for t in ("r0_c0", "r1_c0"):
        touch(os.path.join(gate, f"hold-{t}"))
    runner1, board1 = start("overlay0001")
    out["reached_a"] = wait_states(board1, {"r0_c0": "in_flight", "r0_c1": "pending", "r1_c0": "pending",
                                            "r1_c1": "pending"}) and cs._pump(
        lambda: os.path.exists(os.path.join(gate, "entered-r0_c0")), 60.0)
    out["checkpoints"]["a_in_flight"] = checkpoint("a_in_flight", board1)
    touch(os.path.join(gate, "release-r0_c0"))
    out["reached_b"] = wait_states(board1, {"r0_c0": "ok", "r0_c1": "error", "r1_c0": "in_flight", "r1_c1": "pending"})
    out["checkpoints"]["b_mixed"] = checkpoint("b_mixed", board1)
    touch(os.path.join(gate, "release-r1_c0"))
    cs._pump(lambda: any(j == "overlay0001" for j, _ in finished), 60.0)
    # repaints are coalesced: the final states reach the overlay after the terminal event
    out["reached_c"] = wait_states(board1, {"r0_c0": "ok", "r0_c1": "error", "r1_c0": "ok", "r1_c1": "ok"})
    out["checkpoints"]["c_done"] = checkpoint("c_done", board1)
    out["job1_terminal"] = board1.terminal
    for t in ("r0_c0", "r1_c0"):
        for kind in ("hold", "release", "entered"):
            p = os.path.join(gate, f"{kind}-{t}")
            if os.path.exists(p):
                os.remove(p)

    # job 2: cancelled while its first tile waits at the server
    for t in ("r0_c0", "r0_c1", "r1_c0", "r1_c1"):
        touch(os.path.join(gate, f"hold-{t}"))
    runner2, board2 = start("overlay0002")
    cs._pump(lambda: os.path.exists(os.path.join(gate, "entered-r0_c0")), 60.0)
    controller.cancel()
    cs._pump(lambda: any(j == "overlay0002" for j, _ in finished), 60.0)
    out["reached_d"] = wait_states(board2, {t: "cancelled" for t in OUTER})
    out["checkpoints"]["d_cancelled"] = checkpoint("d_cancelled", board2)
    out["job2_terminal"] = board2.terminal
    for t in ("r0_c0", "r0_c1", "r1_c0", "r1_c1"):
        touch(os.path.join(gate, f"release-{t}"))
        os.remove(os.path.join(gate, f"hold-{t}"))

    # job 3: a new run; a late event of job 2 arrives while it runs and must change nothing
    runner3, board3 = start("overlay0003")
    late = contracts.JobEvent(job_id="overlay0002", seq=10_000, kind="tile_state", session_id=runner2.manifest.session_id,
                              tile_id="r0_c0", tile_state="ok")
    controller.post_event(late)
    cs._pump(lambda: any(j == "overlay0003" for j, _ in finished), 60.0)
    # the server fails r0_c1 in every job
    out["reached_e"] = wait_states(board3, {"r0_c0": "ok", "r0_c1": "error", "r1_c0": "ok", "r1_c1": "ok"})
    out["checkpoints"]["e_new_run"] = checkpoint("e_new_run", board3)
    out["job3_terminal"] = board3.terminal
    out["board2_after_late_event"] = board2.states()
    out["board3_dropped"] = board3.dropped
    out["finished"] = finished
    controller.shutdown()
    return out


SCENARIOS = {
    "plugin_package": scenario_plugin_package,
    "model_browser": scenario_model_browser,
    "remote_registry": scenario_remote_registry,
    "native_vs_rendered": scenario_native_vs_rendered,
    "crs_nodata_edges": scenario_crs_nodata_edges,
    "memory_and_responsiveness": scenario_memory_and_responsiveness,
    "sam_parity": scenario_sam_parity,
    "overlay_grpc": scenario_overlay_grpc,
}
