# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Scenario module for chunk 7's headless driver: Quick Labels end to end inside QGIS.app (plan chunk 5).

Loaded through the driver's ``scenario_modules`` hook (``run_qgis(..., scenario_modules=[this
file])``), so isolation, the network guard, dialog stubs, result.json and ``os._exit`` are the
driver's (this file was a copy of the driver until chunk 7 final; wave2-chunk-5 [7]).

One scenario, ``quick_labels``, runs the production chain once (with the panel's options
``align``, ``vectorize``, ``custom_prompt`` and ``classes``, a categorized vector layer as
"Classes from"):

  offscreen canvas showing a georeferenced synthetic raster
  -> QuickLabelsWidget.generate_quick_labels (chunk 5 orchestration)
  -> chunk 3's real capture, crop, loader and GeoTIFF writer (QImage and GDAL: no Pillow and
     no rasterio in QGIS; ``cv2`` is an assertion stub: QGIS must not call OpenCV)
  -> the production WorkerSupervisor over QProcess -> a real worker process (matched worker
     environment, stub gRPC service, chunk 5's discovered cloud handler)
  -> a loopback HTTP stub playing OpenAI or Azure OpenAI
  -> the returned PNG written as a georeferenced layer.

The scenario records facts; the test asserts.
"""

import json
import os
import sys
import time


def smooth_field(size, seed):
    """A smooth random RGB field (bicubic upsampling), uint8, on host NumPy/SciPy."""

    import numpy as np
    from scipy import ndimage

    rng = np.random.RandomState(seed)
    coarse = rng.randint(0, 255, (size // 16 + 1, size // 16 + 1, 3)).astype(np.float32)
    field = np.stack([ndimage.zoom(coarse[:, :, b], 16, order=3) for b in range(3)], axis=-1)
    return np.clip(field[:size, :size], 0, 255).astype(np.uint8)


def write_raster(path, pixels, origin, pixel_size, epsg):
    from osgeo import gdal, osr

    gdal.UseExceptions()
    height, width = pixels.shape[:2]
    ds = gdal.GetDriverByName("GTiff").Create(path, width, height, 3, gdal.GDT_Byte)
    ds.SetGeoTransform((origin[0], pixel_size, 0.0, origin[1], 0.0, -pixel_size))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    ds.SetProjection(srs.ExportToWkt())
    for band in range(3):
        ds.GetRasterBand(band + 1).WriteArray(pixels[:, :, band])
    ds = None


def read_raster(path):
    import numpy as np
    from osgeo import gdal

    ds = gdal.Open(path)
    bands = [ds.GetRasterBand(i + 1).ReadAsArray() for i in range(ds.RasterCount)]
    info = {"geotransform": list(ds.GetGeoTransform()), "width": ds.RasterXSize, "height": ds.RasterYSize,
            "count": ds.RasterCount}
    ds = None
    return np.stack(bands, axis=-1), info


def rgb_png(array):
    """[H, W, 3] uint8 -> PNG bytes, with QImage (QGIS ships no Pillow)."""

    import numpy as np
    from qgis.PyQt.QtCore import QBuffer, QByteArray, QIODevice
    from qgis.PyQt.QtGui import QImage

    data = np.ascontiguousarray(array, dtype=np.uint8)
    height, width = data.shape[:2]
    fmt = QImage.Format.Format_RGB888 if hasattr(QImage, "Format") else QImage.Format_RGB888
    image = QImage(data.tobytes(), width, height, 3 * width, fmt).copy()
    raw = QByteArray()
    buffer = QBuffer(raw)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly if hasattr(QIODevice, "OpenModeFlag") else QIODevice.WriteOnly)
    assert image.save(buffer, "PNG"), "PNG encoding failed"
    buffer.close()
    return bytes(raw)


def classes_layer(project, classes):
    """A memory polygon layer with a categorized renderer: one category per ``[value, label, [r, g, b]]``."""

    from qgis.core import QgsCategorizedSymbolRenderer, QgsRendererCategory, QgsSymbol, QgsVectorLayer
    from qgis.PyQt.QtGui import QColor

    layer = QgsVectorLayer("Polygon?crs=EPSG:3857&field=kind:string", "labels", "memory")
    categories = []
    for value, label, rgb in classes:
        symbol = QgsSymbol.defaultSymbol(layer.geometryType())
        symbol.setColor(QColor(*rgb))
        categories.append(QgsRendererCategory(value, symbol, label))
    layer.setRenderer(QgsCategorizedSymbolRenderer("kind", categories))
    project.addMapLayer(layer)
    return layer


def vector_record(layer):
    features = list(layer.getFeatures())
    extent = layer.extent()
    return {"kind": "vector", "name": layer.name(), "crs": layer.crs().authid(), "features": len(features),
            "fields": [f.name() for f in layer.fields()],
            "band_values": sorted({tuple(int(f[f"band_{i}"]) for i in (1, 2, 3)) for f in features}),
            "extent": [extent.xMinimum(), extent.yMinimum(), extent.xMaximum(), extent.yMaximum()],
            "properties": {k: layer.customProperty(k) for k in layer.customPropertyKeys()}}


def scenario_quick_labels(h, params):
    import numpy as np

    sys.path.append(params["host_lib"])  # the cv2 assertion stub; appended
    sys.path.insert(0, params["cloud_tests"])
    import _cloud_support as support

    support.bare_subpackage("widgets")
    support.bare_subpackage("core")
    from qgis.core import QgsCoordinateReferenceSystem, QgsProject, QgsRasterLayer, QgsVectorLayer
    from qgis.gui import QgsMapCanvas
    from qgis.PyQt.QtCore import PYQT_VERSION_STR
    from qgis.PyQt.QtGui import QColor, QImage
    from qgis.PyQt.QtWidgets import QApplication, QFrame, QMessageBox

    from nxmndr_qgis import plugin_settings
    from nxmndr_qgis.contracts import host
    from nxmndr_qgis.runtime import LaunchSpec, WorkerSupervisor, build_worker_env
    from nxmndr_qgis.runtime.qt import QProcessTransport, QtScheduler, SupervisorSignals
    from nxmndr_qgis.widgets import quick_labels_widget

    dialogs = []
    for name in ("warning", "critical", "information", "question"):
        setattr(QMessageBox, name, staticmethod(
            lambda *args, _n=name, **kwargs: dialogs.append([_n] + [str(a) for a in args[1:3]]) or 0))

    run_dir = h.run_dir
    size = params["canvas_size"]
    raster_path = os.path.join(run_dir, "input.tif")
    origin, pixel_size = (500000.0, 4000000.0), 2.0
    write_raster(raster_path, smooth_field(size, seed=11), origin, pixel_size, 3857)
    project = QgsProject.instance()
    project.clear()
    layer = QgsRasterLayer(raster_path, "input")
    assert layer.isValid(), "input raster did not load"
    project.addMapLayer(layer)
    project_dir = os.path.join(run_dir, "project")
    os.makedirs(project_dir, exist_ok=True)
    project.setFileName(os.path.join(project_dir, "labels.qgz"))
    assert project.write(), "project could not be saved"

    canvas = QgsMapCanvas()  # chunk 7's offscreen canvas rules: grab() equals the map output size
    canvas.setFrameStyle(QFrame.Shape.NoFrame if hasattr(QFrame, "Shape") else QFrame.NoFrame)
    canvas.setStyleSheet("QAbstractScrollArea { border: 0px; padding: 0px; margin: 0px; }")
    canvas.setPreviewJobsEnabled(False)
    canvas.setParallelRenderingEnabled(False)
    canvas.setCachingEnabled(True)
    canvas.setCanvasColor(QColor(255, 255, 255))
    canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
    canvas.resize(size, size)
    canvas.show()
    canvas.setLayers([layer])
    canvas.setExtent(layer.extent())
    canvas.refresh()
    t0 = time.time()
    while not canvas.isDrawing() and time.time() - t0 < 5:
        QApplication.processEvents()
    canvas.waitWhileRendering()
    QApplication.processEvents()
    extent = canvas.extent()
    grab = canvas.grab().size()
    facts = {"canvas_extent": [extent.xMinimum(), extent.yMinimum(), extent.xMaximum(), extent.yMaximum()],
             "grab_size": [grab.width(), grab.height()],
             "output_size": [canvas.mapSettings().outputSize().width(), canvas.mapSettings().outputSize().height()]}

    class Iface:
        def mapCanvas(self):
            return canvas

        def activeLayer(self):
            return layer

    stub = support.CloudStub()
    received = {}
    to_array = h.qimage_to_array  # the driver's QImage decoder (edit_route's own ``h`` is a height)

    def edit_route(rec):
        import base64

        image = to_array(QImage.fromData(rec.files["image"][2]))[..., :3]
        received["capture"] = image
        if params["align"]:
            h, w = image.shape[:2]
            dy, dx = params["shift"]  # content moves dy rows down and dx columns right
            rows = np.clip(np.arange(h) - dy, 0, h - 1)
            cols = np.clip(np.arange(w) - dx, 0, w - 1)
            answer = image[rows][:, cols]
        else:
            answer = to_array(QImage.fromData(support.mask_png(1024, 1024)))[..., :3]
        received["answer"] = answer
        png = rgb_png(answer)
        if params["answer_as_url"]:
            stub.routes[("GET", "/files/result.png")] = lambda _rec: (200, png, "image/png")
            return 200, {"data": [{"url": f"{stub.url}/files/result.png"}]}, "application/json"
        return 200, {"data": [{"b64_json": base64.b64encode(png).decode()}]}, "application/json"

    identity = params["identity"]
    mode = params.get("mode", "direct")  # direct: the provider's own API; proxy: the nxmndr proxy contract
    deployment = "labels-deployment"
    if mode == "proxy":
        # the stub plays the nxmndr proxy: its client route for the configured model/deployment
        route_model = "gpt-image-1" if identity == "openai" else deployment
        stub.routes[("POST", params["proxy_route"].format(deployment=route_model))] = edit_route
    elif identity == "openai":
        stub.routes[("POST", "/v1/images/edits")] = edit_route
    else:
        stub.routes[("POST", f"/openai/deployments/{deployment}/images/edits")] = edit_route

    settings = plugin_settings.PluginSettings(credential_vault=support.fake_auth_vault())
    settings.set_quick_labels_cloud_provider(identity)
    settings.set_quick_labels_connection_mode(mode)
    if mode == "proxy":
        settings.set_azure_shim_host(stub.url)
        if identity != "openai":
            settings.set_default_deployment(deployment)
    elif identity == "openai":
        settings.set_openai_base_url(f"{stub.url}/v1")
        settings.set_openai_api_key(support.OPENAI_KEY)
    else:
        settings.set_azure_direct_endpoint(stub.url)
        settings.set_azure_direct_api_version("2025-04-01-preview")
        settings.set_default_deployment(deployment)
        settings.set_azure_auth({"access_token": support.AZURE_TOKEN})
    settings.set_quick_labels_timeout_s(60)

    env = build_worker_env(dict(os.environ), private_prefixes=()).env
    spec = LaunchSpec(program=params["worker_python"],
                      args=("-E", "-s", "-B", "-u", params["boot"], "--worker-src", params["worker_src"], "--",
                            "--contracts-dir", params["contracts_dir"]),
                      env=env, cwd=os.path.join(run_dir, "worker"))
    os.makedirs(spec.cwd, exist_ok=True)
    signals = SupervisorSignals()
    worker_log = []
    signals.logLine.connect(worker_log.append)
    supervisor = WorkerSupervisor(lambda: spec, QProcessTransport, QtScheduler(), listener=signals)

    widget = quick_labels_widget.QuickLabelsWidget(
        iface=Iface(), settings=settings, worker_supervisor=supervisor,
        azure_token_provider=lambda: support.AZURE_TOKEN)
    widget.input_layer_combo.setLayer(layer)
    widget.alignment_checkbox.setChecked(bool(params["align"]))
    widget.vectorize_checkbox.setChecked(bool(params.get("vectorize")))
    if params.get("custom_prompt"):
        widget.custom_prompt_input.setPlainText(params["custom_prompt"])
    if params.get("classes"):
        widget.labels_layer_combo.setLayer(classes_layer(project, params["classes"]))
    before = set(project.mapLayers())
    h.log("generate_quick_labels")
    widget.generate_quick_labels()
    h.log("generation returned")
    stopped = supervisor.stop()

    new_layers = [lyr for lid, lyr in project.mapLayers().items() if lid not in before]
    out = {"facts": facts, "dialogs": dialogs, "worker_stopped": stopped, "layers": [],
           "requests": [{"method": r.method, "path": r.path, "query": r.query,
                         "authorization": r.headers.get("authorization", ""),
                         "fields": r.fields,
                         "files": {k: [v[0], v[1], len(v[2])] for k, v in r.files.items()}} for r in stub.requests],
           "worker_log_has_secret": any("SENTINEL" in line for line in worker_log),
           "cv2_used": bool(getattr(sys.modules.get("cv2"), "USED", [])),
           "button_text": widget.generate_button.text(),
           # the QGIS process after Quick Labels: nothing forbidden (CONTRACTS 1.4), no Pillow, no rasterio
           "forbidden_after": host.forbidden_loaded(sys.modules, host.runtime_tiled_forbidden(
               host.qt_binding_for(PYQT_VERSION_STR))),
           "pil_loaded": "PIL" in sys.modules,
           "rasterio_loaded": "rasterio" in sys.modules}
    for new in new_layers:
        if isinstance(new, QgsVectorLayer):
            out["layers"].append(vector_record(new))
            continue
        pixels, info = read_raster(new.source())
        entry = {"kind": "raster", "name": new.name(), "source": new.source(), "crs": new.crs().authid(),
                 "extent": [new.extent().xMinimum(), new.extent().yMinimum(), new.extent().xMaximum(),
                            new.extent().yMaximum()],
                 "raster": info, "properties": {k: new.customProperty(k) for k in new.customPropertyKeys()}}
        if "quick_labels_colormap" not in entry["properties"]:
            # classes from a layer or a custom prompt: no palette is enforced, the answer is written as sent
            entry["pixels_equal_answer"] = bool(np.array_equal(pixels[..., :3], received["answer"]))
        elif not params["align"]:
            answer = received["answer"]
            palette = {tuple(e["rgb"]): e["id"] for e in json.loads(entry["properties"]["quick_labels_colormap"])}
            expected = np.vectorize(lambda r, g, b: palette[(r, g, b)])(answer[..., 0], answer[..., 1], answer[..., 2])
            entry["pixels_equal_expected"] = bool(np.array_equal(pixels[..., 0], expected))
        else:
            capture = received["capture"]
            colormap = json.loads(entry["properties"]["quick_labels_colormap"])
            colors = np.array([e["rgb"] for e in colormap], dtype=np.int32)
            ids = np.array([e["id"] for e in colormap])
            flat = capture.reshape(-1, 3).astype(np.int32)
            expected = ids[np.argmin(((flat[:, None, :] - colors[None, :, :]) ** 2).sum(-1), axis=1)]
            expected = expected.reshape(capture.shape[:2])
            inner = (slice(16, -16), slice(16, -16))
            entry["aligned_agreement"] = float((pixels[..., 0][inner] == expected[inner]).mean())
            answer_ids = ids[np.argmin(((received["answer"].reshape(-1, 3).astype(np.int32)[:, None, :]
                                         - colors[None, :, :]) ** 2).sum(-1), axis=1)].reshape(capture.shape[:2])
            entry["unaligned_agreement"] = float((answer_ids[inner] == expected[inner]).mean())
        out["layers"].append(entry)
    stub.close()
    return out


SCENARIOS = {"quick_labels": scenario_quick_labels}
