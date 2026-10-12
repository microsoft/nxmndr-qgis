# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The ``tiled_run`` phase of the real plugin's import firewall (loaded by chunk 7's driver).

``run(h, package, plugin, params)`` runs one complete tiled job through the real plugin package
the firewall scenario just imported and initialised (JobRunner -> the QGIS task -> the GDAL
adapter -> one gRPC session against the matched worker server -> the output writers -> the
main-thread layer attach), then returns what happened. The scenario records the forbidden
modules afterwards (``contracts.host.runtime_tiled_forbidden``: the ML runtime, rasterio, PIL,
cv2 must be absent; plan r2 raster IO correction).
"""

import importlib
import os
import time


def run(h, *, package, plugin, params):
    import numpy as np
    from osgeo import gdal, osr
    from qgis.core import Qgis, QgsProject
    from qgis.PyQt.QtCore import QCoreApplication

    contracts = importlib.import_module(f"{package}.contracts")
    adapters = importlib.import_module(f"{package}.core.adapters")
    worker = importlib.import_module(f"{package}.widgets.inference_worker")
    io = importlib.import_module(f"{package}.inference.io")

    path = os.path.join(h.run_dir, "firewall_input.tif")
    ds = gdal.GetDriverByName("GTiff").Create(path, 96, 64, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((500000.0, 10.0, 0.0, 4000000.0, 0.0, -10.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    ds.SetProjection(srs.ExportToWkt())
    rows, cols = np.mgrid[0:64, 0:96]
    code = (rows * 96 + cols).astype(np.float32)
    ds.GetRasterBand(1).WriteArray(code)
    ds = None
    request = contracts.JobRequest(
        job_id="firewall01", operation="tiled_inference", output_dir=os.path.join(h.run_dir, "firewall_out"),
        model=contracts.ModelSelection(source_kind="local", locator=params["model"], format="onnx", task="segmentation"),
        provider=contracts.ProviderConfig(provider_id="remote-test", compute_kind="remote", timeout_s=120.0,
                                          endpoint=params["endpoint"]),
        input=adapters.describe_gdal_source(path),
        tiling=contracts.TilingSpec(chip_width=32, chip_height=32, window_width=32, window_height=32, stride_x=32,
                                    stride_y=32),
        prompts=None, options={},
    )
    runner = worker.JobRunner(request)
    events = []
    runner.job_event.connect(events.append)
    runner.start()
    deadline = time.time() + 120
    while time.time() < deadline and not (events and events[-1].is_terminal and runner.outcome is not None):
        QCoreApplication.processEvents()
        time.sleep(0.005)
    terminal = events[-1] if events else None
    layers = []
    identity = None
    project = None
    if terminal is not None and terminal.kind == "result":
        # This runs inside PYQGIS_STARTUP, i.e. inside QgisApp's constructor (loadPythonSupport,
        # qgisapp.cpp:1654 @final-4_2_3). On QGIS 4.2.3 the application project's layersAdded reaches
        # QgisApp::showMapCanvas (connected at :1163), which calls mWelcomeScreen->hideScene() (:14924)
        # before the welcome screen exists (created at :2079): SIGSEGV in addMapLayer (qgis-headless
        # run 36405313096, faulthandler stack). QGIS 3.44's showMapCanvas does not touch it (:14494
        # @final-3_44_9). On QGIS 4 the same attach code therefore runs against a standalone project;
        # after startup (a running QGIS) the application project is safe.
        project = QgsProject.instance() if Qgis.versionInt() < 40000 else QgsProject()
        h._keep.append(project)  # its layers must outlive this function
        layers = io.attach_job_outputs(terminal.outputs, project=project, name_prefix="firewall")
        ds = gdal.Open(terminal.outputs[0].path)
        identity = bool(np.array_equal(ds.GetRasterBand(1).ReadAsArray(), code))
        ds = None
    return {
        "terminal": terminal.kind if terminal else None,
        "message": terminal.message if terminal else None,
        "tiles": len(runner.manifest.tiles),
        "layers": [lyr.name() for lyr in layers],
        "identity": identity,
        "plugin_class": type(plugin).__name__ if plugin is not None else None,
        "attached_to": None if project is None else (
            "application project" if project is QgsProject.instance() else "standalone project"),
    }
