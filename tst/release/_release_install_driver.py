# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""PYQGIS_STARTUP driver of the release user-install simulation (_release_install_sim.py).

Runs inside a real QGIS started on an isolated profile in which the plugin was installed
from the built zip and enabled, so QGIS's own plugin loader (qgis.utils.loadPlugin and
startPlugin: classFactory, initGui) loads it with the real iface. The driver waits until
QGIS finished starting and the plugin is active, then runs the phase named in the
parameters file (RELEASE_SIM_PARAMS):

- ``run``: Settings opens; Runtime, model cache and a remote provider are changed and
  synced to the profile; one local tiled job (the plugin's own worker) and one remote
  tiled job (a loopback nxmndr server) through the real inference view; one job
  cancelled before its first response; then QGIS's unloadPlugin.
- ``verify``: a second QGIS start reads the persisted settings back, then unloads.
- ``lane``: another QGIS build (for example QGIS-LTR 3.40.5): Settings opens, one remote
  tiled job over the loopback server, unload. No local job: the worker environment is
  built for this machine's native architecture.

After every step it records contracts.host's forbidden lists against sys.modules, the
host NumPy version and the child processes of QGIS. Message boxes and modal dialogs are
recorded instead of shown. It writes the result file incrementally and always ends with
os._exit.
"""

import importlib
import json
import os
import subprocess
import sys
import time
import traceback

PARAMS = json.load(open(os.environ["RELEASE_SIM_PARAMS"], encoding="utf-8"))
PKG = "nxmndr_qgis"
T0 = time.time()
result = {"phase": PARAMS["phase"], "steps": {}, "dialogs": [], "errors": [], "ok": False}


def save():
    tmp = PARAMS["result"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=str)
    os.replace(tmp, PARAMS["result"])


def finish(code=0):
    try:
        from qgis.core import QgsSettings

        QgsSettings().sync()
    finally:
        save()
        os._exit(code)


def pump(seconds):
    from qgis.PyQt.QtWidgets import QApplication

    end = time.time() + seconds
    while time.time() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def wait_for(predicate, timeout):
    from qgis.PyQt.QtWidgets import QApplication

    end = time.time() + timeout
    while time.time() < end:
        QApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    QApplication.processEvents()
    return predicate()


def children():
    """(pid, command) of every descendant of this QGIS process."""

    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    table = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            table[int(parts[0])] = (int(parts[1]), parts[2] if len(parts) > 2 else "")
    found, frontier = [], {os.getpid()}
    while frontier:
        nxt = {pid for pid, (ppid, _cmd) in table.items() if ppid in frontier}
        found += [(pid, table[pid][1][:200]) for pid in sorted(nxt)]
        frontier = nxt
    return [c for c in found if not c[1].startswith("ps ")]


def stub_dialogs():
    from qgis.PyQt.QtWidgets import QDialog, QMessageBox

    def stub(kind):
        def _s(*args, **kwargs):
            result["dialogs"].append({"kind": kind, "text": " | ".join(str(a) for a in args[1:3])[:300]})
            return QMessageBox.StandardButton.Ok

        return staticmethod(_s)

    for kind in ("warning", "critical", "information", "question"):
        setattr(QMessageBox, kind, stub(kind))

    def exec_stub(self, *args, **kwargs):
        result["dialogs"].append({"kind": "exec", "text": type(self).__name__})
        return 0

    QDialog.exec = exec_stub


class Recorder:
    def __init__(self):
        from qgis.PyQt.QtCore import PYQT_VERSION_STR

        self.host = importlib.import_module(f"{PKG}.contracts.host")
        self.binding = self.host.qt_binding_for(PYQT_VERSION_STR)

    def __call__(self, step, **extra):
        host = self.host
        numpy = sys.modules.get("numpy")
        rec = {
            "t": round(time.time() - T0, 1),
            "numpy": getattr(numpy, "__version__", None),
            "numpy_file": getattr(numpy, "__file__", None),
            "forbidden_load": host.forbidden_loaded(sys.modules, host.runtime_load_forbidden(self.binding)),
            "forbidden_tiled": host.forbidden_loaded(sys.modules, host.runtime_tiled_forbidden(self.binding)),
            "never_in_host": host.forbidden_loaded(sys.modules, host.HOST_FORBIDDEN),
            "wire": sorted(m for m in sys.modules if m == "nxmndr" or m.startswith("nxmndr.")),
            "grpc_file": getattr(sys.modules.get("grpc"), "__file__", None),
            "children": children(),
        }
        rec.update(extra)
        result["steps"][step] = rec
        save()


def write_input(path, width, height):
    """A georeferenced 3-band uint8 GeoTIFF whose first band alternates 0/255 in 8x8 blocks."""

    import numpy as np
    from osgeo import gdal, osr

    ds = gdal.GetDriverByName("GTiff").Create(path, width, height, 3, gdal.GDT_Byte)
    ds.SetGeoTransform((500000.0, 10.0, 0.0, 4000000.0, 0.0, -10.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    ds.SetProjection(srs.ExportToWkt())
    yy, xx = np.mgrid[0:height, 0:width]
    first = (((yy // 8) + (xx // 8)) % 2 * 255).astype(np.uint8)
    for band, data in enumerate((first, 255 - first, np.full_like(first, 7)), start=1):
        ds.GetRasterBand(band).WriteRaster(0, 0, width, height, np.ascontiguousarray(data).tobytes())
    ds = None
    return first


def read_band(path):
    import numpy as np
    from osgeo import gdal

    ds = gdal.Open(path)
    band = ds.GetRasterBand(1)
    dtype = {gdal.GDT_Byte: np.uint8, gdal.GDT_UInt16: np.uint16, gdal.GDT_UInt32: np.uint32,
             gdal.GDT_Int32: np.int32, gdal.GDT_Float32: np.float32}[band.DataType]
    raw = band.ReadRaster(0, 0, ds.RasterXSize, ds.RasterYSize)
    arr = np.frombuffer(raw, dtype=dtype).reshape(ds.RasterYSize, ds.RasterXSize)
    mask = np.frombuffer(band.GetMaskBand().ReadRaster(0, 0, ds.RasterXSize, ds.RasterYSize),
                         dtype=np.uint8).reshape(ds.RasterYSize, ds.RasterXSize)
    info = {"size": [ds.RasterXSize, ds.RasterYSize], "geotransform": list(ds.GetGeoTransform()),
            "epsg": ds.GetSpatialRef().GetAuthorityCode(None) if ds.GetSpatialRef() else None}
    return arr, mask, info


def run_job(plugin, record, name, *, layer, provider_id=None, cancel=False, chip=32):
    """One job through the real inference view; returns the view."""

    from qgis.core import QgsProject

    wm = plugin.ui.workflow_manager
    selection = {"source": "local", "path": PARAMS["model"], "name": "tiny_first_band", "task_type": "segmentation"}
    if provider_id:
        selection["preferred_provider_id"] = provider_id
    wm.on_model_selected(selection)
    pump(0.3)
    view = wm.inference_widget
    view.refresh_provider_options()
    if provider_id:
        view.provider_combo.setCurrentIndex(view.provider_combo.findData(provider_id))
    view._populate_layer_combo()
    view.layer_combo.setCurrentIndex(view.layer_combo.findData(layer.id()))
    view.capture_mode_combo.setCurrentIndex(view.capture_mode_combo.findData("layer_full"))
    view.chip_spin.setValue(chip)
    view.stride_spin.setValue(chip)
    pump(0.2)
    layers_before = set(QgsProject.instance().mapLayers())
    provider = view.provider_combo.currentData()
    view.run_inference()
    board = view._tile_presenter.board
    if cancel:
        view.cancel_inference()
    done = wait_for(lambda: not view._running, PARAMS["job_timeout_s"])
    pump(0.5)  # late events must not change anything
    sup = plugin.ui._worker_supervisor
    new_layers = [QgsProject.instance().mapLayer(i) for i in set(QgsProject.instance().mapLayers()) - layers_before]
    outputs = []
    for lyr in new_layers:
        if lyr is not None:
            outputs.append({"name": lyr.name(), "valid": lyr.isValid(), "source": lyr.source(),
                            "job_id": lyr.customProperty("nxmndr_job_id"),
                            "provider": lyr.customProperty("nxmndr_provider_id")})
    states = board.states() if board else {}
    record(name, provider=provider, done=done, status=view.status_label.text(),
           terminal=board.terminal if board else None,
           state_counts={s: sum(1 for v in states.values() if v == s) for s in set(states.values())},
           tiles=len(states), outputs=outputs, legend=view.tile_legend.counts(),
           worker_state=sup.state if sup else None,
           worker_numpy=sup.ready_info.numpy_version if sup and sup.ready_info else None,
           worker_python=(sup.ready_info.capabilities or {}).get("worker.python_executable")
           if sup and sup.ready_info else None)
    return view, outputs


def phase_run(plugin, record):
    from qgis.core import QgsProject, QgsRasterLayer, QgsSettings

    import qgis.utils as qu

    iface = qu.iface
    settings = plugin.ui.plugin_settings
    runtime = importlib.import_module(f"{PKG}.runtime")

    plugin.ui.show_settings_dialog()  # opens without a worker; exec is recorded, not shown
    record("settings_opened", execs=[d["text"] for d in result["dialogs"] if d["kind"] == "exec"],
           worker_started=plugin.ui._worker_supervisor is not None
           and plugin.ui._worker_supervisor.state not in ("", "idle", "stopped"))

    settings.set_runtime_settings(runtime.RuntimeSettings(worker_python=PARAMS["worker_python"]))
    settings.set_local_model_cache_dir(PARAMS["model_cache_dir"])
    settings.set_remote_inference_providers([{"name": "loopback", "url": PARAMS["remote_endpoint"]}])
    plugin.ui.show_settings_dialog()  # rebuilds the provider registry from the saved settings
    QgsSettings().sync()
    ini_hits = {}
    for folder in ("qgis.org", "QGIS"):
        ini = os.path.join(PARAMS["profile_dir"], folder, "QGIS3.ini")
        if os.path.isfile(ini):
            text = open(ini, encoding="utf-8", errors="replace").read()
            ini_hits[folder] = {"worker_python": PARAMS["worker_python"] in text,
                                "remote_endpoint": PARAMS["remote_endpoint"] in text}
    record("settings_persisted", ini=ini_hits)

    plugin.ui.show_panel()
    pump(0.3)
    canvas = iface.mapCanvas()
    path = os.path.join(PARAMS["work"], "input.tif")
    first = write_input(path, 96, 64)
    layer = QgsRasterLayer(path, "release input")
    QgsProject.instance().addMapLayer(layer)
    canvas.setDestinationCrs(layer.crs())
    canvas.setLayers([layer])
    canvas.setExtent(layer.extent())
    pump(0.2)
    expected = (first > 127).astype("uint16")

    _view, local_out = run_job(plugin, record, "local_job", layer=layer)
    if local_out:
        arr, mask, info = read_band(local_out[0]["source"])
        record("local_output", equal_to_reference=bool((arr == expected).all()), valid_pixels=int((mask > 0).sum()),
               info=info, dtype=str(arr.dtype))

    _view, remote_out = run_job(plugin, record, "remote_job", layer=layer, provider_id="remote-0")
    if remote_out:
        arr, mask, info = read_band(remote_out[0]["source"])
        record("remote_output", equal_to_reference=bool((arr == expected).all()), valid_pixels=int((mask > 0).sum()),
               info=info)

    big = os.path.join(PARAMS["work"], "input_big.tif")
    write_input(big, 512, 512)
    big_layer = QgsRasterLayer(big, "release cancel input")
    QgsProject.instance().addMapLayer(big_layer)
    view, cancel_out = run_job(plugin, record, "cancelled_job", layer=big_layer, provider_id="remote-0",
                               cancel=True, chip=16)

    record("before_unload")
    qu.unloadPlugin(PKG)
    pump(1.0)
    menus = [a.text() for a in iface.mainWindow().menuBar().actions()]
    record("unloaded", active=list(qu.active_plugins), plugin_modules=sorted(m for m in sys.modules
                                                                              if m == PKG or m.startswith(PKG + ".")),
           models_menu_present="Models" in menus)


def phase_lane(plugin, record):
    from qgis.core import Qgis, QgsProject, QgsRasterLayer

    import qgis.utils as qu

    iface = qu.iface
    settings = plugin.ui.plugin_settings
    plugin.ui.show_settings_dialog()
    record("settings_opened", qgis=Qgis.QGIS_VERSION, python=sys.version.split()[0],
           execs=[d["text"] for d in result["dialogs"] if d["kind"] == "exec"])
    settings.set_remote_inference_providers([{"name": "loopback", "url": PARAMS["remote_endpoint"]}])
    plugin.ui.show_settings_dialog()
    plugin.ui.show_panel()
    pump(0.3)
    path = os.path.join(PARAMS["work"], "input_lane.tif")
    first = write_input(path, 96, 64)
    layer = QgsRasterLayer(path, "lane input")
    QgsProject.instance().addMapLayer(layer)
    canvas = iface.mapCanvas()
    canvas.setDestinationCrs(layer.crs())
    canvas.setLayers([layer])
    canvas.setExtent(layer.extent())
    pump(0.2)
    _view, remote_out = run_job(plugin, record, "remote_job", layer=layer, provider_id="remote-0")
    if remote_out:
        arr, mask, info = read_band(remote_out[0]["source"])
        record("remote_output", equal_to_reference=bool((arr == (first > 127).astype("uint16")).all()),
               valid_pixels=int((mask > 0).sum()), info=info)
    qu.unloadPlugin(PKG)
    pump(0.5)
    record("unloaded", active=list(qu.active_plugins),
           models_menu_present="Models" in [a.text() for a in iface.mainWindow().menuBar().actions()])


def phase_verify(plugin, record):
    settings = plugin.ui.plugin_settings
    import qgis.utils as qu

    record("persisted_settings", worker_python=settings.runtime_settings().worker_python,
           model_cache_dir=settings.local_model_cache_dir(),
           remote_providers=settings.remote_inference_providers())
    qu.unloadPlugin(PKG)
    pump(0.5)
    record("unloaded", active=list(qu.active_plugins))


def run():
    import qgis.utils as qu

    try:
        stub_dialogs()
        plugin = qu.plugins.get(PKG)
        record = Recorder()
        module = sys.modules.get(PKG)
        record("loaded", active=list(qu.active_plugins), module_file=getattr(module, "__file__", None),
               metadata={k: qu.pluginMetadata(PKG, k) for k in ("name", "version", "qgisMinimumVersion",
                                                                "qgisMaximumVersion")},
               menu=[a.text() for a in plugin.ui.menu.actions()] if plugin is not None else None,
               startup_s=round(time.time() - T0, 1))
        if plugin is None:
            raise RuntimeError(f"QGIS did not load {PKG}; active plugins: {qu.active_plugins}")
        {"run": phase_run, "verify": phase_verify, "lane": phase_lane}[PARAMS["phase"]](plugin, record)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001 - recorded
        result["errors"].append({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-6000:]})
    finally:
        finish(0)


def _start():
    from qgis.PyQt.QtCore import QTimer

    poll = QTimer()
    poll.setInterval(100)

    def check():
        import qgis.utils as qu

        iface = qu.iface
        ready = iface is not None and iface.mainWindow() is not None and iface.mainWindow().isVisible()
        if ready and (PKG in qu.active_plugins or time.time() - T0 > PARAMS["load_wait_s"]):
            poll.stop()
            QTimer.singleShot(0, run)

    poll.timeout.connect(check)
    poll.start()
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(lambda: (result["errors"].append({"error": "watchdog"}), finish(3)))
    watchdog.start(int(PARAMS["watchdog_s"] * 1000))
    globals()["_keep"] = (poll, watchdog)  # the timers must outlive this function


try:
    _start()
except Exception:  # noqa: BLE001
    result["errors"].append({"error": "startup", "traceback": traceback.format_exc()[-4000:]})
    finish(2)
