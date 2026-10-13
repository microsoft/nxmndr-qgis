# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""PYQGIS_STARTUP test driver for the headless QGIS harness (plan chunk 7).

Runs inside the QGIS application process, before plugins load and without an event loop,
so everything is synchronous and the script always ends with ``os._exit``. Launch it with
``run_qgis_offscreen.sh RUN_DIR/job.json``; pytest does that through
``tst/fixtures/_harness_qgis.py``.

Two start modes (job key ``driver_mode``: ``sync``, ``deferred`` or ``auto``; auto defers on
QGIS 4 only). ``sync`` runs the scenarios inside the startup script, while QgisApp is still
being constructed: the QGIS 3 behaviour. ``deferred`` sets up the same isolation, then returns
so QGIS finishes starting, and runs the scenarios from its event loop: once QGIS has set
``qgis.utils.iface`` (polled), a slot on ``iface.initializationCompleted`` (QgisApp's signal)
queues them with a 0 ms single-shot timer, or a later poll that finds the event loop running
with the main window shown queues them, whichever comes first. QGIS 4.2.3 crashes when a
layer is added to ``QgsProject.instance()`` before its welcome screen exists (HARNESS.md section 6;
rebuild-wave5-code-review.md W6). ``result.json`` records the mode under ``driver_mode``.

Provenance: the QGIS mechanics are ported from the offscreen case-study driver
``nxmndr-qgis/dev/pyqgis_case_study.py`` (gitignored ``dev/``, 599 lines, read 2026-09-27):
incremental log and result file, ``os._exit`` in ``finally``, the offscreen canvas rules
(NoFrame plus a zero-border stylesheet, no preview jobs, sequential rendering, device pixel
ratio 1, ``grab()`` size equal to the map output size), ``render_canvas``,
``qimage_to_array``, ``render_job``, the fake iface with a real ``QMainWindow``, the
modal-dialog stub and the QGIS message-log sink. Its scenario content (Bing capture, cloud
and GPU paths) is ported separately, onto the rebuilt plugin, in
``tst/integration/case_study/`` (a scenario module for this driver).

Job file (JSON): ``run_dir``, ``settings_dir``, ``tmp_dir``, ``artifacts_dir`` (snapshots a
test keeps on failure), ``profile_dir``, ``harness_lib`` (directory appended to sys.path;
holds ``contracts`` and ``_harness_hygiene``), optional ``env`` (explicit variables applied
after the scrub), ``scenario_modules`` (files loaded before the scenarios run; each module's
``SCENARIOS`` dict of ``name -> fn(h, params)`` is added to this driver's table: the extension
hook for feature chunks), ``scenarios`` (list of ``{"name": ...}``), optional ``driver_mode``
and ``timeout_s`` (the runner's bound; a deferred start waits at most half of it). Result file
``RUN_DIR/result.json`` is rewritten after every scenario, so a timeout still leaves partial
results. The driver records facts; pytest makes the assertions.
"""

import json
import os
import sys
import time
import traceback

T0 = time.time()
DRIVER_VERSION = 3  # 2: scenario_modules hook, call and wire_client scenarios, artifacts_dir; 3: deferred start
DRIVER_MODES = ("auto", "sync", "deferred")
# Deferred start (researcher dials). DEFERRED_POLL_MS: how often the startup script looks for
# qgis.utils.iface; 100 ms is the release install driver's poll (tst/release/_release_install_driver.py).
# DEFERRED_START_SHARE: the share of the job's timeout_s a deferred start may take before the driver
# records the stuck startup and exits, leaving the rest to the scenarios (default timeout_s 180).
DEFERRED_POLL_MS = 100
DEFERRED_START_SHARE = 0.5
_JOB_PATH = os.environ.get("HARNESS_JOB", "")
_state = {"job": None, "run_dir": None, "log_lines": [], "result": None, "exit_code": 2, "phase": "startup"}


def _now():
    return f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.1f}s]"


def log(msg):
    _state["log_lines"].append(f"{_now()} {msg}")
    run_dir = _state["run_dir"]
    if run_dir:
        with open(os.path.join(run_dir, "driver.log"), "w") as fh:
            fh.write("\n".join(_state["log_lines"]) + "\n")


def write_result():
    run_dir = _state["run_dir"]
    if not run_dir or _state["result"] is None:
        return
    tmp = os.path.join(run_dir, "result.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(_state["result"], fh, indent=2, default=str)
    os.replace(tmp, os.path.join(run_dir, "result.json"))


def _exc_record(exc):
    return {
        "type": type(exc).__name__,
        "module_name": getattr(exc, "name", None) if isinstance(exc, ImportError) else None,
        "message": str(exc)[:1000],
        "traceback": traceback.format_exc()[-4000:],
    }


# --------------------------------------------------------------------------- isolation

class Harness:
    """Per-process isolation and helpers shared by the scenarios."""

    def __init__(self, job):
        self.job = job
        self.run_dir = job["run_dir"]
        self.settings_dir = job["settings_dir"]
        self.tmp_dir = job["tmp_dir"]
        self.artifacts_dir = job.get("artifacts_dir") or os.path.join(self.run_dir, "artifacts")
        self.profile_dir = job.get("profile_dir")
        self.net = None
        self.qt_blocked = []
        self.dialogs = []
        self.qgis_messages = []
        self._keep = []  # Qt objects that must outlive their scenario

    def setup(self):
        lib = self.job.get("harness_lib")
        if lib and lib not in sys.path:
            sys.path.append(lib)  # appended: never shadows a package QGIS ships
        import _harness_hygiene as hygiene

        removed = hygiene.scrub_environ()
        os.environ.update({str(k): str(v) for k, v in (self.job.get("env") or {}).items()})
        log(f"env: scrubbed {removed} names; {len(self.job.get('env') or {})} explicit job variables applied")

        import tempfile

        os.makedirs(self.tmp_dir, exist_ok=True)
        os.makedirs(self.artifacts_dir, exist_ok=True)
        tempfile.tempdir = self.tmp_dir

        from qgis.PyQt.QtCore import QSettings

        os.makedirs(self.settings_dir, exist_ok=True)
        ini = QSettings.Format.IniFormat if hasattr(QSettings, "Format") else QSettings.IniFormat  # PyQt6: scoped
        scope = QSettings.Scope.UserScope if hasattr(QSettings, "Scope") else QSettings.UserScope
        QSettings.setPath(ini, scope, self.settings_dir)
        self._seed_keychain_settings(hygiene)

        from qgis.core import QgsProject

        QgsProject.instance().clear()

        self.net = hygiene.NetworkGuard().install()
        self._install_qt_network_guard(hygiene)
        self._suppress_dialogs()
        self._sink_messages()
        log("isolation ready: QSettings, tempfile, project, network guard, dialog stubs")

    @staticmethod
    def log(message):
        """Append to RUN_DIR/driver.log (for scenario modules)."""

        log(message)

    def artifact(self, name):
        """Path for a file worth keeping (PNG snapshots, manifests) under the job's artifacts directory."""

        return os.path.join(self.artifacts_dir, name)

    def _seed_keychain_settings(self, hygiene):
        """Write the keychain lines into the redirected settings file before anything reads it.

        QgsAuthManager reads ``authentication/use_password_helper`` through QgsSettings. After
        the redirect above, a missing line means the default (helper on), and the first
        ``setMasterPassword`` or auth-config read would go to the login keychain and block
        offscreen (plan revision 7). Observed 2026-09-27: without this, passwordHelperEnabled()
        was True inside an isolated profile whose own QGIS3.ini disabled it.
        """

        from qgis.core import QgsSettings

        path = QgsSettings().fileName()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        existing = []
        if os.path.exists(path):
            with open(path) as fh:
                existing = fh.read().splitlines()
        required = set(hygiene.KEYCHAIN_REQUIRED) | set(hygiene.OFFLINE_REQUIRED)
        if not required <= hygiene.ini_lines_by_section("\n".join(existing)):
            with open(path, "w") as fh:
                fh.write("\n".join(list(hygiene.PROFILE_LINES) + [""] + existing) + "\n")
        self.settings_file = path

    def _install_qt_network_guard(self, hygiene):
        """Block and record non-loopback Qt network requests made through QgsNetworkAccessManager."""

        from qgis.core import QgsNetworkAccessManager
        from qgis.PyQt.QtCore import QUrl

        blocked = self.qt_blocked

        def preprocess(request):
            url = request.url()
            host = url.host()
            if url.scheme() in ("http", "https") and not hygiene.is_loopback_host(host):
                # Where the request came from (a deferred start lets QGIS's own startup run after
                # this guard is in place): the URL path, the requesting object's C++ class, when.
                origin = request.originatingObject()
                blocked.append({"kind": "qt", "host": host, "port": url.port(), "scheme": url.scheme(),
                                "path": url.path()[:200],
                                "origin": origin.metaObject().className() if origin is not None else None,
                                "seconds": round(time.time() - T0, 3), "phase": _state["phase"]})
                # Rewrite to the loopback discard port, where nothing listens: the request fails
                # locally instead of leaving the machine.
                request.setUrl(QUrl("http://127.0.0.1:9/harness-blocked"))

        self._keep.append(preprocess)
        self._keep.append(QgsNetworkAccessManager.setRequestPreprocessor(preprocess))

    def _suppress_dialogs(self):
        """Modal dialogs never return offscreen: record and return instead (case-study stub)."""

        from qgis.PyQt.QtWidgets import QDialog, QMessageBox

        dialogs = self.dialogs

        def _message(kind):
            def stub(*args, **kwargs):
                text = " | ".join(str(a) for a in args[1:3])
                dialogs.append({"kind": kind, "text": text[:500]})
                log(f"dialog suppressed ({kind}): {text[:200]}")
                return QMessageBox.StandardButton.Ok if hasattr(QMessageBox, "StandardButton") else 0

            return staticmethod(stub)

        for kind in ("warning", "critical", "information", "question", "about"):
            setattr(QMessageBox, kind, _message(kind))

        def exec_stub(self_dialog, *args, **kwargs):
            dialogs.append({"kind": "exec", "text": type(self_dialog).__name__})
            log(f"dialog exec suppressed: {type(self_dialog).__name__}")
            return 0

        for cls in (QDialog, QMessageBox):
            for name in ("exec", "exec_"):
                if hasattr(cls, name):
                    setattr(cls, name, exec_stub)

        # qgis.utils reports plugin load/start errors in a modal message viewer (its own exec),
        # which never returns offscreen: record the error text instead.
        import qgis.utils as utils

        def show_exception(etype, value, tb, msg="", *args, **kwargs):
            import traceback as _tb

            text = "".join(_tb.format_exception(etype, value, tb))[-3000:]
            dialogs.append({"kind": "qgis.utils.showException", "text": f"{msg} {text}"[:3000]})
            log(f"qgis.utils error suppressed: {msg} {value!r}")

        utils.showException = show_exception
        utils.open_stack_dialog = lambda etype, value, tb, msg="", pop_error=True: show_exception(etype, value, tb, msg)

    def _sink_messages(self):
        from qgis.core import Qgis, QgsApplication

        messages = self.qgis_messages

        def sink(message, tag, level):
            messages.append(f"[{tag}] {message}"[:500])

        try:
            QgsApplication.messageLog().messageReceived[str, str, Qgis.MessageLevel].connect(sink)
            self._keep.append(sink)
        except Exception as exc:  # signal overload names differ between bindings
            log(f"message log sink not connected: {exc}")

    def network_violations(self):
        py = self.net.violations if self.net else []
        return list(py) + list(self.qt_blocked)

    # ------------------------------------------------------------------ canvas helpers (ported)

    def offscreen_canvas(self, size, crs):
        """A QgsMapCanvas whose grab() equals its map output size (case-study rules)."""

        from qgis.gui import QgsMapCanvas
        from qgis.PyQt.QtGui import QColor
        from qgis.PyQt.QtWidgets import QApplication, QFrame

        canvas = QgsMapCanvas()
        no_frame = QFrame.Shape.NoFrame if hasattr(QFrame, "Shape") else QFrame.NoFrame
        canvas.setFrameStyle(no_frame)
        # NoFrame alone leaves a 1 px frame with the macOS style (viewport 1022 for 1024).
        canvas.setStyleSheet("QAbstractScrollArea { border: 0px; padding: 0px; margin: 0px; }")
        canvas.setPreviewJobsEnabled(False)
        canvas.setParallelRenderingEnabled(False)
        canvas.setCachingEnabled(True)
        canvas.setCanvasColor(QColor(255, 255, 255))
        canvas.setDestinationCrs(crs)
        canvas.resize(size, size)
        canvas.show()
        QApplication.processEvents()
        self._keep.append(canvas)
        facts = {
            "output_size": [canvas.mapSettings().outputSize().width(), canvas.mapSettings().outputSize().height()],
            "device_pixel_ratio": canvas.devicePixelRatioF(),
            "grab_size": [canvas.grab().size().width(), canvas.grab().size().height()],
            "requested": [size, size],
        }
        return canvas, facts

    @staticmethod
    def render_canvas(canvas, start_timeout_s=5.0):
        from qgis.PyQt.QtWidgets import QApplication

        canvas.refresh()
        t0 = time.time()
        while not canvas.isDrawing() and time.time() - t0 < start_timeout_s:
            QApplication.processEvents()
        canvas.waitWhileRendering()
        QApplication.processEvents()

    @staticmethod
    def qimage_to_array(img):
        import numpy as np
        from qgis.PyQt.QtGui import QImage

        fmt = QImage.Format.Format_RGBA8888 if hasattr(QImage, "Format") else QImage.Format_RGBA8888
        img = img.convertToFormat(fmt)
        w, h = img.width(), img.height()
        ptr = img.constBits()
        ptr.setsize(h * img.bytesPerLine())
        return np.frombuffer(ptr, np.uint8).reshape(h, img.bytesPerLine() // 4, 4)[:, :w, :].copy()

    def render_job(self, layers, extent, size, crs, out_png, background=None):
        """Blocking render of ``layers`` (index 0 on top) over ``extent``; returns (RGBA array, errors)."""

        from qgis.core import Qgis, QgsMapRendererSequentialJob, QgsMapSettings, QgsProject
        from qgis.PyQt.QtCore import QSize
        from qgis.PyQt.QtGui import QColor

        ms = QgsMapSettings()
        ms.setDestinationCrs(crs)
        ms.setTransformContext(QgsProject.instance().transformContext())
        ms.setOutputSize(QSize(size, size))
        ms.setDevicePixelRatio(1.0)
        ms.setOutputDpi(96)
        ms.setExtent(extent)
        ms.setBackgroundColor(background if background is not None else QColor(255, 255, 255))
        ms.setFlag(Qgis.MapSettingsFlag.Antialiasing, False)
        ms.setFlag(Qgis.MapSettingsFlag.UseAdvancedEffects, True)
        ms.setLayers(list(layers))
        job = QgsMapRendererSequentialJob(ms)
        job.start()
        job.waitForFinished()
        errors = [f"{e.layerID}: {e.message}" for e in job.errors()]
        img = job.renderedImage()
        img.save(out_png, "PNG")
        return self.qimage_to_array(img), errors

    def make_iface(self, canvas=None):
        """Mock(spec=QgisInterface) with a real main window and canvas (case-study FakeIface).

        qgis.testing.mocked.get_iface() is not used: it calls start_app(), which inside
        QGIS.app constructs a second QgsApplication.
        """

        from unittest import mock

        from qgis.gui import QgisInterface, QgsMapCanvas
        from qgis.PyQt.QtWidgets import QMainWindow

        main_window = QMainWindow()
        if canvas is None:
            canvas = QgsMapCanvas(main_window)
            canvas.resize(400, 400)
        iface = mock.Mock(spec=QgisInterface)
        iface.mainWindow.return_value = main_window
        iface.mapCanvas.return_value = canvas
        iface.activeLayer.return_value = None
        iface.addToolBar.side_effect = main_window.addToolBar
        iface.addDockWidget.side_effect = main_window.addDockWidget
        iface.removeDockWidget.side_effect = main_window.removeDockWidget
        self._keep.extend([main_window, canvas, iface])
        return iface


# --------------------------------------------------------------------------- scenarios

def scenario_environment(h, params):
    """Versions, lane facts (plan: UNVERIFIED per lane) and isolation evidence."""

    import importlib.metadata
    import importlib.util
    import platform
    import sysconfig
    import tempfile

    from qgis.core import Qgis, QgsApplication, QgsProject, QgsSettings
    from qgis.PyQt.QtCore import PYQT_VERSION_STR, QT_VERSION_STR

    import _harness_hygiene as hygiene

    def dist_version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def spec_origin(name):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            return None
        return spec.origin if spec else None

    try:
        from osgeo import gdal

        gdal_runtime = gdal.VersionInfo("RELEASE_NAME")
    except Exception as exc:  # recorded, not fatal
        gdal_runtime = f"unavailable: {exc}"

    stdlib = sysconfig.get_path("stdlib") or ""
    return {
        "qgis_version": Qgis.QGIS_VERSION,
        "qgis_version_int": Qgis.QGIS_VERSION_INT,
        "qt_version": QT_VERSION_STR,
        "pyqt_version": PYQT_VERSION_STR,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "platform": sys.platform,
        "machine": platform.machine(),
        "gdal_runtime": gdal_runtime,
        "distributions": {
            name: dist_version(name)
            for name in (
                "numpy",
                "rasterio",
                "GDAL",
                "pandas",
                "grpcio",
                "protobuf",
                "typing_extensions",
                "Pillow",
                "opencv-python",
                "opencv-python-headless",
                "scikit-image",
                "pip",
                "requests",
                "urllib3",
            )
        },
        "module_origins": {name: spec_origin(name) for name in ("numpy", "rasterio", "grpc", "google.protobuf", "PIL", "cv2")},
        "pip_importable": spec_origin("pip") is not None,
        "externally_managed_marker": bool(stdlib) and os.path.exists(os.path.join(stdlib, "EXTERNALLY-MANAGED")),
        "profile_dir": QgsApplication.qgisSettingsDirPath(),
        "settings_file": QgsSettings().fileName(),
        "settings_dir_expected": h.settings_dir,
        "tempdir": tempfile.gettempdir(),
        "tmp_dir_expected": h.tmp_dir,
        "project_file": QgsProject.instance().fileName(),
        "project_layer_count": len(QgsProject.instance().mapLayers()),
        "scrubbed_names_present": sum(1 for name in os.environ if hygiene.should_scrub(name)),
        "dont_write_bytecode": bool(sys.dont_write_bytecode),
        # A settings read only; QgsAuthManager consults it before any keychain access.
        "password_helper_enabled": _password_helper_enabled(),
    }


def _password_helper_enabled():
    from qgis.core import QgsAuthManager

    return bool(QgsAuthManager.passwordHelperEnabled())


def _compare_to_source(rendered_rgba, source):
    """Exact and within-one-pixel agreement of a rendering with the coordinate-coded source.

    The source stores the column in red and the row in green, so the rows and columns the
    rendering actually shows can be read back from it.
    """

    import numpy as np

    rendered = rendered_rgba[..., :3].astype(np.int32)
    src = source.astype(np.int32)
    height, width = src.shape[:2]
    if rendered.shape[:2] != (height, width):
        return {"shape": list(rendered.shape), "exact_mismatched_pixels": None}
    padded = np.pad(src, ((1, 1), (1, 1), (0, 0)), mode="edge")
    near = np.zeros((height, width), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near |= (rendered == padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]).all(axis=2)
    return {
        "shape": list(rendered.shape),
        "exact_mismatched_pixels": int((rendered != src).any(axis=2).sum()),
        "pixels_not_within_one_pixel": int((~near).sum()),
        "source_rows_missing": sorted(set(range(height)) - set(rendered[:, :, 1].ravel().tolist())),
        "source_cols_missing": sorted(set(range(width)) - set(rendered[:, :, 0].ravel().tolist())),
    }


def scenario_canvas(h, params):
    """Offscreen canvas mechanics against a synthetic raster with known pixels.

    Records how the rendered display path compares with the stored pixels. It is not
    asserted to be exact: QGIS 3.44.9 at a nominal 1:1 scale was observed (2026-09-27) to
    draw a 255x255 source window onto 256x256 output pixels (source row 0 and the last
    source column never drawn, every pixel within one pixel of its source). Native-grid
    fidelity is the GDAL window read path, not rendering (plan: native versus rendered).
    """

    import numpy as np
    from osgeo import gdal, osr
    from qgis.core import QgsMultiBandColorRenderer, QgsRasterLayer

    size = int(params.get("size", 256))
    if not 2 <= size <= 256:
        raise ValueError("canvas size must be 2..256 so the coordinate code stays unique")
    path = os.path.join(h.run_dir, "canvas_input.tif")
    rows, cols = np.mgrid[0:size, 0:size]
    source = np.stack(
        [(cols % 256).astype(np.uint8), (rows % 256).astype(np.uint8), ((rows // 16 + cols // 16) % 256).astype(np.uint8)],
        axis=-1,
    )
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(3857)
    x0, y0, px = 1000000.0, 5000000.0, 10.0
    ds = gdal.GetDriverByName("GTiff").Create(path, size, size, 3, gdal.GDT_Byte)
    ds.SetGeoTransform((x0, px, 0.0, y0, 0.0, -px))
    ds.SetProjection(srs.ExportToWkt())
    for band in range(3):
        ds.GetRasterBand(band + 1).WriteArray(source[..., band])
    ds.FlushCache()
    ds = None

    layer = QgsRasterLayer(path, "harness_synthetic")
    if not layer.isValid():
        raise RuntimeError(f"synthetic raster did not load: {path}")
    # No contrast enhancement: rendered bytes equal the stored bytes.
    layer.setRenderer(QgsMultiBandColorRenderer(layer.dataProvider(), 1, 2, 3))
    h._keep.append(layer)

    canvas, facts = h.offscreen_canvas(size, layer.crs())
    canvas.setLayers([layer])
    canvas.setExtent(layer.extent())
    h.render_canvas(canvas)
    ext = canvas.extent()
    facts["layer_extent"] = [layer.extent().xMinimum(), layer.extent().yMinimum(), layer.extent().xMaximum(), layer.extent().yMaximum()]
    facts["canvas_extent"] = [ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum()]
    facts["map_units_per_pixel"] = canvas.mapUnitsPerPixel()

    rendered, errors = h.render_job([layer], layer.extent(), size, layer.crs(), os.path.join(h.run_dir, "canvas_render_job.png"))
    facts["render_job_errors"] = errors
    facts["render_job"] = _compare_to_source(rendered, source)
    facts["grab"] = _compare_to_source(h.qimage_to_array(canvas.grab().toImage()), source)
    return facts


def _enum_int(value) -> int:
    """A Qt enum value as an int: PyQt5 enums are ints, PyQt6 enums are Python enums (``.value``);
    int() of a PyQt6 QNetworkReply.NetworkError raised TypeError on QGIS 4.2.3 (run 36401732142)."""

    return int(getattr(value, "value", value))


def scenario_network_probe(h, params):
    """Loopback allowed and non-loopback blocked, for Python sockets and Qt requests."""

    import http.server
    import socket
    import socketserver
    import threading

    from qgis.core import QgsNetworkAccessManager
    from qgis.PyQt.QtCore import QUrl
    from qgis.PyQt.QtNetwork import QNetworkReply, QNetworkRequest

    import _harness_hygiene as hygiene

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"harness-ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class Server(http.server.HTTPServer):
        def server_bind(self):
            # HTTPServer.server_bind calls socket.getfqdn(), a reverse DNS lookup; skip it.
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    t_start = time.time()
    server = Server(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    external = params.get("external_host", "192.0.2.1")  # TEST-NET-1 (RFC 5737), never routed
    facts = {"loopback_port": port, "external_host": external, "seconds": {"server_start": round(time.time() - t_start, 3)}}
    t_last = [time.time()]

    def lap(label):
        now = time.time()
        facts["seconds"][label] = round(now - t_last[0], 3)
        t_last[0] = now

    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            facts["python_loopback_connect"] = "ok"
        try:
            socket.create_connection((external, 9), timeout=2).close()
            facts["python_external_connect"] = "connected"
        except hygiene.OutboundNetworkBlocked:
            facts["python_external_connect"] = "blocked"
        except OSError as exc:
            facts["python_external_connect"] = f"oserror: {exc}"
        try:
            socket.getaddrinfo("example.invalid", 443)
            facts["python_external_resolve"] = "resolved"
        except hygiene.OutboundNetworkBlocked:
            facts["python_external_resolve"] = "blocked"
        except OSError as exc:
            facts["python_external_resolve"] = f"oserror: {exc}"
        lap("python_checks")

        nam = QgsNetworkAccessManager.instance()
        QgsNetworkAccessManager.setTimeout(15000)
        no_error = QNetworkReply.NetworkError.NoError if hasattr(QNetworkReply, "NetworkError") else QNetworkReply.NoError
        reply = nam.blockingGet(QNetworkRequest(QUrl(f"http://127.0.0.1:{port}/ok")))
        facts["qt_loopback_error"] = _enum_int(reply.error()) if reply.error() != no_error else 0
        facts["qt_loopback_body"] = bytes(reply.content()).decode("ascii", "replace")
        lap("qt_loopback")
        reply = nam.blockingGet(QNetworkRequest(QUrl(f"http://{external}:9/should-not-leave")))
        facts["qt_external_error"] = _enum_int(reply.error()) if reply.error() != no_error else 0
        facts["qt_external_final_url"] = reply.request().url().toString()
        lap("qt_external")
    finally:
        server.shutdown()
        server.server_close()
    return facts


def scenario_import_firewall(h, params):
    """Import a plugin package phase by phase and record forbidden modules after each phase.

    Must be the only scenario in its QGIS process: other scenarios import osgeo and more,
    which would hide what the plugin itself loads.

    The host's own Qt binding is exempt at runtime: ``qgis.PyQt`` is implemented by
    importing it (QGIS 3: PyQt5 and a dozen submodules are in sys.modules before any plugin
    code runs, observed 2026-09-27), so sys.modules cannot tell a direct ``PyQt5`` import
    from the shim. The direct-import rule is static (docs/rebuild/check_host_imports.py).
    At runtime the other binding is forbidden: no PyQt5 in a Qt6 host, no PyQt6 in a Qt5 one.
    numpy needs no exemption: it is not on the lists, and ``import qgis.PyQt.QtCore`` already
    loads the host's numpy (QGIS 3.44.9), so the baseline shows it loaded.
    """

    import importlib
    import importlib.util

    from contracts import host
    from qgis.PyQt.QtCore import PYQT_VERSION_STR

    package = params["package"]
    plugin_dir = params["plugin_dir"]
    phases = list(params.get("phases") or ["import", "classFactory", "initGui", "unload"])
    tiled_entry = params.get("tiled_entry")
    # The contract's own runtime lists (wave2-prep [0]; CONTRACTS.md 1.4, decision 28).
    host_binding = host.qt_binding_for(PYQT_VERSION_STR)
    load_forbidden = tuple(host.runtime_load_forbidden(host_binding))
    tiled_forbidden = tuple(host.runtime_tiled_forbidden(host_binding))

    if plugin_dir not in sys.path:
        sys.path.insert(0, plugin_dir)  # QGIS also puts plugin directories first
    spec = importlib.util.find_spec("numpy")
    numpy_expected = spec.origin if spec else None
    path_before = list(sys.path)

    def numpy_state():
        module = sys.modules.get("numpy")
        if module is None:
            return {"loaded": False}
        return {"loaded": True, "origin": getattr(module, "__file__", None), "version": getattr(module, "__version__", None)}

    def prepended():
        if not path_before:
            return []
        try:
            first = sys.path.index(path_before[0])
        except ValueError:
            return list(sys.path)
        return list(sys.path[:first])

    out = {
        "package": package,
        "plugin_dir": plugin_dir,
        "host_qt_binding": host_binding,
        "load_forbidden": list(load_forbidden),
        "tiled_forbidden": list(tiled_forbidden),
        "numpy_expected_origin": numpy_expected,
        "baseline": {
            "forbidden_load": host.forbidden_loaded(sys.modules, load_forbidden),
            "forbidden_tiled": host.forbidden_loaded(sys.modules, tiled_forbidden),
            "numpy": numpy_state(),
            "package_preloaded": package in sys.modules,
        },
        "phases": {},
        "phase_order": phases,
    }
    module = plugin = None
    tiled_done = False
    for phase in phases:
        rec = {"ran": False}
        log(f"firewall {package}: phase {phase}")  # the last one names the phase of a native crash
        try:
            if phase == "import":
                module = importlib.import_module(package)
                rec["module_file"] = getattr(module, "__file__", None)
            elif phase == "classFactory":
                plugin = module.classFactory(h.make_iface())
            elif phase == "initGui":
                plugin.initGui()
            elif phase == "tiled_run":
                runner_path = params.get("tiled_module")
                if runner_path:  # a harness file driving the real plugin package (run(h, package, plugin, params))
                    runner = load_module_file(runner_path, "_harness_tiled_run")
                    rec["data"] = runner.run(h, package=package, plugin=plugin, params=params.get("tiled_params") or {})
                elif tiled_entry:
                    getattr(module, tiled_entry)()
                else:
                    raise RuntimeError("tiled_run phase needs 'tiled_module' (a file) or 'tiled_entry' (a package attribute)")
            elif phase == "unload":
                plugin.unload()
            else:
                raise ValueError(f"unknown phase {phase!r}")
            rec["ran"] = True
        except BaseException as exc:  # noqa: BLE001 - recorded for pytest to judge
            if isinstance(exc, KeyboardInterrupt):
                raise
            rec["error"] = _exc_record(exc)
            log(f"firewall {package}: phase {phase} failed: {type(exc).__name__}: {str(exc)[:200]}")
        # grpc, protobuf and the wire client may load lazily at the first inference use (CONTRACTS.md 1.4):
        # from the tiled run on, the after-tiled-run list applies, also to the later unload phase.
        tiled_done = tiled_done or phase == "tiled_run"
        rec["forbidden"] = host.forbidden_loaded(sys.modules, tiled_forbidden if tiled_done else load_forbidden)
        rec["rasterio_loaded"] = "rasterio" in sys.modules  # plan r2: an import assertion, rasterio ships in the bundle
        rec["numpy"] = numpy_state()
        rec["sys_path_prepended"] = prepended()
        out["phases"][phase] = rec
        if "error" in rec:
            break  # later phases need this one
    return out


# Test value for the isolated profile's authentication database only (never a user password).
HARNESS_MASTER_PASSWORD = "nxmndr-harness-master-password-0"


def scenario_auth_master_password(h, params):
    """Set the known test master password (plan revision 7) and record the auth system's state.

    Needs an isolated profile whose QGIS3.ini disables the password helper: with the helper
    on, ``setMasterPassword`` would first try the login keychain and block offscreen.
    """

    from qgis.core import QgsApplication, QgsAuthManager

    manager = QgsApplication.authManager()
    helper = QgsAuthManager.passwordHelperEnabled()
    if helper:
        raise RuntimeError("the password helper is enabled in this profile; refusing to touch the keychain")
    before = {"hash_in_db": manager.masterPasswordHashInDatabase(), "is_set": manager.masterPasswordIsSet()}
    ok = manager.setMasterPassword(params.get("password", HARNESS_MASTER_PASSWORD), True)
    return {
        "password_helper_enabled": helper,
        "auth_disabled": manager.isDisabled(),
        "before": before,
        "set_ok": bool(ok),
        "after": {"hash_in_db": manager.masterPasswordHashInDatabase(), "is_set": manager.masterPasswordIsSet()},
    }


def scenario_idle(h, params):
    """Run the Qt event loop for ``seconds`` (default 3) so queued startup work can fire.

    Lets a test observe that QGIS itself does nothing unwanted once events are processed
    (the startup news-feed fetch, for example). A bounded observation, not a synchronization.
    """

    from qgis.PyQt.QtCore import QCoreApplication

    seconds = float(params.get("seconds", 3.0))
    t0 = time.time()
    loops = 0
    while time.time() - t0 < seconds:
        QCoreApplication.processEvents()
        time.sleep(0.01)
        loops += 1
    return {"seconds": seconds, "loops": loops}


def load_module_file(path, name):
    """Import a Python file under ``name`` (scenario modules, tiled-run modules)."""

    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def scenario_call(h, params):
    """Import a module and call one function (wave2-chunk-3 [7]); returns what it returns (JSON-able).

    ``module``: dotted name, resolved after ``plugin_dir`` (optional) is put first on sys.path, the
    way QGIS puts its plugin directories first; or ``module_path``: a file. ``function`` is called
    as ``fn(**kwargs)``, or ``fn(h, **kwargs)`` when ``pass_harness`` is true.
    """

    import importlib

    plugin_dir = params.get("plugin_dir")
    if plugin_dir and plugin_dir not in sys.path:
        sys.path.insert(0, plugin_dir)
    if params.get("module_path"):
        module = load_module_file(params["module_path"], params.get("module_name") or "_harness_called")
    else:
        module = importlib.import_module(params["module"])
    fn = getattr(module, params["function"])
    kwargs = dict(params.get("kwargs") or {})
    return fn(h, **kwargs) if params.get("pass_harness") else fn(**kwargs)


def scenario_wire_client(h, params):
    """The nxmndr-wire client inside QGIS against a loopback worker service (wave2-backend-followup [4]).

    Ported from the backend follow-up's and the adapters' scratch probes (wire_probe.py,
    host_probe.py). ``NXMNDR_HOST_DEPS_DIR`` comes from the job environment (the runner's
    ``env -i`` allowlist drops it); ``host_deps_py`` is the plugin's ``src/host_deps.py``.
    Host NumPy 1.x talks to the worker's NumPy 2.x over real gRPC: ListModels, Capabilities,
    and, when the worker runs the backend doubles, a YOLO and a SAM session over StreamPredict.
    """

    import numpy as np
    from contracts import host
    from qgis.PyQt.QtCore import PYQT_VERSION_STR

    host_deps = load_module_file(params["host_deps_py"], "_harness_host_deps")
    out = {"activated": host_deps.activate(), "status": host_deps.status()}
    deps_dir = os.environ.get("NXMNDR_HOST_DEPS_DIR", "")
    out["appended_last"] = bool(deps_dir) and sys.path[-1] == deps_dir
    out["numpy"] = np.__version__
    import grpc
    import nxmndr
    import nxmndr.client as client_mod
    import nxmndr.tensor_bundle  # noqa: F401  (the PIL-free codec is part of the wire surface)
    from google import protobuf
    from nxmndr.inference import inference_pb2 as pb2

    out["versions"] = {"grpc": grpc.__version__, "protobuf": protobuf.__version__}
    out["origins"] = {m.__name__: getattr(m, "__file__", None) for m in (grpc, protobuf, nxmndr, client_mod, pb2)}
    out["origins_in_host_deps"] = bool(deps_dir) and all(
        (f or "").startswith(deps_dir) for f in out["origins"].values())
    client = client_mod.InferenceGrpcClient(params["endpoint"], timeout=60, max_attempts=1)
    try:
        caps = dict(client.capabilities())
        out["capabilities"] = {k: caps.get(k) for k in ("stream_context_version", "instance_model_classes",
                                                        "stream_max_inflight")}
        if params.get("yolo_checkpoint"):
            spec = pb2.ModelSpec(format=pb2.PYTORCH, source=params["yolo_checkpoint"], model_class="ultralytics_yolo",
                                 task=pb2.SEGMENTATION)
            out["yolo_effective_metadata"] = dict(client.load_model_result("", spec).effective_metadata)
            out["yolo_open"] = client.open_session(session_id="wire-yolo", spec=spec).status
            chip = np.zeros((16, 16, 3), np.uint8)
            chip[:8, :8, 0], chip[:8, 8:, 0], chip[12:, :, 0] = 1, 2, 3
            got = {}
            for r in client.stream_predict(session_id="wire-yolo", tiles=[("r0_c0", chip, None), ("r0_c1", chip * 0, None)]):
                got[r.metadata["tile_id"]] = np.frombuffer(r.output, dtype=np.dtype(r.dtype)).reshape(tuple(r.shape))
            expected = np.stack([chip[:, :, 0] == v for v in (1, 2, 3)]).astype(np.uint8)
            out["yolo_masks_equal"] = bool(np.array_equal(got.get("r0_c0"), expected))
            out["yolo_empty_shape"] = list(got["r0_c1"].shape) if "r0_c1" in got else None
            out["yolo_close_ok_tiles"] = client.close_session("wire-yolo").summary.ok_tiles
        if params.get("sam_repo"):
            spec = pb2.ModelSpec(format=pb2.HUGGINGFACE, source=params["sam_repo"], task=pb2.SEGMENTATION)
            out["sam_capability"] = client.load_model_result("", spec).effective_metadata.get("capability.sam")
            out["sam_open"] = client.open_session(session_id="wire-sam", spec=spec,
                                                  options={"task_type": "segmentation"}).status
            rgb = (np.arange(16 * 16 * 3) % 251).astype(np.uint8).reshape(16, 16, 3)
            tiles = [("text", rgb, {"sam_text_prompt": "field"}), ("box", rgb, {"sam_input_bbox": "[2, 2, 10, 10]"})]
            responses = {r.metadata["tile_id"]: r for r in client.stream_predict(session_id="wire-sam", tiles=tiles)}
            out["sam_prompts"] = {t: r.metadata.get("sam_prompt") for t, r in responses.items()}
            box = responses["box"]
            out["sam_box_pixels"] = int((np.frombuffer(box.output, dtype=np.dtype(box.dtype)) != 0).sum())
            out["sam_close_ok_tiles"] = client.close_session("wire-sam").summary.ok_tiles
        # Unary ListModels through the generated stub (the client wraps no call for it).
        from nxmndr.inference import inference_pb2_grpc

        channel = grpc.insecure_channel(params["endpoint"])
        try:
            listed = inference_pb2_grpc.InferenceServiceStub(channel).ListModels(pb2.ListModelsRequest(), timeout=30)
            out["list_models"] = sorted((m.name or m.model_id) for m in listed.models)
        finally:
            channel.close()
    finally:
        client.close()
    binding = host.qt_binding_for(PYQT_VERSION_STR)
    out["forbidden_after"] = host.forbidden_loaded(sys.modules, host.runtime_tiled_forbidden(binding))
    out["numpy_after"] = np.__version__
    return out


SCENARIOS = {
    "environment": scenario_environment,
    "canvas": scenario_canvas,
    "network_probe": scenario_network_probe,
    "import_firewall": scenario_import_firewall,
    "auth_master_password": scenario_auth_master_password,
    "idle": scenario_idle,
    "call": scenario_call,
    "wire_client": scenario_wire_client,
}


def load_scenario_modules(paths):
    """Add each module's SCENARIOS to the table (the extension hook; wave2-chunk-6 [1], wave2-chunk-3 [7])."""

    loaded = []
    for index, path in enumerate(paths or []):
        module = load_module_file(path, f"_harness_scenarios_{index}")
        added = dict(getattr(module, "SCENARIOS"))
        clash = sorted(set(added) & set(SCENARIOS))
        if clash:
            raise ValueError(f"{path} redefines scenarios {clash}")
        SCENARIOS.update(added)
        loaded.append({"path": path, "scenarios": sorted(added)})
    return loaded


def resolve_driver_mode(job):
    """The job's start mode (module docstring): ``auto`` defers on QGIS 4 and later."""

    from qgis.core import Qgis
    from qgis.PyQt.QtCore import QCoreApplication

    requested = str(job.get("driver_mode") or "auto")
    if requested not in DRIVER_MODES:
        raise ValueError(f"driver_mode must be one of {DRIVER_MODES}, got {requested!r}")
    mode = requested
    if requested == "auto":
        mode = "deferred" if Qgis.QGIS_VERSION_INT >= 40000 else "sync"
    return {"requested": requested, "mode": mode, "deferred": mode == "deferred",
            "qgis_version_int": Qgis.QGIS_VERSION_INT, "qgis_args": list(QCoreApplication.arguments()[1:])}


def main():
    """Set up the run; True when the scenarios were handed to QGIS's event loop (deferred start)."""

    if not _JOB_PATH or not os.path.isfile(_JOB_PATH):
        sys.stderr.write(f"pyqgis_driver: HARNESS_JOB not set or missing: {_JOB_PATH!r}\n")
        _state["exit_code"] = 2
        return False
    with open(_JOB_PATH) as fh:
        job = json.load(fh)
    _state["job"] = job
    _state["run_dir"] = job["run_dir"]
    # A native crash (QGIS 4.2.3 died on signal 11 in run 36401732142's tiled firewall run) leaves no
    # result.json and no Python traceback; faulthandler writes every thread's Python stack to
    # RUN_DIR/faulthandler.log first, then chains to QGIS's own crash handler.
    import faulthandler

    _state["faulthandler_file"] = open(os.path.join(job["run_dir"], "faulthandler.log"), "w")
    faulthandler.enable(file=_state["faulthandler_file"], all_threads=True)
    scenarios = job.get("scenarios") or []
    names = [s.get("name") for s in scenarios]
    result = {
        "driver_version": DRIVER_VERSION,
        "job": os.path.abspath(_JOB_PATH),
        "ok": False,
        "scenario_order": names,
        "scenarios": {},
        "network_violations": [],
        "dialogs_suppressed": [],
        "qgis_messages_tail": [],
    }
    _state["result"] = result
    log(f"driver v{DRIVER_VERSION} pid={os.getpid()} scenarios={names}")
    if "import_firewall" in names and len(names) > 1:
        result["setup_error"] = "import_firewall must be the only scenario in its QGIS process"
        write_result()
        _state["exit_code"] = 1
        return False

    h = Harness(job)
    try:
        mode = result["driver_mode"] = resolve_driver_mode(job)
        h.setup()
        result["scenario_modules"] = load_scenario_modules(job.get("scenario_modules"))
    except BaseException as exc:  # noqa: BLE001
        result["setup_error"] = _exc_record(exc)
        log("setup failed:\n" + traceback.format_exc())
        write_result()
        _state["exit_code"] = 1
        return False
    write_result()
    if mode["deferred"]:
        defer_scenarios(h, scenarios, float(job.get("timeout_s") or 180) * DEFERRED_START_SHARE)
        return True
    run_scenarios(h, scenarios)
    return False


def run_scenarios(h, scenarios):
    _state["phase"] = "scenarios"
    result = _state["result"]
    all_ok = True
    for params in scenarios:
        name = params.get("name")
        key = params.get("key") or name  # the same scenario may run more than once under distinct keys
        t0 = time.time()
        entry = {"ok": False}
        try:
            fn = SCENARIOS[name]
            entry["data"] = fn(h, params)
            entry["ok"] = True
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            entry["error"] = _exc_record(exc)
            log(f"scenario {key} failed:\n" + traceback.format_exc())
        entry["seconds"] = round(time.time() - t0, 3)
        result["scenarios"][key] = entry
        result["network_violations"] = h.network_violations()
        result["dialogs_suppressed"] = list(h.dialogs)
        result["qgis_messages_tail"] = h.qgis_messages[-30:]
        all_ok = all_ok and entry["ok"]
        log(f"scenario {name}: {'ok' if entry['ok'] else 'FAILED'} in {entry['seconds']} s")
        write_result()
    result["ok"] = all_ok
    result["seconds_total"] = round(time.time() - T0, 3)
    write_result()
    log("DONE" if all_ok else "DONE with failures")
    _state["exit_code"] = 0 if all_ok else 1


def defer_scenarios(h, scenarios, start_limit_s):
    """Return to QGIS and run ``scenarios`` from its event loop once its startup has completed.

    Polls every DEFERRED_POLL_MS until QGIS has set ``qgis.utils.iface`` (the startup script
    runs before that), then connects ``iface.initializationCompleted``. The scenarios are
    queued with a 0 ms single-shot timer from that signal, or from a later poll that finds the
    event loop running (``QThread.loopLevel() >= 1``) with the main window shown, whichever
    comes first. A start that takes longer than ``start_limit_s`` is recorded with the
    startup state and ends the process.
    """

    from qgis.PyQt.QtCore import QThread, QTimer

    record = _state["result"]["driver_mode"]
    record.update({"started_by": None, "polls": 0, "start_limit_s": start_limit_s})
    state = {"connected": False, "queued": False}
    poll, watchdog = QTimer(), QTimer()

    def startup_state():
        import qgis.utils
        from qgis.PyQt.QtWidgets import QApplication

        iface = qgis.utils.iface
        window = iface.mainWindow() if iface is not None else None
        modal = QApplication.activeModalWidget()
        return {
            "iface_set": iface is not None,
            "main_window_visible": bool(window is not None and window.isVisible()),
            "loop_level": QThread.currentThread().loopLevel(),
            "active_modal": f"{type(modal).__name__}: {modal.windowTitle()}" if modal is not None else None,
            "top_level_visible": sorted(f"{type(w).__name__}: {w.windowTitle()}"[:120]
                                        for w in QApplication.topLevelWidgets() if w.isVisible()),
        }

    def run():
        try:
            watchdog.stop()
            record["start_seconds"] = round(time.time() - T0, 3)
            record["at_start"] = startup_state()
            record["settings_entries"] = _settings_entries()
            log(f"settings entries at the deferred start: {json.dumps(record['settings_entries'])}")
            write_result()
            run_scenarios(h, scenarios)
        except BaseException:  # noqa: BLE001 - never let QGIS continue into the GUI
            _record_driver_error()
        finally:
            _exit()

    def queue(how):
        if state["queued"]:
            return
        state["queued"] = True
        poll.stop()
        record["started_by"] = how
        log(f"deferred start queued by {how} after {record['polls']} polls")
        QTimer.singleShot(0, run)

    def on_poll():
        record["polls"] += 1
        import qgis.utils

        iface = qgis.utils.iface
        if iface is None:
            return
        if not state["connected"]:
            state["connected"] = True
            record["iface_seen_s"] = round(time.time() - T0, 3)
            iface.initializationCompleted.connect(on_initialized)
            h._keep.append(iface)
        window = iface.mainWindow()
        if window is not None and window.isVisible() and QThread.currentThread().loopLevel() >= 1:
            queue("event_loop")

    def on_initialized():
        queue("initializationCompleted")

    def on_watchdog():
        if state["queued"]:
            return
        record["stuck"] = startup_state()
        _state["result"]["driver_error"] = f"deferred start: QGIS did not finish starting within {start_limit_s:g} s"
        log(_state["result"]["driver_error"] + f": {record['stuck']}")
        write_result()
        _state["exit_code"] = 1
        _exit()

    poll.setInterval(DEFERRED_POLL_MS)
    poll.timeout.connect(on_poll)
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(on_watchdog)
    h._keep.extend([poll, watchdog, run, queue, on_poll, on_initialized, on_watchdog])
    poll.start()
    watchdog.start(int(start_limit_s * 1000))
    log(f"deferred start: returning to QGIS; scenarios run from its event loop (limit {start_limit_s:g} s)")


def _settings_entries(words=("news", "feed", "welcome", "font")):
    """QGIS settings-tree entries whose key names one of ``words``, with their values: what a deferred
    start's QGIS reads for its own startup network use (news feed, font downloads)."""

    from qgis.core import QgsSettingsTree

    out, stack = {}, [QgsSettingsTree.treeRoot()]
    while stack:
        node = stack.pop()
        for entry in node.childrenSettings():
            key = entry.definitionKey()
            if any(word in key.lower() for word in words):
                try:
                    out[key] = str(entry.valueAsVariant())[:80]
                except Exception as exc:  # noqa: BLE001 - a named-list entry needs its key parameters
                    out[key] = f"({type(exc).__name__})"
        stack.extend(node.childrenNodes())
    return dict(sorted(out.items()))


def _record_driver_error():
    if _state["result"] is not None:
        _state["result"]["driver_error"] = traceback.format_exc()[-4000:]
        write_result()
    log("ERROR:\n" + traceback.format_exc())
    _state["exit_code"] = 1


def _exit():
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(_state["exit_code"])


_deferred = False
try:
    _deferred = bool(main())
except BaseException:  # noqa: BLE001 - never let QGIS continue into the GUI
    _record_driver_error()
finally:
    if not _deferred:  # a deferred run exits from the event loop when its scenarios end
        _exit()
