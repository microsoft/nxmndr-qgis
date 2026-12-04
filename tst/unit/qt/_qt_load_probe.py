# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Plugin load-path probe, run in QGIS's own Python by test_qt_load_path.py.

Usage: python _qt_load_probe.py PLUGINS_DIR PACKAGE CONTRACTS_HOST_PY

Imports the staged plugin package the way QGIS does (plugin directory first on
sys.path), then runs classFactory with a minimal iface adapter (Mock(spec=QgisInterface)
around a real QMainWindow and QgsMapCanvas), initGui, opening Settings (the modal exec
is stubbed) and unload. After each phase it records the new modules, the forbidden ones
(contracts.host runtime lists), the plugin's own modules and sys.path. A meta-path
recorder notes whether the host-deps directory was already on sys.path when each plugin
submodule was first imported. Prints one RESULT_MARK line (see _qt_support).
"""

import importlib
import importlib.util
import os
import sys
import traceback

from _qt_support import emit_result

PLUGINS_DIR, PACKAGE, CONTRACTS_HOST = sys.argv[1], sys.argv[2], sys.argv[3]
PHASES = ("import", "classFactory", "initGui", "settings", "unload")


def load_host_contracts(path):
    spec = importlib.util.spec_from_file_location("_contracts_host_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ImportRecorder:
    """Meta-path finder that only observes: records sys.path state at first import of plugin modules."""

    def __init__(self, package, watched_dir):
        self.package = package
        self.watched_dir = watched_dir
        self.first_seen = []

    def find_spec(self, name, path=None, target=None):
        if name == self.package or name.startswith(self.package + "."):
            if name not in (n for n, _ in self.first_seen):
                self.first_seen.append((name, self.watched_dir in sys.path))
        return None


def main():
    host = load_host_contracts(CONTRACTS_HOST)
    from qgis.testing import start_app

    start_app()
    from unittest import mock

    from qgis.gui import QgisInterface, QgsMapCanvas
    from qgis.PyQt.QtCore import PYQT_VERSION_STR
    from qgis.PyQt.QtWidgets import QDialog, QMainWindow

    binding = host.qt_binding_for(PYQT_VERSION_STR)
    forbidden = host.runtime_load_forbidden(binding)

    deps_override = os.environ.get("NXMNDR_HOST_DEPS_DIR", "")
    sys.path.insert(0, PLUGINS_DIR)  # QGIS also puts plugin directories first
    path_before = list(sys.path)
    main_window = QMainWindow()
    canvas = QgsMapCanvas(main_window)
    iface = mock.Mock(spec=QgisInterface)
    iface.mainWindow.return_value = main_window
    iface.mapCanvas.return_value = canvas
    iface.activeLayer.return_value = None
    iface.addToolBar.side_effect = main_window.addToolBar
    iface.addDockWidget.side_effect = main_window.addDockWidget
    iface.removeDockWidget.side_effect = main_window.removeDockWidget

    dialogs = []

    def exec_stub(self_dialog, *args, **kwargs):
        dialogs.append(type(self_dialog).__name__)
        return 0

    for name in ("exec", "exec_"):
        if hasattr(QDialog, name):
            setattr(QDialog, name, exec_stub)

    recorder = None
    out = {
        "qt_binding": binding,
        "pyqt_version": PYQT_VERSION_STR,
        "forbidden_list": list(forbidden),
        "baseline_forbidden": host.forbidden_loaded(sys.modules, forbidden),
        "phases": {},
        "phase_order": list(PHASES),
    }
    known = set(sys.modules)
    module = plugin = None
    for phase in PHASES:
        rec = {"ran": False}
        try:
            if phase == "import":
                # host_deps.host_deps_dir() is what src/__init__.py appends.
                spec = importlib.util.find_spec(PACKAGE)
                deps_mod_path = os.path.join(os.path.dirname(spec.origin), "host_deps.py")
                deps = load_host_contracts(deps_mod_path)  # stdlib-only module, loaded standalone
                watched = deps.host_deps_dir()
                out["host_deps_dir"] = watched
                out["host_deps_dir_exists"] = os.path.isdir(watched)
                out["host_deps_dir_on_path_before_import"] = watched in sys.path
                recorder = ImportRecorder(PACKAGE, watched)
                sys.meta_path.insert(0, recorder)
                module = importlib.import_module(PACKAGE)
                rec["module_file"] = module.__file__
            elif phase == "classFactory":
                plugin = module.classFactory(iface)
            elif phase == "initGui":
                plugin.initGui()
                rec["menus"] = [a.text() for a in main_window.menuBar().actions()]
                menu = getattr(plugin.ui, "menu", None)
                rec["menu_actions"] = [a.text() for a in menu.actions()] if menu is not None else []
            elif phase == "settings":
                rec["settings_result"] = plugin.ui.show_settings_dialog()
                rec["dialogs"] = list(dialogs)
            elif phase == "unload":
                plugin.unload()
                rec["menus"] = [a.text() for a in main_window.menuBar().actions()]
            rec["ran"] = True
        except BaseException as exc:  # noqa: BLE001 - recorded for pytest
            rec["error"] = {
                "type": type(exc).__name__,
                "module_name": getattr(exc, "name", None) if isinstance(exc, ImportError) else None,
                "message": str(exc)[:1000],
                "traceback": traceback.format_exc()[-4000:],
            }
        now = set(sys.modules)
        rec["new_modules"] = sorted(m for m in now - known if not m.startswith("qgs"))
        known = now
        rec["forbidden"] = host.forbidden_loaded(sys.modules, forbidden)
        rec["plugin_modules"] = sorted(m for m in sys.modules if m == PACKAGE or m.startswith(PACKAGE + "."))
        first = path_before[0]
        rec["sys_path_prepended"] = sys.path[: sys.path.index(first)] if first in sys.path else list(sys.path)
        out["phases"][phase] = rec
        if "error" in rec:
            break
    if recorder is not None:
        sys.meta_path.remove(recorder)
        out["first_imports"] = recorder.first_seen
    out["sys_path"] = list(sys.path)
    out["grpc_loaded_after_phases"] = "grpc" in sys.modules
    if deps_override:
        # The stub grpc package in the override directory records how it was reached.
        try:
            import grpc  # noqa: F401 - the stub from NXMNDR_HOST_DEPS_DIR

            out["lazy_grpc"] = {"file": grpc.__file__, "stub": getattr(grpc, "HOST_DEPS_STUB", False)}
        except BaseException as exc:  # noqa: BLE001
            out["lazy_grpc"] = {"error": f"{type(exc).__name__}: {exc}"}
    emit_result(out)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # skip QgsApplication teardown at interpreter exit
