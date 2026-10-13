# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Import firewall inside a pristine QGIS: what may be in sys.modules after plugin load.

Lists come from ``contracts.host`` (CONTRACTS.md 1.4):

- after classFactory / initGui / unload: nothing from ``LOAD_PATH_FORBIDDEN`` or
  ``HOST_FORBIDDEN`` (torch, torchvision, onnxruntime, transformers, ultralytics,
  huggingface_hub, worker-only nxmndr modules; grpc, protobuf, nxmndr, PIL, cv2, skimage,
  rasterio stay lazy). The host's own Qt binding is exempt at runtime because ``qgis.PyQt``
  loads it before any plugin code; the other binding is forbidden (see the driver);
- after a tiled run: nothing from ``FORBIDDEN_AFTER_TILED_RUN`` (adds rasterio, PIL, cv2).
  This is an import assertion, not "rasterio not installed": rasterio ships inside the
  QGIS bundle (plan r2 raster IO correction);
- numpy, if loaded, is the host's own numpy, and the plugin inserts no sys.path entry
  ahead of the host's (host deps are appended). In QGIS 3.44.9 ``import qgis.PyQt.QtCore``
  already loads the host numpy, so a plugin cannot swap numpy itself; a prepended path is
  how a numpy-2 stack would still get in (any other module built against numpy 2).

The guard is proven on small synthetic plugins first, then on the real plugin: its load path,
and a complete tiled run through it against the matched worker server.
"""

import os
import textwrap

import pytest

import _harness_qgis
from _harness_qgis import firewall_violations

pytestmark = pytest.mark.qgis

FULL_PHASES = ["import", "classFactory", "initGui", "tiled_run", "unload"]
TILED_RUN_MODULE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "required", "_required_tiled_run.py")


def _write(path, *parts):
    """Write a module assembled from parts; each part is dedented on its own."""

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(textwrap.dedent(part).strip("\n") for part in parts) + "\n")


def _stub(site, name, version="0.0-harness-stub"):
    _write(os.path.join(site, *name.split("."), "__init__.py"), f'__version__ = "{version}"\n')


PLUGIN_TAIL = """
class _Plugin:
    def __init__(self, iface):
        self.iface = iface
        self.action = None

    def initGui(self):
        from qgis.PyQt.QtWidgets import QAction

        self.action = QAction("harness synthetic", self.iface.mainWindow())
        self._init_gui_extra()

    def _init_gui_extra(self):
        pass

    def unload(self):
        self.action = None


def classFactory(iface):
    return _Plugin(iface)
"""


def _synthetic_clean(plugins_dir):
    pkg = os.path.join(plugins_dir, "harness_synthetic_clean")
    _write(
        os.path.join(pkg, "__init__.py"),
        """
        import json  # standard library
        import numpy  # allowed on the load path: the host's own numpy
        """,
        PLUGIN_TAIL,
        """
        def run_tiled():
            return json.dumps({"tiles": 0})
        """,
    )
    return "harness_synthetic_clean"


def _synthetic_dirty(plugins_dir):
    pkg = os.path.join(plugins_dir, "harness_synthetic_dirty")
    site = os.path.join(pkg, "_fake_site")
    for name in ("torch", "huggingface_hub", "PIL"):
        _stub(site, name)
    # Used only where the host ships no rasterio (the qgis/qgis Linux images; ci-linux-smoke [6]).
    _stub(os.path.join(pkg, "_rasterio_standin"), "rasterio")
    _write(
        os.path.join(pkg, "__init__.py"),
        """
        import os
        import sys

        # What a plugin that puts a worker venv first on sys.path would do.
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "_fake_site"))
        import torch  # noqa: F401  (stub)
        import huggingface_hub  # noqa: F401  (stub)
        """,
        PLUGIN_TAIL.replace(
            "    def _init_gui_extra(self):\n        pass",
            "    def _init_gui_extra(self):\n        import PIL  # noqa: F401  (stub)",
        ),
        """
        def run_tiled():
            try:
                import rasterio  # the real rasterio shipped inside the QGIS bundle (macOS)
            except ModuleNotFoundError:  # a host without rasterio: the same import, of a stand-in
                sys.path.insert(0, os.path.join(os.path.dirname(__file__), "_rasterio_standin"))
                import rasterio

            return rasterio.__version__
        """,
    )
    return "harness_synthetic_dirty"


def _synthetic_numpy2(plugins_dir):
    pkg = os.path.join(plugins_dir, "harness_synthetic_numpy2")
    _stub(os.path.join(pkg, "_fake_site"), "numpy", version="2.4.3")
    _write(
        os.path.join(pkg, "__init__.py"),
        """
        import os
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "_fake_site"))
        import numpy  # noqa: F401  (a numpy-2 stand-in, not the host's)
        """,
        PLUGIN_TAIL,
    )
    return "harness_synthetic_numpy2"


def _firewall(qgis_run, tmp_path, package, plugins_dir, phases, **extra):
    params = {"name": "import_firewall", "package": package, "plugin_dir": plugins_dir, "phases": phases}
    params.update(extra)
    run = qgis_run([params], name=f"firewall_{package}")
    return run, run.scenario("import_firewall")


def test_guard_passes_a_clean_synthetic_plugin(qgis_run, tmp_path):
    plugins = str(tmp_path / "plugins")
    package = _synthetic_clean(plugins)
    run, fw = _firewall(qgis_run, tmp_path, package, plugins, FULL_PHASES, tiled_entry="run_tiled")
    # QGIS's own startup loads nothing on either list (baseline before the plugin import).
    assert fw["baseline"]["forbidden_load"] == [] and fw["baseline"]["forbidden_tiled"] == []
    assert fw["host_qt_binding"] in ("PyQt5", "PyQt6") and fw["host_qt_binding"] not in fw["load_forbidden"]
    assert fw["baseline"]["numpy"]["origin"] == fw["numpy_expected_origin"]
    assert firewall_violations(fw) == [], run.describe()


def test_guard_catches_heavy_imports_and_rasterio_in_the_tiled_run(qgis_run, tmp_path):
    plugins = str(tmp_path / "plugins")
    package = _synthetic_dirty(plugins)
    run, fw = _firewall(qgis_run, tmp_path, package, plugins, FULL_PHASES, tiled_entry="run_tiled")
    phases = fw["phases"]
    assert all(phases[p]["ran"] for p in FULL_PHASES), run.describe()
    assert phases["import"]["forbidden"] == ["huggingface_hub", "torch"]
    assert phases["import"]["sys_path_prepended"] == [os.path.join(plugins, package, "_fake_site")]
    assert phases["initGui"]["forbidden"] == ["PIL", "huggingface_hub", "torch"]
    assert "rasterio" not in phases["initGui"]["forbidden"]
    tiled = phases["tiled_run"]["forbidden"]
    assert "rasterio" in tiled and {"PIL", "huggingface_hub", "torch"} <= set(tiled)
    assert phases["tiled_run"]["numpy"]["origin"] == fw["numpy_expected_origin"]  # rasterio used host numpy
    assert len(firewall_violations(fw)) >= 4


def test_guard_flags_a_prepended_numpy2_path(qgis_run, tmp_path):
    plugins = str(tmp_path / "plugins")
    package = _synthetic_numpy2(plugins)
    run, fw = _firewall(qgis_run, tmp_path, package, plugins, ["import"])
    numpy_state = fw["phases"]["import"]["numpy"]
    # The stand-in is shadowed: QGIS loaded its own numpy before any plugin code ran.
    assert numpy_state == fw["baseline"]["numpy"] and numpy_state["origin"] == fw["numpy_expected_origin"]
    fake_site = os.path.join(plugins, package, "_fake_site")
    assert fw["phases"]["import"]["sys_path_prepended"] == [fake_site]
    assert firewall_violations(fw) == [f"import: sys.path entries inserted ahead of the host: {[fake_site]}"]


class PluginImportBlocked(Exception):
    """The plugin package failed to import on a module QGIS does not ship."""


# Top-level names whose absence explains today's import failure (CONTRACTS.md 1.4
# inventory): anything on the forbidden lists that pristine QGIS does not ship.
_KNOWN_MISSING_TOP_LEVEL = {
    "nxmndr",
    "grpc",
    "google",
    "PIL",
    "cv2",
    "skimage",
    "PyQt6",
    "torch",
    "torchvision",
    "onnxruntime",
    "transformers",
    "ultralytics",
    "huggingface_hub",
}


def test_plugin_load_path_is_firewalled(qgis_run, tmp_path):
    plugins = str(tmp_path / "plugins")
    target = _harness_qgis.stage_plugin(plugins)
    run, fw = _firewall(
        qgis_run, tmp_path, _harness_qgis.PLUGIN_PACKAGE, plugins, ["import", "classFactory", "initGui", "unload"]
    )
    assert fw["baseline"]["package_preloaded"] is False, "a profile copy of the plugin was already imported"
    error = fw["phases"]["import"].get("error")
    if error:
        missing = (error.get("module_name") or "").split(".")[0]
        if error.get("type") == "ModuleNotFoundError" and missing in _KNOWN_MISSING_TOP_LEVEL:
            raise PluginImportBlocked(f"import failed: No module named {error.get('module_name')!r}")
        pytest.fail(f"plugin import failed for an unexpected reason: {error}\n{run.describe()}")
    module_file = os.path.realpath(fw["phases"]["import"]["module_file"])
    assert module_file.startswith(os.path.realpath(target) + os.sep), f"imported the wrong copy: {module_file}"
    assert firewall_violations(fw) == [], run.describe()


@pytest.mark.worker
def test_plugin_tiled_run_leaves_no_forbidden_modules(qgis_run, tmp_path, worker_server, host_deps_dir, identity_models):
    """The real plugin: import, classFactory, initGui, one complete tiled job, unload (plan r2).

    The tiled run goes through the real package (JobRunner, the QGIS task, the GDAL adapter, one
    gRPC session against the matched worker server, the writers, the layer attach); afterwards
    neither the ML runtime nor rasterio, PIL or cv2 may be in sys.modules.
    """

    server = worker_server("firewall")
    plugins = str(tmp_path / "plugins")
    _harness_qgis.stage_plugin(plugins)
    params = {"name": "import_firewall", "package": _harness_qgis.PLUGIN_PACKAGE, "plugin_dir": plugins,
              "phases": FULL_PHASES, "tiled_module": TILED_RUN_MODULE,
              "tiled_params": {"endpoint": server.endpoint, "model": identity_models["float32"]}}
    run = qgis_run([params], name="firewall_tiled", job_env={"NXMNDR_HOST_DEPS_DIR": host_deps_dir})
    fw = run.scenario("import_firewall")
    tiled = fw["phases"]["tiled_run"]
    assert tiled["ran"], (tiled.get("error"), run.describe())
    assert tiled["data"]["terminal"] == "result" and tiled["data"]["identity"] is True, tiled["data"]
    assert tiled["data"]["plugin_class"] == "NxmndrPlugin"
    # attached by the plugin's io.attach_job_outputs (to a standalone project on QGIS 4: _required_tiled_run.py)
    assert tiled["data"]["layers"] == ["firewall prediction"] and tiled["data"]["attached_to"], tiled["data"]
    assert tiled["rasterio_loaded"] is False and tiled["forbidden"] == []
    assert firewall_violations(fw) == [], run.describe()
    assert server.stats()["rpc_calls"].get("Predict", 0) == 0
