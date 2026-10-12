# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The plugin-load path imports nothing forbidden (plan item 19, CONTRACTS.md 1.4).

Runs ``_qt_load_probe.py`` in QGIS's own Python (``arch -arm64
/Applications/QGIS.app/Contents/MacOS/python`` on macOS): the staged plugin package
is imported with its directory first on ``sys.path`` and the host-deps directory
appended by ``src/host_deps.py``, then classFactory with a minimal iface adapter,
initGui, opening Settings, and unload. After every phase no module on the
``contracts.host`` runtime lists is loaded, no Quick Labels module is loaded and no
``sys.path`` entry was put ahead of the host's.

Also checks that ``host_deps.activate()`` runs before any grpc import can happen: the
host-deps directory is on ``sys.path`` before the first plugin submodule is imported,
grpc stays unimported through all phases, and a later lazy ``import grpc`` resolves
from that directory (a stub package there, because QGIS's standalone Python on macOS
cannot load the real grpcio extension from outside the bundle).
"""

import ast
import os

import pytest

import _harness_qgis
from _harness_plugin import missing_prerequisite
from _qt_support import SRC, describe, qgis_python, run_qgis_python

PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_qt_load_probe.py")
CONTRACTS_HOST = os.path.join(SRC, "contracts", "host.py")
PHASES = ["import", "classFactory", "initGui", "settings", "unload"]
# Must stay out of the load path (the task's list; Quick Labels pulls PIL, cv2, rasterio).
NEVER_ON_LOAD_PATH = ("PIL", "cv2", "rasterio", "nxmndr", "torch", "grpc", "google.protobuf")


@pytest.fixture
def python(request):
    path = qgis_python()
    if not path:
        missing_prerequisite(request.config, "QGIS's Python not found (macOS bundle or a python3 that imports qgis)")
    return path


def _probe(python, tmp_path, env=None):
    plugins = str(tmp_path / "plugins")
    _harness_qgis.stage_plugin(plugins)
    proc, result = run_qgis_python(python, [PROBE, plugins, _harness_qgis.PLUGIN_PACKAGE, CONTRACTS_HOST], env=env)
    assert result is not None, describe(proc)
    return result, proc


def _assert_phases_clean(result, proc):
    for phase in PHASES:
        rec = result["phases"].get(phase)
        assert rec is not None and rec["ran"], f"phase {phase} did not run: {rec}\n{describe(proc)}"
        assert rec["forbidden"] == [], f"{phase}: forbidden modules {rec['forbidden']}"
        loaded = [m for m in rec["new_modules"] if m.split(".")[0] in {n.split(".")[0] for n in NEVER_ON_LOAD_PATH}]
        assert loaded == [], f"{phase}: {loaded}"
        quick = [m for m in rec["plugin_modules"] if ".quick_labels" in m]
        assert quick == [], f"{phase}: Quick Labels on the load path: {quick}"
        assert rec["sys_path_prepended"] == [], f"{phase}: sys.path entries ahead of the host: {rec['sys_path_prepended']}"


def test_load_path_imports_nothing_forbidden(python, tmp_path):
    result, proc = _probe(python, tmp_path)
    assert result["baseline_forbidden"] == []
    _assert_phases_clean(result, proc)
    # A plain import loads only the package and host_deps (standard library).
    assert result["phases"]["import"]["plugin_modules"] == ["nxmndr_qgis", "nxmndr_qgis.host_deps"]
    # initGui built the menu; unload removed it.
    assert "Models" in result["phases"]["initGui"]["menus"]
    assert result["phases"]["initGui"]["menu_actions"] == ["Browse models", "Quick Labels", "Settings..."]  # no Debug mode
    assert "Models" not in result["phases"]["unload"]["menus"]
    # Settings opens without the worker runtime (plan chunk 6 Done).
    assert result["phases"]["settings"]["dialogs"] == ["PluginSettingsDialog"]
    assert not result["grpc_loaded_after_phases"]
    # The shared host-deps directory, when installed, is appended after the host's entries.
    if result["host_deps_dir_exists"]:
        path = result["sys_path"]
        assert result["host_deps_dir"] in path
        site = [i for i, p in enumerate(path) if p.endswith("site-packages") and p != result["host_deps_dir"]]
        assert site and path.index(result["host_deps_dir"]) > max(site), path


def test_host_deps_activate_runs_before_any_grpc_import(python, tmp_path):
    deps = tmp_path / "host-deps"
    (deps / "grpc").mkdir(parents=True)
    (deps / "grpc" / "__init__.py").write_text("HOST_DEPS_STUB = True\n")
    result, proc = _probe(python, tmp_path, env={"NXMNDR_HOST_DEPS_DIR": str(deps)})
    _assert_phases_clean(result, proc)
    assert result["host_deps_dir"] == str(deps)
    assert result["host_deps_dir_on_path_before_import"] is False
    first = result["first_imports"]
    # Every plugin module other than the package and host_deps itself was first imported
    # with the directory already on sys.path.
    late = [name for name, on_path in first if name not in ("nxmndr_qgis", "nxmndr_qgis.host_deps") and not on_path]
    assert late == [], late
    assert [name for name, _ in first][:2] == ["nxmndr_qgis", "nxmndr_qgis.host_deps"]
    assert not result["grpc_loaded_after_phases"]
    assert result["lazy_grpc"] == {"file": str(deps / "grpc" / "__init__.py"), "stub": True}


def test_package_init_activates_host_deps_before_other_imports():
    """Static order check of src/__init__.py: the activate() call precedes every other plugin import."""

    tree = ast.parse(open(os.path.join(SRC, "__init__.py"), encoding="utf-8").read())
    order = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            order.append(("import", tuple(a.name for a in node.names)))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Attribute) and func.attr == "activate":
                order.append(("activate", ()))
    assert order[:2] == [("import", ("host_deps",)), ("activate", ())], order
    assert [entry for entry in order if entry[0] == "import"] == [("import", ("host_deps",))], order
