# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helpers shared by the case-study conftest and tests (pytest side, standard library and NumPy)."""

import json
import os
import shutil
import subprocess

import _harness_hygiene as hygiene
import _harness_qgis

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES_DIR = os.path.dirname(os.path.abspath(hygiene.__file__))
TST = os.path.dirname(os.path.dirname(HERE))
CLOUD_TESTS = os.path.join(TST, "unit", "cloud")
SCENARIO_MODULE = os.path.join(HERE, "_case_study_scenarios.py")
MODELS_SCRIPT = os.path.join(HERE, "_case_study_models.py")
BOOT = os.path.join(HERE, "_case_study_worker_boot.py")
# SAM geometric prompt in input pixels (column, row), all inside tile r0_c0: a box, a negative
# point inside it and a positive point outside it (researcher dials; any integer positions
# inside one chip give an exact expectation).
GEOMETRY_BOX_PX = [100, 120, 300, 260]  # x_min, y_min, x_max, y_max
GEOMETRY_POINTS_PX = [[150, 150, 0], [400, 400, 1]]  # x, y, label (0 negative, 1 positive)
CV2_STUB = '''"""Assertion stub: Quick Labels must not use OpenCV inside QGIS (chunk 5)."""
USED = []


def __getattr__(name):
    USED.append(name)
    raise AssertionError(f"cv2.{name} used inside QGIS")
'''


def _run(argv, timeout=600):
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=hygiene.subprocess_env())
    if proc.returncode != 0:
        raise AssertionError(f"{argv[:3]} failed: {proc.stderr[-3000:]}")
    return proc


def make_launcher(root, worker, *, faults=None, gated=False):
    """A worker source directory whose run_worker.py installs the doubles and hooks, then runs the worker."""

    launcher = os.path.join(root, "launcher")
    os.makedirs(launcher)
    shutil.copy2(BOOT, os.path.join(launcher, "run_worker.py"))
    stats_dir = os.path.join(root, "worker-stats")
    os.makedirs(stats_dir)
    config = {"hooks_dir": FIXTURES_DIR, "backend_src": worker.backend_src, "doubles": True, "stats_dir": stats_dir,
              "faults": faults or {}, "gate_dir": ""}
    if gated:
        config["gate_dir"] = os.path.join(root, "local-gates")
        os.makedirs(config["gate_dir"])
    with open(os.path.join(launcher, "harness_config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    return launcher, stats_dir, config["gate_dir"]


def make_host_lib(root):
    """The cv2 assertion stub for the QGIS process (Quick Labels' host code needs no Pillow, 0d3fc57)."""

    lib = os.path.join(root, "host_lib")
    os.makedirs(lib)
    with open(os.path.join(lib, "cv2.py"), "w") as fh:
        fh.write(CV2_STUB)
    return lib


def run_case_study_qgis(env, config, scenarios, name):
    run = _harness_qgis.run_qgis(
        os.path.join(env["root"], name), scenarios, qgis_bin=env["qgis_bin"],
        timeout_s=max(config.getoption("--qgis-timeout"), 600),
        profile=config.getoption("--qgis-profile"), profiles_path=config.getoption("--qgis-profiles-path"),
        job_env={"NXMNDR_HOST_DEPS_DIR": env["host_deps"]}, scenario_modules=[SCENARIO_MODULE],
    )
    assert not run.network_violations, f"outbound network attempted inside QGIS: {run.network_violations}\n{run.describe()}"
    return run


def scenario_params(env, **extra):
    base = {
        "plugin_dir": env["plugins"],
        "package": _harness_qgis.PLUGIN_PACKAGE,
        "host_lib": env["host_lib"],
        "cloud_tests": CLOUD_TESTS,
        "input_npy": env["input_npy"],
        "tiny_input_npy": env["tiny_input_npy"],
        "tiny_onnx": env["tiny_onnx"],
        "yolo_checkpoint": env["yolo_checkpoint"],
        "remote_endpoint": env["server"].endpoint,
        "worker_python": env["worker"].python,
        "launcher_dir": env["launcher"],
        "worker_stats_dir": env["worker_stats_dir"],
        "geometry_box_px": GEOMETRY_BOX_PX,
        "geometry_points_px": GEOMETRY_POINTS_PX,
    }
    base.update(extra)
    return base
