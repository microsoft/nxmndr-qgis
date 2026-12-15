# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Owned endpoints, processes and artifacts for the case-study tests.

Everything runs offline on loopback: a real nxmndr gRPC server with the backend's SAM 3 double
(``_harness_worker_server.py``, matched worker environment), the plugin-supervised local worker
started through ``_case_study_worker_boot.py`` (matched worker environment, YOLO double), a
loopback HTTP stub for the cloud (inside QGIS), the nxmndr-wire client in a host-deps copy.
Only the PIDs these fixtures start are ever stopped. Diagnostics of a failed test are copied to
``--harness-artifacts`` (when given) and are otherwise left in the test's temporary directory.
"""

import json
import os
import re
import shutil
import sys

import numpy as np
import pytest

import _harness_qgis
import _harness_servers as servers

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # the helper modules of this directory
import _case_study_fixtures as fixtures  # noqa: E402
from _case_study_env import MODELS_SCRIPT, _run, make_host_lib, make_launcher  # noqa: E402


@pytest.fixture(scope="module")
def case_study_env(request, tmp_path_factory, qgis_bin, matched_worker, host_deps_dir, tiny_model):
    """Inputs, models, servers and the staged plugin for one module's QGIS run."""

    config = request.config
    root = str(tmp_path_factory.mktemp("case_study"))
    env = {"root": root, "qgis_bin": qgis_bin, "worker": matched_worker, "host_deps": host_deps_dir}
    fields = fixtures.field_raster()
    env["input_npy"] = os.path.join(root, "fields.npy")
    np.save(env["input_npy"], fields)
    env["fields"] = fields
    env["tiny_input_npy"] = os.path.join(root, "tiny.npy")
    np.save(env["tiny_input_npy"], fixtures.tiny_raster())

    # the tiny exported model, with its input layout adapter, and its expected classes
    export_python = config.getoption("--export-python")
    env["tiny_onnx"] = os.path.join(root, "example_model_hwc.onnx")
    _run([export_python, "-B", MODELS_SCRIPT, "wrap", "--src",
          os.path.join(tiny_model["artifact_dir"], "example_model.onnx"), "--dst", env["tiny_onnx"]])
    expected = os.path.join(root, "tiny_expected.json")
    _run([matched_worker.python, "-E", "-s", "-B", MODELS_SCRIPT, "labels", "--model", env["tiny_onnx"],
          "--input", env["tiny_input_npy"], "--chip", "32", "--out", expected])
    with open(expected) as fh:
        env["tiny_expected"] = json.load(fh)

    # DelineateAnything stand-in: the backend's YOLO double, with a whole-region group mask
    # (the adapter must drop it, like the real DelineateAnything group masks)
    env["yolo_checkpoint"] = servers.write_yolo_double_checkpoint(
        matched_worker, os.path.join(root, "delineate_anything_double.pt"), group_mask=True)
    env["launcher"], env["worker_stats_dir"], _ = make_launcher(os.path.join(root, "local"), matched_worker)
    env["host_lib"] = make_host_lib(root)
    env["plugins"] = os.path.join(root, "plugins")
    _harness_qgis.stage_plugin(env["plugins"])
    server = servers.start_worker_server(matched_worker, os.path.join(root, "remote-sam"), doubles=True)
    env["server"] = server
    try:
        yield env
    finally:
        server.stop()


# Catalog models (test_case_study_catalog.py), fixed for determinism: the seeds
# give random weights whose resnet18 answers 3 classes over the 4 chips (the test requires > 1) and
# whose unet answers all 3 classes; 64-pixel chips on 128 x 128 rasters (4 tiles each). vit_b_16
# takes 224 x 224 chips only: a 448 x 448 raster of tinted chips (4 tiles), its
# zero-initialized head redrawn from N(0, 1), and seed 10, whose weights answer 3 classes over the
# 4 chips with torch 2.13.0 and torchvision 0.28.0 (seeds 0 to 11 were tried; 0 to 4, 6 and 11
# answer one class; seed 2 answered 3 classes with torch 2.11.0).
CATALOG_CHIP = 64
RESNET18_SEED = 2
UNET_SEED = 0
UNET_ARGUMENTS = {"classes": 3, "in_channels": 4}  # torchgeo's unet builder keywords
VIT_CHIP = 224
VIT_SEED = 10


@pytest.fixture(scope="module")
def catalog_env(tmp_path_factory, qgis_bin, matched_worker, host_deps_dir):
    """Inputs, random-weight catalog models with their expected labels (computed by torch in the
    matched worker environment), a plugin-supervised worker launcher and the staged plugin."""

    root = str(tmp_path_factory.mktemp("case_study_catalog"))
    env = {"root": root, "qgis_bin": qgis_bin, "worker": matched_worker, "host_deps": host_deps_dir,
           "chip": CATALOG_CHIP}
    inputs = {"rgb": fixtures.catalog_raster(3, RESNET18_SEED),
              "bands4": fixtures.catalog_raster(4, UNET_SEED, scale=100.0),
              "rgb448": fixtures.catalog_raster(3, VIT_SEED, size=2 * VIT_CHIP, chip=VIT_CHIP, tint=True)}
    for key, arr in inputs.items():
        env[f"{key}_npy"] = os.path.join(root, f"{key}.npy")
        np.save(env[f"{key}_npy"], arr)
    # torchvision state dicts are saved as .pth (the file dialog offers *.pth), torchgeo's as .pt
    for key, model_class, arguments, seed, raster, chip, weights, redraw in (
        ("resnet18", "torchvision:resnet18", {"num_classes": 5}, RESNET18_SEED, "rgb", CATALOG_CHIP, "resnet18.pth", []),
        ("unet", "torchgeo:unet", UNET_ARGUMENTS, UNET_SEED, "bands4", CATALOG_CHIP, "unet.pt", []),
        ("vit_b_16", "torchvision:vit_b_16", {"num_classes": 5}, VIT_SEED, "rgb448", VIT_CHIP, "vit_b_16.pth",
         ["--redraw", "heads."]),
    ):
        env[f"{key}_weights"] = os.path.join(root, weights)
        labels, facts = os.path.join(root, f"{key}_expected.npy"), os.path.join(root, f"{key}_expected.json")
        _run([matched_worker.python, "-E", "-s", "-B", MODELS_SCRIPT, "catalog", "--model-class", model_class,
              "--arguments", json.dumps(arguments), "--seed", str(seed), "--input", env[f"{raster}_npy"],
              "--chip", str(chip), "--weights", env[f"{key}_weights"], "--labels", labels, "--out", facts, *redraw])
        with open(facts) as fh:
            env[f"{key}_expected"] = dict(json.load(fh), labels=np.load(labels))
    env["launcher"], env["worker_stats_dir"], _ = make_launcher(os.path.join(root, "local"), matched_worker)
    env["plugins"] = os.path.join(root, "plugins")
    _harness_qgis.stage_plugin(env["plugins"])
    return env


@pytest.fixture(scope="module")
def failures_env(tmp_path_factory, qgis_bin, matched_worker, host_deps_dir):
    """Two remote servers (one failing tile r0_c1, one gated) and a gated local worker launcher."""

    root = str(tmp_path_factory.mktemp("case_study_failures"))
    env = {"root": root, "qgis_bin": qgis_bin, "worker": matched_worker, "host_deps": host_deps_dir}
    env["input_npy"] = os.path.join(root, "fields.npy")
    np.save(env["input_npy"], fixtures.field_raster())
    env["yolo_checkpoint"] = servers.write_yolo_double_checkpoint(
        matched_worker, os.path.join(root, "delineate_anything_double.pt"), group_mask=True)
    env["launcher"], env["worker_stats_dir"], env["local_gate_dir"] = make_launcher(
        os.path.join(root, "local"), matched_worker, gated=True)
    env["plugins"] = os.path.join(root, "plugins")
    _harness_qgis.stage_plugin(env["plugins"])
    faulty = servers.start_worker_server(matched_worker, os.path.join(root, "remote-faulty"), doubles=True,
                                         faults={"error": ["r0_c1"]})
    started = [faulty]
    try:
        gated = servers.start_worker_server(matched_worker, os.path.join(root, "remote-gated"), doubles=True, gated=True)
        started.append(gated)
        # one gRPC handler thread: the held stream occupies it (cancellation promptness case). The
        # pool must be at least max_cores, so max_cores=1; a backend that sized the pool by
        # max_cores gives one thread from it as well.
        single = servers.start_worker_server(matched_worker, os.path.join(root, "remote-single"), doubles=True,
                                             gated=True, max_cores=1, handler_threads=1)
        started.append(single)
        # Its first Capabilities is a cold start (catalog table, YOLO imports, about 10 s); the
        # cancellation case runs with a 10 s provider timeout to measure cancel promptness, so warm it.
        servers.warm_capabilities(matched_worker, single)
        env["faulty"], env["gated"], env["single"] = faulty, gated, single
        yield env
    finally:
        for server in reversed(started):
            server.stop()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call":
        item.stash[_REPORT_KEY] = report


_REPORT_KEY = pytest.StashKey()


@pytest.fixture
def keep_diagnostics_on_failure(request):
    """Register a run directory; on failure its diagnostics (panels, manifest, arrays) are kept."""

    runs = []
    yield runs.append
    report = request.node.stash.get(_REPORT_KEY, None)
    if report is None or not report.failed:
        return
    target_root = request.config.getoption("--harness-artifacts")
    for run_dir in runs:
        source = os.path.join(run_dir, "diagnostics")
        if not os.path.isdir(source):
            continue
        if target_root:
            target = os.path.join(target_root, re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.nodeid))
            shutil.copytree(source, target, dirs_exist_ok=True)
            for name in ("result.json", "driver.log", "qgis_stdout.log"):
                if os.path.exists(os.path.join(run_dir, name)):
                    shutil.copy2(os.path.join(run_dir, name), target)
            report.sections.append(("harness diagnostics", target))
        else:
            report.sections.append(("harness diagnostics", source))
