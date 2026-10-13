# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The PyTorch model catalog through the Local tab and the plugin-managed worker (CONTRACTS.md decisions 48 and 50).

One QGIS process (scenario ``case_study_catalog``): the Local tab's class list before and after the
plugin's own worker is ready, then two catalog classes typed into the class combo, picked from the
filtered list and run as tiled jobs on that worker (the matched backend in the matched worker
environment, real torchvision and torchgeo; random weights written by the test, nothing
downloaded): torchvision resnet18, whose class vector becomes a constant tile (the paper's rule),
and torchgeo unet, whose logits become a label map. Expected values are
torch's own answers on the same chips in the worker environment (``_case_study_models.py
catalog``). The torchvision state dicts are ``.pth`` files. Then through the plugin's Model Browser
and the inference view it opens, with that worker as its local worker: torchvision vit_b_16, which
takes 224 x 224 chips only, so the view sets and locks the chip size at 224 and the job runs 224
chips (decision 50); and the unet with a class count its weights do not have: the field's value
reaches the server, which refuses the load with INVALID_ARGUMENT, and the view's status line shows
the server's one-line reason once (decision 50).
"""

import json
import os
import subprocess

import numpy as np
import pytest

import _case_study_fixtures as fx
import _harness_hygiene as hygiene
import _harness_qgis
from _case_study_env import run_case_study_qgis

pytestmark = [pytest.mark.qgis, pytest.mark.worker]

TILES = ["r0_c0", "r0_c1", "r1_c0", "r1_c1"]
CATALOG_FILE = os.path.join(_harness_qgis.REPO_ROOT, "src", "model_catalog.json")
FREEZE = os.path.join(_harness_qgis.REPO_ROOT, "worker", "freeze_model_catalog.py")


def _catalog():
    with open(CATALOG_FILE, encoding="utf-8") as fh:
        return [entry["name"] for entry in json.load(fh)["classes"]]


def _frozen_sizes():
    with open(CATALOG_FILE, encoding="utf-8") as fh:
        return [f"{entry['name']}={entry['input_size']}" for entry in json.load(fh)["classes"] if "input_size" in entry]


@pytest.fixture(scope="module")
def catalog_run(catalog_env, request):
    env = catalog_env
    params = {
        "plugin_dir": env["plugins"],
        "package": _harness_qgis.PLUGIN_PACKAGE,
        "worker_python": env["worker"].python,
        "launcher_dir": env["launcher"],
        "worker_stats_dir": env["worker_stats_dir"],
        "rgb_npy": env["rgb_npy"],
        "bands4_npy": env["bands4_npy"],
        "rgb448_npy": env["rgb448_npy"],
        "resnet18_weights": env["resnet18_weights"],
        "unet_weights": env["unet_weights"],
        "vit_b_16_weights": env["vit_b_16_weights"],
        "unet_fields": {"num_classes": 3, "in_channels": 4},
        "unet_wrong_fields": {"num_classes": 7, "in_channels": 4},
        "chip": env["chip"],
    }
    run = run_case_study_qgis(env, request.config, [{"name": "case_study_catalog", **params}], "case_study_catalog")
    return {"run": run, "data": run.scenario("case_study_catalog"), "env": env,
            "array": lambda name: np.load(os.path.join(run.run_dir, "arrays", f"{name}.npy"))}


@pytest.fixture(autouse=True)
def _diagnostics(request, keep_diagnostics_on_failure):
    if "catalog_run" in request.fixturenames:
        keep_diagnostics_on_failure(request.getfixturevalue("catalog_run")["run"].run_dir)


def test_the_frozen_list_is_what_the_matched_worker_serves(matched_worker):
    """src/model_catalog.json (the list before a worker is ready) equals the matched worker's catalog."""

    proc = subprocess.run([matched_worker.python, "-E", "-s", "-B", FREEZE, "--check", CATALOG_FILE],
                          capture_output=True, text=True, timeout=300, env=hygiene.subprocess_env())
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_the_class_list_before_and_after_the_worker_is_ready(catalog_run):
    data = catalog_run["data"]
    assert data["worker"]["state"] == "ready", data["worker"]
    advertised = data["worker"]["capabilities"]["pytorch_model_classes"].split(",")
    assert data["offered_before_ready"] == ["ultralytics_yolo"] + _catalog()
    # the ready worker's list: what it advertises, plus YOLO (its Python has ultralytics)
    assert data["worker"]["capabilities"]["instance_model_classes"] == "ultralytics_yolo"
    assert data["offered_after_ready"] == ["ultralytics_yolo"] + advertised
    assert advertised == _catalog() and len(advertised) == 104
    assert sum(name.startswith("torchgeo:") for name in advertised) == 18
    # the fixed chip sizes: the ready worker's entry equals the sizes frozen for the list before it
    sizes = data["worker"]["capabilities"]["pytorch_model_input_sizes"].split(",")
    assert sizes == _frozen_sizes() and len(sizes) == 14, sizes
    assert "torchvision:vit_b_16=224" in sizes and "torchgeo:earthloc=320" in sizes
    assert data["capabilities_seen_by_the_plugin"] == data["worker"]["capabilities"]


def test_torchvision_resnet18_typed_on_the_local_tab_gives_constant_tiles(catalog_run):
    rec = catalog_run["data"]["resnet18"]
    # typing filters the list; Enter on the filtered list picks the class
    assert {"torchvision / resnet18", "torchgeo / resnet18"} <= set(rec["filtered"])
    assert all("resnet18" in row.lower() for row in rec["filtered"]), rec["filtered"]
    assert (rec["picked"], rec["class_error"]) == ("torchvision:resnet18", "")
    assert rec["argument_fields"] == {"num_classes": True, "in_channels": False}  # RGB only
    sel = rec["selection"]
    assert (sel["source_kind"], sel["format"], sel["model_class"]) == ("local", "pytorch", "torchvision:resnet18")
    assert sel["locator"].endswith("resnet18.pth")  # a .pth state dict (the file dialog offers *.pth)
    assert sel["source_metadata"] == {}  # empty fields: the server reads num_classes 5 from the weights
    assert rec["kind"] == "result" and rec["message"] == "4 of 4 tiles succeeded; 0 failed; 0 skipped", rec
    assert rec["request"]["provider"]["compute_kind"] == "local" and rec["request"]["bands"] == [1, 2, 3]
    (layer,) = rec["layers"]
    assert (layer["dtype"], layer["size"]) == ("UInt16", [128, 128])
    expected = catalog_run["env"]["resnet18_expected"]
    out = catalog_run["array"]("catalog_resnet18")
    np.testing.assert_array_equal(out, expected["labels"])
    got = {tile_id: np.unique(out[rs, cs]).tolist() for tile_id, rs, cs in fx.tile_windows(128, 128, 64)}
    assert got == {tile_id: [label] for tile_id, label in expected["tiles"].items()}  # one class fills each chip
    assert sorted(got) == TILES and len(set(expected["tiles"].values())) > 1, expected["tiles"]


def test_torchgeo_unet_typed_on_the_local_tab_gives_the_label_map(catalog_run):
    rec = catalog_run["data"]["unet"]
    assert rec["filtered"] == ["torchgeo / unet"]  # "UNET": case does not matter
    assert (rec["picked"], rec["argument_fields"]) == ("torchgeo:unet", {"num_classes": True, "in_channels": True})
    sel = rec["selection"]
    assert (sel["format"], sel["model_class"]) == ("pytorch", "torchgeo:unet")
    assert sel["source_metadata"] == {"num_classes": "3", "in_channels": "4"}  # the two fields
    assert rec["kind"] == "result" and rec["message"] == "4 of 4 tiles succeeded; 0 failed; 0 skipped", rec
    assert rec["request"]["bands"] == [1, 2, 3, 4]
    (layer,) = rec["layers"]
    assert (layer["dtype"], layer["size"]) == ("UInt16", [128, 128])
    expected = catalog_run["env"]["unet_expected"]["labels"]
    np.testing.assert_array_equal(catalog_run["array"]("catalog_unet"), expected)
    assert set(np.unique(expected).tolist()) == {0, 1, 2}


def test_torchvision_vit_b_16_runs_at_the_chip_size_its_class_requires(catalog_run):
    rec = catalog_run["data"]["vit_b_16"]
    assert (rec["picked"], rec["class_error"]) == ("torchvision:vit_b_16", "")
    sel = rec["selection"]
    assert (sel["format"], sel["model_class"]) == ("pytorch", "torchvision:vit_b_16")
    assert sel["locator"].endswith("vit_b_16.pth")
    # the view opened with the chip size the class requires, locked, and says why
    assert rec["chip_lock"] == {"value": 224, "read_only": True,
                                "note": "torchvision / vit_b_16 takes only 224 x 224 chips."}, rec["chip_lock"]
    assert rec["request"]["tiling"]["chip_width"] == rec["request"]["tiling"]["chip_height"] == 224
    assert rec["request"]["size"] == [448, 448] and rec["request"]["provider"]["compute_kind"] == "local"
    assert rec["kind"] == "result" and rec["message"] == "4 of 4 tiles succeeded; 0 failed; 0 skipped", rec
    assert rec["status"] == "Inference complete for vit_b_16.pth on rgb448.", rec["status"]
    (layer,) = rec["layers"]
    assert (layer["name"], layer["dtype"], layer["size"]) == ("rgb448 vit_b_16.pth prediction", "UInt16", [448, 448])
    expected = catalog_run["env"]["vit_b_16_expected"]
    out = catalog_run["array"]("catalog_vit_b_16")
    np.testing.assert_array_equal(out, expected["labels"])
    got = {tile_id: np.unique(out[rs, cs]).tolist() for tile_id, rs, cs in fx.tile_windows(448, 448, 224)}
    assert got == {tile_id: [label] for tile_id, label in expected["tiles"].items()}  # one class fills each chip
    assert sorted(got) == TILES and len(set(expected["tiles"].values())) > 1, expected["tiles"]


def test_the_constructor_fields_reach_the_server(catalog_run):
    rec = catalog_run["data"]["unet_wrong_classes"]
    assert rec["selection"]["source_metadata"] == {"num_classes": "7", "in_channels": "4"}
    assert rec["kind"] == "error", rec
    assert "does not match torchgeo:unet(classes=7, in_channels=4) (strict load)" in rec["message"], rec["message"]
    assert "shape mismatch segmentation_head.0.weight file [3, 16, 3, 3] model [7, 16, 3, 3]" in rec["message"], rec


def test_a_refused_load_shows_the_servers_one_line_reason_once(catalog_run):
    """The server refuses the unet's load with INVALID_ARGUMENT and one line (backend ed31585); the
    wire client does not retry it, and the view's status line shows that line once."""

    rec = catalog_run["data"]["unet_wrong_classes"]
    weights = catalog_run["env"]["unet_weights"]
    line = (f"weights file {weights} does not match torchgeo:unet(classes=7, in_channels=4) (strict load): "
            "shape mismatch segmentation_head.0.weight file [3, 16, 3, 3] model [7, 16, 3, 3] "
            "(first of 2 differing entries: 2 with another shape)")
    # after vit_b_16's locked view, another class opens the view unlocked, at the default size
    assert rec["chip_lock"] == {"value": 512, "read_only": False, "note": ""}, rec["chip_lock"]
    assert rec["request"]["tiling"]["chip_width"] == 64  # the size typed into the unlocked field
    assert (rec["kind"], rec["running"]) == ("error", False), rec
    assert rec["message"] == f"{line} (gRPC StatusCode.INVALID_ARGUMENT)", rec["message"]
    assert rec["status"] == f"Inference failed on bands4: {line} (gRPC StatusCode.INVALID_ARGUMENT)", rec["status"]
    assert rec["status"].count("does not match") == 1 and "Traceback" not in rec["status"] and "\n" not in rec["status"]
    assert rec["counts"] == {"pending": 0, "in_flight": 0, "ok": 0, "error": 4, "cancelled": 0}, rec["counts"]
    assert (rec["message_boxes"], rec["message_bar"], rec["layers"]) == ([], [], []), rec


def test_the_worker_ran_the_jobs_and_qgis_loaded_no_ml_runtime(catalog_run):
    data = catalog_run["data"]
    assert data["ml_modules_in_qgis"] == [] and data["forbidden_after"] == [], data["forbidden_after"]
    assert data["worker_stop"] == {"stopped": True, "final_state": "idle"}
    (stats,) = data["worker_stats"].values()
    assert stats["pid"] == data["worker"]["pid"]
    calls = stats["rpc_calls"]
    # three jobs streamed (resnet18, unet, vit_b_16); the refused load never streamed. Its OpenSession
    # fails with INVALID_ARGUMENT, which the wire client does not retry, so 3 + 1 (decision 50; with
    # backend f566fb7's INTERNAL it was retried: 3 attempts).
    assert (calls.get("Predict", 0), calls["StreamPredict"], calls["CloseSession"]) == (0, 3, 3), calls
    assert calls["OpenSession"] == 4, calls
