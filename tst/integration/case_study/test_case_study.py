# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The paper's case study through the rebuilt plugin inside QGIS.app (plan chunk 7 scenario table).

One QGIS process runs the three workflows sequentially in one QgsProject (1024 x 1024 input at
the original EPSG:3857 extent, four 512 tiles): cloud Quick Labels, remote SAM3 (unprompted as
in the paper, plus text and geometric prompts) and local DelineateAnything, plus the tiny
exported ONNX model as a real onnxruntime model. Deterministic substitutes: the backend's SAM 3
and YOLO doubles in the matched worker environment, a loopback OpenAI stub. Assertions are on
exact output content, georeferencing, provenance, the stream/session lifecycle, model-loader
reuse and final tile states; panels and a manifest are kept only when a test fails.
"""

import os
import sys

import numpy as np
import pytest

import _case_study_fixtures as fx
import _harness_qgis
from _case_study_env import GEOMETRY_BOX_PX, GEOMETRY_POINTS_PX, run_case_study_qgis, scenario_params

pytestmark = [pytest.mark.qgis, pytest.mark.worker]

OPENAI_TEST_KEY = "sk-test-openai-SENTINEL-0123456789"  # tst/unit/cloud/_cloud_support.OPENAI_KEY
EXTENT = (2238831.0, -4063768.0, 2248162.0, -4054438.0)
TILES = ["r0_c0", "r0_c1", "r1_c0", "r1_c1"]
# The worker environment's required stack, pinned by its lock on every lane.
WORKER_LOCKED = ("numpy", "torch", "onnxruntime")


@pytest.fixture(scope="module")
def case_study(case_study_env, request):
    run = run_case_study_qgis(case_study_env, request.config,
                              [{"name": "auth_master_password"},
                               {"name": "case_study", **scenario_params(case_study_env)}], "case_study")
    data = run.scenario("case_study")
    stats = case_study_env["server"].stats()
    arrays = os.path.join(run.run_dir, "arrays")
    return {"run": run, "data": data, "server": stats, "env": case_study_env,
            "array": lambda name: np.load(os.path.join(arrays, f"{name}.npy"))}


@pytest.fixture(autouse=True)
def _diagnostics(case_study, keep_diagnostics_on_failure):
    keep_diagnostics_on_failure(case_study["run"].run_dir)


def _ids_across_tiles(array, rank_for_tile, size=1024):
    used = []
    for tile_id, rs, cs in fx.tile_windows(size, size, fx.CHIP):
        ok, base, ids = fx.rank_relabeling(array[rs, cs], rank_for_tile(tile_id, rs, cs))
        assert ok, f"{tile_id}: not a relabeling of the expected instances (base {base})"
        used += ids
    assert sorted(used) == list(range(1, len(used) + 1)), "instance IDs are not unique and contiguous in the job"
    return used


def _worker_lock_pins(worker_versions):
    """name -> version pinned by the matched worker's lock, ``worker/locks/<os>-<arch>-cp<XY>.txt``
    (the lane name rule of ``worker/install_worker_env.lane_name``)."""

    os_name = {"darwin": "macos", "win32": "windows"}.get(sys.platform, "linux")
    machine = str(worker_versions["machine"]).lower()
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    major, minor = str(worker_versions["python"]).split(".")[:2]
    pins = {}
    with open(os.path.join(_harness_qgis.REPO_ROOT, "worker", "locks", f"{os_name}-{machine}-cp{major}{minor}.txt")) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if "==" in line:
                name, version = line.split("==", 1)
                pins[name.strip().lower()] = version.strip()
    return pins


def test_input_capture_grid_and_lane_versions(case_study, run_manifest):
    data = case_study["data"]
    versions = data["versions"]
    run_manifest["lane"].update({f"case_study_{k}": v for k, v in versions.items()})
    # Host, lane-aware: the NumPy this lane's QGIS build ships (_harness_qgis.HOST_NUMPY_BY_QGIS_MAJOR,
    # exact on the measured lanes), loaded from the QGIS installation, never from the worker environment
    # or the host-deps directory.
    assert _harness_qgis.host_numpy_problems(versions["qgis"], versions["numpy"]) == []
    origin = os.path.realpath(versions["numpy_origin"])
    for foreign in (case_study["env"]["worker"].venv, case_study["env"]["host_deps"]):
        assert not origin.startswith(os.path.realpath(foreign) + os.sep), (origin, foreign)
    # Worker, on every lane: NumPy 2, torch and onnxruntime at its lock's pins (the harness manifest's
    # installed versions), and the running worker reports that NumPy.
    worker_versions = run_manifest["worker_versions"] or {}
    installed = worker_versions.get("packages") or {}
    pins = _worker_lock_pins(worker_versions)
    assert {n: installed.get(n) for n in WORKER_LOCKED} == {n: pins.get(n) for n in WORKER_LOCKED}, installed
    assert installed["numpy"].startswith("2.") and data["worker"]["numpy"] == installed["numpy"], data["worker"]
    # Import isolation after the three workflows: nothing forbidden (ML runtime, Pillow, cv2), no rasterio.
    assert data["forbidden_after"] == [] and data["rasterio_loaded_after"] is False, data["forbidden_after"]
    inp = data["input"]
    xmin, ymin, xmax, ymax = EXTENT
    assert (inp["crs"], inp["size"], inp["bands"]) == ("EPSG:3857", [1024, 1024], 3)
    assert inp["geotransform"] == pytest.approx([xmin, (xmax - xmin) / 1024, 0, ymax, 0, -(ymax - ymin) / 1024])
    assert np.array_equal(case_study["array"]("input"), case_study["env"]["fields"][..., 0])
    assert data["canvas"]["grab_size"] == data["canvas"]["output_size"] == [1024, 1024]


def test_quick_labels_cloud_route_and_layer(case_study):
    ql = case_study["data"]["quick_labels"]
    received = ql["received"]
    assert {"method": "POST", "path": "/v1/images/edits"} in ql["requests"]
    assert received["authorization"] == f"Bearer {OPENAI_TEST_KEY}"
    assert received["fields"]["model"] == "gpt-image-1" and received["fields"]["size"] == "1024x1024"
    assert received["fields"]["prompt"].strip() and received["fields"]["n"] == "1"
    assert received["files"]["image"][:2] == ["input.png", "image/png"] and received["files"]["image"][2] > 0
    assert ql["key_in_settings_file"] is False  # stored in the QGIS authentication database
    assert (ql["pil_loaded"], ql["rasterio_loaded"]) == (False, False)
    (layer,) = ql["layers"]
    canvas_extent = case_study["data"]["canvas"]["canvas_extent"]
    assert layer["crs"] == "EPSG:3857" and layer["size"] == [1024, 1024]
    assert layer["extent"] == pytest.approx(canvas_extent, abs=1e-6)  # the 1024 capture is the whole canvas
    assert layer["properties"]["quick_labels_aligned"] == "false"
    assert layer["properties"]["quick_labels_model"] == "gpt-image-1"
    import json

    palette = {tuple(e["rgb"]): e["id"] for e in json.loads(layer["properties"]["quick_labels_colormap"])}
    answer = np.load(ql["answer_rgb_npy"])
    expected = np.vectorize(lambda r, g, b: palette[(r, g, b)])(answer[..., 0], answer[..., 1], answer[..., 2])
    assert np.array_equal(case_study["array"]("quick_labels"), expected)


def test_remote_sam3_unprompted_over_one_stream_per_job(case_study):
    sam = case_study["data"]["sam3"]["unprompted"]
    assert sam["kind"] == "result" and sam["message"] == "4 of 4 tiles succeeded; 0 failed; 0 skipped"
    assert sam["tile_ids"] == TILES
    assert all(sam["tile_state_sequences"][t] == ["in_flight", "ok"] for t in TILES)
    assert sam["close_status"] == "closed" and sam["late_or_dropped"] == 0
    req = sam["request"]
    assert (req["input_mode"], req["size"], req["prompts"]) == ("native", [1024, 1024], None)
    assert req["tiling"]["chip_width"] == req["tiling"]["window_width"] == 512
    assert req["provider"]["provider_id"] == "remote-sam" and req["provider"]["compute_kind"] == "remote"
    rank = fx.masks_to_rank(fx.sam_unprompted_masks(512, 512))
    ids = _ids_across_tiles(case_study["array"]("sam3_unprompted"), lambda *_: rank)
    assert len(ids) == 12  # three instances per tile, job-unique
    assert case_study["array"]("sam3_unprompted_mask").all()


def test_sam3_text_and_geometric_prompts(case_study):
    text = case_study["data"]["sam3"]["text"]
    assert text["kind"] == "result" and text["request"]["prompts"]["text"] == "field"
    rank = fx.masks_to_rank(fx.sam_text_field_masks(512, 512))
    assert len(_ids_across_tiles(case_study["array"]("sam3_text"), lambda *_: rank)) == 8

    geo = case_study["data"]["sam3"]["geometry"]
    assert geo["kind"] == "result" and geo["message"] == "1 of 4 tiles succeeded; 0 failed; 3 skipped"
    assert geo["final_states"] == {"r0_c0": "ok", "r0_c1": "cancelled", "r1_c0": "cancelled", "r1_c1": "cancelled"}
    assert all(geo["tile_errors"][t][1] for t in ("r0_c1", "r1_c0", "r1_c1")), geo["tile_errors"]  # a reason
    prompts = geo["request"]["prompts"]
    assert prompts["coordinate_space"] == "map" and prompts["empty_tile_policy"] == "skip"
    assert [p[2] for p in prompts["points"]] == [lab for _, _, lab in GEOMETRY_POINTS_PX]
    out, valid = case_study["array"]("sam3_geometry"), case_study["array"]("sam3_geometry_mask")
    expected = fx.sam_tracker_mask(512, 512, GEOMETRY_BOX_PX, GEOMETRY_POINTS_PX)
    assert np.array_equal(out[:512, :512] == 1, expected) and set(np.unique(out[:512, :512])) == {0, 1}
    # skipped tiles are invalid, never valid background
    assert valid[:512, :512].all() and not valid[:512, 512:].any() and not valid[512:, :].any()


def test_remote_session_lifecycle_and_sam_loader_reuse(case_study):
    calls = case_study["server"]["rpc_calls"]
    assert calls.get("Predict", 0) == 0, "tiles went over unary Predict"
    assert calls["OpenSession"] == calls["StreamPredict"] == calls["CloseSession"] == 3
    assert calls.get("CancelSession", 0) == 0
    sessions = {}
    for tile in case_study["server"]["tiles"]:
        sessions.setdefault(tile["session_id"], []).append(tile["tile_id"])
    by_job = {v: case_study["data"]["sam3"][v]["session_id"] for v in ("unprompted", "text", "geometry")}
    assert sorted(sessions[by_job["unprompted"]]) == TILES and sorted(sessions[by_job["text"]]) == TILES
    assert sessions[by_job["geometry"]] == ["r0_c0"]  # skipped tiles are never sent
    doubles = case_study["server"]["doubles"]
    assert doubles["sam_models_built"] == 1, "the SAM record was not reused across jobs"
    assert doubles["sam_variant_loads"] == {"sam3_tracker@cpu": 1}
    assert case_study["data"]["sam3"]["unprompted"]["limits"]["model_cache_hit"] is False
    assert case_study["data"]["sam3"]["text"]["limits"]["model_cache_hit"] is True


def test_local_delineate_anything_through_selector_and_managed_worker(case_study):
    dam = case_study["data"]["dam"]
    assert dam["selector_emissions"] == 1
    sel = dam["selection"]
    assert (sel["source_kind"], sel["format"], sel["model_class"]) == ("local", "pytorch", "ultralytics_yolo")
    assert dam["kind"] == "result" and dam["message"] == "4 of 4 tiles succeeded; 0 failed; 0 skipped"
    assert dam["request"]["provider"]["compute_kind"] == "local"
    assert dam["request"]["tiling"]["window_width"] == dam["request"]["tiling"]["chip_width"] == 512  # full chip
    # the job carries YOLO's detection settings (wave4-chunk-8.md [1]; the paper's conf 0.1)
    assert {k: dam["request"]["options"].get(k) for k in ("conf", "iou", "max_det")} == \
        {"conf": "0.1", "iou": "0.7", "max_det": "300"}
    fields = case_study["env"]["fields"][..., 0]

    def rank(tile_id, rs, cs):
        values = np.unique(fields[rs, cs][fields[rs, cs] != 0])
        table = np.zeros(256, np.int64)
        table[values] = np.arange(1, len(values) + 1)
        return table[fields[rs, cs]]

    ids = _ids_across_tiles(case_study["array"]("delineate_anything"), rank)
    per_tile = sum(len(np.unique(fields[rs, cs][fields[rs, cs] != 0])) for _, rs, cs in fx.tile_windows(1024, 1024, 512))
    assert len(ids) == per_tile  # no cross-tile reconciliation (plan: YOLO keeps full-chip instances)
    worker = case_study["data"]["worker"]
    assert worker["state"] == "ready" and worker["capabilities"]["instance_model_classes"] == "ultralytics_yolo"
    assert case_study["data"]["worker_stop"] == {"stopped": True, "final_state": "idle"}
    (stats,) = case_study["data"]["worker_stats"].values()
    assert stats["pid"] == worker["pid"]
    assert stats["doubles"]["yolo_checkpoints_opened"] == [case_study["env"]["yolo_checkpoint"]]
    assert stats["doubles"]["yolo_predict_options"] == [{"conf": 0.1, "iou": 0.7, "max_det": 300}]  # reached predict
    assert stats["rpc_calls"].get("Predict", 0) == 0 and stats["rpc_calls"]["OpenSession"] == 2  # DAM + tiny


def test_tiny_onnx_model_runs_in_the_worker_runtime(case_study):
    tiny = case_study["data"]["tiny_onnx"]
    assert tiny["kind"] == "result" and tiny["selection"]["format"] == "onnx"
    out = case_study["array"]("tiny_onnx")
    expected = case_study["env"]["tiny_expected"]["labels"]
    got = {tid: sorted(set(np.unique(out[rs, cs]).tolist())) for tid, rs, cs in fx.tile_windows(64, 96, 32)}
    assert got == {tid: [label] for tid, label in expected.items()}
    assert len(set(expected.values())) > 1, "the chips must not all give one class"


def test_combined_project_holds_the_three_paper_results(case_study):
    data = case_study["data"]
    project = data["project"]
    paper = project["paper_layers"]
    assert all(paper.values()), paper
    assert {"Input (synthetic fields)", *paper.values()} <= set(project["reread_valid_layers"])
    assert project["reread_ok"] is True
    xmin, ymin, xmax, ymax = EXTENT
    gt = [xmin, (xmax - xmin) / 1024, 0.0, ymax, 0.0, -(ymax - ymin) / 1024]
    for key, rec, provider, fmt in (
        ("sam3", data["sam3"]["unprompted"]["layers"][0], "remote-sam", "huggingface"),
        ("dam", data["dam"]["layers"][0], "local", "pytorch"),
    ):
        assert (rec["crs"], rec["size"], rec["dtype"]) == ("EPSG:3857", [1024, 1024], "UInt32"), key
        assert rec["geotransform"] == pytest.approx(gt), key
        assert rec["extent"] == pytest.approx(list(EXTENT)), key
        props = rec["properties"]
        assert props["nxmndr_provider_id"] == provider and props["nxmndr_model_format"] == fmt, key
        assert props["nxmndr_input_mode"] == "native" and props["nxmndr_task"] == "segmentation", key
        assert props["nxmndr_job_id"] == (data["sam3"]["unprompted"] if key == "sam3" else data["dam"])["job_id"]
    sam_ids = set(np.unique(case_study["array"]("sam3_unprompted")).tolist())
    dam_ids = set(np.unique(case_study["array"]("delineate_anything")).tolist())
    assert 0 not in sam_ids and 0 in dam_ids  # SAM covers every pixel; parcel boundaries stay 0
    # No ML runtime, Pillow, rasterio or cv2 in QGIS: Quick Labels' host raster code uses QImage and
    # GDAL (0d3fc57), and the harness links no Pillow (wave5-product.md interface [0]).
    assert data["forbidden_after"] == [], data["forbidden_after"]
    assert all(not p["errors"] for p in data["panels"].values())


@pytest.fixture(scope="module")
def xyz(case_study_env, request):
    run = run_case_study_qgis(case_study_env, request.config,
                              [{"name": "case_study_xyz", **scenario_params(case_study_env)}], "case_study_xyz")
    return {"run": run, "data": run.scenario("case_study_xyz"),
            "array": lambda name: np.load(os.path.join(run.run_dir, "arrays", f"{name}.npy"))}


def test_service_layer_variant_captures_a_loopback_xyz_layer(xyz, case_study_env):
    """The Bing replacement: a loopback XYZ layer rendered by QGIS, captured, tiled and streamed."""

    data = xyz["data"]
    assert data["tile_requests"] > 0 and data["needs_rendered_input"] is True
    req = data["request"]
    assert (req["input_mode"], req["size"], req["bands"], req["dtype"]) == ("rendered", [1024, 1024], [1, 2, 3], "uint8")
    xmin, ymin, xmax, ymax = data["canvas"]["canvas_extent"]
    assert req["geotransform"] == pytest.approx([xmin, (xmax - xmin) / 1024, 0, ymax, 0, -(ymax - ymin) / 1024])
    job = data["job"]
    assert job["kind"] == "result" and job["message"] == "4 of 4 tiles succeeded; 0 failed; 0 skipped"
    assert job["layers"][0]["properties"]["nxmndr_input_mode"] == "rendered"
    capture = xyz["array"]("xyz_capture_band0")
    out = xyz["array"]("xyz_dam")
    for tile_id, rs, cs in fx.tile_windows(1024, 1024, 512):  # exact against the pixels QGIS captured
        ok, _base, _ids = fx.instance_relabeling(out[rs, cs], capture[rs, cs])
        assert ok, tile_id
    # the capture shows the parcels: nearly every pixel carries the parcel ID of its source pixel
    # (researcher dial 0.9: resampling from the XYZ zoom level moves boundaries by about a pixel)
    assert (capture == case_study_env["fields"][..., 0]).mean() > 0.9
