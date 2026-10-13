# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tiled inference inside the real QGIS application against real nxmndr gRPC servers (chunk 3).

One QGIS process per case, driven by chunk 7's ``import_firewall`` scenario: its
``tiled_run`` phase calls ``_pipeline_probe.run()`` (staged as the package
``nxmndr_pipeline_probe``), and the scenario then records the forbidden modules
loaded after a complete tiled run (plan chunk 7: ``rasterio`` and the ML runtime
must be absent).

Servers run the matched backend commit (``--backend-root``'s HEAD) in the matched
worker environment (chunk 7 final; the dev venv is never the worker):

- remote: ``_harness_worker_server.py`` (the backend's ``create_server`` on 127.0.0.1:0,
  ``NXMNDR_CACHE_DIR`` and HOME in the test directory);
- local: started inside QGIS by chunk 2's supervisor (QProcess) with the matched worker
  Python and its installed worker package (``NXMNDR_CACHE_DIR`` in the test directory).

The model is a two-node ONNX graph that returns the chip's first band (built here
with ``onnx`` in ``--export-python``), so every output pixel names the input pixel it
came from. The instance family uses the DelineateAnything stand-in, the backend's YOLO
double (the remote server runs with the backend's model doubles). The QGIS host gets grpcio/protobuf from a copy of the host-deps directory plus
the ``nxmndr-wire`` wheel built from the matched backend (``host_deps_dir``).
Offline throughout: loopback only, no downloads.
"""

import json
import os
import shutil
import subprocess

import pytest

import _harness_hygiene as hygiene
import _harness_qgis
import _harness_servers as servers
from _harness_models import MODEL_SCRIPT
from _harness_plugin import missing_prerequisite

pytestmark = [pytest.mark.qgis, pytest.mark.worker]

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.join(HERE, "_pipeline_probe.py")
PACKAGE = "nxmndr_pipeline_probe"


def _run(argv, **kwargs):
    return subprocess.run(argv, capture_output=True, text=True, timeout=600, env=hygiene.subprocess_env(), **kwargs)


@pytest.fixture(scope="module")
def pipeline_env(request, tmp_path_factory, qgis_bin, matched_worker, host_deps_dir):
    config = request.config
    python = config.getoption("--export-python")  # builds the ONNX identity models only
    root = tmp_path_factory.mktemp("pipeline_env")
    env = {"root": str(root), "host_deps": host_deps_dir}

    # identity models
    f32, u8 = str(root / "first_band_f32.onnx"), str(root / "first_band_u8.onnx")
    built = _run([python, "-B", "-c", MODEL_SCRIPT, f32, u8])
    if built.returncode != 0 and "No module named 'onnx'" in built.stderr:
        missing_prerequisite(config, f"export Python {python} lacks onnx")
    assert built.returncode == 0, built.stderr[-2000:]
    env["models"] = {"float32": f32, "uint8": u8}
    # DelineateAnything stand-in: the backend's YOLO double (one instance per non-zero value of band 1)
    env["models"]["yolo"] = servers.write_yolo_double_checkpoint(matched_worker, str(root / "delineate_anything_double.pt"))

    # the supervised local worker: the matched worker Python and its installed worker package
    env["worker_python"] = matched_worker.python
    env["worker_source_dir"] = ""

    # remote server: the matched backend commit in the matched worker environment
    server = servers.start_worker_server(matched_worker, str(root / "remote"), doubles=True)
    try:
        env["remote_endpoint"] = server.endpoint
        env["remote_server"] = server
        yield env
    finally:
        server.stop()


def _stage(plugins_dir):
    target = os.path.join(plugins_dir, PACKAGE)
    shutil.copytree(_harness_qgis.SRC, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(PROBE, os.path.join(target, "__init__.py"))
    return target


def _probe(qgis_run, tmp_path, env, cases, name):
    plugins = str(tmp_path / f"{name}_plugins")
    _stage(plugins)
    work = tmp_path / f"{name}_work"
    work.mkdir()
    (work / "worker-home").mkdir()
    job = {
        "cases": cases,
        "result": str(work / "probe_result.json"),
        "work_dir": str(work),
        "remote_endpoint": env["remote_endpoint"],
        "models": env["models"],
        "worker_python": env["worker_python"],
        "worker_source_dir": env["worker_source_dir"],
        "worker_home": str(work / "worker-home"),
        "worker_cache_dir": str(work / "worker-nxmndr-cache"),
    }
    job_path = work / "probe_job.json"
    job_path.write_text(json.dumps(job))
    run = qgis_run(
        [{"name": "import_firewall", "package": PACKAGE, "plugin_dir": plugins, "phases": ["import", "tiled_run"],
          "tiled_entry": "run"}],
        name=name,
        job_env={"NXMNDR_HOST_DEPS_DIR": env["host_deps"], "NXMNDR_PIPELINE_PROBE_JOB": str(job_path)},
    )
    fw = run.scenario("import_firewall")
    assert os.path.exists(job["result"]), run.describe()
    result = json.loads(open(job["result"]).read())
    for case in cases:
        entry = result["cases"].get(case) or {}
        assert entry.get("ok"), f"{case}: {entry.get('error')}\n{entry.get('traceback')}\n{run.describe()}"
    return run, fw, result


def test_tiled_runs_inside_qgis_local_and_remote(qgis_run, tmp_path, pipeline_env):
    run, fw, result = _probe(qgis_run, tmp_path, pipeline_env, ["streaming"], "streaming")
    envr = result["environment"]
    data = result["cases"]["streaming"]["data"]

    # host stack unchanged (the NumPy this lane's QGIS build ships, not from the host-deps directory);
    # gRPC from the host-deps directory (appended, never the bundle)
    assert _harness_qgis.host_numpy_problems(envr["qgis_version"], envr["numpy_version"]) == []
    assert not os.path.realpath(envr["numpy_file"]).startswith(os.path.realpath(pipeline_env["host_deps"]) + os.sep)
    assert envr["grpc_version"] == "1.78.0" and envr["grpc_file"].startswith(pipeline_env["host_deps"])
    assert envr["nxmndr_file"].startswith(pipeline_env["host_deps"])

    remote = data["remote"]
    assert remote["finished"] and remote["kind"] == "result", remote
    assert remote["check"] == {"identity": True, "mask_all_valid": True, "gt_equal": True, "size": [90, 70]}
    assert remote["all_on_main_thread"] and remote["late_events"] == 0
    # plan item 24: an ok reached the main thread while other tiles were pending and the task still ran
    assert remote["pending_when_first_ok_delivered"] > 0
    assert remote["first_ok_delivered_before_task_finished"]
    assert set(remote["final_states"].values()) == {"ok"} and len(remote["final_states"]) == remote["tiles"] == 30
    assert remote["limits"]["max_inflight"] == 1 and remote["close_status"] == "closed"
    assert data["layers_added_by_remote"] == 1 and remote["layers"][0]["valid"] and remote["attach_error"] is None
    assert remote["layers"][0]["props"]["nxmndr_job_id"] == "remote0001"
    # decision 51: the layer was in the project while the task still ran (the probe holds the job thread
    # after its first output_progress until the main thread has looked), on the final path, and a fresh
    # GDAL handle read the first tile and its mask; the finished job kept that layer (no second one)
    progressive = remote["progressive"]
    assert progressive["held"] and progressive["released_in_time"], progressive
    assert progressive["task_running"] and progressive["layer_valid"] and progressive["layer_source_is_output"]
    assert progressive["role"] == "prediction"
    assert progressive["message"] == {"kind": "labels", "tiles_written": 1, "label_values": progressive["first_tile_values"]}
    assert progressive["partial"] == "1" and progressive["first_tile_equal"] and progressive["first_tile_valid"]
    assert progressive["valid_fraction"] < 1.0
    assert progressive["same_layer_at_end"] and progressive["output_progress_events"] == 30

    local = data.get("local")
    assert data["local_worker_state"] == "ready", (data.get("local_worker_error"), run.describe())
    assert data["local_worker_numpy"].startswith("2.")
    assert data["local_worker_caps"].get("stream_context_version") == "1"
    assert local["kind"] == "result" and local["check"]["identity"] and local["check"]["gt_equal"]
    assert data["local_equals_remote"] is True
    assert data["local_worker_stopped"] is True

    cancel = data["cancel"]
    assert cancel["kind"] == "cancelled" and cancel["terminal_kind"] == "cancelled"
    assert cancel["outputs"] == [] and cancel["output_dir_files"] == []
    assert data["layers_added_by_cancel"] == 0 and cancel["late_events"] == 0
    states = list(cancel["final_states"].values())
    assert "cancelled" in states and "pending" not in states and "in_flight" not in states
    assert cancel["close_status"] in ("cancelled", "disconnected")

    no_worker = data["no_worker"]
    assert no_worker["kind"] == "error" and "not configured" in no_worker["message"]

    # after the complete tiled runs: no ML runtime, no rasterio/PIL/cv2 in the QGIS process
    assert fw["phases"]["tiled_run"]["ran"], fw["phases"]["tiled_run"].get("error")
    assert fw["phases"]["tiled_run"]["forbidden"] == []
    assert result["after"]["forbidden_after_tiled_run"] == [] and result["after"]["rasterio_loaded"] is False
    assert fw["phases"]["import"]["forbidden"] == []
    assert fw["phases"]["tiled_run"]["sys_path_prepended"] == []


def test_rendered_capture_is_georeferenced_from_the_map_output(qgis_run, tmp_path, pipeline_env):
    run, fw, result = _probe(qgis_run, tmp_path, pipeline_env, ["capture"], "capture")
    data = result["cases"]["capture"]["data"]
    # plan item 20: the widget grab includes the frame; the capture is the map output size
    assert data["grab_size"] != data["output_size"], "the regression setup needs a framed canvas"
    assert data["viewport"]["size"] == data["output_size"]
    assert data["capture_canvas_image"] == {"ok": True, "method": "render_job", "size": data["output_size"]}
    assert data["viewport"]["pixel_size"] == pytest.approx(data["expected_pixel_size"], rel=1e-9)
    assert data["viewport"]["pixel_size"] != pytest.approx(data["grab_pixel_size"], rel=1e-6)
    # the display path is not pixel exact (chunk 7: within one pixel)
    for grid in ("viewport", "center"):
        assert data[grid]["pixels_compared"] > 1000
        assert data[grid]["max_col_error_px"] <= 1 and data[grid]["max_row_error_px"] <= 1, data[grid]
    assert data["center"]["size"] == [256, 256]
    job = data["rendered_job"]
    assert job["kind"] == "result", job
    assert job["prediction_equals_red_channel"] and job["gt_equals_capture"]
    assert fw["phases"]["tiled_run"]["forbidden"] == []


def test_band_choices_reach_the_model_inside_qgis(qgis_run, tmp_path, pipeline_env):
    # Run Inference in the real view: with every band at its default the job reads the layer's own
    # bands; red set to band 3 with green and blue at their defaults reads bands 3, 2, 3 (the first-band
    # model then returns band 3); an explicit swap of all three reads them in that order.
    run, fw, result = _probe(qgis_run, tmp_path, pipeline_env, ["bands"], "bands")
    data = result["cases"]["bands"]["data"]
    for name, bands, first in (("defaults", [1, 2, 3], 1), ("red_only", [3, 2, 3], 3), ("swap", [2, 3, 1], 2)):
        facts = data[name]
        assert facts["finished"] and facts["kind"] == "result", facts
        assert (facts["bands"], facts["equals_band"], facts["mask_all_valid"]) == (bands, [first], True), facts
    # A SAM-style model on a 16-bit raster runs on the map as drawn: the selectors (holding bands 3, 2, 1)
    # are disabled with the reason, the job reads the capture's bands with no band mapping, and the model
    # returns the capture's red channel; once SAM-style is off the selectors are enabled again.
    rendered = data["rendered"]
    assert (rendered["enabled"], rendered["choice"]) == ([False] * 3, [3, 2, 1]), rendered
    assert "symbology" in rendered["note"], rendered
    assert rendered["finished"] and rendered["kind"] == "result", rendered
    assert (rendered["mode"], rendered["bands"], rendered["stored_mapping"]) == ("rendered", [1, 2, 3], None), rendered
    assert rendered["valid_pixels"] > 0 and rendered["equals_capture_red"], rendered
    assert rendered["enabled_native"] == [True] * 3
    assert fw["phases"]["tiled_run"]["forbidden"] == []


def test_result_families_builder_and_controller_inside_qgis(qgis_run, tmp_path, pipeline_env):
    run, fw, result = _probe(qgis_run, tmp_path, pipeline_env, ["families", "builder", "controller"], "more")
    fam = result["cases"]["families"]["data"]

    seg = fam["segmentation"]
    assert seg["kind"] == "result", seg
    assert [o["role"] for o in seg["outputs"]] == ["prediction", "confidence"]
    assert seg["labels_equal"] and seg["pred_dtype"] == "uint16"
    assert seg["layers_added"] == 2 and seg["renderers"][0] == "paletted"
    assert 0.0 <= seg["confidence_range"][0] <= seg["confidence_range"][1] <= 1.0

    det = fam["detection"]
    assert det["kind"] == "result" and [o["role"] for o in det["outputs"]] == ["vector"], det
    assert det["layer_types"] == ["QgsVectorLayer"] and det["feature_counts"] == [12]  # 4 tiles x labels 1..3
    assert [lyr["name"] for lyr in det["layers"]] == ["probe detect detections"]  # the role word (decision 49)

    # Decision 49 (audit rows "Instance output styling", "Multi-mask segmentation shown as one paletted
    # layer"): the instance map gets a paletted renderer, 0 transparent, one hue per ID seeded by the job.
    inst = fam["instances"]
    assert inst["kind"] == "result" and [o["role"] for o in inst["outputs"]] == ["instances"], inst
    assert inst["instance_ids"] == list(range(1, 13))  # 4 tiles x the 3 non-zero blocks of each
    assert inst["layers_added"] == 1 and inst["renderers"] == ["paletted"]
    assert inst["classes"][0] == [0, [0, 0, 0, 0]]  # background transparent
    assert [value for value, _ in inst["classes"]] == list(range(0, 13))
    assert inst["classes"][1:] == inst["expected_classes"] and all(c[1][3] == 255 for c in inst["classes"][1:])

    emb = fam["embedding"]
    assert emb["kind"] == "result" and [o["role"] for o in emb["outputs"]] == ["embedding"], emb
    assert emb["layers_added"] == 0
    assert emb["embedding_files"] == ["manifest.json", "r0_c0.npy", "r0_c1.npy", "r1_c0.npy", "r1_c1.npy"]

    b = result["cases"]["builder"]["data"]
    full, view, center = b["layer_full"], b["viewport_full"], b["center_1024"]
    assert (full["mode"], full["size"], full["bands"], full["dtype"]) == ("native", [300, 200], [1, 2, 3, 4], "uint16")
    assert full["tiling"] == {"chip_width": 64, "chip_height": 64, "window_width": 32, "window_height": 32,
                              "stride_x": 32, "stride_y": 32}
    assert full["provider"]["compute_kind"] == "remote" and full["provider"]["endpoint"] == "127.0.0.1:65000"
    assert full["model"]["format"] == "onnx" and full["model"]["task"] == "segmentation"
    assert full["options"] == {"task_type": "segmentation"} and full["prompts"] is None
    assert view["mode"] == "native" and view["size"][0] < 300 and view["corners_inside"] is True
    assert center["size"] == [300, 200]  # a 1024 px window clipped to the raster
    assert all(b[m]["preview_matches"] and b[m]["output_dir_exists"] for m in ("layer_full", "viewport_full", "center_1024"))
    assert b["local_yolo"]["provider"]["compute_kind"] == "local"
    assert b["local_yolo"]["tiling"]["window_width"] == 64 and b["local_yolo"]["model"]["format"] == "pytorch"
    assert b["sam_native_needs_render"] is False and b["sam_ms16_needs_render"] is True
    assert b["sam_native"]["mode"] == "native" and b["sam_native"]["dtype"] == "uint8"
    assert b["sam_native"]["text"] == "field" and b["sam_native"]["labels"] == [1, 0]
    assert b["sam_native"]["point_error"] < 1e-6
    rendered = b["sam_rendered"]
    assert (rendered["mode"], rendered["bands"], rendered["dtype"]) == ("rendered", [1, 2, 3], "uint8")
    assert rendered["size"] == rendered["output_size"]
    assert rendered["click_pixel"] == pytest.approx(rendered["canvas_center_pixel"], abs=1e-6)

    # InferenceController.start_job(manifest, runner) with the real JobRunner (runner.start(emit))
    ctl = result["cases"]["controller"]["data"]
    assert ctl["done"] and ctl["error"] is None, ctl
    assert ctl["board_job_id"] == ctl["manifest_job_id"] == "ctl0000001"
    assert ctl["job_finished"] == [["ctl0000001", "result", ctl["job_finished"][0][2]]]
    assert ctl["runner_outcome"] == "result" and ctl["terminal"] == "result"
    assert ctl["tile_ids"] == ["r0_c0", "r0_c1", "r0_c2", "r1_c0", "r1_c1", "r1_c2"]
    for tile_id in ctl["tile_ids"]:
        assert [s for _, t, s in ctl["tile_states"] if t == tile_id] == ["in_flight", "ok"], tile_id
    assert {j for j, _, _ in ctl["tile_states"]} == {"ctl0000001"}
    assert set(ctl["final_states"].values()) == {"ok"}
    # seq-ordered delivery on the main thread: nothing dropped by the guard, seqs strictly increasing
    assert ctl["dropped"] == 0 and ctl["all_on_main_thread"]
    assert ctl["transition_seqs"] == sorted(set(ctl["transition_seqs"]))
    assert ctl["layers"] == 1 and ctl["layers_added"] == 1 and ctl["layer_job_ids"] == ["ctl0000001"]
    assert ctl["progress_last"] == 100
    assert fw["phases"]["tiled_run"]["forbidden"] == []
