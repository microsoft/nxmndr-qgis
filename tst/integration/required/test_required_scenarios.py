# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Plan chunk 7 required scenarios beyond the case study, inside QGIS.app (see _required_scenarios.py).

Servers are the matched backend commit in the matched worker environment (loopback, the backend's
doubles); the QGIS host gets the wire client from ``host_deps_dir``. Researcher dials are named
where they are defined, with the value observed on the development Mac.
"""

import json
import os
import zipfile

import pytest

import _harness_qgis
import _harness_servers as servers

pytestmark = [pytest.mark.qgis, pytest.mark.worker]

HERE = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = os.path.join(HERE, "_required_scenarios.py")
CASE_STUDY_DIR = os.path.join(os.path.dirname(HERE), "case_study")
SAM_DOUBLE_REPO = "nxmndr-test/sam3-double"
TILES = ["r0_c0", "r0_c1", "r1_c0", "r1_c1"]
# Researcher dials (bounds, not tuned values):
MEMORY_FRACTION = 0.25  # traced host memory peak must stay below this share of the raster's bytes
MAX_TICK_GAP_S = 0.5  # the main thread's 20 ms timer may not stall longer while a job runs
CANCEL_BOUND_S = 5.0  # cancel() to the terminal event during host processing
COLOR_TOLERANCE = 16  # per-channel distance of an outline pixel from the composited palette color
MAX_ACROSS_PX = 0.5  # outlines sit on the expected pixel row or column


@pytest.fixture(scope="module")
def required_env(tmp_path_factory, qgis_bin, matched_worker, host_deps_dir, identity_models):
    root = str(tmp_path_factory.mktemp("required"))
    env = {"root": root, "qgis_bin": qgis_bin, "worker": matched_worker, "host_deps": host_deps_dir,
           "models": identity_models, "plugins": os.path.join(root, "plugins")}
    _harness_qgis.stage_plugin(env["plugins"])
    env["yolo_checkpoint"] = servers.write_yolo_double_checkpoint(matched_worker, os.path.join(root, "yolo_double.pt"))
    started = []
    try:
        env["plain"] = servers.start_worker_server(matched_worker, os.path.join(root, "plain"), doubles=True)
        started.append(env["plain"])
        env["overlay"] = servers.start_worker_server(matched_worker, os.path.join(root, "overlay"), doubles=True,
                                                     gated=True, faults={"error": ["r0_c1"]})
        started.append(env["overlay"])
        yield env
    finally:
        for server in reversed(started):
            server.stop()


def _params(env, **extra):
    base = {"plugin_dir": env["plugins"], "package": _harness_qgis.PLUGIN_PACKAGE, "case_study_dir": CASE_STUDY_DIR,
            "models": env["models"]}
    base.update(extra)
    return base


def _run(env, config, scenarios, name, **kwargs):
    run = _harness_qgis.run_qgis(
        os.path.join(env["root"], name), scenarios, qgis_bin=env["qgis_bin"],
        timeout_s=max(config.getoption("--qgis-timeout"), 600), profile=config.getoption("--qgis-profile"),
        profiles_path=config.getoption("--qgis-profiles-path"), job_env={"NXMNDR_HOST_DEPS_DIR": env["host_deps"]},
        scenario_modules=[SCENARIOS], **kwargs)
    assert not run.network_violations, run.network_violations
    return run


@pytest.fixture(scope="module")
def pipeline_run(required_env, request):
    env = required_env
    endpoint = env["plain"].endpoint
    run = _run(env, request.config, [
        {"name": "native_vs_rendered", **_params(env, endpoint=endpoint)},
        {"name": "crs_nodata_edges", **_params(env, endpoint=endpoint)},
        {"name": "sam_parity", **_params(env, endpoint=endpoint, sam_repo=SAM_DOUBLE_REPO)},
        {"name": "memory_and_responsiveness", **_params(env, endpoint=endpoint)},
    ], "pipeline")
    return run, env["plain"].stats()


def test_native_samples_versus_rendered_rgb(pipeline_run):
    data = pipeline_run[0].scenario("native_vs_rendered")
    native, rendered = data["native"], data["rendered"]
    # native: the raster's own 16-bit samples, cast exactly to the float32 the model takes
    assert native["kind"] == "result" and native["descriptor"] == {"mode": "native", "dtype": "float32", "bands": [1, 2, 3, 4]}
    assert native["equals_band1"] is True and native["max_value"] > 255  # 16-bit samples, no stretch
    assert rendered["kind"] == "result" and rendered["descriptor"] == {"mode": "rendered", "dtype": "uint8", "bands": [1, 2, 3]}
    assert rendered["equals_capture_red"] is True and rendered["max_value"] <= 255
    assert rendered["fraction_equal_to_native_band1"] < 0.05  # the display path is not the samples


@pytest.mark.parametrize("nodata", ["number", "nan"])
def test_crs_transform_nodata_edge_tiles_and_halo(pipeline_run, nodata):
    rec = pipeline_run[0].scenario("crs_nodata_edges")[nodata]
    assert rec["kind"] == "result" and rec["final_states"] == ["ok"], rec
    assert rec["tiles"] == 70 and rec["edge_tiles"] == 16  # 10 x 7 windows of 16 on 150 x 110
    assert rec["gt_equal"] and rec["crs_equal"] and rec["size"] == [150, 110]
    assert rec["values_equal_where_valid"] is True  # rotated grid, 8-pixel halo: exact placement
    assert rec["mask_equals_input_validity"] is True  # nodata stays invalid, never a value


def test_sam_unary_and_streaming_parity(pipeline_run):
    run, stats = pipeline_run
    data = run.scenario("sam_parity")
    for name, case in data.items():
        assert case["equal_bytes"] and case["equal_shape"] and case["equal_dtype"], (name, case)
        assert case["unary_meta"] == case["stream_meta"], (name, case)
    assert data["unprompted"]["stream_meta"]["sam_prompt"] == "none"
    assert data["text"]["stream_meta"]["sam_prompt"] == "text"
    assert data["box"]["stream_meta"]["sam_prompt"] == "geometry"
    assert data["box_and_text"]["stream_meta"]["sam_prompt"] == "geometry"  # geometry wins over text
    assert data["points"]["nonzero"] > 0 and data["box"]["nonzero"] > 0
    assert stats["rpc_calls"]["Predict"] == len(data)  # the unary side of the parity cases only


def test_incremental_writer_memory_bound_and_responsiveness(pipeline_run):
    data = pipeline_run[0].scenario("memory_and_responsiveness")
    assert data["job"]["kind"] == "result" and data["identity"] is True, data["job"]
    assert data["tiles"] == 1024 and data["counters"]["reads"] == 1024
    assert data["counters"]["max_outstanding"] <= data["window"], data["counters"]
    assert data["traced_peak_bytes"] < MEMORY_FRACTION * data["raster_bytes"], data
    assert data["timer_ticks"] > 10 and data["max_tick_gap_s"] < MAX_TICK_GAP_S, data
    cancel = data["cancel"]
    assert cancel["kind"] == "cancelled" and cancel["output_dir_files"] == []
    assert data["cancel_to_terminal_s"] < CANCEL_BOUND_S
    assert cancel["ok_at_cancel"] >= 20 and cancel["final_state_counts"].get("cancelled", 0) > 0


@pytest.fixture(scope="module")
def overlay_run(required_env, request):
    env = required_env
    run = _run(env, request.config, [{"name": "overlay_grpc", **_params(
        env, endpoint=env["overlay"].endpoint, gate_dir=env["overlay"].gate_dir)}], "overlay")
    return run, run.scenario("overlay_grpc"), env["overlay"].stats()


def _edge_problems(checkpoint, name):
    problems = []
    for tile_id, rec in checkpoint["tiles"].items():
        if rec["painted"] != rec["state"]:
            problems.append(f"{name} {tile_id}: painted {rec['painted']} for state {rec['state']}")
        for edge, probe in rec["edges"].items():
            if probe["distance"] > COLOR_TOLERANCE or probe["nearest_state"] != rec["state"]:
                problems.append(f"{name} {tile_id} {edge}: pixel {probe['rgb']} nearest {probe['nearest_state']}, "
                                f"expected {rec['state']} (distance {probe['distance']})")
            if probe["across_px"] > MAX_ACROSS_PX:
                problems.append(f"{name} {tile_id} {edge}: {probe['across_px']} px off the edge")
    return problems


def test_overlay_over_real_grpc_pending_in_flight_ok_error(overlay_run):
    _run_, data, stats = overlay_run
    assert data["reached_a"] and data["reached_b"] and data["reached_c"], data
    a, b = data["checkpoints"]["a_in_flight"], data["checkpoints"]["b_mixed"]
    assert {t: r["state"] for t, r in a["tiles"].items()} == {"r0_c0": "in_flight", "r0_c1": "pending",
                                                             "r1_c0": "pending", "r1_c1": "pending"}
    # an ok is visible while a tile is still pending (plan item 24), and error is red, not green
    assert {t: r["state"] for t, r in b["tiles"].items()} == {"r0_c0": "ok", "r0_c1": "error",
                                                             "r1_c0": "in_flight", "r1_c1": "pending"}
    assert b["legend"] == {"pending": 1, "in_flight": 1, "ok": 1, "error": 1, "cancelled": 0}
    problems = _edge_problems(a, "a") + _edge_problems(b, "b") + _edge_problems(data["checkpoints"]["c_done"], "c")
    assert problems == [], "\n".join(problems + [a["snapshot"], b["snapshot"]])
    assert data["job1_terminal"] == "result"
    assert stats["rpc_calls"].get("Predict", 0) == 0


def test_overlay_cancelled_run_then_new_run_ignores_a_late_old_event(overlay_run):
    _run_, data, _stats = overlay_run
    d, e = data["checkpoints"]["d_cancelled"], data["checkpoints"]["e_new_run"]
    assert data["reached_d"] and data["job2_terminal"] == "cancelled"
    assert all(r["state"] == "cancelled" for r in d["tiles"].values())
    assert data["reached_e"] and data["job3_terminal"] == "result"
    assert {t: r["state"] for t, r in e["tiles"].items()} == {"r0_c0": "ok", "r0_c1": "error", "r1_c0": "ok",
                                                             "r1_c1": "ok"}  # the server fails r0_c1 every time
    assert data["board2_after_late_event"] == {t: "cancelled" for t in TILES}  # the old board is untouched
    problems = _edge_problems(d, "d") + _edge_problems(e, "e")
    assert problems == [], "\n".join(problems + [d["snapshot"], e["snapshot"]])
    assert [kind for _job, kind in data["finished"]] == ["result", "cancelled", "result"]


def test_browse_select_and_restore_models(required_env, request):
    env = required_env
    run = _run(env, request.config, [{"name": "model_browser", **_params(
        env, onnx_model=env["models"]["float32"], yolo_checkpoint=env["yolo_checkpoint"])}], "browser")
    data = run.scenario("model_browser")
    assert data["tabs"] == ["Saved", "Hugging Face", "Local"]  # docs/rebuild/UI_SURFACE.md, Model Browser
    # no local worker is ready here: the list frozen from the locked worker (src/model_catalog.json)
    with open(os.path.join(_harness_qgis.REPO_ROOT, "src", "model_catalog.json"), encoding="utf-8") as fh:
        catalog = [entry["name"].replace(":", " / ", 1) for entry in json.load(fh)["classes"]]
    assert data["local_classes"] == ["Select model class...", "Ultralytics YOLO"] + catalog
    assert data["first_emissions"] == 2  # exactly one payload per selection
    onnx_sel, yolo_sel = data["selections"]
    assert (onnx_sel["source_kind"], onnx_sel["format"], onnx_sel["locator"]) == ("local", "onnx", env["models"]["float32"])
    assert (yolo_sel["format"], yolo_sel["model_class"]) == ("pytorch", "ultralytics_yolo")
    assert "local" in data["saved_providers"] and data["saved_cards"] >= 2 and data["restore_card_found"]
    # the Saved tab restores the selection with the provider it was saved under
    assert data["restore_emissions"] == 1 and data["restored"] == dict(onnx_sel, preferred_provider_id="local")
    assert data["registry_has_secret_like_key"] is False


def test_saved_tab_lists_restores_and_removes_remote_registry_entries(required_env, request, tmp_path):
    # Decision 49 (decision 45 applied to ui-diff-audit row "Remote provider in the Saved combo"): a
    # loopback server of the matched backend, reached through the plugin's real wire client.
    env = required_env
    server = servers.start_worker_server(env["worker"], str(tmp_path / "registry-server"))
    try:
        run = _run(env, request.config, [{"name": "remote_registry", **_params(env, endpoint=server.endpoint)}],
                   "remote_registry")
    finally:
        server.stop()
    data = run.scenario("remote_registry")
    f32, u8 = env["models"]["float32"], env["models"]["uint8"]
    assert data["server_before"] == sorted([f32, u8])  # LoadModel recorded both
    assert "remote-0" in data["providers"]
    assert data["listed"] == sorted([f32, u8])  # ListModelRegistry, shown as Saved cards
    restored = data["restored"]
    assert (restored["source_kind"], restored["format"], restored["locator"]) == ("local", "onnx", f32)
    assert restored["preferred_provider_id"] == data["restored_preferred_provider"] == "remote-0"
    assert data["default_provider"] == "remote-0"  # the inference view starts on that provider
    assert data["listed_after_remove"] == [f32] and data["server_after"] == [f32]  # EvictModelRegistryEntry


def test_packaged_plugin_installs_and_loads_through_the_qgis_plugin_path(required_env, request, tmp_path):
    env = required_env
    package = _harness_qgis.PLUGIN_PACKAGE
    zip_path = _harness_qgis.build_plugin_zip(str(tmp_path / f"{package}.zip"))
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    assert {f"{package}/__init__.py", f"{package}/metadata.txt", f"{package}/ui.py"} <= names
    assert not any("__pycache__" in n for n in names)
    installed = {}

    def install(profile_dir):
        installed["dir"] = _harness_qgis.install_plugin_zip(profile_dir, zip_path, package)

    run = _run(env, request.config, [{"name": "plugin_package", "package": package}], "plugin_package",
               before_launch=install)
    data = run.scenario("plugin_package")
    # sync start: QGIS has not filled qgis.utils.plugin_paths yet and the scenario sets the profile's
    # directory; deferred start (QGIS 4): QGIS filled it at startup, the profile's directory first, then
    # its own python/plugins (HARNESS.md section 1, start modes)
    if run.result["driver_mode"]["deferred"]:
        assert data["plugin_paths_at_startup"] == data["plugin_paths"], data
        assert data["plugin_paths"][0] == data["home_plugins_path"] and len(data["plugin_paths"]) == 2, data
    else:
        assert data["plugin_paths_at_startup"] == [] and data["plugin_paths"] == [data["home_plugins_path"]], data
    assert os.path.realpath(data["home_plugins_path"]) == os.path.realpath(os.path.dirname(installed["dir"]))
    assert data["available"] is True, data
    assert data["metadata"]["name"] == "Anaximander" and data["metadata"]["version"] == "1.0"
    assert (data["metadata"]["qgisMinimumVersion"], data["metadata"]["qgisMaximumVersion"]) == ("3.40", "4.99")
    assert data["loaded"] and data["started"] and data["plugin_class"] == "NxmndrPlugin", data
    assert os.path.realpath(data["module_file"]).startswith(os.path.realpath(installed["dir"]) + os.sep)
    assert {"Browse models", "Quick Labels", "Settings..."} <= set(data["actions_after_start"])
    assert data["forbidden_after_start"] == []
    assert data["unloaded"] is True and data["still_registered"] is False
    assert data["forbidden_after_unload"] == []
