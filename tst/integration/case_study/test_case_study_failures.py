# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Case-study fault, delay, cancellation and crash cases inside QGIS.app (plan chunk 7 acceptance).

One QGIS process, one project, the DelineateAnything-style job (the backend's YOLO double) on the
1024 x 1024 case-study input: (a) the server fails one tile, (b) one tile is held at the server
until the others are done, (c) the job is cancelled while every tile waits at the server, (d) the
plugin-supervised local worker is killed with a tile in flight and restarts automatically, then
(e) a local and (f) a remote job succeed. Delays are barriers the test controls (gate files the
server waits on), not sleeps. Colors are the chunk 6 palette of each tile's board state.
"""

import os

import numpy as np
import pytest

import _case_study_fixtures as fx
from _case_study_env import SCENARIO_MODULE

import _harness_qgis

pytestmark = [pytest.mark.qgis, pytest.mark.worker]

TILES = ["r0_c0", "r0_c1", "r1_c0", "r1_c1"]
GREEN, RED, GRAY, YELLOW = (0, 200, 83, 220), (220, 20, 60, 220), (158, 158, 158, 220), (255, 215, 0, 220)


@pytest.fixture(scope="module")
def failures(failures_env, request):
    config = request.config
    params = {
        "name": "case_study_failures",
        "plugin_dir": failures_env["plugins"],
        "package": _harness_qgis.PLUGIN_PACKAGE,
        "input_npy": failures_env["input_npy"],
        "yolo_checkpoint": failures_env["yolo_checkpoint"],
        "faulty_endpoint": failures_env["faulty"].endpoint,
        "gated_endpoint": failures_env["gated"].endpoint,
        "gate_dir": failures_env["gated"].gate_dir,
        "single_endpoint": failures_env["single"].endpoint,
        "single_gate_dir": failures_env["single"].gate_dir,
        "worker_python": failures_env["worker"].python,
        "launcher_dir": failures_env["launcher"],
        "local_gate_dir": failures_env["local_gate_dir"],
        "worker_stats_dir": failures_env["worker_stats_dir"],
    }
    run = _harness_qgis.run_qgis(
        os.path.join(failures_env["root"], "failures"), [params], qgis_bin=failures_env["qgis_bin"],
        timeout_s=max(config.getoption("--qgis-timeout"), 900), profile=config.getoption("--qgis-profile"),
        profiles_path=config.getoption("--qgis-profiles-path"),
        job_env={"NXMNDR_HOST_DEPS_DIR": failures_env["host_deps"]}, scenario_modules=[SCENARIO_MODULE],
    )
    assert not run.network_violations, run.network_violations
    data = run.scenario("case_study_failures")
    arrays = os.path.join(run.run_dir, "arrays")
    return {"run": run, "data": data, "faulty": failures_env["faulty"].stats(), "gated": failures_env["gated"].stats(),
            "array": lambda name: np.load(os.path.join(arrays, f"{name}.npy"))}


@pytest.fixture(autouse=True)
def _diagnostics(failures, keep_diagnostics_on_failure):
    keep_diagnostics_on_failure(failures["run"].run_dir)


def test_one_tile_error_gives_a_partial_result_with_that_tile_masked(failures):
    job = failures["data"]["tile_error"]
    assert job["kind"] == "result" and job["message"] == "3 of 4 tiles succeeded; 1 failed; 0 skipped"
    assert job["final_states"] == {"r0_c0": "ok", "r0_c1": "error", "r1_c0": "ok", "r1_c1": "ok"}
    assert job["tile_errors"]["r0_c1"][0] == "inference_failed"
    assert job["board_colors"]["r0_c1"] == [list(RED), False] and job["board_colors"]["r0_c0"] == [list(GREEN), False]
    assert job["layers_added"] == 1
    mask = failures["array"]("tile_error_mask")
    assert not mask[:512, 512:].any(), "the failed tile must be invalid, not background"
    assert mask[:512, :512].all() and mask[512:, :].all()
    assert failures["faulty"]["rpc_calls"].get("Predict", 0) == 0


def test_delayed_tile_stays_in_flight_while_the_others_finish(failures):
    snap = failures["data"]["delayed_snapshot"]
    assert snap["reached"] and snap["terminal_before_release"] is False
    assert snap["states"] == {"r0_c0": "ok", "r0_c1": "ok", "r1_c0": "ok", "r1_c1": "in_flight"}
    assert snap["board_colors"]["r1_c1"] == list(YELLOW) and snap["board_colors"]["r0_c0"] == list(GREEN)
    job = failures["data"]["delayed"]
    assert job["kind"] == "result" and set(job["final_states"].values()) == {"ok"}
    assert job["tile_state_sequences"]["r1_c1"] == ["in_flight", "ok"]


def test_cancel_while_waiting_for_the_first_tile(failures):
    snap = failures["data"]["cancel_snapshot"]
    assert snap["reached"] and "ok" not in snap["states"].values()
    job = failures["data"]["cancelled"]
    assert job["kind"] == "cancelled" and job["terminal_kind"] == "cancelled"
    assert set(job["final_states"].values()) == {"cancelled"}
    assert all(c == [list(GRAY), True] for c in job["board_colors"].values())  # gray, dashed
    assert job["layers_added"] == 0 and job["output_dir_files"] == [] and job["late_or_dropped"] == 0
    assert job["close_status"] in ("cancelled", "disconnected"), job["close_status"]
    assert failures["gated"]["rpc_calls"]["CancelSession"] == 1
    assert failures["data"]["cancel_to_terminal_s"] < CANCEL_BOUND_S


# Researcher dial: seconds from JobRunner.cancel() to the terminal event. The host cancels the
# stream and CancelSession over loopback; the observed value on the gated server (free handler
# threads) was well under 1 s. The bound only has to be far below the provider timeout (10 s in
# the next test).
CANCEL_BOUND_S = 5.0


def test_cancel_is_prompt_when_the_server_has_no_free_handler_thread(failures):
    single = failures["data"]["single_thread_cancel"]
    assert single["reached"] and single["kind"] == "cancelled", single
    assert single["cancel_to_terminal_s"] < CANCEL_BOUND_S, single["cancel_to_terminal_s"]


def test_worker_crash_fails_the_job_and_the_worker_restarts(failures):
    data = failures["data"]
    assert data["worker"]["state"] == "ready" and data["crash_snapshot"]["reached"]
    crash = data["crash"]
    assert crash["kind"] == "error" and crash["terminal_error_code"] == "transport_failed", crash["terminal_message"]
    assert "pending" not in crash["final_states"].values() and "in_flight" not in crash["final_states"].values()
    assert crash["layers_added"] == 0 and crash["output_dir_files"] == []
    assert data["restart"] == {"ready": True, "state": "ready", "pid": data["restart"]["pid"], "new_pid": True}


def test_successful_runs_after_the_failures(failures, request):
    data = failures["data"]
    fields = np.load(request.getfixturevalue("failures_env")["input_npy"])[..., 0]
    for key in ("after_restart", "remote_after"):
        job = data[key]
        assert job["kind"] == "result" and job["message"] == "4 of 4 tiles succeeded; 0 failed; 0 skipped", key
        out = failures["array"](key)
        for tile_id, rs, cs in fx.tile_windows(1024, 1024, 512):
            ok, _base, _ids = fx.instance_relabeling(out[rs, cs], fields[rs, cs])
            assert ok, (key, tile_id)
    assert data["worker_stop"] == {"stopped": True, "final_state": "idle"}
    # the restarted worker (the only one that exited normally) wrote its stats
    stats = [s for s in data["worker_stats"].values() if s["pid"] == data["restart"]["pid"]]
    assert len(stats) == 1 and stats[0]["rpc_calls"].get("Predict", 0) == 0
