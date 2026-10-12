# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Headless QGIS lane checks: boot, isolation, offscreen canvas mechanics, network guard.

Each test starts one QGIS application process through ``run_qgis_offscreen.sh``.
"""

import os
import subprocess
import sys

import pytest

import _harness_hygiene as hygiene
import _harness_qgis

pytestmark = pytest.mark.qgis


def _real(path):
    return os.path.realpath(path) if path else path


def test_qgis_boots_offscreen_isolated(qgis_run, record_testsuite_property, run_manifest):
    run = qgis_run([{"name": "environment"}], name="environment")
    env = run.scenario("environment")
    # Lane facts the plan lists as unverified per lane; recorded as JUnit test-suite properties and
    # in the run manifest (with the backend commit and worker versions from the session).
    for key in ("qgis_version", "qt_version", "pyqt_version", "python_version", "gdal_runtime", "machine"):
        record_testsuite_property(key, env[key])
        run_manifest["lane"][key] = env[key]
    run_manifest["lane"]["numpy"] = env["distributions"]["numpy"]
    run_manifest["lane"]["rasterio_in_bundle"] = env["distributions"]["rasterio"]
    record_testsuite_property("numpy", env["distributions"]["numpy"])
    record_testsuite_property("rasterio", env["distributions"]["rasterio"])
    record_testsuite_property("pip_importable", env["pip_importable"])
    record_testsuite_property("externally_managed_marker", env["externally_managed_marker"])

    assert env["qgis_version"], run.describe()
    assert _real(env["settings_file"]).startswith(_real(env["settings_dir_expected"]) + os.sep), env["settings_file"]
    assert _real(env["tempdir"]) == _real(env["tmp_dir_expected"]), env["tempdir"]
    assert env["project_file"] == "" and env["project_layer_count"] == 0
    assert env["scrubbed_names_present"] == 0
    assert env["dont_write_bytecode"] is True
    # The redirected settings keep the keychain lines (plan revision 7), whatever the profile.
    assert env["password_helper_enabled"] is False
    assert run.returncode == 0, run.describe()


@pytest.mark.parametrize("mode", ["sync", "deferred"])
def test_driver_start_modes_run_scenarios_and_record_the_mode(qgis_run, mode):
    """Both driver start modes run scenarios in real QGIS (rebuild-wave5-code-review.md W6).

    deferred: the scenarios run from QGIS's event loop after its startup (QGIS 4 crashes when a
    layer is added earlier), with --noplugins, and the start is recorded in result.json.
    """

    run = qgis_run([{"name": "environment"}], name=f"driver_{mode}", driver_mode=mode)
    env = run.scenario("environment")
    rec = run.result["driver_mode"]
    assert (rec["requested"], rec["mode"], rec["deferred"]) == (mode, mode, mode == "deferred"), rec
    assert run.returncode == 0 and env["project_layer_count"] == 0, run.describe()
    assert ("--noplugins" in rec["qgis_args"]) is (mode == "deferred"), rec
    if mode == "deferred":
        assert rec["started_by"] in ("initializationCompleted", "event_loop"), rec
        start = rec["at_start"]
        assert start["iface_set"] and start["main_window_visible"] and start["loop_level"] >= 1, rec
        assert start["active_modal"] is None, rec
    else:
        assert "started_by" not in rec, rec


def test_auto_driver_mode_defers_on_qgis_4_only(qgis_run, qgis_bin):
    run = qgis_run([{"name": "environment"}], name="driver_auto", driver_mode="auto")
    env = run.scenario("environment")
    rec = run.result["driver_mode"]
    assert rec["deferred"] is (env["qgis_version_int"] >= 40000), rec
    # the pytest side resolved the same mode from the executable, so --noplugins goes with deferred
    assert _harness_qgis.resolve_driver_mode("auto", qgis_bin) == rec["mode"], rec
    assert ("--noplugins" in rec["qgis_args"]) is rec["deferred"], rec


def test_offscreen_canvas_mechanics(qgis_run, record_testsuite_property):
    size = 256
    run = qgis_run([{"name": "canvas", "size": size}], name="canvas")
    canvas = run.scenario("canvas")
    assert canvas["device_pixel_ratio"] == 1.0, "offscreen Qt scaling is on (QT_ENABLE_HIGHDPI_SCALING=0 missing?)"
    assert canvas["output_size"] == [size, size]
    assert canvas["grab_size"] == [size, size], "grab() includes a frame or is scaled; capture extents would be wrong (plan item 20)"
    assert canvas["canvas_extent"] == pytest.approx(canvas["layer_extent"], abs=1e-6)
    assert canvas["render_job_errors"] == []
    for path in ("render_job", "grab"):
        cmp = canvas[path]
        assert cmp["shape"][:2] == [size, size], cmp
        # The display path is not pixel-exact (see pyqgis_driver.scenario_canvas); it must
        # stay within one pixel of the stored grid. Exact figures go to the JUnit suite properties.
        assert cmp["pixels_not_within_one_pixel"] == 0, cmp
        record_testsuite_property(f"canvas_{path}_exact_mismatched_pixels", cmp["exact_mismatched_pixels"])
        record_testsuite_property(f"canvas_{path}_source_rows_missing", cmp["source_rows_missing"])
        record_testsuite_property(f"canvas_{path}_source_cols_missing", cmp["source_cols_missing"])


def test_network_guard_inside_qgis(qgis_run):
    run = qgis_run([{"name": "network_probe"}], name="network", allow_network_attempts=True)
    probe = run.scenario("network_probe")
    assert probe["python_loopback_connect"] == "ok"
    assert probe["python_external_connect"] == "blocked"
    assert probe["python_external_resolve"] == "blocked"
    assert probe["qt_loopback_error"] == 0 and probe["qt_loopback_body"] == "harness-ok"
    assert probe["qt_external_error"] != 0
    assert probe["qt_external_final_url"].startswith("http://127.0.0.1:9/")
    # Exactly the three deliberate attempts: QGIS itself tried nothing else.
    assert sorted((v["kind"], v["host"]) for v in run.network_violations) == sorted(
        [("connect", "192.0.2.1"), ("resolve", "example.invalid"), ("qt", "192.0.2.1")]
    ), run.network_violations


@pytest.mark.skipif(sys.platform != "darwin", reason="profile preflight is macOS-only")
def test_runner_refuses_a_missing_profile_on_macos(tmp_path, qgis_bin):
    run_dir = tmp_path / "preflight"
    run_dir.mkdir()
    job = run_dir / "job.json"
    job.write_text("{}")
    proc = subprocess.run(
        ["bash", _harness_qgis.RUNNER, str(job)],
        env=hygiene.subprocess_env({"QGIS_BIN": qgis_bin, "QGIS_PROFILE": "harness-profile-that-does-not-exist"}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 2, proc.stderr
    assert "master password setup" in proc.stderr
    assert not (run_dir / "qgis_stdout.log").exists(), "QGIS must not start"


SCENARIO_MODULE = '''
def scenario_echo(h, params):
    from qgis.core import Qgis

    with open(h.artifact("echo.txt"), "w") as fh:
        fh.write(str(params["value"]))
    h.log("echo scenario ran")
    return {"value": params["value"], "qgis": Qgis.QGIS_VERSION, "artifacts_dir": h.artifacts_dir}


def triple(value):
    return {"tripled": 3 * value}


SCENARIOS = {"echo": scenario_echo}
'''


def test_scenario_modules_extend_the_driver(qgis_run, tmp_path):
    """The extension hook (wave2-chunk-6 [1], wave2-chunk-5 [7], wave2-chunk-3 [7])."""

    module = tmp_path / "_extra_scenarios.py"
    module.write_text(SCENARIO_MODULE)
    artifacts = tmp_path / "ci-artifacts"
    run = qgis_run(
        [{"name": "echo", "value": 7},
         {"name": "echo", "key": "echo_again", "value": 8},
         {"name": "call", "module_path": str(module), "function": "triple", "kwargs": {"value": 5}}],
        name="hook",
        scenario_modules=[str(module)],
        artifacts_dir=str(artifacts),
    )
    assert run.scenario("echo")["value"] == 7 and run.scenario("echo_again")["value"] == 8
    assert run.scenario("echo")["artifacts_dir"] == str(artifacts)
    assert (artifacts / "echo.txt").read_text() == "8"
    assert run.scenario("call") == {"tripled": 15}
    assert run.result["scenario_modules"] == [{"path": str(module), "scenarios": ["echo"]}]
    assert run.returncode == 0, run.describe()


def test_scenario_module_cannot_replace_a_driver_scenario(qgis_run, tmp_path):
    module = tmp_path / "_clash.py"
    module.write_text("SCENARIOS = {'environment': lambda h, params: {}}\n")
    run = qgis_run([{"name": "environment"}], name="clash", scenario_modules=[str(module)])
    assert "redefines scenarios ['environment']" in run.result["setup_error"]["message"], run.describe()
    assert run.returncode == 1
