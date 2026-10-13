# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Isolated QGIS profiles: fresh per run, never touching the login keychain (plan revision 7).

For a profile whose ``qgis-auth.db`` has no master-password hash, QGIS 3.44 writes a random
master password into the login keychain at startup and, under the offscreen platform, then
waits forever for qtkeychain (qgisapp.cpp:16794-16806, qgsauthmanager.cpp:3391-3471). The
harness writes ``generate-random-password-for-keychain=false`` and ``use_password_helper=false``
into every fresh profile before its first launch. Evidence that the keychain is not used:

- the run completes (the offscreen hang is the symptom of the keychain path);
- the profile's settings never record ``using-generated-random-password=true``;
- ``qgis-auth.db`` holds a master-password hash only when a scenario set the known test
  password, and that call returns with the password helper disabled.

The keychain itself is never read by these tests.
"""

import os
import subprocess
import sys

import pytest

import _harness_hygiene as hygiene
import _harness_qgis

pytestmark = pytest.mark.qgis


@pytest.fixture
def isolated_only(request):
    if request.config.getoption("--qgis-profile") != _harness_qgis.ISOLATED:
        pytest.skip("runs with the default isolated profiles only")


def _lines_intact(state):
    folder = "qgis.org" if sys.platform == "darwin" else "QGIS"
    return state["ini_keychain_lines"].get(folder) == {
        "[authentication] generate-random-password-for-keychain=false": True,
        "[auth] use_password_helper=false": True,
    }


def test_fresh_profile_per_run_without_the_keychain(qgis_run, isolated_only):
    first = qgis_run([{"name": "environment"}], name="profile_a")
    second = qgis_run([{"name": "environment"}], name="profile_b")
    for run in (first, second):
        env = run.scenario("environment")
        assert run.returncode == 0, run.describe()
        assert os.path.realpath(env["profile_dir"]).startswith(os.path.realpath(run.run_dir) + os.sep), env["profile_dir"]
        state = _harness_qgis.profile_auth_state(run.profile_dir)
        assert _lines_intact(state), state
        assert not any(state["ini_generated_random_password"].values()), state
        assert all(state["ini_offline_lines"].values()) and not any(state["news_feed_fetched"].values()), state
        # No scenario set a master password, so no hash may exist (QGIS created the database itself).
        assert state["auth_pass_rows"] in (None, 0), state
    assert first.profile_dir != second.profile_dir


def test_known_master_password_only_when_a_scenario_sets_it(qgis_run, isolated_only):
    run = qgis_run([{"name": "auth_master_password"}], name="profile_auth")
    auth = run.scenario("auth_master_password")
    assert run.returncode == 0, run.describe()
    assert auth["password_helper_enabled"] is False
    assert auth["before"] == {"hash_in_db": False, "is_set": False}, auth
    assert auth["set_ok"] is True and auth["after"] == {"hash_in_db": True, "is_set": True}, auth
    state = _harness_qgis.profile_auth_state(run.profile_dir)
    assert state["auth_pass_rows"] == 1, state
    assert _lines_intact(state) and not any(state["ini_generated_random_password"].values()), state


@pytest.mark.skipif(sys.platform != "darwin", reason="the keychain guard is macOS-only")
def test_runner_refuses_a_fresh_profile_without_the_keychain_lines(tmp_path, qgis_bin):
    profiles = tmp_path / "profiles"
    (profiles / "profiles" / "bare" / "qgis.org").mkdir(parents=True)
    run_dir = tmp_path / "guard"
    run_dir.mkdir()
    job = run_dir / "job.json"
    job.write_text("{}")
    proc = subprocess.run(
        ["bash", _harness_qgis.RUNNER, str(job)],
        env=hygiene.subprocess_env({"QGIS_BIN": qgis_bin, "QGIS_PROFILE": "bare", "QGIS_PROFILES_PATH": str(profiles)}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 2, proc.stderr
    assert "keychain" in proc.stderr and "Refusing to start" in proc.stderr, proc.stderr
    assert not (run_dir / "qgis_stdout.log").exists(), "QGIS must not start"
    assert not (profiles / "profiles" / "bare" / "qgis-auth.db").exists()


def test_isolated_profile_creation_refuses_an_existing_profile(tmp_path):
    root = str(tmp_path / "profiles")
    profile = _harness_qgis.write_isolated_profile(root)
    with open(os.path.join(profile, "qgis.org", "QGIS3.ini")) as fh:
        assert fh.read().splitlines() == list(hygiene.PROFILE_LINES)
    with pytest.raises(FileExistsError):
        _harness_qgis.write_isolated_profile(root)


# Researcher dial: how long the event loop runs before the check. A fresh profile without the
# offline lines stored feed.qgis.org entries within this time (measured 2026-09-28: 4 s probe).
IDLE_S = 4.0


def test_qgis_startup_makes_no_network_request_of_its_own(qgis_run, isolated_only):
    """QGIS's startup news-feed fetch and version check are off in every harness profile.

    The fetch starts before PYQGIS_STARTUP, where the driver's guard cannot see it; its trace is
    the feed entries QGIS stores in the settings. Neither the profile's settings nor the
    driver's redirected settings may hold any after the event loop ran.
    """

    run = qgis_run([{"name": "idle", "seconds": IDLE_S}], name="profile_idle")
    run.scenario("idle")
    state = _harness_qgis.profile_auth_state(run.profile_dir)
    assert all(state["ini_offline_lines"].values()), state
    assert not any(state["news_feed_fetched"].values()), state
    assert not _harness_qgis.settings_news_feed_fetched(run.job["settings_dir"])
    assert run.network_violations == []
