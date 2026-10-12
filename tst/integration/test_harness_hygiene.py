# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The harness's own hygiene: environment scrub, per-test isolation, network guard.

Runs in the pytest process only (no QGIS, no worker). Failure messages name variables,
never their values.
"""

import os
import socket
import tempfile

import pytest

import _harness_hygiene as hygiene


def test_scrub_removes_every_nxmndr_variable_and_endpoints_and_credentials():
    env = {
        # every NXMNDR_* variable, not only credentials (plan r2 item 23)
        "NXMNDR_STREAM_MAX_INFLIGHT": "3",
        "NXMNDR_SESSION_TTL_SECONDS": "1",
        "NXMNDR_A_VARIABLE_ADDED_LATER": "1",
        "INFERENCE_MODEL_CACHE_SIZE": "1",
        "OPENAI_API_KEY": "x",
        "AZURE_OPENAI_ENDPOINT": "x",
        "HF_TOKEN": "x",
        "HUGGINGFACE_TOKEN": "x",
        "VISION_DEPLOYMENT_NAME": "x",
        "GPT_DEPLOYMENT_NAME": "x",
        "GPT_ENDPOINT_URL": "x",
        "ENDPOINT_URL": "x",
        "API_VERSION": "x",
        "MASTER_ADDR": "x",
        "MASTER_PORT": "x",
        "https_proxy": "x",
        "HTTP_PROXY": "x",
        "grpc_proxy": "x",
        "NO_PROXY": "x",
        "SOME_SERVICE_TOKEN": "x",
        "SOME_SERVICE_SECRET": "x",
        # kept
        "PATH": "/usr/bin",
        "HOME": "/home/x",
        "LANG": "C",
        "QT_QPA_PLATFORM": "offscreen",
        "HF_HUB_OFFLINE": "1",
    }
    removed = hygiene.scrub_mapping(env)
    assert sorted(env) == ["HF_HUB_OFFLINE", "HOME", "LANG", "PATH", "QT_QPA_PLATFORM"]
    assert "NXMNDR_STREAM_MAX_INFLIGHT" in removed


def test_scrub_keeps_the_suites_own_test_configuration():
    # wave2-chunk-3 [7]: NXMNDR_TEST_WORKER_PYTHON must reach the real-service runtime tests.
    env = {"NXMNDR_TEST_WORKER_PYTHON": "/venv/bin/python", "NXMNDR_TEST_STUB_DELAY": "1",
           "NXMNDR_STREAM_MAX_INFLIGHT": "3", "NXMNDR_TESTING": "1"}
    removed = hygiene.scrub_mapping(env)
    assert sorted(env) == ["NXMNDR_TEST_STUB_DELAY", "NXMNDR_TEST_WORKER_PYTHON"]
    assert sorted(removed) == ["NXMNDR_STREAM_MAX_INFLIGHT", "NXMNDR_TESTING"]


def test_session_environment_is_scrubbed_and_offline():
    leftovers = sorted(name for name in os.environ if hygiene.should_scrub(name))
    assert leftovers == [], f"scrubbed names still present: {leftovers}"
    for name, value in hygiene.OFFLINE_ENV.items():
        assert os.environ.get(name) == value, name


def test_subprocess_env_drops_interpreter_leakage():
    os.environ["PYTHONPATH"] = "/somewhere/else"
    env = hygiene.subprocess_env({"EXTRA_FOR_CHILD": "1"})
    assert "PYTHONPATH" not in env and "PYQGIS_STARTUP" not in env
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["EXTRA_FOR_CHILD"] == "1"
    assert not [name for name in env if hygiene.should_scrub(name)]


def test_env_leak_probe_part1_sets_a_variable():
    os.environ["NXMNDR_LEAK_PROBE"] = "1"  # direct write, not monkeypatch


def test_env_leak_probe_part2_does_not_see_it():
    assert "NXMNDR_LEAK_PROBE" not in os.environ


def test_tempdir_is_per_test(tmp_path):
    assert os.path.commonpath([tempfile.gettempdir(), str(tmp_path)]) == str(tmp_path)
    assert os.environ["TMPDIR"].startswith(str(tmp_path))


def test_loopback_connection_is_allowed():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        with socket.create_connection(server.getsockname(), timeout=5):
            pass
    finally:
        server.close()


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1", "[::1]", "127.8.9.10"])
def test_loopback_names(host):
    assert hygiene.is_loopback_host(host)


@pytest.mark.parametrize("host", ["192.0.2.1", "10.0.0.1", "example.com", "0.0.0.0", "", None])
def test_non_loopback_names(host):
    assert not hygiene.is_loopback_host(host)


def test_guard_blocks_and_records_outbound_connect_and_lookup():
    # A second guard stacked on the session guard: it blocks first, so the session guard
    # never records these deliberate attempts.
    guard = hygiene.NetworkGuard().install()
    try:
        with pytest.raises(hygiene.OutboundNetworkBlocked):
            socket.create_connection(("192.0.2.1", 9), timeout=1)
        with pytest.raises(hygiene.OutboundNetworkBlocked):
            socket.getaddrinfo("example.invalid", 443)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            with pytest.raises(hygiene.OutboundNetworkBlocked):
                udp.sendto(b"x", ("192.0.2.1", 53))
    finally:
        guard.uninstall()
    assert [(v["kind"], v["host"]) for v in guard.violations] == [
        ("connect", "192.0.2.1"),
        ("resolve", "example.invalid"),
        ("sendto", "192.0.2.1"),
    ]


def test_guard_answers_loopback_reverse_lookups_locally_and_blocks_others():
    guard = hygiene.NetworkGuard().install()
    try:
        assert socket.gethostbyaddr("127.0.0.1") == ("localhost", [], ["127.0.0.1"])
        assert socket.getfqdn("127.0.0.1") == "localhost"
        with pytest.raises(hygiene.OutboundNetworkBlocked):
            socket.gethostbyaddr("192.0.2.1")
    finally:
        guard.uninstall()
    assert [(v["kind"], v["host"]) for v in guard.violations] == [("reverse", "192.0.2.1")]


def test_guard_uninstall_restores_socket_class():
    before = dict(vars(socket.socket))
    guard = hygiene.NetworkGuard().install()
    guard.uninstall()
    assert dict(vars(socket.socket)) == before


def test_swallowed_outbound_attempt_still_fails_the_test(pytester):
    pytester.makepyfile(
        test_swallow="""
        import socket

        def test_swallows():
            try:
                socket.create_connection(("192.0.2.1", 9), timeout=1)
            except OSError:
                pass
        """
    )
    result = pytester.runpytest("-p", "_harness_plugin")
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*outbound network attempted*192.0.2.1*"])


def test_stray_process_detection(tmp_path):
    """The per-test stray-process check finds a child left running and a re-parented process
    that carries the session's temporary directory, and exempts fixture-owned servers."""

    import subprocess
    import sys

    from _harness_plugin import find_strays

    marker = str(tmp_path / "marker-dir")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", marker])
    try:
        strays = find_strays({marker}, set())
        assert [pid for pid, _ in strays] == [child.pid]
        assert find_strays({marker}, {child.pid}) == []  # a registered server is allowed
        rows = [(4242, 1, f"/Applications/QGIS.app/Contents/MacOS/QGIS --profiles-path {marker}/profiles"),
                (4343, 1, "/usr/bin/some-unrelated-daemon")]
        assert find_strays({marker}, set(), rows=rows, root=999999) == [(4242, rows[0][2])]
        # the processes that started pytest (shell, gtimeout, arch) carry the marker in their arguments
        rows = [(900, 800, f"gtimeout 1500 arch -arm64 python -m pytest --basetemp {marker}"), (1000, 900, "python"),
                (1100, 1000, f"/Applications/QGIS.app/Contents/MacOS/QGIS --profiles-path {marker}/p")]
        assert find_strays({marker}, set(), rows=rows, root=1000) == [(1100, rows[2][2])]
    finally:
        child.kill()  # the PID this test started
        child.wait(10)
