# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""pytest plugin for the plugin test tree: options, hygiene, network guard, collection guard.

Loaded by ``tst/conftest.py``. Kept as a plugin module (not conftest code) so tests can
load the same behaviour into a pytester inner run with ``-p _harness_plugin``.

Hygiene, for every test in ``tst/``:

- At configure time, before any test module is imported, every ``NXMNDR_*`` variable
  except the suite's own ``NXMNDR_TEST_*`` configuration, and every endpoint, proxy and
  credential variable, is removed from the process environment and model-hub downloads
  are switched off (``_harness_hygiene``). Module-level reads such as the server's
  ``NXMNDR_STREAM_MAX_INFLIGHT`` therefore see defaults.
- Each test gets its own temporary directory (``TMPDIR``/``tempfile``) and runs with a
  snapshot of the environment that is restored afterwards, so one test cannot leak
  variables into the next.
- Python-level outbound network is loopback only. A blocked attempt raises, and the test
  fails at teardown even if the code under test swallowed the exception. Attempts outside
  any test fail the session.
- A function imported from the backend's ``remote_test_utils`` under a test-like name is a
  collection error (plan r2 item 23; see ``pytest_pycollect_makeitem``). The backend renamed
  its helper ``start_test_server`` (872efc1); the guard stays for older checkouts.

Matched worker (plan chunk 7: "Backend streaming contract tests and plugin headless tests
must both run against the matched backend artifact/commit"). At configure time, before test
modules are imported, the worker environment for ``--backend-root``'s commit is resolved
(``_harness_worker_env.resolve``): an explicit ``NXMNDR_TEST_WORKER_PYTHON`` is accepted only
when its installed nxmndr equals that commit file by file; otherwise the cached environment
built by ``_harness_worker_env.py build`` (or by ``--build-worker-env``) is used. The result
replaces ``NXMNDR_TEST_WORKER_PYTHON`` for every test (unittest modules read it at import) and
sets ``NXMNDR_TEST_BACKEND_SRC`` (the commit's export, for the backend's test doubles). There is
no fallback: without a matched environment the variable is removed, worker tests skip, and
under ``--require-prereqs`` the session stops with the reason. The run manifest (backend
commit, worker versions, lane facts) is written to ``--harness-manifest``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import pytest

import _harness_hygiene as hygiene
import _harness_worker_env as worker_env

_GUARD_KEY = pytest.StashKey()
_SCRUBBED_KEY = pytest.StashKey()
_ATTRIBUTED_KEY = pytest.StashKey()
_WORKER_KEY = pytest.StashKey()
_MANIFEST_KEY = pytest.StashKey()
WORKER_PYTHON_ENV = "NXMNDR_TEST_WORKER_PYTHON"
BACKEND_SRC_ENV = "NXMNDR_TEST_BACKEND_SRC"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAP_MODULE = "remote_test_utils"


def pytest_addoption(parser):
    group = parser.getgroup("nxmndr-harness", "nxmndr QGIS harness (chunk 7)")
    group.addoption("--qgis-bin", default=None, help="QGIS executable (default: /Applications/QGIS.app/... on macOS, qgis on PATH on Linux)")
    group.addoption(
        "--qgis-profile",
        default="isolated",
        help="'isolated' (default): a fresh profile per QGIS run, created with the keychain lines; "
        "or the name of an existing profile such as the fallback 'blank'",
    )
    group.addoption("--qgis-profiles-path", default=None, help="QGIS --profiles-path for a named profile (default: QGIS's own location)")
    group.addoption("--qgis-timeout", type=int, default=180, help="seconds per headless QGIS process (default: 180)")
    group.addoption(
        "--qgis-driver-mode",
        choices=("auto", "sync", "deferred"),
        default=None,
        help="when the harness driver runs its scenarios: 'sync' inside the startup script (QGIS 3), 'deferred' "
        "from QGIS's event loop after startup (QGIS 4), 'auto' (default, or $NXMNDR_TEST_QGIS_DRIVER_MODE) "
        "deferred on QGIS 4 and later only",
    )
    group.addoption(
        "--export-python",
        default=sys.executable,
        help="interpreter that builds test model artifacts (torch, onnx, onnxscript; default: this Python). "
        "Never a worker or server: those always use the matched worker environment",
    )
    group.addoption("--backend-root", default=None, help="backend package directory that contains tst/example_model (e.g. <nxmndr repo>/nxmndr)")
    group.addoption(
        "--worker-env-cache",
        default=None,
        help=f"cache of matched worker environments (default ${worker_env.CACHE_ENV} or the user cache directory)",
    )
    group.addoption(
        "--build-worker-env",
        action="store_true",
        default=False,
        help="build the matched worker environment when the cache has none (downloads wheels: a setup step)",
    )
    group.addoption("--harness-manifest", default=None, help="write the run manifest here (default: <basetemp>/harness_manifest.json)")
    group.addoption(
        "--harness-artifacts",
        default=None,
        help="copy diagnostics (panels, manifests, logs) of failed QGIS tests here (CI artifact directory)",
    )
    group.addoption(
        "--require-prereqs",
        action="store_true",
        default=False,
        help="fail instead of skip when QGIS, its profile, the worker Python or the backend checkout is missing (required CI lanes)",
    )


def _git_state(path):
    try:
        commit = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=30).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, timeout=30).stdout.strip())
        return {"commit": commit or None, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _resolve_worker(config):
    explicit = os.environ.get(WORKER_PYTHON_ENV, "")
    env, reason = worker_env.resolve(
        config.getoption("--backend-root"),
        cache_root=config.getoption("--worker-env-cache"),
        explicit_python=explicit,
        allow_build=config.getoption("--build-worker-env"),
    )
    if env is None:
        os.environ.pop(WORKER_PYTHON_ENV, None)
        os.environ.pop(BACKEND_SRC_ENV, None)
    else:
        os.environ[WORKER_PYTHON_ENV] = env.python
        os.environ[BACKEND_SRC_ENV] = env.backend_src
    return {"env": env, "reason": reason, "explicit_was_set": bool(explicit)}


def pytest_configure(config):
    config.stash[_SCRUBBED_KEY] = hygiene.scrub_environ()
    if config.getoption("--qgis-driver-mode"):  # read by _harness_qgis.run_qgis
        os.environ["NXMNDR_TEST_QGIS_DRIVER_MODE"] = config.getoption("--qgis-driver-mode")
    config.stash[_GUARD_KEY] = hygiene.NetworkGuard().install()
    config.stash[_ATTRIBUTED_KEY] = [0]
    worker = config.stash[_WORKER_KEY] = _resolve_worker(config)
    config.stash[_MANIFEST_KEY] = {
        "plugin": _git_state(REPO_ROOT),
        "backend_root": config.getoption("--backend-root"),
        "matched_worker": worker["env"].manifest() if worker["env"] else None,
        "matched_worker_reason": worker["reason"] or None,
        "worker_versions": worker_env.worker_versions(worker["env"].python) if worker["env"] else None,
        "lane": {},
    }

    config.addinivalue_line("markers", "qgis: needs a QGIS application, run headless through run_qgis_offscreen.sh")
    config.addinivalue_line("markers", "worker: needs the worker Python with the backend ML stack")
    config.addinivalue_line("markers", "integration: test under tst/integration (added automatically)")


def pytest_unconfigure(config):
    guard = config.stash.get(_GUARD_KEY, None)
    if guard is not None:
        guard.uninstall()


def pytest_report_header(config):
    scrubbed = config.stash.get(_SCRUBBED_KEY, 0)
    worker = config.stash.get(_WORKER_KEY, None) or {}
    env = worker.get("env")
    matched = (f"matched worker {env.python} (backend {env.backend_commit[:12]}"
               f"{', working tree dirty: the environment is the commit' if env.backend_dirty else ''})"
               if env else f"no matched worker: {worker.get('reason')}")
    return [
        f"harness: {scrubbed} environment variables scrubbed (names withheld); model downloads off; "
        "outbound network loopback only (Python sockets)",
        f"harness: {matched}",
    ]


def pytest_sessionstart(session):
    config = session.config
    worker = config.stash[_WORKER_KEY]
    manifest = config.stash[_MANIFEST_KEY]
    try:  # --junitxml: pytest keeps its writer in the stash (older releases: config._xml)
        from _pytest.junitxml import xml_key

        xml = config.stash.get(xml_key, None)
    except ImportError:
        xml = getattr(config, "_xml", None)
    if xml is not None:
        xml.add_global_property("plugin_commit", manifest["plugin"]["commit"])
        if worker["env"] is not None:
            xml.add_global_property("backend_commit", worker["env"].backend_commit)
            xml.add_global_property("worker_python", worker["env"].python)
            for name, version in (manifest["worker_versions"] or {}).get("packages", {}).items():
                xml.add_global_property(f"worker_{name}", version)
    if config.getoption("--require-prereqs") and worker["env"] is None:
        raise pytest.UsageError(f"missing prerequisite (--require-prereqs): {worker['reason']}")


@pytest.fixture(autouse=True)
def _harness_isolation(request, tmp_path, monkeypatch):
    """Per-test temp dir, environment snapshot/restore and network-attempt check."""

    saved_env = dict(os.environ)
    tmp = tmp_path / "_tmp"
    tmp.mkdir()
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, str(tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    guard = request.config.stash[_GUARD_KEY]
    mark = guard.snapshot()
    yield
    attempts = guard.since(mark)
    request.config.stash[_ATTRIBUTED_KEY][0] += len(attempts)
    os.environ.clear()
    os.environ.update(saved_env)
    if attempts:
        pytest.fail(f"outbound network attempted (loopback only in tests): {attempts}", pytrace=False)


def process_table():
    """``[(pid, ppid, command)]`` of every process (``ps``; full command lines)."""

    out = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,command="], capture_output=True, text=True, timeout=30).stdout
    rows = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2] if len(parts) > 2 else ""))
    return rows


def find_strays(markers, allowed, *, rows=None, root=None):
    """Processes this session left behind: live descendants of ``root`` (default: this process) and
    processes whose command line carries a ``marker`` (this session's temporary directory: QGIS runs
    and the workers they start re-parent to launchd when their parent dies). ``allowed`` PIDs and
    their descendants (fixture-owned servers) are exempt."""

    rows = process_table() if rows is None else rows
    root = os.getpid() if root is None else root
    children = {}
    for pid, ppid, _cmd in rows:
        children.setdefault(ppid, []).append(pid)

    def descendants(start):
        found, stack = set(), list(start)
        while stack:
            for child in children.get(stack.pop(), []):
                if child not in found:
                    found.add(child)
                    stack.append(child)
        return found

    parents = {pid: ppid for pid, ppid, _cmd in rows}
    ancestors, pid = set(), root
    while pid in parents and parents[pid] not in ancestors and parents[pid] > 1:
        pid = parents[pid]
        ancestors.add(pid)  # the shell, gtimeout or arch that started pytest may carry the marker too
    exempt = set(allowed) | descendants(allowed) | ancestors
    mine = descendants([root])
    strays = []
    for pid, _ppid, cmd in rows:
        if pid == root or pid in exempt or cmd.startswith("ps -axww"):
            continue
        if pid in mine or any(m and m in cmd for m in markers):
            strays.append((pid, cmd[:300]))
    return strays


@pytest.fixture(autouse=True)
def _no_stray_processes(request):
    """Fail a test that leaves a process running (plan chunk 7: no stray processes after every test).

    Strays are stopped by PID; each is a child of this session or carries its temporary
    directory, so only processes this session started are ever signalled.
    """

    yield
    import signal

    import _harness_servers as servers

    if sys.platform == "win32":  # no ps; the Windows smoke lane does not claim this check
        return
    base = str(request.config._tmp_path_factory.getbasetemp())
    strays = find_strays({base, os.path.realpath(base)}, servers.LIVE_PIDS)
    if not strays:
        return
    for pid, _cmd in strays:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    pytest.fail(f"stray processes after the test (stopped): {strays}", pytrace=False)


@pytest.fixture(scope="session")
def matched_worker(request):
    """The matched worker environment (``_harness_worker_env.WorkerEnv``); skip or fail without one."""

    worker = request.config.stash[_WORKER_KEY]
    if worker["env"] is None:
        missing_prerequisite(request.config, worker["reason"])
    return worker["env"]


@pytest.fixture(scope="session")
def run_manifest(request):
    """The session's run manifest dict; tests add lane facts under ``run_manifest["lane"]``."""

    return request.config.stash[_MANIFEST_KEY]


def _qgis_driver_summary():
    """How this session's QGIS runs started (rebuild-wave5-code-review.md W6): sync or deferred."""

    import _harness_qgis

    runs = list(_harness_qgis.RUN_MODES)
    modes, started_by = {}, {}
    for run in runs:
        driver = run.get("driver") or {}
        mode = driver.get("mode") or "no result"
        modes[mode] = modes.get(mode, 0) + 1
        if driver.get("started_by"):
            started_by[driver["started_by"]] = started_by.get(driver["started_by"], 0) + 1
    return {"requested": os.environ.get("NXMNDR_TEST_QGIS_DRIVER_MODE") or "auto", "runs": len(runs),
            "modes": modes, "deferred_started_by": started_by, "per_run": runs}


def _write_manifest(session, exitstatus):
    config = session.config
    manifest = config.stash.get(_MANIFEST_KEY, None)
    if manifest is None:
        return
    path = config.getoption("--harness-manifest")
    if not path:
        try:
            path = os.path.join(str(config._tmp_path_factory.getbasetemp()), "harness_manifest.json")
        except Exception:  # noqa: BLE001 - no tmp_path factory (e.g. -p no:tmpdir)
            return
    manifest["exitstatus"] = int(exitstatus)
    manifest["qgis_driver"] = _qgis_driver_summary()
    manifest["counts"] = {k: len(v) for k, v in (getattr(config.pluginmanager.get_plugin("terminalreporter"),
                                                          "stats", {}) or {}).items() if k}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"harness: run manifest {path}")


def pytest_sessionfinish(session, exitstatus):
    _write_manifest(session, exitstatus)
    guard = session.config.stash.get(_GUARD_KEY, None)
    if guard is None:
        return
    unattributed = len(guard.violations) - session.config.stash[_ATTRIBUTED_KEY][0]
    if unattributed > 0:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                f"harness: {unattributed} outbound network attempt(s) outside tests: {guard.violations[-unattributed:]}",
                red=True,
            )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def _from_trap_module(obj) -> bool:
    module = getattr(obj, "__module__", None) or ""
    return module.rsplit(".", 1)[-1] == TRAP_MODULE


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makeitem(collector, name, obj):
    """Refuse to collect a test-named helper of the backend's ``remote_test_utils`` (plan r2 item 23).

    Backends before 872efc1 define ``test_server``, a helper that starts a real gRPC server
    on every interface, named like a test. It escapes collection in the backend only
    because its file name matches no pytest pattern; importing the name into a collected
    module makes pytest run it. From 872efc1 the helper is ``start_test_server`` (loopback
    only), which pytest does not collect. For an older checkout, import the module and
    alias the function: ``import remote_test_utils as rtu; start_backend_server = rtu.test_server``.
    """

    if callable(obj) and _from_trap_module(obj) and collector.funcnamefilter(name):
        raise collector.CollectError(
            f"{name!r} in {collector.nodeid} is {obj.__module__}.{getattr(obj, '__name__', name)}, "
            "a backend helper named like a test (plan r2 item 23). Use the backend's start_test_server "
            "(872efc1 and later), or import the module and alias it: "
            "'import remote_test_utils as rtu; start_backend_server = rtu.test_server'."
        )
    return None


def missing_prerequisite(config, reason: str):
    """Skip, or fail under --require-prereqs (required lanes must not skip silently)."""

    if config.getoption("--require-prereqs"):
        pytest.fail(f"missing prerequisite (--require-prereqs): {reason}", pytrace=False)
    pytest.skip(reason)
