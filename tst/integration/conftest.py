# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Fixtures for headless QGIS and worker-side tests (chunk 7).

Every QGIS check starts its own QGIS process (``qgis_run``). Worker-side fixtures run the
worker interpreter as a subprocess with a scrubbed, offline environment; nothing that
imports torch or other ML packages is imported into pytest or QGIS.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

import _harness_hygiene as hygiene
import _harness_qgis
import _harness_servers as servers
from _harness_plugin import BACKEND_SRC_ENV, missing_prerequisite

_FIXTURES = os.path.dirname(os.path.abspath(hygiene.__file__))
TINY_MODEL_SCRIPT = os.path.join(_FIXTURES, "_harness_tiny_model.py")
# Researcher dial: any fixed integer works; determinism across exports is what the
# fixture asserts. Passed to the backend's export(seed=...); the backend pins the same 0.
TINY_MODEL_SEED = 0


def pytest_collection_modifyitems(session, config, items):
    here = os.path.dirname(os.path.abspath(__file__)) + os.sep
    for item in items:
        if str(item.fspath).startswith(here):
            item.add_marker(pytest.mark.integration)


def _macos_profile_dir(config):
    root = config.getoption("--qgis-profiles-path") or os.path.expanduser("~/Library/Application Support/QGIS/QGIS3")
    return os.path.join(root, "profiles", config.getoption("--qgis-profile"))


@pytest.fixture(scope="session")
def qgis_bin(request):
    """The QGIS executable; skip (or fail under --require-prereqs) when unavailable."""

    config = request.config
    path = config.getoption("--qgis-bin") or _harness_qgis.default_qgis_bin()
    if not path or not os.access(path, os.X_OK):
        missing_prerequisite(config, f"QGIS executable not found ({path or 'none'}); pass --qgis-bin")
    if sys.platform == "darwin":
        if not shutil.which("gtimeout"):
            missing_prerequisite(config, "gtimeout not found (brew install coreutils)")
        profile_dir = _macos_profile_dir(config)
        if config.getoption("--qgis-profile") != _harness_qgis.ISOLATED and not os.path.isdir(profile_dir):
            missing_prerequisite(
                config,
                f"QGIS profile directory {profile_dir} does not exist; a fresh profile needs the keychain lines "
                "(use the default --qgis-profile isolated, or create the profile once in the QGIS GUI).",
            )
    elif not shutil.which("timeout"):
        missing_prerequisite(config, "timeout (coreutils) not found")
    return path


@pytest.fixture
def qgis_run(request, qgis_bin, tmp_path):
    """Factory: ``qgis_run(scenarios, name=..., job_env=..., allow_network_attempts=False, **run_qgis_kwargs)``.

    Starts one headless QGIS process with a fresh isolated profile (unless ``--qgis-profile``
    names an existing one) and returns a ``QgisRun``. By default any outbound network attempt
    recorded inside QGIS (Python sockets or Qt requests) fails the test. Extra keywords go to
    ``_harness_qgis.run_qgis`` (``scenario_modules``, ``artifacts_dir``, ``before_launch``).
    """

    config = request.config

    def run(scenarios, *, name="qgis", job_env=None, allow_network_attempts=False, **kwargs):
        result = _harness_qgis.run_qgis(
            str(tmp_path / name),
            scenarios,
            qgis_bin=qgis_bin,
            timeout_s=config.getoption("--qgis-timeout"),
            profile=config.getoption("--qgis-profile"),
            profiles_path=config.getoption("--qgis-profiles-path"),
            job_env=job_env,
            **kwargs,
        )
        if not allow_network_attempts:
            assert not result.network_violations, (
                f"outbound network attempted inside QGIS: {result.network_violations}\n{result.describe()}"
            )
        return result

    return run


@pytest.fixture(scope="session")
def tiny_model(request, tmp_path_factory):
    """Seeded export of the backend's tiny test model, checked identical across two exports.

    Returns the report written by ``_harness_tiny_model.py`` (``artifact_dir``, SHA-256 of
    each artifact, torch version, seed). Runs in the export Python (``--export-python``: it
    needs torch, onnx and onnxscript), never in pytest or QGIS. The example module comes from
    the matched backend commit's export when there is one, else from ``--backend-root``.
    """

    config = request.config
    backend = os.environ.get(BACKEND_SRC_ENV) or config.getoption("--backend-root")
    if not backend:
        missing_prerequisite(config, "pass --backend-root <nxmndr repo>/nxmndr (the directory with tst/example_model)")
    example_dir = os.path.join(os.path.abspath(backend), "tst", "example_model")
    if not os.path.isfile(os.path.join(example_dir, "modeling_exampleconv.py")):
        missing_prerequisite(config, f"backend example model not found under {example_dir}")
    python = config.getoption("--export-python")
    if not python or not os.access(python, os.X_OK):
        missing_prerequisite(config, f"export Python not executable: {python}")

    out = tmp_path_factory.mktemp("tiny_model")
    result_path = out / "tiny_model.json"
    proc = subprocess.run(
        [python, "-B", TINY_MODEL_SCRIPT, "--example-dir", example_dir, "--out", str(out),
         "--seed", str(TINY_MODEL_SEED), "--result", str(result_path)],
        env=hygiene.subprocess_env(),
        capture_output=True,
        text=True,
        timeout=900,
    )
    if not result_path.exists():
        pytest.fail(f"tiny model export left no report (exit {proc.returncode}): {proc.stderr[-2000:]}", pytrace=False)
    report = json.loads(result_path.read_text())
    error = report.get("error")
    if error and error.get("type") == "ModuleNotFoundError":
        missing_prerequisite(
            config,
            f"export Python {python} cannot run the backend export(): No module named "
            f"{error.get('module_name')!r} (the backend 'dev' extra pins what export() needs, e.g. onnxscript)",
        )
    if error:
        pytest.fail(f"tiny model export failed: {error.get('type')}: {error.get('message')}\n{error.get('traceback')}", pytrace=False)
    return report



@pytest.fixture
def worker_server(matched_worker, tmp_path):
    """Factory: ``worker_server(name, doubles=..., faults=..., gated=...)``; stopped at teardown.

    Each call starts ``_harness_worker_server.py`` in the matched worker environment
    (``_harness_servers.start_worker_server``).
    """

    started = []

    def start(name="server", **kwargs):
        server = servers.start_worker_server(matched_worker, str(tmp_path / name), **kwargs)
        started.append(server)
        return server

    yield start
    for server in started:
        server.stop()


@pytest.fixture(scope="session")
def host_deps_dir(request, tmp_path_factory, matched_worker):
    """Host dependencies for QGIS: a copy of the shared host-deps directory plus the matched wire wheel.

    grpcio and protobuf come from the per-user host-deps directory (copied, never modified;
    ``NXMNDR_TEST_HOST_DEPS_SOURCE`` names another). The ``nxmndr-wire`` wheel is built from the
    matched backend commit's export with its own ``wire/build_wire_dist.py``. Pass the result as
    ``NXMNDR_HOST_DEPS_DIR`` in the QGIS job environment.
    """

    source = servers.host_deps_source()
    if not source or not os.path.isdir(source):
        missing_prerequisite(request.config, f"no host-deps directory {source!r} for QGIS's Python "
                                             f"({servers.qgis_cache_tag()}); run scripts/install_host_deps.py with "
                                             "QGIS's Python or set NXMNDR_TEST_HOST_DEPS_SOURCE")
    root = tmp_path_factory.mktemp("host_deps")
    return servers.prepare_host_deps(str(root / servers.qgis_cache_tag()), matched_worker, source=source)


@pytest.fixture(scope="session")
def identity_models(request, tmp_path_factory):
    """``{"float32": path, "uint8": path}``: first-band identity ONNX models (``_harness_models``)."""

    from _harness_models import MODEL_SCRIPT

    python = request.config.getoption("--export-python")
    root = tmp_path_factory.mktemp("identity_models")
    f32, u8 = str(root / "first_band_f32.onnx"), str(root / "first_band_u8.onnx")
    built = subprocess.run([python, "-B", "-c", MODEL_SCRIPT, f32, u8], capture_output=True, text=True, timeout=300,
                           env=hygiene.subprocess_env())
    if built.returncode != 0 and "No module named 'onnx'" in built.stderr:
        missing_prerequisite(request.config, f"export Python {python} lacks onnx")
    assert built.returncode == 0, built.stderr[-2000:]
    return {"float32": f32, "uint8": u8}
