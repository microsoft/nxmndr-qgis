# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Owned loopback servers and host dependencies for integration tests (pytest side, stdlib only).

- ``start_worker_server``: ``_harness_worker_server.py`` in the matched worker environment (a
  real nxmndr gRPC server from the backend commit under test; optional doubles, gates and
  injected tile errors). Only the PID it starts is ever stopped or killed.
- ``prepare_host_deps``: the directory QGIS's Python appends for grpcio, protobuf and the
  ``nxmndr-wire`` client (a copy of the per-user host-deps directory plus the wire wheel built
  from the matched backend export).
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import zipfile

import _harness_hygiene as hygiene

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER_SERVER_SCRIPT = os.path.join(HERE, "_harness_worker_server.py")
SERVER_START_S = 240.0  # bound for the server's ready line (a cold torch import takes seconds)


def _plugin_host_deps():
    """The plugin's own ``src/host_deps.py`` (standard library only), loaded by path."""

    import importlib.util

    path = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src", "host_deps.py")
    spec = importlib.util.spec_from_file_location("_harness_plugin_host_deps", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The per-user host-deps root holding grpcio/protobuf for QGIS's Python (read, never written): the
# plugin's own location rule, so the harness and the plugin cannot disagree (ci-linux-smoke [6]).
SHARED_HOST_DEPS = _plugin_host_deps().base_dir()


# PIDs of servers fixtures started and have not stopped yet: the stray-process check allows them
# (and their descendants) while a module- or session-scoped fixture keeps them.
LIVE_PIDS = set()


class WorkerServer:
    """A running ``_harness_worker_server.py``; see its docstring for the stdin commands."""

    def __init__(self, proc, endpoint, stats_path, gate_dir, log_path, root):
        self.proc = proc
        self.endpoint = endpoint
        self.stats_path = stats_path
        self.gate_dir = gate_dir
        self.log_path = log_path
        self.root = root

    @property
    def pid(self):
        return self.proc.pid

    def stats(self) -> dict:
        """Current counters (the server writes them on the ``stats`` command)."""

        self.proc.stdin.write("stats\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if line.strip() != "ok":
            raise AssertionError(f"worker server did not answer stats: {line!r}\n{self.log_tail()}")
        with open(self.stats_path) as fh:
            return json.load(fh)

    def log_tail(self, lines=40) -> str:
        with open(self.log_path, errors="replace") as fh:
            return "".join(fh.readlines()[-lines:])

    def stop(self) -> dict:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("stop\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
                self.proc.wait(60)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()  # only the PID start_worker_server started
                self.proc.wait(10)
        LIVE_PIDS.discard(self.proc.pid)
        if os.path.exists(self.stats_path):
            with open(self.stats_path) as fh:
                return json.load(fh)
        return {}


def start_worker_server(worker, root, *, doubles=False, faults=None, gated=False, max_cores=4,
                        handler_threads=0) -> WorkerServer:
    """Start the harness server in the matched worker environment ``worker`` under ``root``.

    ``max_cores`` is passed to ``create_server``, where it sizes the device plan and the number of
    inference calls that run at once; 4 is the backend's default. The backend sizes its gRPC
    handler pool for concurrent calls, not by ``max_cores`` (an older backend used
    ``min(max_cores, cpu_count)``). ``handler_threads`` > 0 gives the pool exactly that many
    threads (at least ``max_cores``; the older backend ignores it); 0 keeps the backend's size.
    """

    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, "nxmndr-cache")
    home = os.path.join(root, "home")
    os.makedirs(home, exist_ok=True)
    stats = os.path.join(root, "server_stats.json")
    argv = [worker.python, "-E", "-s", "-B", WORKER_SERVER_SCRIPT, "--backend-src", worker.backend_src,
            "--cache-dir", os.path.join(cache, "models"), "--stats", stats, "--max-cores", str(int(max_cores))]
    if handler_threads:
        argv += ["--handler-threads", str(int(handler_threads))]
    if doubles:
        argv.append("--doubles")
    gate_dir = None
    if gated:
        gate_dir = os.path.join(root, "gates")
        os.makedirs(gate_dir, exist_ok=True)
        argv += ["--gate-dir", gate_dir]
    if faults:
        path = os.path.join(root, "faults.json")
        with open(path, "w") as fh:
            json.dump(faults, fh)
        argv += ["--faults", path]
    log_path = os.path.join(root, "server.log")
    # NXMNDR_CACHE_DIR: the server's registry and default artifact directory stay in the test
    # directory (wave2-backend-followup [5]); HOME too, for anything else that writes there.
    env = hygiene.subprocess_env({"NXMNDR_CACHE_DIR": cache, "HOME": home})
    with open(log_path, "w") as log:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
    LIVE_PIDS.add(proc.pid)
    ready, _, _ = select.select([proc.stdout], [], [], SERVER_START_S)
    line = proc.stdout.readline() if ready else ""
    if not line:
        proc.kill()
        proc.wait(10)
        LIVE_PIDS.discard(proc.pid)
        with open(log_path, errors="replace") as fh:
            raise AssertionError(f"worker server did not start (exit {proc.poll()}):\n{fh.read()[-4000:]}")
    endpoint = json.loads(line)["endpoint"]
    return WorkerServer(proc, endpoint, stats, gate_dir, log_path, root)


def qgis_cache_tag() -> str:
    """``cpython-<maj><min>-<platform>`` of the lane's QGIS Python (the host-deps directory name).

    ``NXMNDR_TEST_QGIS_PY_TAG`` overrides it (QGIS-LTR 3.40.5 on macOS is ``cpython-39-darwin``).
    """

    tag = os.environ.get("NXMNDR_TEST_QGIS_PY_TAG")
    if tag:
        return tag
    if sys.platform == "darwin":
        return "cpython-312-darwin"  # QGIS 3.44 and 4.x macOS bundles ship CPython 3.12 (plan r4)
    return f"cpython-{sys.version_info.major}{sys.version_info.minor}-{sys.platform}"


def host_deps_source() -> str:
    """Where grpcio/protobuf for QGIS come from: ``NXMNDR_TEST_HOST_DEPS_SOURCE`` or the per-user directory."""

    explicit = os.environ.get("NXMNDR_TEST_HOST_DEPS_SOURCE")
    if explicit:
        return explicit
    return os.path.join(SHARED_HOST_DEPS, qgis_cache_tag())


def prepare_host_deps(target: str, worker, *, source: str = "") -> str:
    """Copy ``source`` (never modified) to ``target`` and unpack the matched ``nxmndr-wire`` wheel into it."""

    source = source or host_deps_source()
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "nxmndr", "nxmndr_wire*"))
    wheel_dir = os.path.join(os.path.dirname(target), "wheel")
    built = subprocess.run(
        [sys.executable, "-B", os.path.join(worker.backend_src, "wire", "build_wire_dist.py"), "--out", wheel_dir],
        capture_output=True, text=True, timeout=300, env=hygiene.subprocess_env(),
    )
    if built.returncode != 0:
        raise AssertionError(f"build_wire_dist.py failed: {built.stderr[-2000:]}")
    wheel = next(os.path.join(wheel_dir, n) for n in sorted(os.listdir(wheel_dir)) if n.startswith("nxmndr_wire-"))
    with zipfile.ZipFile(wheel) as zf:
        zf.extractall(target)  # pure-Python wheel: the files pip install --target writes
    return target


_CHECKPOINT_CODE = (
    "import json, sys; sys.path.insert(0, sys.argv[1]); "
    "from tst.support.ultralytics_double import write_checkpoint; "
    "print(write_checkpoint(sys.argv[2], **json.loads(sys.argv[3])))"
)


def write_yolo_double_checkpoint(worker, path, **settings) -> str:
    """A checkpoint for the backend's YOLO double, written by the backend's own writer in the worker env."""

    proc = subprocess.run([worker.python, "-E", "-s", "-B", "-c", _CHECKPOINT_CODE, worker.backend_src, path,
                           json.dumps(settings)], capture_output=True, text=True, timeout=300,
                          env=hygiene.subprocess_env())
    if proc.returncode != 0:
        raise AssertionError(f"write_checkpoint failed: {proc.stderr[-2000:]}")
    return path


_CAPABILITIES_CODE = (
    "import sys, grpc\n"
    "from nxmndr.inference import inference_pb2, inference_pb2_grpc\n"
    "stub = inference_pb2_grpc.InferenceServiceStub(grpc.insecure_channel(sys.argv[1]))\n"
    "stub.Capabilities(inference_pb2.CapabilitiesRequest(), timeout=float(sys.argv[2]))\n"
)


def warm_capabilities(worker, server, timeout_s=SERVER_START_S) -> None:
    """Answer one Capabilities call on ``server`` from the worker env, so later calls hit its caches.

    A server's first Capabilities builds the catalog's input-size table and imports the YOLO stack,
    about 10 s with a fresh home directory. A scenario with a short provider timeout measures
    something else and should not depend on that cold start.
    """

    proc = subprocess.run([worker.python, "-E", "-s", "-B", "-c", _CAPABILITIES_CODE, server.endpoint, str(timeout_s)],
                          capture_output=True, text=True, timeout=timeout_s + 30, env=hygiene.subprocess_env())
    if proc.returncode != 0:
        raise AssertionError(f"Capabilities on {server.endpoint} failed: {proc.stderr[-2000:]}")


__all__ = ["LIVE_PIDS", "WorkerServer", "host_deps_source", "prepare_host_deps", "qgis_cache_tag", "start_worker_server",
           "warm_capabilities", "write_yolo_double_checkpoint"]
