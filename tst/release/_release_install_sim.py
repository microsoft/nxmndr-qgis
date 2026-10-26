# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Release check: simulate a user install from scratch, then drive it in headless QGIS (macOS).

    python tst/release/_release_install_sim.py --scratch <new dir> --backend <backend checkout>/nxmndr \\
        [--ref <commit>] [--base-python <CPython 3.12>] [--worker-python <existing worker env python>] \\
        [--wire-python <builder with the recorded setuptools>]

Steps, all inside ``--scratch`` except reading this checkout, the backend commit and QGIS.app:

1. build the plugin zip (scripts/build_plugin_zip.py);
2. create an isolated QGIS profile whose QGIS3.ini carries the keychain lines, QGIS's
   own network switched off and the plugin enabled, and unpack the zip into it;
3. build the nxmndr-wire wheel from the backend commit (scripts/refresh_wire_wheel.py,
   ``--wire-python`` as the builder, requirements-host.txt unchanged) and install the host
   packages and that wheel with scripts/install_host_deps.py ``--wire-wheel`` (QGIS's own
   Python) into a scratch NXMNDR_HOST_DEPS_DIR; the installer refuses the wheel unless its
   sha256 is the recorded one, so this step also checks that the release asset reproduces;
4. create the worker environment from the lock with the installed plugin's
   worker/install_worker_env.py and a ``git archive`` of the backend commit (skipped when
   ``--worker-python`` names an existing one);
5. export a tiny ONNX model with torch (``[H, W, C]`` uint8 chip -> labels) and start a
   loopback nxmndr server from the worker environment;
6. start QGIS offscreen on that profile twice with _release_install_driver.py as
   PYQGIS_STARTUP (phase ``run``, then ``verify``);
7. stop the server and check: no process left that runs from the scratch directory, and
   no file changed since the start in the user locations QGIS, the plugin or the worker
   could write (the QGIS bundle, QGIS's own profiles, the shared host-deps and worker
   directories, ~/.cache/nxmndr, the Ultralytics settings, this checkout).

Writes ``<scratch>/summary.json`` and prints it; exit status 0 only when every check
passes. Needs network for steps 3 and 4 (PyPI), so it is not part of the default suite:
tst/release/test_release_user_install.py runs it when NXMNDR_RELEASE_SIM=1.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
QGIS_APP = "/Applications/QGIS.app"
QGIS_BIN = os.path.join(QGIS_APP, "Contents", "MacOS", "QGIS")
QGIS_PYTHON = os.path.join(QGIS_APP, "Contents", "MacOS", "python")
PROFILE = "release"
PROFILE_LINES = (
    # Keychain guard ([auth] is the key QGIS 3.44.9 reads for the helper).
    "[authentication]", "generate-random-password-for-keychain=false", "use_password_helper=false", "",
    "[auth]", "use_password_helper=false", "",
    # QGIS's own startup network use off (news feed, version check, plugin repository check).
    "[core]", "httpsfeedqgisorg\\disabled=true", "",
    "[qgis]", "checkVersion=false", "allowVersionCheck=false", "",
    "[app]", "plugin_installer\\checkOnStart=false", "",
    "[PythonPlugins]", "nxmndr_qgis=true",
)
EXPECTED_HOST_NUMPY = "1.26.4"
SERVER = r"""
import signal, sys, threading
from nxmndr.server.server import create_server, stop_server
server, port, service = create_server("127.0.0.1", 0, model_cache_dir=sys.argv[1])
print(f"RELEASE_SIM_PORT {port}", flush=True)  # nxmndr also logs to stdout; this line is the one to read
done = threading.Event()
signal.signal(signal.SIGTERM, lambda *a: done.set())
done.wait()
stop_server(server, service, grace=2.0)
"""
EXPORT = r"""
import sys, torch
class FirstBandThreshold(torch.nn.Module):
    def forward(self, x):  # [H, W, C] uint8 -> [H, W] int64: 1 where band 1 > 127
        return (x[:, :, 0] > 127).to(torch.int64)
torch.onnx.export(FirstBandThreshold().eval(), (torch.zeros((32, 32, 3), dtype=torch.uint8),), sys.argv[1],
                  input_names=["x"], output_names=["labels"], dynamo=False, opset_version=17,
                  dynamic_axes={"x": {0: "h", 1: "w"}, "labels": {0: "h", 1: "w"}})
"""


def arm64(cmd):
    return ["arch", "-arm64"] + list(cmd) if sys.platform == "darwin" else list(cmd)


def run(cmd, log, env=None, cwd=None, timeout=1800):
    with open(log, "w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=cwd, timeout=timeout)
    if proc.returncode != 0:
        tail = open(log, errors="replace").read()[-3000:]
        raise SystemExit(f"step failed ({proc.returncode}): {' '.join(cmd)}\n{tail}")


def base_env(scratch):
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "LANG") if k in os.environ}
    env.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin", TMPDIR=os.path.join(scratch, "tmp"),
               PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               PIP_CACHE_DIR=os.environ.get("RELEASE_SIM_PIP_CACHE") or os.path.join(scratch, "pip-cache"))
    return env


def changed_since(stamp, roots, scratch):
    hits = []
    for root in roots:
        if not os.path.exists(root):
            continue
        out = subprocess.run(["find", root, "-newer", stamp, "-not", "-type", "d"], capture_output=True, text=True).stdout
        hits += [p for p in out.splitlines() if p and not p.startswith(scratch)]
    return hits


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scratch", required=True, help="new, empty directory for everything the run creates")
    parser.add_argument("--backend", required=True, help="the nxmndr directory of the matched backend git checkout")
    parser.add_argument("--ref", default="HEAD", help="backend commit (default HEAD)")
    parser.add_argument("--base-python", default=sys.executable, help="CPython 3.12 for the worker environment")
    parser.add_argument("--export-python", default=sys.executable, help="a Python with torch and onnx for the model")
    parser.add_argument("--worker-python", default="", help="reuse this worker environment instead of building one")
    parser.add_argument("--wire-python", default=sys.executable,
                        help="builder of the nxmndr-wire wheel (needs the setuptools refresh_wire_wheel.py pins)")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per QGIS start (bound only)")
    args = parser.parse_args(argv)

    scratch = os.path.realpath(args.scratch)
    if os.path.exists(scratch) and os.listdir(scratch):
        raise SystemExit(f"{scratch} is not empty; the simulation starts from a fresh directory")
    for sub in ("tmp", "logs", "work", "dist", "home"):
        os.makedirs(os.path.join(scratch, sub), exist_ok=True)
    logs = os.path.join(scratch, "logs")
    stamp = os.path.join(scratch, "stamp")
    open(stamp, "w").close()
    time.sleep(1.1)  # find -newer compares at one-second resolution on some filesystems
    env = base_env(scratch)
    summary = {"scratch": scratch, "checks": {}}

    # 1. plugin zip
    out = subprocess.run([sys.executable, "-B", os.path.join(REPO, "scripts", "build_plugin_zip.py"), "--out",
                          os.path.join(scratch, "dist")], capture_output=True, text=True, check=True)
    archive = out.stdout.strip().splitlines()[-1]
    summary["zip"] = archive

    # 2. isolated profile with the plugin installed from the zip and enabled
    profiles = os.path.join(scratch, "profiles")
    profile_dir = os.path.join(profiles, "profiles", PROFILE)
    for folder in ("qgis.org", "QGIS"):
        os.makedirs(os.path.join(profile_dir, folder))
        with open(os.path.join(profile_dir, folder, "QGIS3.ini"), "w") as fh:
            fh.write("\n".join(PROFILE_LINES) + "\n")
    plugins = os.path.join(profile_dir, "python", "plugins")
    os.makedirs(plugins)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(plugins)
    plugin_dir = os.path.join(plugins, "nxmndr_qgis")

    # 3. the wire wheel from the backend commit, then the host packages with QGIS's own Python
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import refresh_wire_wheel

    wire = refresh_wire_wheel.build(args.backend, args.ref, args.wire_python, os.path.join(scratch, "wire"))
    summary["wire_wheel"] = {"sha256": wire["sha256"], "builder_setuptools": wire["builder_setuptools"]}
    host_deps = os.path.join(scratch, "host-deps", "cpython-312-darwin")
    run(arm64([QGIS_PYTHON, "-B", os.path.join(REPO, "scripts", "install_host_deps.py"), "--wire-wheel", wire["path"]]),
        os.path.join(logs, "install_host_deps.log"), env=dict(env, NXMNDR_HOST_DEPS_DIR=host_deps), timeout=900)

    # 4. worker environment from the lock, through the installed plugin's installer
    top = subprocess.run(["git", "-C", args.backend, "rev-parse", "--show-toplevel"], capture_output=True,
                         text=True, check=True).stdout.strip()
    prefix = os.path.relpath(os.path.realpath(args.backend), os.path.realpath(top))
    commit = subprocess.run(["git", "-C", top, "rev-parse", "--verify", f"{args.ref}^{{commit}}"],
                            capture_output=True, text=True, check=True).stdout.strip()
    summary["backend_commit"] = commit
    export_dir = os.path.join(scratch, "backend-src")
    os.makedirs(export_dir)
    archive_bytes = subprocess.run(["git", "-C", top, "archive", "--format=tar", commit, prefix],
                                   capture_output=True, check=True).stdout
    import io

    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as tar:
        tar.extractall(export_dir, filter="data")
    worker_python = args.worker_python
    if not worker_python:
        venv = os.path.join(scratch, "worker-env")
        run(arm64([args.base_python, "-B", os.path.join(plugin_dir, "worker", "install_worker_env.py"),
                   "--python", args.base_python, "--nxmndr", os.path.join(export_dir, prefix), "--venv", venv]),
            os.path.join(logs, "install_worker_env.log"), env=env, timeout=2400)
        worker_python = os.path.join(venv, "bin", "python")
    summary["worker_python"] = worker_python

    # 5. tiny exported model and a loopback server from the worker environment
    model = os.path.join(scratch, "work", "tiny_first_band.onnx")
    run(arm64([args.export_python, "-B", "-c", EXPORT, model]), os.path.join(logs, "export_model.log"), env=env)
    server_env = dict(env, HOME=os.path.join(scratch, "home"), NXMNDR_CACHE_DIR=os.path.join(scratch, "server-cache"))
    server_log = open(os.path.join(logs, "server.log"), "w")
    server = subprocess.Popen(arm64([worker_python, "-E", "-s", "-B", "-c", SERVER, os.path.join(scratch, "server-models")]),
                              stdout=subprocess.PIPE, stderr=server_log, text=True, env=server_env)
    port = ""
    for line in server.stdout:  # skip the server's own log lines
        if line.startswith("RELEASE_SIM_PORT "):
            port = line.split()[1]
            break
    if not port:
        raise SystemExit("the loopback server did not report its port; see logs/server.log")
    import threading

    def drain():  # keep reading, or a full pipe would block the server's logging
        for line in server.stdout:
            server_log.write(line)
            server_log.flush()

    threading.Thread(target=drain, daemon=True).start()
    summary["server"] = {"pid": server.pid, "port": port}

    try:
        # 6. QGIS twice on the isolated profile
        results = {}
        for phase in ("run", "verify"):
            params = {
                "phase": phase, "result": os.path.join(scratch, f"result_{phase}.json"), "work": os.path.join(scratch, "work"),
                "model": model, "worker_python": worker_python, "remote_endpoint": f"127.0.0.1:{port}",
                "model_cache_dir": os.path.join(scratch, "model-cache"), "profile_dir": profile_dir,
                "job_timeout_s": 300, "load_wait_s": 60, "watchdog_s": args.timeout - 20,
            }
            params_path = os.path.join(scratch, f"params_{phase}.json")
            with open(params_path, "w") as fh:
                json.dump(params, fh, indent=2)
            qgis_env = dict(env, QT_QPA_PLATFORM="offscreen", QT_ENABLE_HIGHDPI_SCALING="0",
                            PYQGIS_STARTUP=os.path.join(HERE, "_release_install_driver.py"),
                            RELEASE_SIM_PARAMS=params_path, NXMNDR_HOST_DEPS_DIR=host_deps,
                            NXMNDR_CACHE_DIR=os.path.join(scratch, "worker-cache"))
            cmd = ["gtimeout", "-k", "10", str(args.timeout)] + arm64(
                [QGIS_BIN, "--nologo", "--profiles-path", profiles, "--profile", PROFILE])
            cmd[0] = shutil.which("gtimeout") or "gtimeout"
            with open(os.path.join(logs, f"qgis_{phase}.log"), "w") as fh:
                code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=qgis_env).returncode
            with open(params["result"]) as fh:
                results[phase] = json.load(fh)
            results[phase]["exit"] = code
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        server_log.close()
    summary["results"] = {k: {"ok": v.get("ok"), "exit": v.get("exit"), "errors": v.get("errors")} for k, v in results.items()}

    # 7. checks
    steps = results["run"].get("steps", {})
    checks = summary["checks"]
    checks["qgis_loaded_plugin_from_profile"] = str(steps.get("loaded", {}).get("module_file", "")).startswith(plugin_dir)
    checks["host_numpy_1_26_4"] = all(s.get("numpy") == EXPECTED_HOST_NUMPY for s in steps.values())
    # grpc, protobuf and the wire client are forbidden only on the load path: they are imported
    # at the first job. The never-in-host list plus rasterio, PIL and cv2 are forbidden always.
    load_steps = ("loaded", "settings_opened", "settings_persisted")
    checks["no_forbidden_modules"] = all(not s.get("forbidden_tiled") for s in steps.values()) \
        and all(not steps.get(name, {}).get("forbidden_load") for name in load_steps) and bool(steps)
    checks["wire_client_from_scratch_host_deps"] = str(steps.get("remote_job", {}).get("grpc_file", "")).startswith(host_deps)
    local, remote, cancelled = steps.get("local_job", {}), steps.get("remote_job", {}), steps.get("cancelled_job", {})
    checks["local_job_ok"] = local.get("terminal") == "result" and local.get("state_counts") == {"ok": local.get("tiles")} \
        and steps.get("local_output", {}).get("equal_to_reference") is True
    checks["remote_job_ok"] = remote.get("terminal") == "result" and remote.get("state_counts") == {"ok": remote.get("tiles")} \
        and steps.get("remote_output", {}).get("equal_to_reference") is True
    checks["local_worker_numpy_2"] = str(local.get("worker_numpy", "")).startswith("2.")
    checks["cancel_ok"] = cancelled.get("terminal") == "cancelled" and not cancelled.get("outputs") \
        and "cancelled" in cancelled.get("state_counts", {}) \
        and set(cancelled.get("state_counts", {})) <= {"cancelled", "ok"}
    checks["setting_persisted"] = results["verify"].get("steps", {}).get("persisted_settings", {}).get("worker_python") \
        == worker_python
    unloaded = steps.get("unloaded", {})
    checks["unload_released_everything"] = not unloaded.get("children") and "nxmndr_qgis" not in \
        unloaded.get("active", ["nxmndr_qgis"]) and unloaded.get("models_menu_present") is False
    summary["modules_left_after_unload"] = unloaded.get("plugin_modules")
    checks["both_qgis_starts_ok"] = all(v.get("ok") and v.get("exit") == 0 for v in results.values())
    ps = subprocess.run(["ps", "-A", "-o", "pid=,command="], capture_output=True, text=True).stdout
    own = {str(os.getpid()), str(os.getppid())}
    summary["stray_processes"] = [line.strip() for line in ps.splitlines()
                                  if scratch in line and "ps -A" not in line and line.split()[0] not in own]
    checks["no_stray_processes"] = not summary["stray_processes"]
    home = os.path.expanduser("~")
    watched = [QGIS_APP, os.path.join(home, "Library", "Application Support", "QGIS"),
               os.path.join(home, "Library", "Application Support", "nxmndr"),
               os.path.join(home, "Library", "Application Support", "Ultralytics"),
               os.path.join(home, ".cache", "nxmndr"), REPO]
    summary["writes_outside_scratch"] = changed_since(stamp, watched, scratch)
    checks["no_writes_outside_scratch"] = not summary["writes_outside_scratch"]
    summary["ok"] = all(checks.values())
    with open(os.path.join(scratch, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
