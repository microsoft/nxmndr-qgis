# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Create the isolated worker environment for the nxmndr QGIS plugin.

    python worker/install_worker_env.py --python <cpython> --nxmndr <nxmndr checkout or wheel>

Run it with any Python; ``--python`` names the base interpreter for the new virtual
environment: a CPython whose platform has a lock (``worker/locks/<os>-<arch>-cp<XY>.txt``).
The environment must not see QGIS: a base that can import ``qgis`` is accepted only when a
venv made from it cannot (Debian and Ubuntu's system python3 sees QGIS's bindings through
dist-packages, which a venv without system site-packages does not; QGIS's macOS bundle Python
does not even start in isolated mode). Steps:

1. ``<python> -m venv <dir>``
2. install this platform's lock, wheels only (except the pinned packages in ``SOURCE_ONLY``,
   which PyPI publishes only as source); a lock that pins PyTorch CPU builds (``+cpu``) gets the
   PyTorch CPU index, the only index that serves them
3. install nxmndr from the given path, without dependencies (the lock has them)
4. install the worker package (this directory), without dependencies
5. run the worker's ``--check`` probe against the plugin's contracts
6. warm up: start the worker's gRPC service once and stop it (``--warm-up``), with the
   environment variables the plugin gives the worker, so that the plugin's first start is
   not the first load of the environment's libraries and finds the font cache matplotlib
   builds in the home directory

``--no-lock`` replaces steps 2 and 3 by the manifest (``requirements-worker.txt``, nxmndr from
the given path) resolved by pip: for a platform without a lock, and to freeze a new one.

``--with-yolo`` adds ``requirements-yolo.txt`` to step 2 (with ``--no-lock``: to the manifest):
Ultralytics, for local YOLO models, and the packages that only it requires, all pinned. The
license of Ultralytics is AGPL-3.0, so the manifest and the locks do not have it and it is
installed only on request.

It prints the environment's Python at the end: set Settings > Runtime > Worker Python
to it. ``--dry-run`` prints the plan without changing anything. Nothing is installed
into QGIS, and QGIS's own packages are never touched.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# The plugin package: src/ in a source checkout; in an installed plugin zip, worker/ sits
# inside the plugin directory itself (scripts/build_plugin_zip.py).
PLUGIN = os.path.join(REPO, "src") if os.path.isdir(os.path.join(REPO, "src", "contracts")) else REPO
CONTRACTS_DIR = os.path.join(PLUGIN, "contracts")
sys.path.insert(0, PLUGIN)

import host_deps  # noqa: E402  (same per-user data root as the host dependencies)

MANIFEST = os.path.join(HERE, "requirements-worker.txt")
# PyTorch's CPU-only wheels (torch==X+cpu) are published only on this index, not on PyPI.
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
# Locked packages that PyPI publishes only as a source archive; pip builds them (pure Python).
# antlr4-python3-runtime: omegaconf 2.3 and hydra-core 1.3 (torchgeo's dependency lightly) pin
# 4.9.*, and 4.9.3 has no wheel.
SOURCE_ONLY = ("antlr4-python3-runtime",)
# What --with-yolo adds: Ultralytics (license AGPL-3.0) and the packages only it requires,
# pinned. Never part of the manifest or the locks.
YOLO_REQUIREMENTS = os.path.join(HERE, "requirements-yolo.txt")
# Bound of the warm-up step. The slowest cold first start measured was 97 s (CPU and disk
# throttled); 600 s leaves room for slower disks and still ends an install whose service hangs.
WARM_UP_TIMEOUT_S = 600.0


def _worker_env() -> dict:
    """The environment the plugin gives the worker: the runtime's scrub (stdlib-only module, loaded by file).

    Run from inside QGIS, the parent environment carries QGIS's PYTHONPATH/PYTHONHOME
    and library paths; none of that may reach the new environment's interpreters.
    """

    import importlib.util

    path = os.path.join(PLUGIN, "runtime", "environment.py")
    spec = importlib.util.spec_from_file_location("_nxmndr_runtime_environment", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module.build_worker_env(os.environ).env


def _scrubbed_env() -> dict:
    """``_worker_env`` plus PIP_*, for the steps that run pip."""

    env = _worker_env()
    env.update({k: v for k, v in os.environ.items() if k.startswith("PIP_")})
    return env

PROBE = (
    "import importlib.util, json, os, platform, sys; print(json.dumps({"
    "'version': list(sys.version_info[:3]), 'implementation': sys.implementation.name, "
    "'prefix': os.path.realpath(sys.prefix), 'machine': platform.machine().lower(), "
    "'platform': sys.platform, 'qgis': importlib.util.find_spec('qgis') is not None}))"
)


def lane_name(info: dict) -> str:
    os_name = {"darwin": "macos", "win32": "windows"}.get(info["platform"], "linux")
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(info["machine"], info["machine"])
    major, minor = info["version"][:2]
    return f"{os_name}-{machine}-cp{major}{minor}"


def lock_pins_cpu_builds(lock: str) -> bool:
    """True when the lock pins a PyTorch CPU build (a ``+cpu`` local version)."""

    with open(lock, encoding="utf-8") as fh:
        return any("+cpu" in line.split("#", 1)[0] for line in fh)


def lock_source_only(lock: str) -> list:
    """The packages of ``SOURCE_ONLY`` that the lock pins."""

    with open(lock, encoding="utf-8") as fh:
        pinned = {line.split("#", 1)[0].split("==", 1)[0].strip().lower() for line in fh}
    return [name for name in SOURCE_ONLY if name in pinned]


def manifest_requirements(nxmndr: str) -> list:
    """The worker manifest's requirements, with nxmndr taken from ``nxmndr`` (keeping its extras)."""

    with open(MANIFEST, encoding="utf-8") as fh:
        roots = [line.split("#", 1)[0].strip() for line in fh]
    out = []
    for root in filter(None, roots):
        match = re.match(r"nxmndr(\[[^\]]*\])?(?![\w.-])", root)
        out.append(os.path.abspath(nxmndr) + (match.group(1) or "") if match else root)
    return out


def default_venv(info: dict) -> str:
    root = os.path.dirname(host_deps.base_dir())  # <data root>/nxmndr
    return os.path.join(root, "worker-env", lane_name(info))


def venv_python(venv: str, platform_name: str) -> str:
    if platform_name == "win32":
        return os.path.join(venv, "Scripts", "python.exe")
    return os.path.join(venv, "bin", "python")


def plan(args, info: dict):
    lane = lane_name(info)
    venv = os.path.abspath(args.venv or default_venv(info))
    lock = args.lock or os.path.join(HERE, "locks", f"{lane}.txt")
    vpy = venv_python(venv, info["platform"])
    pip = [vpy, "-E", "-s", "-m", "pip", "install", "--disable-pip-version-check"]
    steps = [[args.python, "-E", "-s", "-m", "venv", venv]]
    yolo = ["-r", YOLO_REQUIREMENTS] if args.with_yolo else []
    if args.no_lock:
        steps.append(pip + manifest_requirements(args.nxmndr) + yolo)
    else:
        index = ["--extra-index-url", TORCH_CPU_INDEX] if os.path.isfile(lock) and lock_pins_cpu_builds(lock) else []
        source = [f"--no-binary={name}" for name in lock_source_only(lock)] if os.path.isfile(lock) else []
        steps.append(pip + ["--only-binary=:all:"] + source + index + ["-r", lock] + yolo)
        steps.append(pip + ["--no-deps", os.path.abspath(args.nxmndr)])
    steps.append(pip + ["--no-deps", HERE])
    steps.append([vpy, "-E", "-s", "-m", "nxmndr_worker", "--check", "--contracts-dir", CONTRACTS_DIR])
    # The plugin's interpreter flags (runtime.launch.INTERPRETER_FLAGS without -u, which only
    # unbuffers the protocol): -B, so nothing is written next to the plugin's contracts.
    steps.append([vpy, "-E", "-s", "-B", "-m", "nxmndr_worker", "--warm-up", "--contracts-dir", CONTRACTS_DIR])
    return venv, vpy, lock, steps


def probe(python: str, env: dict) -> dict:
    """``PROBE``'s facts for ``python`` run in isolated mode; raises on failure (with its stderr)."""

    proc = subprocess.run([python, "-E", "-s", "-c", PROBE], capture_output=True, text=True, timeout=60, env=env)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError(proc.stderr or str(exc)) from exc


def venv_sees_qgis(python: str, env: dict) -> bool:
    """Whether a venv made from ``python`` the way step 1 makes one can import qgis.

    Made in a temporary directory without pip (offline, a fraction of a second), so a dry run
    changes nothing and a refusal comes before any download.
    """

    with tempfile.TemporaryDirectory(prefix="nxmndr-worker-probe-") as tmp:
        venv = os.path.join(tmp, "venv")
        subprocess.run([python, "-E", "-s", "-m", "venv", "--without-pip", venv], check=True, capture_output=True,
                       timeout=120, env=env)
        return bool(probe(venv_python(venv, sys.platform), env)["qgis"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python", required=True,
                        help="base CPython for the new environment, with a lock for its platform (not QGIS's)")
    parser.add_argument("--nxmndr", required=True, help="path to the nxmndr backend checkout (with pyproject.toml) or wheel")
    parser.add_argument("--venv", default="", help="environment directory (default: per-user data directory)")
    parser.add_argument("--lock", default="", help="lock file (default: worker/locks/<os>-<arch>-cp<XY>.txt)")
    parser.add_argument("--no-lock", action="store_true",
                        help="resolve the manifest (requirements-worker.txt) instead of a lock (unverified platforms)")
    parser.add_argument("--with-yolo", action="store_true",
                        help="also install Ultralytics (license AGPL-3.0; pins in requirements-yolo.txt) for "
                             "local YOLO models; not installed without this option")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    args = parser.parse_args(argv)

    env = _scrubbed_env()
    worker_env = _worker_env()
    try:
        info = probe(args.python, env)
    except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
        lines = str(exc).strip().splitlines()
        tail = " | ".join([line.strip() for line in lines if "Error" in line] or lines[-2:])
        print(f"error: {args.python} does not run in isolated mode (-E -s): {tail}. The worker needs a "
              "standalone CPython; QGIS's Python cannot run without QGIS's own PYTHONHOME.", file=sys.stderr)
        return 2
    if info["implementation"] != "cpython":
        print(f"error: {args.python} is {info['implementation']} {'.'.join(map(str, info['version']))}; "
              "the worker locks are for CPython.", file=sys.stderr)
        return 2
    if info["qgis"]:
        try:
            isolated = not venv_sees_qgis(args.python, env)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            print(f"error: {args.python} can import qgis and a venv of it could not be probed: {exc}", file=sys.stderr)
            return 2
        if not isolated:
            print(f"error: {args.python} is QGIS's Python (a venv of it still imports qgis). The worker needs "
                  "its own environment; pass a separate CPython.", file=sys.stderr)
            return 2
        print(f"note        : {args.python} can import qgis (system site-packages); a venv of it cannot, so it "
              "is used as the base")
    if not os.path.exists(args.nxmndr):
        print(f"error: nxmndr source {args.nxmndr} does not exist", file=sys.stderr)
        return 2

    venv, vpy, lock, steps = plan(args, info)
    if not args.no_lock and not os.path.isfile(lock):
        print(f"error: no lock for this platform ({lane_name(info)}): {lock}. Verify an environment with "
              "--no-lock, then record one with worker/freeze_lock.py.", file=sys.stderr)
        return 2
    print(f"base python : {args.python} ({info['implementation']} {'.'.join(map(str, info['version']))})")
    print(f"environment : {venv}")
    print(f"lock        : {'none (--no-lock)' if args.no_lock else lock}")
    if args.with_yolo:
        print(f"yolo        : {YOLO_REQUIREMENTS} (--with-yolo: Ultralytics, license AGPL-3.0)")
    check, warm = steps[-2:]
    for step in steps:
        print("$ " + shlex.join(step))
        if not args.dry_run:
            # The check and the warm-up run from inside the environment: with -m, the working
            # directory is sys.path[0], and a source checkout there would shadow the installed worker.
            # The warm-up gets exactly the plugin's worker environment: the caches it builds are
            # found by HOME and the cache variables.
            if step is warm:
                # The warm-up loads no model: a scratch model cache keeps it from creating the
                # default cache directory when the user has chosen another one.
                with tempfile.TemporaryDirectory(prefix="nxmndr-warm-up-") as cache:
                    try:
                        result = subprocess.run(step + ["--model-cache-dir", cache], env=worker_env, cwd=venv,
                                                timeout=WARM_UP_TIMEOUT_S)
                    except subprocess.TimeoutExpired:
                        print(f"error: the warm-up did not finish within {WARM_UP_TIMEOUT_S:.0f} s",
                              file=sys.stderr)
                        return 1
            else:
                result = subprocess.run(step, env=env, cwd=venv if step is check else None)
            if result.returncode != 0:
                print(f"error: step failed with exit code {result.returncode}", file=sys.stderr)
                return result.returncode
    print(f"Worker Python: {vpy}")
    print("Set Settings > Runtime > Worker Python to that path.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
