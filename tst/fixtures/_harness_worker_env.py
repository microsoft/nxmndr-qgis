# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Matched worker environment: built from the backend commit under test, cached by that commit.

Plan chunk 7: "Backend streaming contract tests and plugin headless tests must both run
against the matched backend artifact/commit." The dev venv's nxmndr is an editable install
of whatever checkout it was created from, so a test that starts a worker or server from it
runs that checkout, not ``--backend-root``. Every required test that starts a worker or a
server therefore uses the environment this module builds:

1. ``git archive`` of the backend commit (``HEAD`` of the repository that holds
   ``--backend-root``) into ``<cache>/<key>/backend``. A dirty working tree is recorded, not
   used: the environment is exactly the commit.
2. A copy of the plugin's ``worker/`` and ``src/`` into ``<cache>/<key>/plugin`` (pip builds
   in-tree; the copy keeps build files out of the checkout).
3. ``worker/install_worker_env.py --python <base> --nxmndr <export>/<backend relpath> --venv
   <cache>/<key>/venv`` (lock, nxmndr without dependencies, worker package, ``--check``,
   ``--warm-up``).
4. ``<cache>/<key>/build.json`` last: its presence marks a complete build.

``<key>`` is the first 12 hex digits of the backend commit and of a hash of the plugin's
``worker/`` tree, so a change to either gives a new environment.

Building downloads wheels from the package index, so it is a setup step, not a test: pytest
builds only with ``--build-worker-env``; otherwise a cache miss is a missing prerequisite.
CLI (the same code path): ``python tst/fixtures/_harness_worker_env.py build --backend-root
<backend>/nxmndr --cache <dir> [--base-python <cpython3.12>]``.

Standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
WORKER_DIR = os.path.join(REPO_ROOT, "worker")
BUILD_TIMEOUT_S = 1800  # bound only: a cold build took about 25 minutes (2026-09-27)
CACHE_ENV = "NXMNDR_TEST_WORKER_ENV_CACHE"
_SKIP_PARTS = frozenset({"__pycache__", "build", ".pytest_cache"})


class WorkerEnvError(RuntimeError):
    """The matched environment is missing, stale or could not be built."""


@dataclasses.dataclass(frozen=True)
class WorkerEnv:
    python: str
    venv: str
    key: str
    backend_commit: str
    backend_dirty: bool
    backend_src: str  # exported backend package directory (has src/nxmndr and tst/support)
    build: dict

    def manifest(self) -> dict:
        return {
            "worker_python": self.python,
            "worker_env_key": self.key,
            "backend_commit": self.backend_commit,
            "backend_working_tree_dirty": self.backend_dirty,
            "backend_src": self.backend_src,
            "worker_hash": self.build.get("worker_hash"),
            "built_utc": self.build.get("built_utc"),
            "check": self.build.get("check"),
        }


def default_cache_root() -> str:
    explicit = os.environ.get(CACHE_ENV)
    if explicit:
        return explicit
    if sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Caches")
    elif sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "nxmndr-qgis-harness", "worker-envs")


def _git(args, cwd) -> str:
    return subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, check=True, timeout=60).stdout.strip()


def backend_identity(backend_root: str) -> dict:
    """Commit, repository top level, package path inside it and dirty flag of ``backend_root``."""

    backend_root = os.path.realpath(backend_root)
    try:
        top = os.path.realpath(_git(["rev-parse", "--show-toplevel"], backend_root))
        commit = _git(["rev-parse", "HEAD"], backend_root)
        dirty = bool(_git(["status", "--porcelain", "--untracked-files=no", "--", "."], backend_root))
    except (OSError, subprocess.SubprocessError) as exc:
        raise WorkerEnvError(f"--backend-root {backend_root} is not inside a git checkout: {exc}") from exc
    return {"commit": commit, "top": top, "relpath": os.path.relpath(backend_root, top), "dirty": dirty}


def tree_hash(root: str) -> str:
    digest = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_PARTS and not d.endswith(".egg-info"))
        for name in sorted(filenames):
            if name.endswith((".pyc", ".pyo")):
                continue
            path = os.path.join(dirpath, name)
            digest.update(os.path.relpath(path, root).encode() + b"\0")
            with open(path, "rb") as fh:
                digest.update(hashlib.sha256(fh.read()).digest())
    return digest.hexdigest()


def cache_key(commit: str, worker_hash: str) -> str:
    return f"{commit[:12]}-{worker_hash[:12]}"


def _python_argv(python: str) -> list:
    # From an x86_64 (Rosetta) parent a universal interpreter starts as x86_64; force arm64.
    if sys.platform == "darwin" and platform.machine() == "arm64" and shutil.which("arch"):
        return ["arch", "-arm64", python]
    return [python]


def _load(entry: str, identity: dict) -> WorkerEnv | None:
    path = os.path.join(entry, "build.json")
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        build = json.load(fh)
    if not os.access(build.get("python", ""), os.X_OK):
        return None
    return WorkerEnv(
        python=build["python"],
        venv=build["venv"],
        key=os.path.basename(entry),
        backend_commit=build["backend_commit"],
        backend_dirty=identity["dirty"],
        backend_src=build["backend_src"],
        build=build,
    )


def find(backend_root: str, cache_root: str | None = None) -> WorkerEnv | None:
    """The cached environment for ``backend_root``'s commit and this plugin's worker tree, or None."""

    identity = backend_identity(backend_root)
    key = cache_key(identity["commit"], tree_hash(WORKER_DIR))
    root = os.path.abspath(cache_root or default_cache_root())
    return _load(os.path.join(root, key), identity) or _load(os.path.join(root, key + "-nolock"), identity)


@contextlib.contextmanager
def _exclusive(path: str):
    if os.name == "nt":  # Windows: msvcrt byte-range lock (UNVERIFIED: no Windows run)
        import msvcrt

        with open(path, "a+") as fh:
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def build(backend_root: str, cache_root: str | None = None, base_python: str | None = None, log=print,
          no_lock: bool = False) -> WorkerEnv:
    """Build (or reuse) the matched environment. Serialized across processes by a lock file.

    ``no_lock``: resolve from nxmndr's own pins (``install_worker_env.py --no-lock``) where the
    plugin has no lock for the platform (only ``macos-arm64-cp312`` exists); the key and
    ``build.json`` record it.
    """

    identity = backend_identity(backend_root)
    worker_hash = tree_hash(WORKER_DIR)
    cache_root = os.path.abspath(cache_root or default_cache_root())
    key = cache_key(identity["commit"], worker_hash) + ("-nolock" if no_lock else "")
    entry = os.path.join(cache_root, key)
    os.makedirs(cache_root, exist_ok=True)
    with _exclusive(entry + ".lock"):
        found = _load(entry, identity)
        if found is not None:
            log(f"worker env: cache hit {entry}")
            return found
        if os.path.exists(entry):
            log(f"worker env: removing incomplete build {entry}")
            shutil.rmtree(entry)
        os.makedirs(entry)
        export = os.path.join(entry, "backend")
        os.makedirs(export)
        archive = subprocess.run(["git", "-C", identity["top"], "archive", identity["commit"]], capture_output=True, check=True, timeout=300)
        subprocess.run(["tar", "-x", "-C", export], input=archive.stdout, check=True, timeout=300)
        backend_src = os.path.join(export, identity["relpath"])
        plugin = os.path.join(entry, "plugin")
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "build", "*.egg-info")
        shutil.copytree(WORKER_DIR, os.path.join(plugin, "worker"), ignore=ignore)
        shutil.copytree(os.path.join(REPO_ROOT, "src"), os.path.join(plugin, "src"), ignore=ignore)
        venv = os.path.join(entry, "venv")
        base = base_python or sys.executable
        cmd = _python_argv(sys.executable) + [
            os.path.join(plugin, "worker", "install_worker_env.py"),
            "--python", base, "--nxmndr", backend_src, "--venv", venv,
        ] + (["--no-lock"] if no_lock else [])
        env = dict(os.environ)
        for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PIP_REQUIRE_VIRTUALENV"):
            env.pop(name, None)
        env["PIP_CACHE_DIR"] = os.path.join(cache_root, "pip-cache")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        log(f"worker env: building {entry} (backend {identity['commit'][:12]}, worker {worker_hash[:12]})")
        with open(os.path.join(entry, "build.log"), "w") as out:
            proc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, timeout=BUILD_TIMEOUT_S, cwd=entry)
        if proc.returncode != 0:
            raise WorkerEnvError(f"install_worker_env.py exited {proc.returncode}; see {os.path.join(entry, 'build.log')}")
        python = os.path.join(venv, "bin", "python") if sys.platform != "win32" else os.path.join(venv, "Scripts", "python.exe")
        mismatch = verify(python, backend_src)
        if mismatch:
            raise WorkerEnvError(f"built environment does not match the backend export: {mismatch}")
        record = {
            "python": python,
            "venv": venv,
            "backend_commit": identity["commit"],
            "backend_relpath": identity["relpath"],
            "backend_src": backend_src,
            "worker_hash": worker_hash,
            "base_python": base,
            "lock": "none (--no-lock: nxmndr's own pins)" if no_lock else "worker/locks (platform lock)",
            "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "check": "install_worker_env.py --check passed",
        }
        tmp = os.path.join(entry, "build.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(record, fh, indent=2)
        os.replace(tmp, os.path.join(entry, "build.json"))
        return _load(entry, identity)


def export_backend(backend_root: str, cache_root: str | None = None) -> str:
    """``git archive`` of the backend commit (cached by commit); returns its package directory.

    Used to check an interpreter given by ``NXMNDR_TEST_WORKER_PYTHON`` and to reach the
    backend's ``tst/support`` doubles at exactly that commit.
    """

    identity = backend_identity(backend_root)
    cache_root = os.path.abspath(cache_root or default_cache_root())
    target = os.path.join(cache_root, f"src-{identity['commit'][:12]}")
    package = os.path.join(target, identity["relpath"])
    os.makedirs(cache_root, exist_ok=True)
    with _exclusive(target + ".lock"):
        if not os.path.isfile(os.path.join(target, ".complete")):
            if os.path.exists(target):
                shutil.rmtree(target)
            os.makedirs(target)
            archive = subprocess.run(["git", "-C", identity["top"], "archive", identity["commit"]],
                                     capture_output=True, check=True, timeout=300)
            subprocess.run(["tar", "-x", "-C", target], input=archive.stdout, check=True, timeout=300)
            open(os.path.join(target, ".complete"), "w").close()
    return package


def resolve(backend_root: str | None, *, cache_root: str | None = None, explicit_python: str = "",
            allow_build: bool = False, log=print):
    """``(WorkerEnv or None, reason)`` for this session. Never falls back to another interpreter.

    - ``explicit_python`` (``NXMNDR_TEST_WORKER_PYTHON``): accepted only when its installed
      nxmndr equals the backend commit's ``src/nxmndr`` file by file (the dev venv's editable
      install of another checkout is refused).
    - otherwise the cached environment for the backend commit and this worker tree, built
      first when ``allow_build`` (``--build-worker-env``; needs the package index).
    """

    if not backend_root:
        return None, "no --backend-root: the matched worker environment cannot be built or checked"
    try:
        identity = backend_identity(backend_root)
        if explicit_python:
            package = export_backend(backend_root, cache_root)
            mismatch = verify(explicit_python, package)
            if mismatch:
                return None, (f"NXMNDR_TEST_WORKER_PYTHON={explicit_python} is not the matched worker for backend "
                              f"{identity['commit'][:12]}: {mismatch}")
            build_record = {"python": explicit_python, "check": "explicit NXMNDR_TEST_WORKER_PYTHON, verified"}
            return WorkerEnv(python=explicit_python, venv=os.path.dirname(os.path.dirname(explicit_python)),
                             key="explicit", backend_commit=identity["commit"], backend_dirty=identity["dirty"],
                             backend_src=package, build=build_record), ""
        found = find(backend_root, cache_root)
        if found is None and allow_build:
            found = build(backend_root, cache_root, log=log)
        if found is None:
            key = cache_key(identity["commit"], tree_hash(WORKER_DIR))
            return None, (f"no matched worker environment for backend {identity['commit'][:12]} in "
                          f"{os.path.abspath(cache_root or default_cache_root())} (key {key}); build it with "
                          f"'python tst/fixtures/_harness_worker_env.py build --backend-root {backend_root}' "
                          "or pass --build-worker-env")
        return found, ""
    except (WorkerEnvError, OSError, subprocess.SubprocessError) as exc:
        return None, f"matched worker environment unavailable: {exc}"


def verify(python: str, backend_src: str) -> str:
    """'' when ``python``'s installed nxmndr equals ``backend_src/src/nxmndr`` file by file, else why not.

    Catches the dev venv (editable install of another checkout) and stale environments.
    """

    probe = "import json, os, nxmndr; print(json.dumps(os.path.dirname(os.path.realpath(nxmndr.__file__))))"
    try:
        out = subprocess.run(_python_argv(python) + ["-E", "-s", "-B", "-c", probe], capture_output=True, text=True, timeout=120)
        installed = json.loads(out.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return f"{python} cannot import nxmndr in isolated mode"
    source = os.path.join(backend_src, "src", "nxmndr")

    def py_files(root):
        found = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for name in filenames:
                if name.endswith(".py"):
                    path = os.path.join(dirpath, name)
                    with open(path, "rb") as fh:
                        found[os.path.relpath(path, root)] = hashlib.sha256(fh.read()).hexdigest()
        return found

    want, have = py_files(source), py_files(installed)
    if want == have:
        return ""
    differ = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    return f"nxmndr at {installed} differs from {source} in {len(differ)} files (first: {differ[:3]})"


_VERSIONS_PROBE = (
    "import importlib.metadata as m, json, platform, sys\n"
    "def v(n):\n"
    "    try:\n        return m.version(n)\n    except m.PackageNotFoundError:\n        return None\n"
    "print(json.dumps({'python': sys.version.split()[0], 'machine': platform.machine(), "
    "'packages': {n: v(n) for n in ('nxmndr', 'nxmndr-qgis-worker', 'numpy', 'torch', 'onnxruntime', "
    "'grpcio', 'protobuf', 'transformers', 'openai', 'pillow', 'opencv-python-headless')}}))"
)


def worker_versions(python: str) -> dict:
    """Installed versions in the worker environment (distribution metadata only; nothing heavy is imported)."""

    try:
        out = subprocess.run(_python_argv(python) + ["-E", "-s", "-B", "-c", _VERSIONS_PROBE],
                             capture_output=True, text=True, timeout=120)
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        return {"error": str(exc)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build or show the matched worker environment")
    parser.add_argument("action", choices=["build", "show"])
    parser.add_argument("--backend-root", required=True)
    parser.add_argument("--cache", default=None, help=f"cache root (default ${CACHE_ENV} or the user cache directory)")
    parser.add_argument("--base-python", default=None, help="base CPython 3.12 for the venv (default: this interpreter)")
    parser.add_argument("--no-lock", action="store_true", help="no platform lock: resolve from nxmndr's own pins")
    args = parser.parse_args(argv)
    if args.action == "show":
        found = find(args.backend_root, args.cache)
        print(json.dumps(found.manifest() if found else None, indent=2))
        return 0 if found else 1
    env = build(args.backend_root, args.cache, args.base_python, no_lock=args.no_lock)
    print(json.dumps(env.manifest(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
