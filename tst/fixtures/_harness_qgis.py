# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""pytest-side control of the headless QGIS harness.

pytest runs in a separate interpreter (the dev/test venv on macOS: pristine QGIS ships no
pytest, and its standalone Python cannot load grpcio from outside the bundle). Every
QGIS check runs in a fresh QGIS application process started by
``tst/integration/headless/run_qgis_offscreen.sh`` with ``pyqgis_driver.py`` as
PYQGIS_STARTUP. The driver records facts in ``RUN_DIR/result.json``; tests assert on them.

Profiles: every run gets a fresh profile ``RUN_DIR/profiles/profiles/harness`` (``profile=ISOLATED``,
the default). ``write_isolated_profile`` writes the keychain lines into its QGIS3.ini and QGIS4.ini
before QGIS first starts (plan revisions 7 and 8: without them QGIS 3.44 stores a random master
password in the login keychain and hangs offscreen). A scenario that needs the authentication system sets the
known test master password itself (``pyqgis_driver.scenario_auth_master_password``). The user's
existing ``blank`` profile remains a documented fallback (``profile="blank"``).

Start mode (rebuild-wave5-code-review.md W6; pyqgis_driver module docstring): ``driver_mode``
``sync`` runs the scenarios inside the startup script (QGIS 3), ``deferred`` from QGIS's event
loop after its startup (QGIS 4, whose startup crashes when a layer is added earlier), ``auto``
(default, or ``NXMNDR_TEST_QGIS_DRIVER_MODE`` / ``--qgis-driver-mode``) picks deferred for
QGIS 4 and later. A deferred run starts QGIS with ``--noplugins``: in sync mode QGIS never
reaches its plugin loading, so a deferred run loads no plugin either. ``RUN_MODES`` keeps each
run's requested and recorded mode for the session manifest.
"""

from __future__ import annotations

import functools
import json
import os
import plistlib
import re
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass, field

import _harness_hygiene as hygiene

HERE = os.path.dirname(os.path.abspath(__file__))
TST = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(TST)
SRC = os.path.join(REPO_ROOT, "src")
HEADLESS = os.path.join(TST, "integration", "headless")
RUNNER = os.path.join(HEADLESS, "run_qgis_offscreen.sh")
DRIVER = os.path.join(HEADLESS, "pyqgis_driver.py")

MACOS_QGIS = "/Applications/QGIS.app/Contents/MacOS/QGIS"
PLUGIN_PACKAGE = "nxmndr_qgis"
ISOLATED = "isolated"  # profile sentinel: a fresh profile inside the run directory
ISOLATED_PROFILE_NAME = "harness"
# QGIS 3.44 reads these at startup and at the first setMasterPassword (plan revision 7).
KEYCHAIN_LINES = hygiene.KEYCHAIN_LINES
# QSettings folder of a profile: organization domain on macOS, organization name elsewhere
# (Linux QGIS/ verified on 3.44.15 and 4.2.3, ci-linux-smoke facts [4], [9]).
PROFILE_INI_DIRS = ("qgis.org", "QGIS")
# The settings file inside it is <QgsApplication::QGIS_APPLICATION_NAME>.ini: QGIS3 on 3.x, QGIS4 on
# 4.x (@final-4_2_3; verified on Linux, ci-linux-smoke interface [1]). Both are written.
PROFILE_INI_APPS = ("QGIS3", "QGIS4")
# The NumPy each lane's QGIS build ships (rebuild-wave5-code-review.md W6): the declared expectation by
# QGIS major version, and the exact version measured on each verified lane (HARNESS.md section 2: QGIS
# 3.44.9 on macOS and 3.44.15 in qgis/qgis ltr-noble ship 1.26.4; QGIS 4.2.3 in 4.2.3-trixie ships 2.2.4).
HOST_NUMPY_BY_QGIS_MAJOR = {3: "1.", 4: "2."}
HOST_NUMPY_MEASURED = {(3, 44, 9): "1.26.4", (3, 44, 15): "1.26.4", (4, 2, 3): "2.2.4"}
DRIVER_MODES = ("auto", "sync", "deferred")
DRIVER_MODE_ENV = "NXMNDR_TEST_QGIS_DRIVER_MODE"
RUN_MODES: list = []  # one record per run_qgis call (the session manifest's "qgis_driver")


def default_qgis_bin() -> str | None:
    if sys.platform == "darwin":
        return MACOS_QGIS if os.path.exists(MACOS_QGIS) else None
    return shutil.which("qgis")


@functools.lru_cache(maxsize=None)
def qgis_version_int(qgis_bin: str) -> int | None:
    """``Qgis.QGIS_VERSION_INT`` of a QGIS executable without starting it, or None when unknown.

    macOS: the bundle's ``Info.plist`` (``CFBundleShortVersionString``). Elsewhere: ``qgis.core``
    imported by the system ``python3`` with the bindings directory of the executable's prefix, as
    run_qgis_offscreen.sh finds it (QGIS 4 Debian packages install the bindings only there).
    """

    real = os.path.realpath(qgis_bin)
    if sys.platform == "darwin":
        try:
            with open(os.path.join(os.path.dirname(os.path.dirname(real)), "Info.plist"), "rb") as fh:
                version = str(plistlib.load(fh).get("CFBundleShortVersionString", ""))
            major, minor, patch = (int(part) for part in version.split(".")[:3])
        except (OSError, ValueError, plistlib.InvalidFileException):
            return None
        return major * 10000 + minor * 100 + patch
    python = shutil.which("python3")
    if not python:
        return None
    share = os.path.join(os.path.dirname(os.path.dirname(real)), "share", "qgis", "python")
    extra = {"QT_QPA_PLATFORM": "offscreen"}
    if os.path.isdir(os.path.join(share, "qgis")):
        extra["PYTHONPATH"] = share
    try:
        proc = subprocess.run([python, "-B", "-c", "from qgis.core import Qgis; print(Qgis.QGIS_VERSION_INT)"],
                              capture_output=True, text=True, timeout=120, env=hygiene.subprocess_env(extra))
        return int(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def host_numpy_problems(qgis_version: str, numpy_version: str) -> list:
    """Why ``numpy_version`` (loaded in QGIS ``qgis_version``, e.g. ``3.44.9-Solothurn``) is not the NumPy
    that lane's QGIS build ships; [] when it is."""

    match = re.match(r"(\d+)\.(\d+)\.(\d+)", str(qgis_version))
    if not match:
        return [f"cannot read the QGIS version {qgis_version!r}"]
    version = tuple(int(part) for part in match.groups())
    prefix = HOST_NUMPY_BY_QGIS_MAJOR.get(version[0])
    if prefix is None:
        return [f"no declared host NumPy for QGIS {qgis_version}"]
    problems = []
    if not str(numpy_version).startswith(prefix):
        problems.append(f"host NumPy {numpy_version} in QGIS {qgis_version}: QGIS {version[0]} builds ship {prefix}x")
    measured = HOST_NUMPY_MEASURED.get(version)
    if measured and numpy_version != measured:
        problems.append(f"host NumPy {numpy_version} in QGIS {qgis_version}: this lane's build ships {measured}")
    return problems


def resolve_driver_mode(requested: str, qgis_bin: str) -> str:
    """The mode a job asks for: ``sync`` or ``deferred``, or ``auto`` when the QGIS version is unknown
    (the driver then decides from the running QGIS, without ``--noplugins``)."""

    if requested not in DRIVER_MODES:
        raise ValueError(f"driver_mode must be one of {DRIVER_MODES}, got {requested!r}")
    if requested != "auto":
        return requested
    version = qgis_version_int(qgis_bin)
    if version is None:
        return "auto"
    return "deferred" if version >= 40000 else "sync"


def _ignore_caches(_dir, names):
    return [n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))]


def stage_harness_lib(run_dir: str) -> str:
    """Copy ``contracts`` and the hygiene module into RUN_DIR/harness_lib for the driver."""

    lib = os.path.join(run_dir, "harness_lib")
    os.makedirs(lib, exist_ok=True)
    shutil.copytree(os.path.join(SRC, "contracts"), os.path.join(lib, "contracts"), ignore=_ignore_caches, dirs_exist_ok=True)
    shutil.copy2(os.path.join(HERE, "_harness_hygiene.py"), lib)
    return lib


def write_isolated_profile(profiles_root: str, name: str = ISOLATED_PROFILE_NAME) -> str:
    """Create ``profiles_root/profiles/<name>`` with the keychain lines; return the profile directory.

    Must run before QGIS first starts the profile. Refuses to touch an existing profile.
    """

    profile_dir = os.path.join(profiles_root, "profiles", name)
    if os.path.exists(profile_dir):
        raise FileExistsError(f"profile {profile_dir} already exists; isolated profiles are fresh per run")
    for folder in PROFILE_INI_DIRS:
        os.makedirs(os.path.join(profile_dir, folder))
        for app in PROFILE_INI_APPS:
            with open(os.path.join(profile_dir, folder, f"{app}.ini"), "w") as fh:
                fh.write("\n".join(hygiene.PROFILE_LINES) + "\n")  # keychain lines plus QGIS's own network off
    return profile_dir


def profile_auth_state(profile_dir: str) -> dict:
    """Read-only facts about a profile's authentication database and settings (no secrets).

    ``auth_pass_rows`` is the number of stored master-password hashes (the row QGIS writes when
    a master password is set); the hash itself is never read.
    """

    state = {"auth_db_exists": False, "auth_pass_rows": None, "ini_keychain_lines": {},
             "ini_generated_random_password": {}}
    db = os.path.join(profile_dir, "qgis-auth.db")
    if os.path.isfile(db):
        state["auth_db_exists"] = True
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            state["auth_tables"] = sorted(tables)
            if "auth_pass" in tables:
                state["auth_pass_rows"] = con.execute("SELECT count(*) FROM auth_pass").fetchone()[0]
        finally:
            con.close()
    for folder in PROFILE_INI_DIRS:
        inis = [os.path.join(profile_dir, folder, f"{app}.ini") for app in PROFILE_INI_APPS]
        inis = [ini for ini in inis if os.path.isfile(ini)]
        if inis:
            found = set()
            for ini in inis:  # QGIS writes the file of its own major version; a line counts in either
                with open(ini, errors="replace") as fh:
                    found |= hygiene.ini_lines_by_section(fh.read())
            state["ini_keychain_lines"][folder] = {
                f"[{section}] {line}": (section, line) in found for section, line in hygiene.KEYCHAIN_REQUIRED
            }
            state["ini_generated_random_password"][folder] = any(
                line == "using-generated-random-password=true" for _section, line in found
            )
            state.setdefault("ini_offline_lines", {})[folder] = all(pair in found for pair in hygiene.OFFLINE_REQUIRED)
            state.setdefault("news_feed_fetched", {})[folder] = _news_feed_fetched(found)
    return state


def _news_feed_fetched(found) -> bool:
    """True when QGIS stored news-feed results (a fetch from feed.qgis.org happened)."""

    return any(section == "app" and line.startswith("news-feed\\") and ("last-fetch-time" in line or "\\entries\\" in line)
               for section, line in found)


def settings_news_feed_fetched(settings_dir: str) -> bool:
    """The same check on every INI file under the driver's redirected settings directory."""

    for dirpath, _dirs, files in os.walk(settings_dir):
        for name in files:
            if name.endswith(".ini"):
                with open(os.path.join(dirpath, name), errors="replace") as fh:
                    if _news_feed_fetched(hygiene.ini_lines_by_section(fh.read())):
                        return True
    return False


def stage_plugin(plugins_dir: str, package: str = PLUGIN_PACKAGE, src: str | None = None) -> str:
    """Copy the plugin source into ``plugins_dir/package`` the way an installed plugin looks.

    A copy, not a symlink, so QGIS never writes into the worktree. The root ``metadata.txt``
    is added when the package has none (chunk 8 moves it into the package). The source is
    ``src``, else ``NXMNDR_TEST_PLUGIN_SRC`` (another plugin tree: a candidate patch, an
    unpacked release), else this repository's ``src/``.
    """

    src = src or os.environ.get("NXMNDR_TEST_PLUGIN_SRC") or SRC
    target = os.path.join(plugins_dir, package)
    shutil.copytree(src, target, ignore=_ignore_caches, dirs_exist_ok=True)
    metadata = os.path.join(REPO_ROOT, "metadata.txt")
    if not os.path.exists(os.path.join(target, "metadata.txt")) and os.path.exists(metadata):
        shutil.copy2(metadata, target)
    return target


def build_plugin_zip(zip_path: str, package: str = PLUGIN_PACKAGE, src: str | None = None) -> str:
    """The packaged plugin: ``<package>/`` with the plugin sources and ``metadata.txt`` at its root.

    The layout QGIS's plugin installer expects (a zip whose single top-level folder is the plugin
    package). Bytecode caches are left out. Chunk 8 owns the release packaging; this is the
    harness's own build of the same tree for the install test.
    """

    import zipfile

    src = src or os.environ.get("NXMNDR_TEST_PLUGIN_SRC") or SRC
    metadata = os.path.join(src, "metadata.txt")
    if not os.path.exists(metadata):
        metadata = os.path.join(REPO_ROOT, "metadata.txt")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for name in sorted(filenames):
                if name.endswith((".pyc", ".pyo")):
                    continue
                path = os.path.join(dirpath, name)
                zf.write(path, os.path.join(package, os.path.relpath(path, src)))
        if not os.path.exists(os.path.join(src, "metadata.txt")):
            zf.write(metadata, os.path.join(package, "metadata.txt"))
    return zip_path


def install_plugin_zip(profile_dir: str, zip_path: str, package: str = PLUGIN_PACKAGE) -> str:
    """Install a plugin zip into a profile the way QGIS's installer does: unpack into
    ``<profile>/python/plugins`` and enable it (``[PythonPlugins] <package>=true``)."""

    import zipfile

    plugins = os.path.join(profile_dir, "python", "plugins")
    os.makedirs(plugins, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(plugins)
    for folder in PROFILE_INI_DIRS:
        for app in PROFILE_INI_APPS:
            ini = os.path.join(profile_dir, folder, f"{app}.ini")
            if os.path.exists(ini):
                with open(ini, "a") as fh:
                    fh.write(f"\n[PythonPlugins]\n{package}=true\n")
    return os.path.join(plugins, package)


@dataclass
class QgisRun:
    returncode: int
    run_dir: str
    result: dict | None
    stderr: str = ""
    job: dict = field(default_factory=dict)
    profile_dir: str | None = None

    def _tail(self, name, lines=25):
        path = os.path.join(self.run_dir, name)
        if not os.path.exists(path):
            return f"({name} missing)"
        with open(path, errors="replace") as fh:
            return "".join(fh.readlines()[-lines:])

    def describe(self) -> str:
        return (
            f"QGIS run exit={self.returncode} run_dir={self.run_dir}\n"
            f"runner stderr: {self.stderr.strip()[-800:]}\n"
            f"--- driver.log (tail)\n{self._tail('driver.log')}\n"
            f"--- qgis_stdout.log (tail)\n{self._tail('qgis_stdout.log')}"
            + self._crash_stack()
        )

    def _crash_stack(self) -> str:
        """The driver's faulthandler output (Python stacks at a native crash), when there is any."""

        path = os.path.join(self.run_dir, "faulthandler.log")
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return ""
        return f"\n--- faulthandler.log (Python stacks at the crash)\n{self._tail('faulthandler.log', 60)}"

    def scenario(self, name: str) -> dict:
        """The scenario's recorded data; AssertionError (with logs) if it did not run cleanly."""

        if self.result is None:
            raise AssertionError(f"no result.json\n{self.describe()}")
        if self.result.get("setup_error"):
            raise AssertionError(f"driver setup failed: {self.result['setup_error']}\n{self.describe()}")
        entry = (self.result.get("scenarios") or {}).get(name)
        if entry is None:
            raise AssertionError(f"scenario {name!r} did not run\n{self.describe()}")
        if not entry.get("ok"):
            raise AssertionError(f"scenario {name!r} raised: {entry.get('error')}\n{self.describe()}")
        return entry["data"]

    @property
    def network_violations(self) -> list:
        return list((self.result or {}).get("network_violations") or [])


def run_qgis(
    run_dir: str,
    scenarios: list,
    *,
    qgis_bin: str,
    timeout_s: int = 180,
    profile: str = ISOLATED,
    profiles_path: str | None = None,
    job_env: dict | None = None,
    scenario_modules: list | None = None,
    driver: str | None = None,
    artifacts_dir: str | None = None,
    before_launch=None,
    driver_mode: str | None = None,
) -> QgisRun:
    """Start one QGIS process for ``scenarios`` and return its recorded result.

    ``profile=ISOLATED`` (default) creates a fresh profile in ``run_dir``; any other name uses
    that existing profile under ``profiles_path`` (QGIS's own location when None), e.g. the
    ``blank`` fallback. ``scenario_modules``: files whose ``SCENARIOS`` dict the driver adds
    to its own before running (the extension hook for feature chunks). ``driver``: another
    PYQGIS_STARTUP script (HARNESS_DRIVER); prefer ``scenario_modules``. ``artifacts_dir``:
    where scenarios save snapshots worth keeping (default ``run_dir/artifacts``).
    ``before_launch(profile_dir)``: called after the profile exists and before QGIS starts.
    ``driver_mode``: ``auto`` (default: ``NXMNDR_TEST_QGIS_DRIVER_MODE``, else auto), ``sync`` or
    ``deferred`` (module docstring); it applies to the harness driver only.
    """

    run_dir = os.path.abspath(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    profile_dir = None
    if profile == ISOLATED:
        profiles_path = os.path.join(run_dir, "profiles")
        profile = ISOLATED_PROFILE_NAME
        profile_dir = write_isolated_profile(profiles_path, profile)
    elif profiles_path:
        profile_dir = os.path.join(profiles_path, "profiles", profile)
    job = {
        "run_dir": run_dir,
        "settings_dir": os.path.join(run_dir, "settings"),
        "tmp_dir": os.path.join(run_dir, "tmp"),
        "artifacts_dir": os.path.abspath(artifacts_dir or os.path.join(run_dir, "artifacts")),
        "profile_dir": profile_dir,
        "harness_lib": stage_harness_lib(run_dir),
        "env": dict(job_env or {}),
        "scenario_modules": [os.path.abspath(m) for m in (scenario_modules or [])],
        "scenarios": list(scenarios),
    }
    requested = driver_mode or os.environ.get(DRIVER_MODE_ENV) or "auto"
    mode = resolve_driver_mode(requested, qgis_bin)
    if driver is None:  # another startup script has its own start logic
        job["driver_mode"] = mode
        job["timeout_s"] = int(timeout_s)
    if before_launch is not None:
        before_launch(profile_dir)
    job_path = os.path.join(run_dir, "job.json")
    with open(job_path, "w") as fh:
        json.dump(job, fh, indent=2)
    runner_env = {
        "QGIS_BIN": qgis_bin,
        "HARNESS_TIMEOUT": str(int(timeout_s)),
        "QGIS_PROFILE": profile,
    }
    if profiles_path:
        runner_env["QGIS_PROFILES_PATH"] = profiles_path
    if driver:
        runner_env["HARNESS_DRIVER"] = os.path.abspath(driver)
    elif mode == "deferred":
        runner_env["HARNESS_NOPLUGINS"] = "1"
    proc = subprocess.run(
        ["bash", RUNNER, job_path],
        env=hygiene.subprocess_env(runner_env),
        capture_output=True,
        text=True,
        timeout=int(timeout_s) + 60,
    )
    result = None
    result_path = os.path.join(run_dir, "result.json")
    if os.path.exists(result_path):
        with open(result_path) as fh:
            result = json.load(fh)
    RUN_MODES.append({"run": os.path.basename(run_dir), "requested": requested, "job_mode": job.get("driver_mode"),
                      "driver": (result or {}).get("driver_mode")})
    return QgisRun(returncode=proc.returncode, run_dir=run_dir, result=result, stderr=proc.stderr, job=job,
                   profile_dir=profile_dir)


def firewall_violations(fw: dict, *, phases=None) -> list:
    """Human-readable violations in an ``import_firewall`` scenario record.

    Checks per phase: no forbidden module (load-path list, or the after-tiled-run list for
    the ``tiled_run`` phase); numpy, if loaded, is the module the host's own sys.path
    resolves (no numpy-2 stack from a prepended path); no sys.path entry inserted ahead of
    the host's entries (host dependencies are appended, CONTRACTS 1.3).
    """

    out = []
    expected_numpy = fw.get("numpy_expected_origin")
    for phase in phases or fw.get("phase_order") or []:
        rec = (fw.get("phases") or {}).get(phase)
        if rec is None:
            out.append(f"{phase}: did not run")
            continue
        if rec.get("error"):
            err = rec["error"]
            out.append(f"{phase}: raised {err.get('type')}: {err.get('message')}")
        if rec.get("forbidden"):
            out.append(f"{phase}: forbidden modules loaded: {rec['forbidden']}")
        numpy_rec = rec.get("numpy") or {}
        if numpy_rec.get("loaded") and numpy_rec.get("origin") != expected_numpy:
            out.append(
                f"{phase}: numpy {numpy_rec.get('version')} loaded from {numpy_rec.get('origin')}, "
                f"host resolves {expected_numpy}"
            )
        if rec.get("sys_path_prepended"):
            out.append(f"{phase}: sys.path entries inserted ahead of the host: {rec['sys_path_prepended']}")
    return out


def main(argv=None) -> int:
    """Dev loop without pytest: ``python tst/fixtures/_harness_qgis.py RUN_DIR SCENARIO [SCENARIO ...]``.

    Scenarios that take no parameters: environment, canvas, network_probe. Prints the
    result path and each scenario's status; exit status is the runner's.
    """

    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("scenarios", nargs="+", choices=["environment", "canvas", "network_probe"])
    parser.add_argument("--qgis-bin", default=default_qgis_bin())
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--profile", default=ISOLATED, help="'isolated' (fresh per run, default) or an existing profile name")
    args = parser.parse_args(argv)
    if not args.qgis_bin:
        parser.error("QGIS executable not found; pass --qgis-bin")
    hygiene.scrub_environ()
    run = run_qgis(args.run_dir, [{"name": n} for n in args.scenarios], qgis_bin=args.qgis_bin, timeout_s=args.timeout, profile=args.profile)
    print(f"exit {run.returncode}; result {os.path.join(run.run_dir, 'result.json')}")
    for name in args.scenarios:
        entry = ((run.result or {}).get("scenarios") or {}).get(name) or {}
        print(f"  {name}: {'ok' if entry.get('ok') else 'FAILED'} {entry.get('seconds', '')}")
    if run.network_violations:
        print(f"  network attempts: {run.network_violations}")
    return run.returncode


if __name__ == "__main__":
    sys.exit(main())
