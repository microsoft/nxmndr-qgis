# nxmndr QGIS rebuild: the headless harness (chunk 7)

Plan: `qgis-rebuild-plan.md` revision 8, section "7 — Harness worker". Contracts: `CONTRACTS.md`. Owner of `tst/`, `ci/`, the workflow and this file: chunk 7.

Load-bearing goals the harness enforces (CONTRACTS.md 0): the QGIS process never imports the ML runtime or NumPy 2; tiled inference uses the real gRPC stream (one OpenSession / StreamPredict / CloseSession per job, no unary Predict per tile, no HTTP sessions); Quick Labels keeps its cloud workflow; the paper's three workflows (local YOLO, remote SAM, cloud Quick Labels) run in required tests with deterministic substitutes.

## 1. Layout

| Path | What it is |
|---|---|
| `tst/conftest.py`, `tst/fixtures/_harness_plugin.py` | pytest plugin: options, environment scrub, loopback-only network guard, matched-worker resolution, run manifest, stray-process check |
| `tst/fixtures/_harness_qgis.py` | starts one QGIS process per run (`run_qgis`), isolated profiles, packaged-plugin zip and install |
| `tst/integration/headless/run_qgis_offscreen.sh` | the launcher: `env -i` allowlist, `gtimeout`, the binary's own architecture, profile guard |
| `tst/integration/headless/pyqgis_driver.py` | the `PYQGIS_STARTUP` driver: isolation, scenario table, `scenario_modules` hook, start modes (sync, deferred), `result.json` |
| `tst/fixtures/_harness_worker_env.py` | builds, caches and verifies the matched worker environment |
| `tst/fixtures/_harness_worker_server.py`, `_harness_worker_hooks.py`, `_harness_servers.py` | a real nxmndr gRPC server in the matched worker environment; model doubles, RPC counters, gates, injected tile errors |
| `tst/integration/case_study/` | the paper's case study through the rebuilt plugin (Quick Labels, remote SAM3, local DelineateAnything, combined project, failures, loopback XYZ variant) |
| `tst/integration/required/` | the other required scenarios: packaged plugin, model browser, the Saved tab's remote registry, native versus rendered, CRS/nodata/edges, memory and responsiveness, SAM parity, the real-gRPC overlay |
| `tst/integration/{pipeline,cloud,qt,selector}/` | feature chunks' QGIS-process tests on the same harness |
| `ci/lane_*.sh`, `ci/lane_windows_smoke.ps1`, `.github/workflows/qgis-headless.yml` | one script per lane; the workflow calls them |
| `ci/linux/facts.py`, `ci/linux/summarize.py` | the Linux lanes' image facts and job-summary tables |

pytest always runs in a separate interpreter (the dev/test venv on macOS): pristine QGIS ships no pytest, and its standalone Python cannot load grpcio from outside the bundle (CONTRACTS.md 1.1). Every QGIS check is a fresh QGIS application process; every worker or server is a process of the matched worker environment. Nothing that imports torch runs in pytest or QGIS.

**Start modes (rebuild-wave5-code-review.md W6).** The driver runs its scenarios in one of two ways, chosen per run by `--qgis-driver-mode` (or `NXMNDR_TEST_QGIS_DRIVER_MODE`; default `auto`):

- `sync`: inside the `PYQGIS_STARTUP` script, while QGIS is still constructing its main window, then `os._exit`. QGIS never reaches its plugin loading, welcome screen or event loop. This is the QGIS 3 behaviour, unchanged.
- `deferred`: the script sets up the same isolation (settings redirect, temp directory, cleared project, network guards, dialog stubs), then returns so QGIS finishes starting, and runs the scenarios from QGIS's event loop. It polls every 100 ms until QGIS has set `qgis.utils.iface`, connects `iface.initializationCompleted` (QgisApp's end-of-startup signal; `QgsApplication` has none) and queues the scenarios with a 0 ms single-shot timer from it, or from a later poll that finds the event loop running (`QThread.loopLevel() >= 1`) with the main window shown. QGIS starts with `--noplugins` (a sync run never loads plugins either). A start that takes more than half of the run's timeout is recorded with the startup state (iface, main window, loop level, modal and top-level windows) and ends the run. Needed on QGIS 4: 4.2.3 crashes when a layer is added to `QgsProject.instance()` before its welcome screen exists (section 6).
- `auto`: `deferred` on QGIS 4 and later, `sync` on QGIS 3. pytest reads the version from the executable before launch (the macOS bundle's `Info.plist`; on Linux `qgis.core` in the system `python3` with the bindings directory the runner uses), so `--noplugins` goes with every deferred run; the driver confirms the mode from the running QGIS.

`result.json` records the run's `driver_mode` (requested, mode, QGIS version, QGIS arguments and, when deferred, what started the scenarios, after how many polls, the startup state at that moment and the settings-tree entries naming news, feed, welcome or font); the run manifest sums them under `qgis_driver`. The Qt network guard records each blocked request's URL path, requesting class, time and phase (`startup` before the scenarios, `scenarios` after). `test_harness_headless.py` runs both modes on every lane and checks that `auto` defers on QGIS 4 only.

## 2. Running the lanes locally

### macOS arm64 + QGIS 3.44.9 (verified here)

`<venv>` is the dev/test virtual environment: an arm64 CPython 3.12 with pytest and the plugin's dev requirements.

```sh
# once per backend commit (downloads wheels; about 2 to 25 minutes)
arch -arm64 <venv>/bin/python tst/fixtures/_harness_worker_env.py build \
    --backend-root <backend>/nxmndr --cache <cache dir> --base-python <venv>/bin/python

# the lane (a required lane: --require-prereqs, never skips a missing QGIS, worker or backend)
HARNESS_PYTHON=<venv>/bin/python BACKEND_ROOT=<backend>/nxmndr \
WORKER_ENV_CACHE=<cache dir> ARTIFACTS=<out> gtimeout 1800 bash ci/lane_macos.sh
```

Result on 2026-09-28 (plugin `rebuild/wave5` `efef97e`, backend `9da35cd`, `--require-prereqs`): 391 passed, 111 skipped, 0 xfailed, 0 failed, 229 s. The skips are unit tests that run only under QGIS's own Python (`qgis not importable; run with QGIS's Python`) or need its `osgeo`, the 4 proxy-route tests of `test_cloud_handler.py` (the dev venv's nxmndr predates `nxmndr.server.proxy_routes`; under the matched worker they pass) and cases that skip themselves (stub-only fault injection, the opt-in release simulation). `ARTIFACTS` gets `junit.xml` (lane facts and the backend commit as properties), `manifest.json` and, for failed tests, `failures/`.

The same run without the script, as the plan's verify command:

```sh
NXMNDR_TEST_WORKER_PYTHON=<cache dir>/<key>/venv/bin/python NXMNDR_TEST_WORKER_ENV_CACHE=<cache dir> \
NXMNDR_STREAM_MAX_INFLIGHT=3 OPENAI_API_KEY=dummy-not-a-key PYTHONDONTWRITEBYTECODE=1 \
gtimeout 1500 arch -arm64 <venv>/bin/python -m pytest tst -p no:cacheprovider -q \
    --backend-root <backend>/nxmndr --junitxml <out>/junit.xml --harness-manifest <out>/manifest.json
```

(`NXMNDR_STREAM_MAX_INFLIGHT` and `OPENAI_API_KEY` are planted to prove the scrub removes them.)

Review pass (plugin `rebuild/review-plugin` `4d67b6e` and again at `81274d7`, backend `9da35cd`, `--require-prereqs`, default start mode; `ci/lane_macos.sh` at `81274d7` the same): 398 passed, 113 skipped, 0 xfailed, 0 failed, 253 s; 37 QGIS runs, 36 sync and 1 deferred (the explicit deferred-start test). Against wave 5 the 7 more passed are the output-consistency tests of `test_pipeline_orchestrator.py` (4) and the start-mode tests of `test_harness_headless.py` (3); the 2 more skipped are the GDAL writer tests of the same fix, which run under QGIS's Python in `test_pipeline_qgis_python` (73 tests, no skip). The deferred start on this QGIS 3.44.9 (`--qgis-driver-mode deferred`, the start QGIS 4 uses): the case-study suite 15 passed (3 QGIS runs, all started by `initializationCompleted`), and the whole suite 398 passed, 113 skipped, 0 failed at `81274d7` (35 of 37 runs deferred, 34 started by `initializationCompleted`, one a deliberate setup error; the other two are the explicit sync test and `auto`, which is sync here).

### macOS + QGIS-LTR 3.40.5 (tried, does not launch headlessly)

```sh
QGIS_BIN=/Applications/QGIS-LTR.app/Contents/MacOS/QGIS QGIS_PY_TAG=cpython-39-darwin \
HOST_DEPS_SOURCE=<dir with grpcio/protobuf for cp39, from the bundle's own pip --target> ... bash ci/lane_macos.sh
```

The bundle is x86_64 only (Python 3.9.5, NumPy 1.20.1); the runner starts it with `arch -x86_64`. On 2026-09-28 it crashed (SIGSEGV) in the `QgisApp` constructor at `QgsClipboard::hasFormat` (from `activateDeactivateLayerRelatedActions`), under both the `offscreen` and the `minimal` Qt platform, before `PYQGIS_STARTUP` ran; a startup script that only writes a file never ran. No QGIS test executes on this lane here. A QGIS 3.40 lane needs a Linux image (plan: a maintained custom image) or a build that starts headlessly.

### Linux (Docker: the CI lanes, verified on GitHub Actions)

One definition: `ci/lane_linux_docker.sh STAGE...`, run inside a digest-pinned `qgis/qgis` container. `.github/workflows/qgis-headless.yml` only pulls the image, starts one container (`docker run --init`: zombie reaping for the process-group tests) and runs one stage per step, so a failure names its stage; every step writes its table to the job summary. Locally (Docker; each image is several GB):

```sh
# $PWD holds plugin/ (this repository) and backend/ (nxmndr at the workflow's BACKEND_REF)
docker run --rm --init -v "$PWD:/work" -w /work/plugin -e BACKEND_ROOT=/work/backend/nxmndr \
    qgis/qgis@sha256:497c1629c68ced7735dc25c25e33ada0040f5144099e92b78fae978bdf233466 bash ci/lane_linux_docker.sh all
```

| Stage | What it does |
|---|---|
| `facts` | what the image ships (`ci/linux/facts.py`): QGIS, Qt, PyQt, Python, NumPy, GDAL, rasterio, pip, PEP 668 marker, distro grpcio/protobuf/typing-extensions, setuptools; on stderr (the step log), the strings of QGIS's libraries around its news-feed and font-download settings |
| `hostdeps` | `scripts/install_host_deps.py` with the image's `python3` (QGIS's Python on Linux), `--target` into the lane's host-deps directory; the wire client built from `BACKEND_ROOT` (`scripts/refresh_wire_wheel.py --no-write` in a throwaway venv with the setuptools that script pins) and passed as `--wire-wheel`, so the installer's sha256 check proves the release asset reproducible from the matched commit; the installer's probe names the copies that load |
| `harness` | the pytest interpreter: a venv of the image's `python3`, built by `worker/install_worker_env.py` from the lane's lock, plus the matched backend's pytest and ONNX export pins |
| `worker` | the matched worker environment (`tst/fixtures/_harness_worker_env.py build`, base `/usr/bin/python3`, the lane's lock) |
| `boot` | the harness smoke subset in real QGIS, offscreen: isolated profiles, no startup network, the import firewall on the load path and a tiled run, the wire client inside QGIS against the matched worker |
| `unit` | `tst/unit/{contracts,runtime,qt}`: contracts, runtime against the real service, the Qt cases in QGIS's Python |
| `runtime-qt` | `test_runtime_qt` under the image's `python3`: QProcess transport and the real nxmndr service |
| `full` | the whole suite, QGIS under Xvfb (`HARNESS_DISPLAY=xvfb`: the runner starts, stops and reaps its own server) |
| `lock` | freezes `worker/locks/<lane>.txt` in the image (the workflow's `worker-locks` job runs it when `freeze_lock.py --check` finds a lock missing or stale; the fresh lock is uploaded, the job fails until it is committed, and that run's lanes test with it) |

The earlier `linux-smoke` workflow (branch `ci/linux-smoke`, runs 36389150464 to 36393839923) is retired: its stages (a) facts, (b) host dependencies, (c) boot, (d) unit and (e) worker and real service are the stages above, and its boot script's checks (the profile keys QGIS reads, the import firewall per phase, host-deps origins, the host NumPy kept) are the `boot` stage's harness tests.

Every pytest stage is a required lane (`--require-prereqs`). What each image verifies:

| Lane | Image and host | Stages | Result (qgis-headless run) |
|---|---|---|---|
| `ltr-noble` | `qgis/qgis@sha256:497c1629...`: QGIS 3.44.15, Qt 5.15.13, PyQt 5.15.10, Ubuntu 24.04, Python 3.12.3, NumPy 1.26.4, GDAL 3.8.4, no rasterio | boot, runtime-qt, full (contains unit) | 36439946764 (plugin `4d67b6e`, backend `9da35cd`): boot 18 passed, 2 skipped; full 397 passed, 114 skipped, 0 xfailed, 0 failed (310 s); QProcess transport Ran 26, OK (skipped=4); worker numpy 2.4.3, torch 2.11.0+cpu. Earlier, 36411727818 (plugin `efef97e`, backend `9da35cd`): boot 15 passed, 2 skipped (the two macOS-only profile guards); full 390 passed, 112 skipped, 0 xfailed, 0 failed (310 s), with the 8 Quick Labels tests passing and no Pillow or rasterio in QGIS; QProcess transport Ran 26, OK (skipped=4); worker numpy 2.4.3, torch 2.11.0+cpu |
| `4.2.3-trixie` | `qgis/qgis@sha256:56c69c92...`: QGIS 4.2.3, Qt 6.8.2, PyQt 6.9.0, Debian 13, Python 3.13.5, NumPy 2.2.4 (the host NumPy there is 2.x), GDAL 3.10.3, no rasterio, no setuptools | boot, runtime-qt, full (contains unit) | 36439946764 (plugin `4d67b6e`, backend `9da35cd`): boot 18 passed, 2 skipped; full 396 passed, 115 skipped, 0 xfailed, 0 failed (309 s), with QGIS runs started deferred (`auto`), the case study (15 tests) and the pipeline QGIS-app scenarios (3) passing; QProcess transport Ran 26, OK (skipped=4); worker numpy 2.4.3, torch 2.11.0+cpu (cp313 lock). Earlier, 36411727818 (boot, unit, runtime-qt only): boot 15 passed, 2 skipped (the same guards); unit 159 passed, 30 skipped (26 are the Qt runtime cases, which runtime-qt runs), 0 failed; QProcess transport Ran 26, OK (skipped=4); worker numpy 2.4.3, torch 2.11.0+cpu (cp313 lock) |

The worker locks are frozen in the images: `linux-x86_64-cp312` (ltr-noble) and `linux-x86_64-cp313` (4.2.3-trixie), torch and torchvision `+cpu` from the PyTorch CPU index, which `install_worker_env.py` adds for any lock that pins `+cpu` builds. The worker's base is the image's `/usr/bin/python3`: it can import `qgis` through dist-packages, and the installer accepts it because a venv made from it cannot. The workflow refuses a backend commit whose `nxmndr.__version__` is not the nxmndr-wire version `requirements-host.txt` names, and the host-deps step installs a wheel built from it only if its sha256 is the one that line records. Caches: pip (`pip-v1-<lane>-<hash of the locks and requirements-host.txt>`) and the matched worker environments (`worker-envs-v1-<lane>-<hash of worker/>-<backend commit>`). Artifacts: `headless-<lane>` (facts, host-deps log, JUnit, manifests, worker environment), and `headless-<lane>-pytest-tmp` for a failed run (every QGIS run directory: `driver.log`, `qgis_stdout.log`, `faulthandler.log`, `result.json`).

Linux facts the runner and the lane depend on, each measured in these images (wave1-reports/ci-linux-smoke.md and the runs above): Linux QGIS exits at startup without `DISPLAY` whatever `QT_QPA_PLATFORM` says, so offscreen runs get a placeholder `DISPLAY=:0`; `PYQGIS_STARTUP` runs before QGIS adds `<prefix>/share/qgis/python` to `sys.path`, where the QGIS 4 Debian packages put the bindings, so the runner sets `PYTHONPATH` to it; QGIS 4 starts QtWebEngine, which exits as root without `QTWEBENGINE_DISABLE_SANDBOX=1`; QGIS 4 reads `QGIS/QGIS4.ini` and `[authentication] use-password-helper`; the pip cache restored by `actions/cache` must be chowned to root; the container's git trusts the runner-owned checkouts through environment configuration only. The nxmndr-wire 0.1.0 wheel rebuilt in the noble image from full history reproduces the recorded sha256 (a depth-1 clone gives `9081bd81...` on Linux and on macOS alike).

Not verified by the Linux lanes:
- **QGIS 4 in sync mode.** QGIS 4 runs start deferred (section 1); only the explicit sync start test runs a QGIS 4 process in sync mode, since a layer added there would crash 4.2.3 (section 6). The tiled firewall run still attaches to a standalone project on QGIS 4.
- `test_pipeline_qgis_python` and `test_selector_qgis_python` locate QGIS's standalone Python in the macOS bundle and skip on Linux (their QGIS-process counterparts run in `full`).
- QGIS 3.40 (no official image), the questing, `ltr-trixie` and nightly tags, Windows, and macOS on a GitHub runner. The containers run as root (`linux/amd64` only), so permission behaviour for a normal user is untested.

### Windows smoke (written, not executed)

`ci/lane_windows_smoke.ps1`: OSGeo4W QGIS's Python installs the host dependencies and passes the static load-path check; a matched worker (CPython 3.12, `--no-lock`) runs the runtime tests (start, cancel, crash and restart, no children). The stray-process check is off on Windows (no `ps`).

### Dev loop

```sh
python3 tst/fixtures/_harness_qgis.py /tmp/run1 environment canvas network_probe   # one QGIS process, no pytest
pytest tst/integration/case_study -k combined --backend-root <backend>/nxmndr      # one area
```

## 3. The isolated-profile rule

Every QGIS run gets a fresh profile, `RUN_DIR/profiles/profiles/harness`, created by `_harness_qgis.write_isolated_profile` before QGIS first starts it. The same lines go into `QGIS3.ini` (QGIS 3) and `QGIS4.ini` (QGIS 4 reads `<QGIS_APPLICATION_NAME>.ini`), under both `qgis.org/` (macOS) and `QGIS/` (Linux):

```ini
[authentication]
generate-random-password-for-keychain=false
use_password_helper=false
use-password-helper=false

[auth]
use_password_helper=false

[core]
httpsfeedqgisorg\disabled=true

[app]
news-feed\items\httpsfeedqgisorg\disabled=true

[fonts]
downloadMissingFonts=false

[qgis]
checkVersion=false
allowVersionCheck=false
```

The `[app]` and `[fonts]` lines matter once a deferred start lets QGIS finish starting (section 1). QGIS 4.2.3 fetches `https://feed.qgis.org/` during startup unless its settings-tree entry `app/news-feed/items/<feed>/disabled` is true (it does not read the 3.44 `[core]` key), and on the Linux images QGIS downloads Open Sans from `https://github.com/google/fonts/` unless `fonts/downloadMissingFonts` is false. Evidence: qgis-headless runs 36433346678 to 36438228993 recorded both requests with the driver's Qt guard (URL path, time, `startup` phase), listed the entry from the settings tree inside QGIS 4.2.3, and showed that QGIS 4.2.3 did not read these keys from the driver's redirected settings, so they are profile lines; run 36439946764 has neither request.

Why (plan revisions 6 and 7; QGIS source at final-3_44_9): for a profile whose `qgis-auth.db` holds no master-password hash, `QgisApp::masterPasswordSetup()` generates a random master password, writes it into the user's login keychain and, under the offscreen platform, then waits forever for qtkeychain's completion on the GCD main queue, which offscreen Qt never drains. Every such launch also overwrote the keychain item of the profile's name. `generate-random-password-for-keychain=false` stops the startup write.

Two measured corrections to the plan's three lines (QGIS 3.44.9, 2026-09-27/28, `PYQGIS_STARTUP` probes):

- `use_password_helper` is read by `QgsAuthManager.passwordHelperEnabled()` from QgsSettings Section Auth, whose INI section is `[auth]` (QGIS 4.x reads `[authentication] use-password-helper` instead; both verified at runtime on Linux, plan revision 8). With only the plan's `[authentication] use_password_helper=false`, `passwordHelperEnabled()` is still True, so the first `setMasterPassword()` would read the keychain and block. The profile carries both lines; the runner checks the `[auth]` one.
- The welcome page fetches `https://feed.qgis.org/` during startup, before `PYQGIS_STARTUP`, so the driver's network guard cannot see it; its trace is feed entries stored under `app/news-feed/items/httpsfeedqgisorg/`. `core/httpsfeedqgisorg/disabled=true` (the untyped key built from `QgsNewsFeedParser.keyForFeed`) stops it; `app/news-feed/items/<feed>/disabled` and `core/NewsFeed/<feed>/disabled` do not. `test_qgis_startup_makes_no_network_request_of_its_own` guards it (a mutation run without the lines reproduces the fetch). Isolated-profile runs before this fix (the harness's own test runs and probes between 2026-09-27 23:41 and 2026-09-28 about 00:15 local time, and the one mutation check after it) made that one public request each; no credential and no paid service was involved.

The driver redirects QSettings to `RUN_DIR/settings` and writes the same lines into the redirected file first: QgsAuthManager reads its settings through QgsSettings, and after the redirect a missing line means the default (helper on). A scenario that needs the authentication system runs `auth_master_password` first: it sets a known test master password with `setMasterPassword(<known>, True)` and refuses to run if the helper is enabled. `test_harness_profiles.py` proves it: fresh profiles complete, record no `using-generated-random-password`, and hold an `auth_pass` row only after that scenario. The keychain itself is never read.

`run_qgis_offscreen.sh` refuses (exit 2, before QGIS starts) a macOS profile whose QGIS3.ini lacks the required lines and whose `qgis-auth.db` has no master-password hash. The user's existing `blank` profile stays usable as a fallback (`--qgis-profile blank`): it has a hash, so the guard lets it through; its QSettings are redirected at runtime like any profile. Do not start a fresh profile without the lines, not even once.

## 4. The matched-worker rule

Every required test that starts a worker or a server uses a worker environment built from the backend commit under test (`--backend-root`'s HEAD). Why: the dev venv's nxmndr is an editable install of the primary backend checkout (pre-rebuild baseline `154e3c3`); a worker started from it runs that code while the tests claim to test `--backend-root` (plan: "Backend streaming contract tests and plugin headless tests must both run against the matched backend artifact/commit").

- `tst/fixtures/_harness_worker_env.py build` exports the commit with `git archive`, copies the plugin's `worker/` and `src/`, runs `worker/install_worker_env.py` (lock, nxmndr without dependencies, the worker package, `--check`, `--warm-up`) and writes `build.json` last. The cache key is the commit plus a hash of `worker/`; a dirty backend tree is recorded, not used.
- At configure time the pytest plugin resolves the environment: an explicit `NXMNDR_TEST_WORKER_PYTHON` is accepted only when its installed nxmndr equals the commit's `src/nxmndr` file by file (the dev venv is refused, tested); otherwise the cached environment. The variable is then replaced (or removed: there is no fallback), `NXMNDR_TEST_BACKEND_SRC` names the export (the backend's `tst/support` doubles at that commit), and `--require-prereqs` stops the session without one.
- Building downloads wheels, so it is a setup step: the CLI above, or `--build-worker-env`. Tests themselves stay offline.
- Every worker-side server gets `NXMNDR_CACHE_DIR` and HOME in its test directory (wave2-backend-followup [5]); the supervised local worker gets `NXMNDR_CACHE_DIR` through its environment allowlist.
- The run manifest and the JUnit report record the backend commit and the worker's package versions.
- Model artifacts that need torch, onnx and onnxscript (the seeded ExampleModel export, the identity ONNX models) are built with `--export-python`; that interpreter never serves or runs a job.

## 5. Adding a scenario

1. Write a scenario module anywhere under `tst/`: functions `fn(h, params) -> dict` and a module-level `SCENARIOS = {"name": fn}`. It runs inside QGIS, synchronously: inside the startup script with no event loop (sync) or from a timer callback of QGIS's event loop after startup (deferred, section 1); in both, pump with `QCoreApplication.processEvents()` against a predicate and a bound (see `_case_study_scenarios._pump`) and never start a nested event loop of your own. Record facts; assert in pytest.
2. Run it: `qgis_run([{"name": "name", ...params}], scenario_modules=[path])` (function fixture) or `_harness_qgis.run_qgis(...)` in a module fixture. A module may not redefine a driver scenario. The same scenario can run twice under distinct `"key"`s.
3. `h` gives `run_dir`, `artifacts_dir`/`artifact(name)` (snapshots CI keeps), `log()`, `offscreen_canvas(size, crs)` (grab equals map output size), `render_canvas`, `render_job`, `qimage_to_array`, `make_iface()`, `dialogs` (modal dialogs and `qgis.utils` error dialogs are recorded, never shown).
4. Driver scenarios you can reuse: `environment`, `canvas`, `network_probe`, `import_firewall` (phases import, classFactory, initGui, tiled_run via `tiled_module`, unload; lists from `contracts.host`), `auth_master_password`, `idle`, `call` (import a module and call one function), `wire_client`.
5. Plugin code: stage it with `_harness_qgis.stage_plugin(dir)` and import `nxmndr_qgis.*` inside the scenario; `NXMNDR_HOST_DEPS_DIR` in `job_env` (the `host_deps_dir` fixture) makes grpc and the wire client importable. `NXMNDR_TEST_PLUGIN_SRC` stages another plugin tree (a candidate patch, an unpacked release) without touching `src/`.
6. Servers: `worker_server(name, doubles=True, gated=True, faults={"error": [tile_id]}, max_cores=4)` or `_harness_servers.start_worker_server(matched_worker, root, ...)`. The backend sizes its gRPC handler pool for concurrent calls, not by `max_cores`; `handler_threads=n` (n at least `max_cores`) gives the server exactly n handler threads. Gates are files: `hold-<tile>` makes the server wait before running that tile, it writes `entered-<tile>`, and `release-<tile>` lets it go. `server.stats()` gives RPC counts (assert `Predict == 0` for streamed jobs), per-tile outcomes and the doubles' load counters. The plugin's own supervisor can start the matched worker through `tst/integration/case_study/_case_study_worker_boot.py` (Worker source directory = a launcher dir) with the same hooks.
7. Rules every test obeys: loopback only (Python sockets and QGIS network requests are guarded; pass only loopback endpoints to gRPC); delays are gates or predicates with bounds, not sleeps; a process left running fails the test; researcher dials are named constants with the reason and the observed value; product defects are strict xfails whose reason names the owner and the report's patch.

Quick Labels patch points after the pre-wave-2 split (wave2-prep [1]): the harness patches none, it stubs the HTTP boundary (a loopback OpenAI/Azure/proxy stub). The HTTP call now runs in the worker helper `worker/nxmndr_worker/handlers/cloud_image_edit.py`; on the host `requests` and `call_image_edits_endpoint` live in `widgets/quick_labels_cloud.py`, and `align_images_ecc` and `vectorize_segmentation` in `widgets/quick_labels_raster.py`.

## 6. Defects the harness records (strict xfails and findings)

| Finding | Owner | State |
|---|---|---|
| Cancellation waits for the provider timeout when every server handler thread is busy: `GrpcTileSession.cancel` sends CancelSession before cancelling the stream, and `run_tiled_job` emits the terminal event only after CloseSession (10.01 s with a 10 s timeout, one handler thread) | chunk 3 | fixed by `8945976` (cancel the stream first, terminal event before CloseSession); the strict xfail is removed and the test passes |
| NaN nodata: the host fills padding and nodata of float chips with NaN; the backend rejects NaN chips (47 of 70 tiles failed) | chunk 3, chunk 0 (CONTRACTS 2.2 rule 4), backend | fixed by `8945976` (finite fill: nodata if finite, else 0); the strict xfail is removed and the test passes |
| Quick Labels' host raster code needed Pillow (not shipped by QGIS) and loaded rasterio | chunks 3 and 5 | fixed by `0d3fc57` (QImage and GDAL); the harness links no Pillow into QGIS and asserts that nothing forbidden, and no PIL or rasterio, is loaded after every Quick Labels run |
| Quick Labels on a QGIS without rasterio (the `qgis/qgis` images): `canvas.save_georeferenced_result` imported rasterio, and `generate_quick_labels` only logged the ImportError: no layer, no dialog, the button stayed "Cancel label generation" | pipeline and cloud areas | fixed by `0d3fc57` (no rasterio) and `dff751f` (a failure after the answer is saved, or a missing capture file, now shows a message box and resets the button, progress bar and layer visibility; unit tests in `tst/unit/cloud/test_cloud_quick_labels_qgis.py`); the exact-signature xfail guard is removed, so Quick Labels must pass on the Linux images |
| QGIS 4.2.3 crashes (SIGSEGV) when a `PYQGIS_STARTUP` script adds a layer to `QgsProject.instance()`: `QgisApp::showMapCanvas` (connected at qgisapp.cpp:1163) dereferences the welcome screen (:14924), which is created at :2079, after Python support loads (:1654) | QGIS 4 (startup order), harness | the harness starts its scenarios deferred on QGIS 4 (section 1), after the welcome screen exists: the whole suite runs on 4.2.3 (qgis-headless run 36439946764); the tiled firewall run still attaches to a standalone project on QGIS 4 |
| After a deferred start QGIS's own startup made two requests the Qt guard blocked: the news feed on 4.2.3 and a download of Open Sans from github.com/google/fonts on both Linux images | QGIS (startup), harness | switched off by two isolated-profile lines (section 3; CONTRACTS.md 1.6, decision 41); neither request in run 36439946764 |
| The backend's `prepare_segmentation_mask` cast a 2-D output to uint16 labels, wrapping values above 65535 | backend | fixed by backend `9da35cd`: only whole labels in [0, 65535] are cast, anything else comes back raw with a `task_warning`; the identity jobs still run without a task |
| QGIS-LTR 3.40.5 segfaults at startup under offscreen and minimal Qt | QGIS 3.40.5 | lane not executed |

## 7. Options and variables

| Option / variable | Meaning |
|---|---|
| `--qgis-bin`, `--qgis-timeout` | QGIS executable; seconds per QGIS process |
| `--qgis-profile` | `isolated` (default) or an existing profile (`blank`); `--qgis-profiles-path` for a named one |
| `--backend-root` | backend package directory at the commit under test |
| `--worker-env-cache`, `NXMNDR_TEST_WORKER_ENV_CACHE` | matched worker cache (default the user cache directory) |
| `--build-worker-env` | build the matched worker when missing (network) |
| `NXMNDR_TEST_WORKER_PYTHON` | an explicit worker interpreter; accepted only when it matches the backend commit |
| `--export-python` | interpreter that builds model artifacts |
| `--require-prereqs` | required lanes: missing QGIS, profile, worker or backend fails |
| `--harness-manifest`, `--harness-artifacts` | run manifest path; where failed tests' diagnostics are copied |
| `NXMNDR_TEST_HOST_DEPS_SOURCE`, `NXMNDR_TEST_QGIS_PY_TAG` | grpcio/protobuf directory for QGIS's Python and its name (`cpython-312-darwin`) |
| `NXMNDR_TEST_PLUGIN_SRC` | stage another plugin tree |
| `HARNESS_DRIVER`, `HARNESS_DISPLAY` | the runner's startup script; Linux display mode (`offscreen` with a placeholder `DISPLAY`, or `xvfb`: the runner's own Xvfb on a free display, stopped and reaped when QGIS exits) |
| `--qgis-driver-mode`, `NXMNDR_TEST_QGIS_DRIVER_MODE` | when the driver runs its scenarios: `auto` (default: deferred on QGIS 4 and later), `sync` or `deferred` (section 1) |
| `HARNESS_NOPLUGINS` | the runner adds `--noplugins` (set by `run_qgis` for a deferred run) |
