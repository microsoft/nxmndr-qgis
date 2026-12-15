# Development

## Running the tests

pytest runs in its own Python environment, never in QGIS's Python: QGIS ships no pytest, and
on macOS its standalone Python cannot load grpcio from outside the app. Each QGIS check starts
a fresh QGIS process (`tst/integration/headless/run_qgis_offscreen.sh`, with
`tst/integration/headless/pyqgis_driver.py` as `PYQGIS_STARTUP`). Each worker or server is a
process of the matched worker environment. Nothing that imports torch runs in pytest or in
QGIS. The macOS lane runs locally; CI runs the Linux lanes.

**The matched-worker rule.** Every test that starts a worker or a server uses a worker
environment built from the backend commit under test (the `HEAD` of the repository that holds
`--backend-root`). The reason: the dev environment's nxmndr can be an editable install of
another, older backend checkout, and a worker started from it would run that code. The worker
also refuses an nxmndr without `create_server`, so an environment built from an older backend
fails the real-service tests. pytest accepts `NXMNDR_TEST_WORKER_PYTHON` only when its
installed nxmndr equals the commit's source file by file; otherwise it uses the cached
environment. There is no fallback: without a matched environment the worker tests skip, and
`--require-prereqs` stops the session. Building the environment downloads wheels, so it is a
setup step (the command below, or `--build-worker-env`); the tests themselves stay offline.

**The macOS lane** (arm64; tested with QGIS 3.44.9). `<venv>` is the dev and test
environment: an arm64 CPython 3.12 with pytest. It is also the default `--export-python`,
which builds the test models and needs torch, onnx and onnxscript. (The Linux lanes make
theirs with `worker/install_worker_env.py` from the lane's lock, plus the setuptools that
`scripts/refresh_wire_wheel.py` pins, and pytest and the ONNX pins
of the backend's `dev` extra.)

```sh
# once per backend commit: the matched worker environment (downloads wheels; up to about 25 minutes)
arch -arm64 <venv>/bin/python tst/fixtures/_harness_worker_env.py build \
    --backend-root <backend>/nxmndr --cache <cache dir> --base-python <venv>/bin/python

# the lane
HARNESS_PYTHON=<venv>/bin/python BACKEND_ROOT=<backend>/nxmndr \
WORKER_ENV_CACHE=<cache dir> ARTIFACTS=<out> gtimeout 1800 bash ci/lane_macos.sh
```

It is a required lane (`--require-prereqs`): a missing QGIS, worker environment or backend
fails it, and it never skips them. `<out>` gets `junit.xml`, `manifest.json` (the backend
commit and the worker's package versions) and, for failed tests, `failures/`. `QGIS_BIN`,
`BUILD_WORKER_ENV=1`, `PYTEST_ARGS` and the other variables are listed at the top of
`ci/lane_macos.sh`. `gtimeout` comes from Homebrew's coreutils.

**The Linux lanes** (Docker; each image is several GB). `ci/lane_linux_docker.sh` defines
them; the workflow only starts one container and runs one stage per step. To run a lane,
put this repository in `plugin/` and a git checkout of the backend at `BACKEND_REF`, with its
full history, in `backend/`. Then, from the directory that holds both:

```sh
docker run --rm --init -v "$PWD:/work" -w /work/plugin -e BACKEND_ROOT=/work/backend/nxmndr \
    <image> bash ci/lane_linux_docker.sh all
```

`<image>` is a lane's digest-pinned image in the `linux` job of
`.github/workflows/qgis-headless.yml`. Keep `--init`: the process-group tests need it to reap
zombie processes. `all` runs the stages `facts hostdeps harness worker boot unit runtime-qt
full`; name one or more of them to run only those. Every pytest stage is a required lane.
When the workflow's `worker-locks` job finds a lock in `worker/locks/` missing or stale, it
freezes a new one (stage `lock`), uploads it as the artifact `worker-lock-<lock>` (for example `worker-lock-linux-x86_64-cp312`) and fails
until you commit that file. The workflow refuses a backend commit whose `nxmndr.__version__`
is not the `nxmndr-wire` version in `requirements-host.txt`.

**Dev loop.**

```sh
python3 tst/fixtures/_harness_qgis.py /tmp/run1 environment canvas network_probe   # one QGIS process, no pytest
<venv>/bin/python -m pytest tst -m qgis                                             # headless QGIS tests only
<venv>/bin/python -m pytest tst/integration/case_study -k combined --backend-root <backend>/nxmndr   # one area
```

## The isolated-profile rule

The harness starts every QGIS run on a fresh profile, `RUN_DIR/profiles/profiles/harness`.
Before QGIS first starts it, `_harness_qgis.write_isolated_profile` writes the lines of
`PROFILE_LINES` (`tst/fixtures/_harness_hygiene.py`) into `QGIS3.ini` and `QGIS4.ini`, under
`qgis.org/` (macOS) and `QGIS/` (Linux). These lines stop the write of a random master password
into the login keychain, turn off the password helper, and turn off the news feed, the font
download and the version check at startup. The driver then redirects QSettings to
`RUN_DIR/settings` and writes the same lines there. A scenario that needs the authentication
system runs the driver scenario `auth_master_password` first, which sets a known test master
password.

Do not start QGIS on a fresh profile without these lines, not even once. QGIS 3.44 then writes
a generated master password into the macOS login keychain, replaces the keychain item that has
the profile's name, and waits forever under the offscreen platform. `run_qgis_offscreen.sh`
refuses (exit 2) a macOS profile whose `qgis.org/QGIS3.ini` lacks the keychain lines and whose
`qgis-auth.db` has no master-password hash. An existing profile with a hash, such as `blank`,
still works as a fallback (`--qgis-profile blank`). If you start headless QGIS yourself, give
it a fresh profile that already holds `PROFILE_LINES`: QGIS 4.2.3 reads these settings from the
profile, not from a redirected settings file.

## Adding a scenario

A scenario is a function `fn(h, params) -> dict` that runs inside QGIS. Put it in a module
anywhere under `tst/`, with a module-level `SCENARIOS = {"name": fn}`.

- Run it with the `qgis_run` fixture, `qgis_run([{"name": "name", ...}], scenario_modules=[path])`,
  or with `_harness_qgis.run_qgis(...)` in a module-scoped fixture. A module may not redefine a
  driver scenario; reuse them instead: `environment`, `canvas`, `network_probe`,
  `import_firewall`, `auth_master_password`, `idle`, `call` and `wire_client`. The same
  scenario can run twice under different `"key"` values.
- The scenario runs synchronously: inside the startup script with no event loop (`sync`, QGIS
  3), or from a timer callback of QGIS's event loop after startup (`deferred`, QGIS 4, because
  QGIS 4.2.3 crashes when a startup script adds a layer before its welcome screen exists). In
  both modes, wait with `QCoreApplication.processEvents()` against a predicate and a time bound
  (see `_pump` in `tst/integration/case_study/_case_study_scenarios.py`), and never start a
  nested event loop. Record facts in the returned dict; assert in pytest.
- `h` gives `run_dir`, `artifact(name)` (files that CI keeps), `log()`,
  `offscreen_canvas(size, crs)`, `render_canvas`, `render_job`, `qimage_to_array`,
  `make_iface()` and `dialogs` (modal dialogs are recorded, never shown).
- Plugin code: stage it with `_harness_qgis.stage_plugin(dir)` and import `nxmndr_qgis.*` in
  the scenario. In a `sync` run, `PYQGIS_STARTUP` runs before QGIS sets `qgis.utils.iface` and
  `qgis.utils.plugin_paths`, so build the interface with `h.make_iface()`. Pass the
  `host_deps_dir` fixture as `NXMNDR_HOST_DEPS_DIR` in `job_env` to make grpc and the wire
  client importable.
- Servers: `worker_server(name, doubles=True, gated=True, faults={"error": [tile_id]}, max_cores=4)`,
  or `_harness_servers.start_worker_server(matched_worker, root, ...)`. Gates are files: when
  `hold-<tile>` exists, the server writes `entered-<tile>` and waits for `release-<tile>`.
  `server.stats()` gives the RPC counts (assert `Predict == 0` for a streamed job), the
  per-tile outcomes and the load counters of the model doubles.

Rules for every test:

- Use only loopback network. Python sockets and QGIS network requests are guarded; give gRPC
  only loopback endpoints.
- Wait on gates or predicates with bounds, never on sleeps.
- Stop every process you start: a process left running fails the test.
- Make each bound and threshold a named constant, with the reason and the observed value.
- Mark a product defect as a strict xfail whose reason names the proposed fix.

## Test options and variables

| Option or variable | Meaning |
|---|---|
| `--backend-root` | the backend package directory (`<nxmndr repo>/nxmndr`) at the commit under test |
| `--require-prereqs` | a missing QGIS, profile, worker or backend fails instead of skipping (required lanes) |
| `--worker-env-cache`, `NXMNDR_TEST_WORKER_ENV_CACHE` | the cache of matched worker environments (default: the user cache directory) |
| `--build-worker-env` | build a missing matched worker environment (downloads wheels) |
| `NXMNDR_TEST_WORKER_PYTHON` | an explicit worker Python; accepted only when it matches the backend commit |
| `--export-python` | the Python that builds test models (torch, onnx, onnxscript; default: the pytest Python) |
| `--qgis-bin`, `--qgis-timeout` | the QGIS executable; seconds per QGIS process (default 180) |
| `--qgis-profile`, `--qgis-profiles-path` | `isolated` (default) or an existing profile such as `blank`; the profiles root for a named profile |
| `--qgis-driver-mode`, `NXMNDR_TEST_QGIS_DRIVER_MODE` | when the driver runs its scenarios: `auto` (default: `deferred` on QGIS 4 and later, else `sync`), `sync` or `deferred` |
| `--harness-manifest`, `--harness-artifacts` | the run manifest path; where the diagnostics of failed QGIS tests go |
| `NXMNDR_TEST_HOST_DEPS_SOURCE`, `NXMNDR_TEST_QGIS_PY_TAG` | grpcio and protobuf for QGIS's Python, and that directory's name (default `cpython-312-darwin` on macOS) |
| `NXMNDR_TEST_PLUGIN_SRC` | stage another plugin tree (a candidate patch, an unpacked release) instead of `src/` |
| `HARNESS_DISPLAY` | Linux: `offscreen` (the runner's default) or `xvfb` (the runner starts and stops its own Xvfb) |
| `HARNESS_DRIVER`, `HARNESS_NOPLUGINS` | the runner's startup script; `1` starts QGIS with `--noplugins` (set for a deferred run) |

## Releases

Release checks: `python scripts/release_check.py --backend <backend checkout>/nxmndr --rebuild`
(the nxmndr-wire line in requirements-host.txt, no binary file tracked by git, the backend
version and a rebuild with the recorded sha256, metadata, QGIS-side
manifests, Qt imports, NumPy shims, placeholder text in the UI),
and `python tst/release/_release_install_sim.py --scratch <new dir> --backend <backend checkout>/nxmndr`
for the install simulation on macOS.

The `nxmndr-wire` wheel is published as a GitHub release asset, never committed. Its
version is the backend's `nxmndr.__version__`, and a published asset never changes, so a
change to the wire client comes with a backend version bump. Then:

1. `python scripts/refresh_wire_wheel.py --backend <backend checkout>/nxmndr --ref <commit>`
   (the builder, `--python` or else the Python that runs the script, needs exactly the
   setuptools `BUILDER_SETUPTOOLS` in that script; another version gives another sha256)
   builds the wheel into `build/wire/`, writes its url and sha256 line in
   `requirements-host.txt` and prints the `gh release create` command that publishes it as
   the asset of release `nxmndr-wire-<version>`, titled `nxmndr-wire <version>`. The build
   exports the sources with their committed line endings and fixes the file dates and
   permissions in the wheel, so the bytes do not depend on the umask or the Python version.
   They still differ on Windows (setuptools writes METADATA with CRLF line endings) and
   with a Python that uses zlib-ng (Windows CPython 3.14+, Fedora 40+), so rebuild on Linux
   or macOS with classic zlib. When the sha256 is unchanged it says that no
   new release is needed; when the sources changed under the same version it stops.
2. Run the printed command (needs write access to the repository), point `BACKEND_REF` in
   `.github/workflows/qgis-headless.yml` at the commit, and commit `requirements-host.txt`.
3. `python scripts/release_check.py --fetch` downloads the published asset and compares
   its sha256 with the recorded one (anonymously, as users download it).

## Repository layout

```
nxmndr-qgis/
├── metadata.txt            # QGIS plugin metadata (the zip puts it in the package)
├── requirements-host.txt   # the only packages QGIS's Python gains (nxmndr-wire by release url and sha256)
├── scripts/                # install_host_deps, build_plugin_zip, refresh_wire_wheel, release_check,
│                           # third_party_licenses, check_host_imports
├── src/                    # the plugin package (classFactory in __init__.py)
├── worker/                 # the worker package, its locks and install_worker_env.py
├── ci/                     # lane scripts: Linux (.github/workflows/qgis-headless.yml runs it), macOS (local)
└── tst/                    # tests
```
