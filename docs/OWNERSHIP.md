# nxmndr QGIS plugin: file ownership by maintenance area

Contracts: `docs/CONTRACTS.md`.

## Rules

1. Every `src/**/*.py` file has exactly one row. Rows for other paths name an existing file or directory; a row for a file inside a listed directory is more specific and wins.
2. The **Area** column names the file's maintenance area: `contracts` (contracts, fixtures, the `scripts/check_*.py` checks), `runtime` (worker process, worker environment, host dependencies), `pipeline` (QGIS raster pipeline, streaming client, outputs), `selector` (model sources and selection), `cloud` (Quick Labels cloud settings, credentials, worker cloud helpers), `qt-ui` (plugin UI, Qt5/Qt6 compatibility, overlay), `harness` (headless QGIS tests and CI), `release` (packaging, dependency manifests, README, release checks). Two test helpers select rows by area: `tst/unit/selector/_selector_support.py` the `selector` rows, `tst/unit/qt/_qt_case_audit.py` the `qt-ui` rows.
3. A new `src/` file gets its row in the same commit. Check: `python scripts/check_ownership.py` (standard library only); it exits 1 on an unowned or double-owned `src/**/*.py` file, an unknown area, or a row for a missing path. It also prints the number of `src/` files per area.

## Ownership table

<!-- ownership-table:start -->
| File | Area | Concern |
|---|---|---|
| `src/__init__.py` | qt-ui | plugin entry point `classFactory`; keep the load path import-safe |
| `src/cloud/__init__.py` | cloud | cloud package exports (stdlib and contracts only; safe on the load path) |
| `src/cloud/credentials.py` | cloud | credential storage by reference (`qgis_auth:`, `memory:`); secret resolution for one provider |
| `src/cloud/jobs.py` | cloud | `cloud_image_edit` and cloud `model_catalog` helper JobRequests |
| `src/cloud/providers.py` | cloud | Quick Labels cloud settings snapshot; OpenAI/Azure identity independent of direct/proxy; `ProviderConfig` v1 |
| `src/cloud/runner.py` | cloud | runs cloud helper jobs on the worker supervisor without blocking QGIS |
| `src/contracts/__init__.py` | contracts | v1 contract exports (stdlib only) |
| `src/contracts/common.py` | contracts | contract validation helpers, `ContractError` |
| `src/contracts/fixtures/__init__.py` | contracts | loader for the JSON contract fixtures |
| `src/contracts/host.py` | contracts | host dependency pins and import-firewall lists |
| `src/contracts/jobs.py` | contracts | JobRequest v1, JobEvent v1, JobEventGuard, InputDescriptor, PromptSet, OutputRef |
| `src/contracts/selection.py` | contracts | ModelSelection v1, ProviderConfig v1 |
| `src/contracts/tiles.py` | contracts | TileManifest v1, tile states, stream context keys, SAM option codec |
| `src/contracts/worker.py` | contracts | process-control NDJSON messages |
| `src/core/__init__.py` | pipeline | core package exports (QGIS-free inference helpers) |
| `src/core/adapters.py` | pipeline | `RasterSourceAdapter` and `GdalRasterAdapter`: read one tile's chip from the job's input raster |
| `src/core/decode.py` | pipeline | decode StreamPredict responses into chip-grid arrays (all result families; host NumPy only) |
| `src/core/logging.py` | pipeline | QGIS-free logger helper used by core |
| `src/core/status.py` | pipeline | producer-side tile state for one job and its session (`TileStateTracker`): validated transitions, job events in order |
| `src/core/tiling.py` | pipeline | windowed tile iterator and assembler (bounded, incremental, halo-correct) |
| `src/host_deps.py` | runtime | host-dependency directory: locate, append to sys.path, status |
| `src/inference/__init__.py` | pipeline | inference package; imports nothing at load time |
| `src/inference/io.py` | pipeline | prediction raster writer; layers attach on the main thread only |
| `src/inference/orchestrator.py` | pipeline | tiled inference orchestration |
| `src/inference/prompts.py` | pipeline | SAM prompt mapping into each tile's chip pixels, with the per-tile selection and empty-tile policy |
| `src/inference/streaming.py` | pipeline | one tiled gRPC session (Capabilities gate, OpenSession, one StreamPredict, CloseSession, CancelSession) |
| `src/inference/tiling.py` | pipeline | tiling parameter parsing and resolution |
| `src/model_registry.py` | selector | persistent previous-model registry; allowlisted, secret-free serialization; `ModelUsageRegistryMixin` |
| `src/model_selection.py` | selector | selection normalization; emits `ModelSelection` v1 |
| `src/model_catalog.json` | selector | the Local tab's model classes before a local worker is ready: the catalog names the locked worker serves, with their constructor arguments (frozen by `worker/freeze_model_catalog.py`) |
| `src/plugin_settings.py` | cloud | persistent settings keys and migration |
| `src/provider_registry.py` | cloud | provider registry from settings; source of `ProviderConfig` v1 |
| `src/qgis_logging.py` | qt-ui | QGIS message-log handler |
| `src/qt_compat.py` | qt-ui | Qt5/Qt6 helpers: mouse-event position, main-thread check, deleted-wrapper check |
| `src/runtime/__init__.py` | runtime | worker runtime exports (stdlib and contracts only; safe on the load path) |
| `src/runtime/diagnostics.py` | runtime | host versus worker environment comparison (prefix, import paths, NumPy) |
| `src/runtime/environment.py` | runtime | scrubbed worker environment (platform-aware allowlist, QGIS paths removed) |
| `src/runtime/errors.py` | runtime | actionable worker errors |
| `src/runtime/launch.py` | runtime | worker command line, interpreter checks, `--check` probe |
| `src/runtime/processes.py` | runtime | verified worker process-group ownership and signalling |
| `src/runtime/qt.py` | runtime | QProcess transport, QTimer scheduler, supervisor signals (qgis.PyQt only) |
| `src/runtime/settings.py` | runtime | RuntimeSettings (Runtime section interface for the cloud area) and lifecycle timeouts |
| `src/runtime/supervisor.py` | runtime | worker lifecycle state machine (Qt-free) |
| `src/runtime/transport.py` | runtime | launch spec, NDJSON line framing, stdlib subprocess transport and event loop |
| `src/style.py` | qt-ui | shared widget styling |
| `src/ui.py` | qt-ui | plugin UI: menus, actions, docks, Azure sign-in wiring, unload |
| `src/widgets/__init__.py` | qt-ui | widgets package exports on the load path |
| `src/widgets/azure/__init__.py` | selector | Azure package exports (the sign-in dialog) |
| `src/widgets/azure/azure_login_dialog.py` | cloud | Azure device-code sign-in dialog (credential acquisition) |
| `src/widgets/canvas.py` | pipeline | canvas capture, capture extent, georeferenced capture write |
| `src/widgets/huggingface/__init__.py` | selector | Hugging Face package exports |
| `src/widgets/huggingface/hf_runtime.py` | selector | Hugging Face token helpers and source normalization |
| `src/widgets/huggingface/huggingface.py` | selector | Hugging Face search result list and search manager |
| `src/widgets/huggingface/huggingface_login_dialog.py` | selector | Hugging Face token dialog |
| `src/widgets/huggingface/huggingface_widget.py` | selector | Hugging Face model-source tab |
| `src/widgets/huggingface/search.py` | selector | HTTP-only Hugging Face Hub search (requests), a port of the backend's `nxmndr/huggingface/search.py`; the nxmndr-wire wheel also ships that module for the host (CONTRACTS.md 1.5) |
| `src/widgets/inference_controller.py` | qt-ui | controller relaying job events to widgets |
| `src/widgets/inference_job.py` | pipeline | the inference view's job logic: tiling values, capture, run settings, request building (`InferenceJobMixin`) |
| `src/widgets/inference_widget.py` | qt-ui | inference view: model card, tiling and band-mapping controls, overlay presentation, run/cancel UI |
| `src/widgets/inference_worker.py` | pipeline | Qt side of a tiled job: `JobRunner` on the main thread and the QGIS task that runs the job, which never touches the project |
| `src/widgets/local_widget.py` | selector | local-file model-source tab |
| `src/widgets/model_class_selector.py` | selector | model class combo: type to filter, offered classes only, constructor-argument fields |
| `src/widgets/model_source_selector.py` | selector | model-source selector (Saved, Hugging Face and Local tabs); each selection leaves as one `model_selected(dict)` that carries a `ModelSelection` v1 |
| `src/widgets/openai_login_dialog.py` | cloud | OpenAI API key dialog for the Authentication tab (credential acquisition) |
| `src/widgets/plugin_settings_dialog.py` | cloud | settings dialog, including the Runtime section built on the runtime area's interface |
| `src/widgets/previous_models_widget.py` | selector | previous-models tab |
| `src/widgets/quick_labels_cloud.py` | cloud | Quick Labels cloud path: prompt, connection and auth helpers, images/edits call, model list (`QuickLabelsCloudMixin`) |
| `src/widgets/quick_labels_raster.py` | pipeline | Quick Labels raster path: color maps, polygonize, ECC alignment, capture, pixel reads, georeferenced write, layer creation and styling (`QuickLabelsRasterMixin`) |
| `src/widgets/quick_labels_widget.py` | cloud | Quick Labels view and workflow control; `generate_quick_labels` orchestrates the two modules above |
| `src/widgets/sam_toolbar.py` | qt-ui | SAM point and box prompt map tools |
| `src/widgets/search_result.py` | selector | model card widget for search and previous results |
| `src/widgets/tile_state.py` | qt-ui | tile status palette (defined once) and per-job `TileStateBoard` behind `JobEventGuard` (Qt-free) |
| `src/widgets/tiling.py` | qt-ui | tile overlay rubber bands, legend and palette |
| `src/widgets/workflow_manager.py` | qt-ui | workflow container widget |
| `.github/workflows/` | harness | headless QGIS CI lanes |
| `ci/` | harness | lane scripts: `lane_macos.sh`, `lane_linux_docker.sh` (the Linux lanes' stages), `lane_windows_smoke.ps1`; `linux/facts.py` and `linux/summarize.py` (image facts, job-summary tables) |
| `.gitignore` | release | repository ignore rules |
| `README.md` | release | user documentation: install, runtime setup, providers, credentials, tested versions, unsupported combinations |
| `SECURITY.md` | release | security policy (Microsoft template) |
| `docs/CONTRACTS.md` | contracts | contracts and design decisions |
| `docs/HARNESS.md` | harness | how to run the lanes, the isolated-profile and matched-worker rules, adding a scenario |
| `docs/OWNERSHIP.md` | contracts | this table |
| `docs/QT_MIGRATION.md` | qt-ui | Qt5/Qt6 compatibility rules and the supported-version decision |
| `docs/UI_SURFACE.md` | qt-ui | every user-reachable entry point with its status and proof; `tst/unit/qt/_qt_case_surface.py` checks its locators against the running plugin |
| `metadata.txt` | release | QGIS plugin metadata (version range 3.40 to 4.99); the zip puts it at the package root |
| `pyproject.toml` | release | QGIS-side dependency metadata (host packages only) and pytest configuration |
| `requirements-host.txt` | release | the host packages QGIS's Python gains; the installer adds the nxmndr-wire release asset |
| `requirements.txt` | release | QGIS-side requirements: includes requirements-host.txt |
| `scripts/build_plugin_zip.py` | release | installable plugin zip (src/ + metadata.txt + worker/) |
| `scripts/check_host_imports.py` | contracts | static plugin-load-path import check |
| `scripts/check_ownership.py` | contracts | check for this table |
| `scripts/install_host_deps.py` | runtime | host-dependency installer (QGIS's own pip, --target, outside the bundle) |
| `scripts/refresh_wire_wheel.py` | release | builds the nxmndr-wire wheel from a backend commit, writes its url and sha256 line in requirements-host.txt, prints the release command |
| `scripts/release_check.py` | release | release gates: wire wheel provenance (tag, url and sha256 checked against a fresh build, sha256 against the published asset) and backend commit, no tracked binaries, metadata, host manifests, Qt imports, NumPy shims, UI placeholder text, Qt audit, zip |
| `src/contracts/fixtures/` | contracts | JSON contract fixtures |
| `tst/` | harness | the test tree and its harness-wide rules (matched worker, environment scrub, isolated profiles, stray-process check); the more specific rows below keep the area test files with their areas |
| `tst/conftest.py` | harness | root pytest configuration |
| `tst/fixtures/` | harness | harness helpers |
| `tst/integration/` | harness | headless QGIS and cross-process tests |
| `tst/integration/selector/test_selector_qgis_python.py` | selector | runs tst/unit/selector under QGIS's Python |
| `tst/release/` | release | release-check and runtime-setup tests |
| `tst/unit/cloud/` | cloud | cloud settings, providers and worker helper tests |
| `tst/unit/contracts/` | contracts | contract tests |
| `tst/unit/pipeline/` | pipeline | raster pipeline and streaming tests |
| `tst/unit/qt/` | qt-ui | Qt5/Qt6 audit, overlay and widget cases |
| `tst/unit/runtime/` | runtime | worker runtime and supervisor tests |
| `tst/unit/selector/` | selector | model selector tests |
| `worker/` | runtime | isolated worker package, manifest, lock and installer |
| `worker/nxmndr_worker/handlers/cloud_image_edit.py` | cloud | Quick Labels cloud image-edit and cloud model-catalog helpers |
<!-- ownership-table:end -->

**`tst/`.** The harness area covers `tst/` as a whole; the area rows (`tst/unit/<area>/`, the selector wrapper) keep those test files with their areas. Harness-wide rules apply to every test file (for example, no dev-venv fallback in `tst/unit/cloud/test_cloud_worker_process.py`).

`tst/` has no `__init__.py` files; name test modules `test_<area>_*.py` and helper modules `_<area>_*.py` so pytest's default import mode does not collide on basenames.
