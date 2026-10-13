# nxmndr QGIS plugin: file ownership by maintenance area

Branch `rebuild/chunk-8` (the integrator), 2026-09-28. Contracts: `docs/rebuild/CONTRACTS.md`. The rebuild's per-chunk tables, the collision list and the split specification that used to live here are in git history (this file at `a06d303`; split commits `da59c95`, `866dee5`).

## Rules

1. Every `src/**/*.py` file has exactly one row. Rows for other paths name an existing file or directory; a row for a file inside a listed directory is more specific and wins.
2. The **Area** column is the owner. The numeric **Key** column is the area's identifier: it keeps the rebuild's chunk numbers only because two test helpers select rows by it (`tst/unit/selector/_selector_support.py` rows with key `4`, `tst/unit/qt/_qt_case_audit.py` rows with key `6`). A future maintainer needs only the area name. Keys and areas: `0` contracts (contracts, fixtures, rebuild documentation checks), `2` runtime (worker process, worker environment, host dependencies), `3` pipeline (QGIS raster pipeline, streaming client, outputs), `4` selector (model sources and selection), `5` cloud (Quick Labels cloud settings, credentials, worker cloud helpers), `6` qt-ui (plugin UI, Qt5/Qt6 compatibility, overlay), `7` harness (headless QGIS tests and CI), `8` release (packaging, dependency manifests, README, release checks).
3. A change in another area's file goes through that area's owner, or is recorded as an interface request naming the file.
4. A new `src/` file gets its row in the same commit. Check: `python docs/rebuild/check_ownership.py` (standard library only); it exits 1 on an unowned or double-owned `src/**/*.py` file, an unknown key, a key and area that disagree, or a row for a missing path.

Counts: 82 `src/` files: contracts 8, runtime 11, pipeline 23, selector 14, cloud 12, qt-ui 14. The wiring pass (`a06d303`) and the passes up to `rebuild/wave6` had 87; branch `rebuild/ui-readiness` deleted the segmentation package (`src/widgets/segmentation/`, 4 files: the panel is not loaded), the Azure AI Foundry model-source tab (`src/widgets/azure/azure_aifoundry_widget.py`: the server cannot run its selections) and Debug mode's flag (`src/debug_state.py`); `docs/rebuild/UI_SURFACE.md`.

## Ownership table

<!-- ownership-table:start -->
| File | Key | Area | Concern |
|---|---|---|---|
| `src/__init__.py` | 6 | qt-ui | plugin entry point `classFactory`; keep the load path import-safe |
| `src/cloud/__init__.py` | 5 | cloud | cloud package exports (stdlib and contracts only; safe on the load path) |
| `src/cloud/credentials.py` | 5 | cloud | credential storage by reference (`qgis_auth:`, `memory:`); secret resolution for one provider |
| `src/cloud/jobs.py` | 5 | cloud | `cloud_image_edit` and cloud `model_catalog` helper JobRequests |
| `src/cloud/providers.py` | 5 | cloud | Quick Labels cloud settings snapshot; OpenAI/Azure identity independent of direct/proxy; `ProviderConfig` v1 |
| `src/cloud/runner.py` | 5 | cloud | runs cloud helper jobs on the worker supervisor without blocking QGIS |
| `src/contracts/__init__.py` | 0 | contracts | frozen v1 contract exports (stdlib only) |
| `src/contracts/common.py` | 0 | contracts | contract validation helpers, `ContractError` |
| `src/contracts/fixtures/__init__.py` | 0 | contracts | loader for the JSON contract fixtures |
| `src/contracts/host.py` | 0 | contracts | host dependency pins and import-firewall lists |
| `src/contracts/jobs.py` | 0 | contracts | JobRequest v1, JobEvent v1, JobEventGuard, InputDescriptor, PromptSet, OutputRef |
| `src/contracts/selection.py` | 0 | contracts | ModelSelection v1, ProviderConfig v1 |
| `src/contracts/tiles.py` | 0 | contracts | TileManifest v1, tile states, stream context keys, SAM option codec |
| `src/contracts/worker.py` | 0 | contracts | process-control NDJSON messages |
| `src/controller.py` | 6 | qt-ui | legacy view controller (local / Hugging Face view switching) |
| `src/core/__init__.py` | 3 | pipeline | core package exports (QGIS-free inference helpers) |
| `src/core/adapters.py` | 3 | pipeline | QGIS layer to raster source; becomes the `RasterSourceAdapter` |
| `src/core/decode.py` | 3 | pipeline | decode StreamPredict responses into chip-grid arrays (all result families; host NumPy only) |
| `src/core/logging.py` | 3 | pipeline | QGIS-free logger helper used by core |
| `src/core/protocol.py` | 3 | pipeline | re-export of `nxmndr.session_protocol` and `RasterSource`; must leave the load path |
| `src/core/status.py` | 3 | pipeline | tile-state producer guard; extend with job/session identity |
| `src/core/tiling.py` | 3 | pipeline | windowed tile iterator and assembler (bounded, incremental, halo-correct) |
| `src/host_deps.py` | 2 | runtime | host-dependency directory: locate, append to sys.path, status (adopted from `rebuild/host-deps` 9e79eff) |
| `src/inference/__init__.py` | 3 | pipeline | inference package exports; make import-safe |
| `src/inference/backends.py` | 3 | pipeline | legacy local and remote backends; replaced by the streaming client path |
| `src/inference/capture_io.py` | 3 | pipeline | capture IO placeholder |
| `src/inference/contracts.py` | 3 | pipeline | legacy `InferenceRequest` dataclasses; superseded by `contracts.JobRequest` |
| `src/inference/io.py` | 3 | pipeline | prediction raster writer; layers attach on the main thread only |
| `src/inference/orchestrator.py` | 3 | pipeline | tiled inference orchestration |
| `src/inference/prompts.py` | 3 | pipeline | SAM prompt mapping into each tile's chip pixels, with the per-tile selection and empty-tile policy |
| `src/inference/remote_runner.py` | 3 | pipeline | remote runner placeholder |
| `src/inference/session.py` | 3 | pipeline | client tile pool and session primitives |
| `src/inference/session_client.py` | 3 | pipeline | removed HTTP session client; retire after parity |
| `src/inference/streaming.py` | 3 | pipeline | one tiled gRPC session (Capabilities gate, OpenSession, one StreamPredict, CloseSession, CancelSession) |
| `src/inference/tiling.py` | 3 | pipeline | tiling parameter parsing and resolution |
| `src/model_registry.py` | 4 | selector | persistent previous-model registry; allowlisted, secret-free serialization; `ModelUsageRegistryMixin` (registry helpers from the inference view split) |
| `src/model_selection.py` | 4 | selector | selection normalization; emits `ModelSelection` v1 |
| `src/model_catalog.json` | 4 | selector | the Local tab's model classes before a local worker is ready: the catalog names the locked worker serves, with their constructor arguments (frozen by `worker/freeze_model_catalog.py`) |
| `src/plugin_settings.py` | 5 | cloud | persistent settings keys and migration |
| `src/provider_registry.py` | 5 | cloud | provider registry from settings; source of `ProviderConfig` v1 |
| `src/qgis_logging.py` | 6 | qt-ui | QGIS message-log handler |
| `src/qt_compat.py` | 6 | qt-ui | Qt5/Qt6 helpers: mouse-event position, main-thread check, deleted-wrapper check (chunk 6) |
| `src/runtime/__init__.py` | 2 | runtime | worker runtime exports (stdlib and contracts only; safe on the load path) |
| `src/runtime/diagnostics.py` | 2 | runtime | host versus worker environment comparison (prefix, import paths, NumPy) |
| `src/runtime/environment.py` | 2 | runtime | scrubbed worker environment (platform-aware allowlist, QGIS paths removed) |
| `src/runtime/errors.py` | 2 | runtime | actionable worker errors |
| `src/runtime/launch.py` | 2 | runtime | worker command line, interpreter checks, `--check` probe |
| `src/runtime/processes.py` | 2 | runtime | verified worker process-group ownership and signalling |
| `src/runtime/qt.py` | 2 | runtime | QProcess transport, QTimer scheduler, supervisor signals (qgis.PyQt only) |
| `src/runtime/settings.py` | 2 | runtime | RuntimeSettings (Runtime section interface for chunk 5) and lifecycle timeouts |
| `src/runtime/supervisor.py` | 2 | runtime | worker lifecycle state machine (Qt-free) |
| `src/runtime/transport.py` | 2 | runtime | launch spec, NDJSON line framing, stdlib subprocess transport and event loop |
| `src/style.py` | 6 | qt-ui | shared widget styling |
| `src/ui.py` | 6 | qt-ui | plugin UI: menus, actions, docks, Azure sign-in wiring, unload |
| `src/widgets/__init__.py` | 6 | qt-ui | widgets package exports on the load path |
| `src/widgets/azure/__init__.py` | 4 | selector | Azure package exports (the sign-in dialog) |
| `src/widgets/azure/azure_login_dialog.py` | 5 | cloud | Azure device-code sign-in dialog (credential acquisition) |
| `src/widgets/canvas.py` | 3 | pipeline | canvas capture, capture extent, georeferenced capture write |
| `src/widgets/geo_sam_prompt_toolbar.py` | 6 | qt-ui | SAM text-prompt toolbar UI |
| `src/widgets/huggingface/__init__.py` | 4 | selector | Hugging Face package exports |
| `src/widgets/huggingface/hf_runtime.py` | 4 | selector | Hugging Face token and spec helpers; become pure `ModelSelection` data |
| `src/widgets/huggingface/huggingface.py` | 4 | selector | Hugging Face search result list and search manager |
| `src/widgets/huggingface/huggingface_login_dialog.py` | 4 | selector | Hugging Face token dialog |
| `src/widgets/huggingface/huggingface_widget.py` | 4 | selector | Hugging Face model-source tab |
| `src/widgets/huggingface/search.py` | 4 | selector | HTTP-only Hugging Face Hub search (requests), a port of the backend's `nxmndr/huggingface/search.py`; the nxmndr-wire wheel now ships that module for the host (CONTRACTS.md 1.5), so this port can delegate to it |
| `src/widgets/inference_controller.py` | 6 | qt-ui | controller relaying job events to widgets (event signatures agreed with 3) |
| `src/widgets/inference_job.py` | 3 | pipeline | inference job logic split out of the view: tiling values, capture, run settings, request building (`InferenceJobMixin`) |
| `src/widgets/inference_widget.py` | 6 | qt-ui | inference view: model card, tiling and band-mapping controls, overlay presentation, run/cancel UI |
| `src/widgets/inference_worker.py` | 3 | pipeline | legacy inference task worker; project mutation off the worker thread |
| `src/widgets/local_widget.py` | 4 | selector | local-file model-source tab |
| `src/widgets/model_class_selector.py` | 4 | selector | model class combo: type to filter, offered classes only, constructor-argument fields |
| `src/widgets/model_source_selector.py` | 4 | selector | canonical model source selector (upstream merge) |
| `src/widgets/openai_login_dialog.py` | 5 | cloud | OpenAI API key dialog for the Authentication tab (credential acquisition) |
| `src/widgets/plugin_settings_dialog.py` | 5 | cloud | settings dialog, including the Runtime section built on chunk 2's interface |
| `src/widgets/previous_models_widget.py` | 4 | selector | previous-models tab |
| `src/widgets/quick_labels_cloud.py` | 5 | cloud | Quick Labels cloud path: prompt, connection and auth helpers, images/edits call, model list (`QuickLabelsCloudMixin`) |
| `src/widgets/quick_labels_raster.py` | 3 | pipeline | Quick Labels raster path: color maps, polygonize, ECC alignment, capture, pixel reads, georeferenced write, layer creation and styling (`QuickLabelsRasterMixin`) |
| `src/widgets/quick_labels_widget.py` | 5 | cloud | Quick Labels view and workflow control; `generate_quick_labels` orchestrates the two modules above |
| `src/widgets/sam_toolbar.py` | 6 | qt-ui | SAM point and box prompt map tools |
| `src/widgets/search_result.py` | 4 | selector | model card widget for search and previous results |
| `src/widgets/tile_state.py` | 6 | qt-ui | tile status palette (defined once) and per-job `TileStateBoard` behind `JobEventGuard` (Qt-free; chunk 6) |
| `src/widgets/tiling.py` | 6 | qt-ui | tile overlay rubber bands, legend and palette |
| `src/widgets/workflow_manager.py` | 6 | qt-ui | workflow container widget |
| `.github/workflows/` | 7 | harness | headless QGIS CI lanes |
| `ci/` | 7 | harness | lane scripts: `lane_macos.sh`, `lane_linux_docker.sh` (the Linux lanes' stages), `lane_windows_smoke.ps1`; `linux/facts.py` and `linux/summarize.py` (image facts, job-summary tables) |
| `.gitignore` | 8 | release | repository ignore rules |
| `README.md` | 8 | release | user documentation: install, runtime setup, providers, credentials, tested versions, unsupported combinations |
| `SECURITY.md` | 8 | release | security policy (Microsoft template) |
| `docs/rebuild/CONTRACTS.md` | 0 | contracts | frozen contracts and the decision ledger |
| `docs/rebuild/HARNESS.md` | 7 | harness | how to run the lanes, the isolated-profile and matched-worker rules, adding a scenario |
| `docs/rebuild/OPEN_QUESTIONS.md` | 8 | release | design questions left open on purpose |
| `docs/rebuild/OWNERSHIP.md` | 0 | contracts | this table |
| `docs/rebuild/PAPER_MISMATCHES.md` | 8 | release | paper claims the code does not match, for a later paper revision |
| `docs/rebuild/QT_MIGRATION.md` | 6 | qt-ui | Qt5/Qt6 migration recipe and the supported-version decision |
| `docs/rebuild/UI_SURFACE.md` | 6 | qt-ui | every user-reachable entry point with its status and proof; `tst/unit/qt/_qt_case_surface.py` checks its locators against the running plugin |
| `docs/rebuild/check_host_imports.py` | 0 | contracts | static plugin-load-path import check |
| `docs/rebuild/check_ownership.py` | 0 | contracts | check for this table |
| `docs/rebuild/upstream/` | 4 | selector | exact upstream selector source and its provenance (reference only; never shipped) |
| `metadata.txt` | 8 | release | QGIS plugin metadata (version range 3.40 to 4.99); the zip puts it at the package root |
| `pyproject.toml` | 8 | release | QGIS-side dependency metadata (host packages only) and pytest configuration |
| `requirements-host.txt` | 8 | release | the host packages QGIS's Python gains, including the nxmndr-wire wheel line |
| `requirements.txt` | 8 | release | QGIS-side requirements: includes requirements-host.txt |
| `scripts/build_plugin_zip.py` | 8 | release | installable plugin zip (src/ + metadata.txt + worker/) |
| `scripts/install_host_deps.py` | 2 | runtime | host-dependency installer (QGIS's own pip, --target, outside the bundle) |
| `scripts/refresh_wire_wheel.py` | 8 | release | rebuilds wheels/ from a backend commit and writes PROVENANCE.txt |
| `scripts/release_check.py` | 8 | release | release gates: wheel sha256 and backend commit, metadata, host manifests, Qt imports, NumPy shims, UI placeholder text, Qt audit, zip |
| `src/contracts/fixtures/` | 0 | contracts | JSON contract fixtures |
| `tst/` | 7 | harness | the test tree and its harness-wide rules (matched worker, environment scrub, isolated profiles, stray-process check); the more specific rows below keep the area test files with their areas |
| `tst/conftest.py` | 7 | harness | root pytest configuration |
| `tst/fixtures/` | 7 | harness | harness helpers |
| `tst/integration/` | 7 | harness | headless QGIS and cross-process tests |
| `tst/integration/selector/test_selector_qgis_python.py` | 4 | selector | runs tst/unit/selector under QGIS's Python |
| `tst/release/` | 8 | release | release-check and runtime-setup tests |
| `tst/unit/cloud/` | 5 | cloud | cloud settings, providers and worker helper tests |
| `tst/unit/contracts/` | 0 | contracts | contract tests |
| `tst/unit/pipeline/` | 3 | pipeline | raster pipeline and streaming tests |
| `tst/unit/qt/` | 6 | qt-ui | Qt5/Qt6 audit, overlay and widget cases |
| `tst/unit/runtime/` | 2 | runtime | worker runtime and supervisor tests |
| `tst/unit/selector/` | 4 | selector | model selector tests |
| `wheels/` | 8 | release | the nxmndr-wire wheel and PROVENANCE.txt |
| `worker/` | 2 | runtime | isolated worker package, manifest, lock and installer |
| `worker/nxmndr_worker/handlers/cloud_image_edit.py` | 5 | cloud | Quick Labels cloud image-edit and cloud model-catalog helpers |
<!-- ownership-table:end -->

**`tst/` (wave4-chunk-7-final.md interface request [7]).** The harness owns `tst/` as a whole; the area rows (`tst/unit/<area>/`, the selector wrapper) keep those test files with their areas. The harness may apply a harness-wide rule to an area's test file and names the file in its commit, as chunk 7 final did for `tst/unit/cloud/test_cloud_worker_process.py` (no dev-venv fallback, `f3cfdd9`); any other change there goes through the area (rule 3).

`tst/` has no `__init__.py` files; name test modules `test_<area>_*.py` and helper modules `_<area>_*.py` so pytest's default import mode does not collide on basenames.
