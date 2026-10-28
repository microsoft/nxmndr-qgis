# nxmndr QGIS plugin: contracts (v1)

Code: `src/contracts/` (standard library only). Fixtures: `src/contracts/fixtures/*.json`. Tests: `tst/unit/contracts/`. Ownership: `docs/OWNERSHIP.md`.

## 0. Load-bearing goals

1. A dedicated worker process with its own Python environment runs every NumPy 2 or ML dependency. QGIS never imports the worker's NumPy, ML packages or native libraries. Nothing in the QGIS interpreter is upgraded to satisfy the worker.
2. Tiled inference, local and remote, uses nxmndr's gRPC `OpenSession`, one bidirectional `StreamPredict` per job, and `CloseSession`. No HTTP session routes. No per-tile unary `Predict` presented as streaming. No tiles or results over the process-control JSON channel.
3. Quick Labels keeps its direct cloud workflow. The HTTP image-edit call runs in a worker helper. It is not a gRPC model type.

If a later change contradicts one of these, stop and raise it with the maintainers.

## 0.1 Change control

- Every top-level contract serializes as a JSON object that starts with `"contract"` and `"version"`. Readers reject another name, another version and any unknown field. `to_dict()` always emits every field; `from_dict()` accepts omitted optional fields. Valid fixture payloads are canonical: `from_dict(p).to_dict() == p`.
- Floats are finite JSON numbers. The one exception is `InputDescriptor.nodata`, which encodes NaN and infinities as the strings `"nan"`, `"inf"`, `"-inf"`.
- A contract changes only in `src/contracts/`: bump its `VERSION`, update the fixtures and this document, then consumers merge.
- The backend repository cannot import the plugin. It keeps verbatim copies of the fixture files it needs in its own test tree (`tst/fixtures/contracts/`), with a table there that names each copy's path in the plugin and its sha256, and a backend test pins that hash. When a plugin fixture changes, the backend copy and its pinned hash change together.

---

## 1. Host dependency contract

### 1.1 Verified baseline (pristine QGIS 3.44.9, macOS arm64)

| Fact | Evidence |
|---|---|
| QGIS Python is 3.12.11; ships numpy 1.26.4, GDAL 3.12.0, rasterio 1.5.0, requests 2.32.5, urllib3 2.6.3, typing_extensions 4.11.0 | `arch -arm64 /Applications/QGIS.app/Contents/MacOS/python -B -c "import ..."`; `ls .../site-packages` |
| QGIS does not ship grpc, google.protobuf, PIL, cv2, skimage, aiohttp | same probe: `ModuleNotFoundError` |
| Generated stubs need grpcio >= 1.76.0 and protobuf >= 6.31.1, < 7 | backend `inference_pb2_grpc.py:11` `GRPC_GENERATED_VERSION = '1.76.0'`; `inference_pb2.py:15-21` `ValidateProtobufRuntimeVersion(PUBLIC, 6, 31, 1)` |
| Backend pins grpcio==1.78.0, protobuf==6.33.6 | backend `nxmndr/pyproject.toml` dependencies |
| Wheels exist for this lane: grpcio 1.78.0 `cp312-cp312-macosx_11_0_universal2`; protobuf 6.33.6 `cp39-abi3-macosx_10_9_universal2` | `WHEEL` files in the dev venv's `lib/python3.12/site-packages/*.dist-info` |
| Inside `QGIS.app` (offscreen, `PYQGIS_STARTUP` probe), grpcio 1.78.0 and protobuf 6.33.6 import from a directory outside the bundle, protobuf uses the `upb` C implementation, numpy stays 1.26.4, the committed `inference_pb2.py` loads, and a loopback gRPC server plus client round-trips a serialized `StreamPredictRequest` with `context["tile_id"]` over one unary call (streaming RPCs not exercised) | probe script run via `QT_QPA_PLATFORM=offscreen QT_ENABLE_HIGHDPI_SCALING=0 PYQGIS_STARTUP=<probe> gtimeout 120 arch -arm64 /Applications/QGIS.app/Contents/MacOS/QGIS --nologo --profile blank`; result `{"grpc": "1.78.0", "protobuf": "6.33.6", "protobuf_impl": "upb", "numpy": "1.26.4", "loopback_tile_id": "r0_c0", "ok": true}` |
| The standalone interpreter `Contents/MacOS/python` cannot load the grpcio extension from outside the bundle: macOS library validation rejects it ("different Team IDs"). Pure-Python protobuf still loads there. | same packages on `sys.path` of the standalone interpreter |

Nothing was installed into `/Applications/QGIS.app` to obtain these results.

### 1.2 What the QGIS interpreter gains

| Package | Pin (all lanes) | Floor | Status |
|---|---|---|---|
| `grpcio` | `1.78.0` | `>=1.76.0` | verified on macOS arm64 QGIS 3.44.9 (1.1) |
| `protobuf` | `6.33.6` | `>=6.31.1,<7` | verified on macOS arm64 QGIS 3.44.9 (1.1) |
| nxmndr wire distribution | a GitHub release asset of the plugin repository, built from the matched backend commit (`requirements-host.txt` names it by url with its sha256) | n/a | `nxmndr-wire` wheel, built by the backend (1.5); downloaded, sha256-checked by pip and installed into the host-deps directory by the same installer, not vendored; release check compares the backend version, the sha256 of a fresh build and the published asset's; import surface listed in 1.5 |
| `typing-extensions` | `4.16.0`, fallback only | grpcio declares `~=4.12` | the install directory is appended to `sys.path`, so a copy the host already ships (QGIS 3.44.9: 4.11.0) always wins; this copy is used only where the host has none |

Nothing else. Specifically: no NumPy change, no Pillow, no OpenCV, no scikit-image, no ML package, and the bundle's own typing_extensions is never replaced. Neither package declares a NumPy dependency (outside extras, grpcio 1.78.0 `Requires-Dist` is only `typing-extensions~=4.12`; protobuf 6.33.6 has none), and the probe in 1.1 shows numpy still 1.26.4 after both load, so the NumPy 1 ABI constraint of the bundle is untouched. The data form of this table is `contracts.host.HOST_REQUIREMENTS`, `HOST_FALLBACK_REQUIREMENTS` and `HOST_REQUIREMENT_FLOORS`. The wire wheel's version follows the backend and is not pinned in `contracts.host` (1.5).

### 1.3 Install rule, owner and fallback

- **Location.** Outside the application bundle, in a per-user directory the host-dependency installer owns. The plugin **appends** it to `sys.path` (packages QGIS ships always win) before anything imports `grpc`; activating at plugin load is fine because it only edits `sys.path` and imports nothing third-party. Reason: the bundle stays pristine and survives a QGIS reinstall; section 1.1 shows an external directory works inside `QGIS.app`.
- **Implementation.** `requirements-host.txt` (grpcio 1.78.0, protobuf 6.33.6, typing-extensions 4.16.0 and the wire wheel, 1.5), `scripts/install_host_deps.py` (`pip install --target ... --no-deps`), `src/host_deps.py` (append and status; runtime area), and the activation call in `src/__init__.py` (qt-ui area).
- **`--no-deps`.** Install exactly the pinned set. grpcio 1.78.0 declares `typing-extensions~=4.12`; QGIS 3.44.9 ships 4.11.0. A dependency-resolving install into the bundle would replace a bundled package. The probe in 1.1 ran with the bundled 4.11.0. The harness's streaming test on this lane covers the grpc code paths that the loopback probe does not exercise.
- **Host tests that need grpc run inside `QGIS.app`** (for example via `PYQGIS_STARTUP`, as in 1.1), never in the standalone `Contents/MacOS/python`, because of library validation (1.1). Whether `qgis_process` carries the same entitlement is not checked.
- **Owners.** The runtime area owns the installer mechanism (same script family as the worker environment install). The cloud area owns the Settings dialog wiring to it (it owns `plugin_settings_dialog.py`). The release area owns the user documentation.
- **Fallback for a lane that cannot take them.** The plugin still loads and Settings still opens. Tiled inference reports an actionable error naming the missing host packages. There is no JSON-relay fallback for tiles.
- **Other lanes.** Linux is verified on two digest-pinned `qgis/qgis` images (qgis-headless workflow, `docs/HARNESS.md` section 2): `ltr-noble` (QGIS 3.44.15, CPython 3.12.3) and `4.2.3-trixie` (QGIS 4.2.3, CPython 3.13.5). The installer puts grpcio 1.78.0, protobuf 6.33.6, typing-extensions 4.16.0 and the wire wheel into the lane's host-deps directory (`cpython-312-linux`, `cpython-313-linux`), and its probe loads grpcio and protobuf from that directory (the workflow's host-deps log). Neither image ships a distro grpcio or protobuf, and on trixie the image's own typing-extensions 4.13.2 wins, as the append rule intends. QGIS 3.40 (no official image) and Windows are not verified. The `4.2.3-trixie` lane runs the full suite as well.

### 1.4 Plugin-load path rule and current inventory

Data form: `contracts.host`. Static check: `python scripts/check_host_imports.py` (stdlib only; exit 1 on any violation). It follows module-level imports and the imports inside the bodies of `classFactory`, `initGui` and `show_settings_dialog` (the plugin imports its UI inside `classFactory`; module-level imports alone reach 2 files), and no other function body; `tst/unit/contracts/test_contracts_host_imports.py` checks that it reaches the UI and Settings and reports a forbidden import behind `classFactory`. The runtime proofs are `tst/unit/qt/test_qt_load_path.py` (QGIS's Python: import, classFactory, initGui, Settings, unload) and the harness's `test_plugin_load_path_is_firewalled` (inside `QGIS.app`), both with `contracts.host.forbidden_loaded`.

- **Allowed on the load path** (`classFactory`, `initGui`, opening Settings): the standard library, `qgis` (including `qgis.PyQt`), `numpy`, `osgeo`, `requests`, `urllib3`. All ship with QGIS.
- **Forbidden on the load path; lazy import allowed:** `grpc`, `google.protobuf`, `nxmndr` (imported at first inference use, so a missing host runtime cannot block load); `PIL`, `cv2`, `skimage`, `rasterio` (only behind an availability guard, the feature degrades); `PyQt5`, `PyQt6` (use `qgis.PyQt`).
- **Never in the QGIS process:** `torch`, `torchvision`, `onnxruntime`, `transformers`, `ultralytics`, `huggingface_hub`, `nxmndr.models`, `nxmndr.server`, `nxmndr.inference.inference`, `nxmndr.inference.image_utils`.
- **Absent after a complete tiled run** (harness assertion): the never-in-host list plus `rasterio`, `PIL`, `cv2`.

Pillow and OpenCV are off the plugin-load path. scikit-image stays under the lazy rule; no plugin module imports it.

**Qt bindings: static rule, runtime exemption.** `PyQt5` and `PyQt6` in the forbidden list are a static-import rule: plugin code imports Qt only through `qgis.PyQt`, and `check_host_imports.py` checks the source. At runtime `sys.modules` cannot tell a direct import from the shim, because `qgis.PyQt` is implemented by importing the host's own binding. The harness observed on QGIS 3.44.9 that PyQt5 and 12 of its submodules are loaded before any plugin code runs, and that `import qgis.PyQt.QtCore` already loads the host's numpy. The runtime firewall therefore exempts the host binding, forbids the other binding, and covers the numpy-2 risk with the check that the plugin prepends no `sys.path` entry, not by listing numpy. Data form: `contracts.host.QT_BINDINGS`, `qt_binding_for(PYQT_VERSION_STR)`, `runtime_load_forbidden(binding)` (the load-path and never-in-host lists without the host binding) and `runtime_tiled_forbidden(binding)` (the after-tiled-run list without it); they return what the harness's `pyqgis_driver.py` derives.

Inventory: `check_host_imports.py` reaches 33 plugin files from `src/__init__.py` and finds 0 forbidden load-path imports and 0 never-in-host imports anywhere under `src/`. `ui.py` imports the Model Browser (`widgets.workflow_manager`), Quick Labels and the Hugging Face package inside the methods that open them, and `widgets/__init__.py` exports lazily, so none of them is on the load path. Quick Labels images are NumPy arrays read and written with QImage, and its GeoTIFFs and polygons come from the host GDAL; `cv2` is imported only inside the host ECC fallback `align_images_ecc` (`widgets/quick_labels_raster.py`), which the widget does not call (the worker aligns).

### 1.5 Lightweight client packaging boundary

The host may import only these nxmndr modules, lazily (`contracts.host.HOST_WIRE_MODULES`):

`nxmndr`, `nxmndr.session_protocol`, `nxmndr.client`, `nxmndr.inference`, `nxmndr.inference.inference_pb2`, `nxmndr.inference.inference_pb2_grpc`, `nxmndr.tensor_bundle`, `nxmndr.constants`, `nxmndr.huggingface`, `nxmndr.huggingface.search`.

Requirements on the backend:

- These modules import only the standard library, `numpy` (must work with 1.26.4), `grpc`, `google.protobuf` and, for `nxmndr.huggingface.search`, `requests` (allowed on the load path, 1.4; QGIS 3.44.9 ships 2.32.5). `nxmndr.huggingface.search` imports `huggingface_hub` and `nxmndr.models` only inside `hf_model_supports_inference` and `to_spec`, which raise `ImportError` in QGIS.
- `nxmndr/inference/__init__.py` is lazy like the package root; importing `nxmndr.inference.inference_pb2` must not import `nxmndr.inference.inference`.
- `pack_tensor_bundle` and `unpack_tensor_bundle` live in the PIL-free module `nxmndr.tensor_bundle`; `nxmndr.inference.image_utils` may keep re-exporting them for the worker.
- One schema: the wire distribution ships the same generated `inference_pb2*.py` files; no copied protocol in the plugin.
- **Distribution.** The wire distribution is named `nxmndr-wire`. Backend `nxmndr/wire/build_wire_dist.py` builds the wheel offline from the same source files as the full package: its `WIRE_FILES` (the ten modules above plus `inference_pb2.pyi` and `inference.proto`, 12 files). Its version is `nxmndr.__version__`; its `Requires-Dist` is `numpy`, `grpcio>=1.76.0`, `protobuf>=6.31.1,<7`, `requests`. It installs into the host-deps directory (1.3) with the same installer and flags as grpcio and protobuf (`--target`, `--only-binary=:all:`, `--no-deps`), so the host's own numpy and requests meet its requirements and nothing transitive is installed. The plugin repository does not carry the built wheel (no binary files in the repository): it is the asset of the GitHub release `nxmndr-wire-<version>` of microsoft/nxmndr-qgis, and `requirements-host.txt` names it by url with its sha256, which pip checks when `scripts/install_host_deps.py` installs it (or a local copy given with `--wire-wheel`, under the same sha256). `scripts/refresh_wire_wheel.py` builds it from `git archive <backend commit>` with its committed line endings (`core.autocrlf` off), setuptools 81.0.0 and `SOURCE_DATE_EPOCH` fixed at 1980-01-01, then rewrites the zip entries with fixed permissions (0644; RECORD 0664) and a Unix creator, so the bytes do not depend on the umask or the Python version (Windows builds, with CRLF METADATA, and zlib-ng builds give other bytes: build on Linux or macOS with classic zlib), writes that line, and refuses changed sources under an unchanged version: a published asset never changes, so the backend version is bumped first.
- The pipeline area codes against the module names above.

### 1.6 Headless QGIS runs: profile lines and startup order

Every headless QGIS process (tests, probes, CI lanes) starts on a fresh isolated profile whose settings file already holds these lines before the first launch (`tst/fixtures/_harness_hygiene.py` `PROFILE_LINES`):

| Section and line | Why | Evidence |
|---|---|---|
| `[authentication]` `generate-random-password-for-keychain=false` | without it, a profile with no master-password hash writes a generated password into the login keychain at startup and, under the offscreen platform, waits forever for the keychain job | QGIS source at final-3_44_9 |
| `[auth]` `use_password_helper=false` | QGIS 3.44 reads the password-helper switch from QgsSettings Section Auth, whose INI section is `[auth]`; the spelling `[authentication]` `use_password_helper=false` is inert (`passwordHelperEnabled()` stays True, and the first `setMasterPassword()` would read the keychain and block) | harness `PYQGIS_STARTUP` probe on macOS QGIS 3.44.9; Linux QGIS 3.44.15 |
| `[authentication]` `use-password-helper=false` | the QGIS 4.x spelling of the same switch | Linux QGIS 4.2.3 |
| `[core]` `httpsfeedqgisorg\disabled=true` | the welcome page fetches `https://feed.qgis.org/` during startup, before `PYQGIS_STARTUP` runs, so no in-process network guard sees it; this key (from `QgsNewsFeedParser.keyForFeed`) stops it, while `app/news-feed/items/<feed>/disabled` and `core/NewsFeed/<feed>/disabled` do not | harness probe on QGIS 3.44.9; Linux QGIS 3.44.15 (7 feed failures gone); not checked on 4.2 |
| `[qgis]` `checkVersion=false` | the startup version check is on in a fresh profile | harness probe on QGIS 3.44.9 |
| `[app]` `news-feed\items\httpsfeedqgisorg\disabled=true` | QGIS 4.2.3 fetches `https://feed.qgis.org/` during startup unless its settings-tree entry `app/news-feed/items/%1/disabled` (default false) is true; it does not read the 3.44 key above. The fetch runs after `PYQGIS_STARTUP`, so only a deferred start reaches it | qgis-headless workflow on QGIS 4.2.3: the fetch, recorded by the driver's Qt guard, and the entry, listed from the settings tree |
| `[fonts]` `downloadMissingFonts=false` | on the Linux images QGIS queues a download of Open Sans from `https://github.com/google/fonts/` during startup and sends it once startup completes (a deferred start); the entry is `QgsSettingsTree` `/fonts/downloadMissingFonts`, default true | the entry on QGIS 3.44.9 (settings-tree API); the download in the qgis-headless workflow on 3.44.15 and 4.2.3 |

The file is `qgis.org/QGIS3.ini` (macOS 3.x), `QGIS/QGIS3.ini` (Linux 3.x) or `QGIS/QGIS4.ini` (Linux 4.x). A run that needs the authentication system sets a known master password with `QgsApplication.authManager().setMasterPassword(<known>, True)`; the keychain is never used.

**Startup order.** `PYQGIS_STARTUP` runs before QGIS sets `qgis.utils.iface` and `qgis.utils.plugin_paths` (observed on QGIS 3.44.9): a startup script that loads the plugin builds its own interface object and stages the plugin directory itself, as the harness does (`pyqgis_driver.py` `make_iface`, `_harness_qgis.stage_plugin`). A deferred start (`docs/HARNESS.md` section 1) runs the harness scenarios only after QGIS's startup has completed; there QGIS has set both, and QGIS 4.2.3 was seen reading its settings from the profile rather than the driver's redirected file (`fonts/downloadMissingFonts` read true inside QGIS with the redirected file saying false), so the lines above must be in the profile before the first launch.

---

## 2. Tile identity contract

### 2.1 One identity scheme

**The tile identity is the string `tile_id`**, and it is the same value in all of these places:

- `TileSpec.tile_id` in the host manifest,
- `StreamPredictRequest.context["tile_id"]` and `StreamPredictResponse.metadata["tile_id"]`,
- `JobEvent.tile_id`,
- `nxmndr.session_protocol.TileEnvelope.tile_id` and `TileProgress.tile_id` where those are used.

Canonical format: `f"r{row}_c{col}"` from the tile's grid position (`contracts.tile_id_for`). Receivers treat it as opaque. It is unique within one job. The row-major ordinal is `TileSpec.index`; it is never an identity in events, signals or the wire. Tile states are exactly `nxmndr.session_protocol.TileStatus`: `pending`, `in_flight`, `ok`, `error`, `cancelled` (a test checks this where nxmndr is importable). The contracts package does not import nxmndr, because pristine QGIS cannot.

### 2.2 Host-side manifest (`contracts.TileManifest`, v1)

The wire `TileManifest` (`inference.proto:157-167`) is a uniform-grid descriptor without tile IDs or per-tile geometry, and the server reads only `total_tiles`. The authoritative manifest is host-side:

| Field | Meaning |
|---|---|
| `job_id`, `session_id` | the job and its caller-generated gRPC session ID (generated before `OpenSession`, reused on retry) |
| `crs`, `geotransform`, `width`, `height` | the input grid (GDAL geotransform order). For rendered input this is the declared capture grid. |
| `tiling` | `TilingSpec(chip_width, chip_height, window_width, window_height, stride_x, stride_y)` |
| `tiles` | ordered `TileSpec`s, row-major |

`TileSpec`: `tile_id`, `index`, `row`, `col`, `chip_origin` (input-grid `(col, row)` of the chip's top-left pixel, may be negative), `read_window` (the part of the chip inside the raster, `[col_off, row_off, width, height]`), `dest_window` (the output pixels this tile writes), `geometry` (map-space corners of `dest_window`: upper-left, upper-right, lower-right, lower-left, through the full affine, so rotated and skewed grids are exact).

Grid convention (v1):

1. `stride == window` on both axes. The written windows partition the raster: every output pixel is written by exactly one tile. `TilingSpec` rejects anything else.
2. `halo_left = (chip_width - window_width) // 2`, `halo_top = (chip_height - window_height) // 2`; the extra pixel of an odd difference goes right or bottom.
3. Tile `(row, col)`: `dest_window = (col*stride_x, row*stride_y, min(window_w, W - col*stride_x), min(window_h, H - row*stride_y))`; `chip_origin = (dest.col_off - halo_left, dest.row_off - halo_top)`; `read_window = chip rectangle ∩ raster`.
4. The chip is always `chip_width x chip_height`. Pixels outside `read_window` are padding: fill value is the input nodata if set and finite, else 0, and they are invalid in the valid mask. In a float chip, nodata samples inside `read_window` carry the same fill, so a NaN or infinite nodata is never sent (the backend rejects non-finite chips); the valid mask still marks them invalid.
5. Placement invariant: prediction pixel `(r, c)` corresponds to input pixel `(chip_origin_row + r, chip_origin_col + c)` when the model output has the chip's height and width. The tile writes `prediction[crop_row : crop_row + dest.height, crop_col : crop_col + dest.width]` to `dest_window`, where `crop_offset = (halo_left, halo_top)` for every tile. `tst/unit/contracts/test_contracts_tiles.py` proves it with a coordinate-coded identity predictor, including a 224 chip with a 32 window.
6. Output shapes that are not chip-sized (classification scalars, detections) are the result decoder's business (pipeline area). YOLO keeps its full-chip output; use `window == chip` for it.
7. The manifest always holds the full grid. A tile that is skipped is `cancelled` with a reason; it is never removed. The manifest is immutable for the run. `TileManifest` validates that `tiles` equals `plan_tiles(...)` exactly.

`manifest.to_wire_manifest()` gives the values for `OpenSessionRequest.manifest` (`total_tiles`, `tile_h/w` = chip, `stride_h/w`, `window_h/w`, `geotransform`, `crs`).

### 2.3 `StreamPredictRequest.context` (v1)

| Key | Rule |
|---|---|
| `session_id` | On every message of a session stream. Must name a session opened with `OpenSession` on this server; an unknown ID fails the stream with `NOT_FOUND` (no fabricated sessions). Absent means a sessionless stream. |
| `tile_id` | On every message of a tile: each data chunk and the end-of-sequence message. Echoed in every per-tile response. A second tile with the same ID in one session is a tile-scope error `duplicate_tile_id`. |
| `batch_size` | Reserved. The v1 server ignores it, and v1 hosts never send it (batch size is a session setting). |
| any other unprefixed key | Reserved. A v1 server never interprets it as an inference option. |
| `opt.<name>` | A per-tile inference option `<name>`. `<name>` matches `^[a-z][a-z0-9_]*$`, is not a reserved key, and uses the same vocabulary as `PredictRequest.options` (for example `opt.sam_input_points`). Sent on the **first** message of the tile only. |

- **Session options** are `OpenSessionRequest.options` minus the session-control keys `max_tile_bytes` and `batch_size`. They use unprefixed names.
- **Effective options for a tile** = session options, then updated by that tile's own `opt.*` entries. Nothing carries over from the previous tile (`contracts.effective_tile_options`).
- **Sessionless streams** have no session options; every option is sent per tile.
- **Capability gate.** A server that implements this layout returns `Capabilities` entry `stream_context_version = "1"`. The host refuses to open a tiled session on a server without it, with an actionable error, rather than sending options an old server would silently drop.
- Reference encoder and decoder: `contracts.encode_tile_context`, `contracts.decode_tile_context`. Fixture: `stream_context_v1.json`.

### 2.4 Chip tensor on the wire

`shape = [H, W, C]` (height, width, bands in `InputDescriptor.bands` order), C-contiguous, little-endian, `dtype` is the NumPy name of the bytes actually sent (`uint8`, `uint16`, `float32`, ...). The declared dtype always matches the bytes: an override casts before serializing or is rejected. Data chunks carry `shape` and `dtype`; the end-of-sequence message carries no data.

**Model input (backend `server/server.py` module docstring).** The server gives the model the chip exactly as sent: the declared shape and dtype, no batch dimension, no band selection, scaling, normalization or transpose. ONNX models receive that array; the PyTorch RPC worker receives it as a float32 tensor of the same shape. Hugging Face models apply their own processor, SAM 3 prompts go through `nxmndr.models.sam`, and `ultralytics_yolo` models convert the chip as `nxmndr.models.ultralytics_yolo` documents. `ModelSpec.preprocessing` and `ModelSpec.postprocessing` are not supported: `LoadModel` and `OpenSession` (also `OpenSession` by `model_id`) refuse a non-empty list with `INVALID_ARGUMENT`. A model that needs other input (for example NCHW float normalized with ImageNet statistics) must carry that preprocessing inside the exported model.

### 2.5 SAM prompt options (unary `Predict.options` and per-tile `opt.*`, same encoding)

All coordinates are **chip pixels**: `x` = column, `y` = row, origin at the top-left corner of the chip's top-left pixel. All points and the box form one object prompt.

| Option | Value |
|---|---|
| `sam_text_prompt` | plain text |
| `sam_input_points` | JSON `[[x, y], ...]` |
| `sam_input_labels` | JSON `[1, 0, ...]`, 1 positive, 0 negative, same length as points; required with points and only with points |
| `sam_input_bbox` | JSON `[x_min, y_min, x_max, y_max]`, one box, `x_min < x_max`, `y_min < y_max` |
| `sam_conf_threshold`, `sam_mask_threshold` | decimal in `[0, 1]` |

The server converts this flat encoding to whatever nesting the model's processor needs. The legacy 4-level nesting `[[[[x, y]]]]` is not valid v1 input. A malformed value is a tile-scope error `malformed_options`; it never falls back to unprompted inference. Reference codec: `contracts.encode_sam_prompt_options`, `contracts.decode_sam_prompt_options`. Mapping map-space prompts into a tile: `contracts.map_to_pixel(geotransform, x, y)` gives input-grid pixel coordinates; subtract `chip_origin`. Per-tile selection (`inference/prompts.py`): a point belongs to a tile when it lies inside the tile's read window (padding is not image content), and point-label pairs stay together; the box is clipped to the read window and a box with no area left is not sent; negative points alone are not a geometric prompt. A tile without a geometric prompt, in a job whose prompt set has geometry, follows `PromptSet.empty_tile_policy`: `skip` leaves it out of the stream and ends it `cancelled` with a reason; `unprompted` sends it without geometry. A text prompt is a session option for every tile.

### 2.6 `StreamPredictResponse.metadata` (v1)

| Key | Rule |
|---|---|
| `session_id` | echoed on every response of a session stream |
| `tile_id` | on every per-tile response, success or error |
| `error` | human-readable message; its presence means failure |
| `error_code` | one of `missing_tile_id`, `duplicate_tile_id`, `unknown_session`, `session_not_open`, `malformed_payload`, `malformed_options`, `chunk_too_large`, `tile_too_large`, `backpressure`, `resource_exhausted`, `inference_failed`, `cancelled`, `internal` |
| `error_scope` | `tile`: only that tile failed; the stream continues. `stream`: the stream is ending; the host marks every unresolved tile `error` with this reason. A tile-scope error carries `tile_id`; a stream-scope error has none. |
| `payload_format` | `raw`: `output` is one array described by `shape`/`dtype`. `npz`: `output` is an NPZ tensor bundle; `bundle_keys` lists the array names comma-separated. |
| `result_type` | `segmentation_mask`, `bounding_boxes`, `embeddings`, `raw` |
| `sam_prompt` | On every successful response from a SAM 3 model (`capability.sam`, 2.8): `geometry` when points or a box were given (geometry wins over text), `text` for a text-only prompt, `none` for the unprompted fallback. Absent for other models. |
| `output_family` | On every successful response from a catalog model (backend `server/dispatch.py` `catalog_output`): `class_vector` (a `[1, K]` output: `result_type=segmentation_mask`, a `[H, W]` `uint16` tile of the argmax class everywhere; with `return_confidence` the confidence tile is that class's softmax probability), `label_map` (`[1, K, H, W]` logits: the segmentation path) or `embeddings` (no class head, or an embedding task: `result_type=embeddings`). An output of another shape is `INVALID_ARGUMENT` for unary `Predict` and a tile-scope `inference_failed` in a stream. Absent for other models. |

Fixed-size catalog models (backend `server/dispatch.py` `check_catalog_chip`): a chip whose height or width is not the model's required size (2.8, `pytorch_model_input_sizes`) is refused before the model runs, a tile-scope `malformed_payload` with `error` `<name> takes only <n> x <n> chips; this chip is <h> x <w>`; the stream continues. Unary `Predict` answers `INVALID_ARGUMENT` with the same text. The inference view sets such a model's chip size itself, so its jobs do not meet this error.

Instance models (`capability.instances`, 2.8): the result is always `result_type=segmentation_mask` with a `(N, H, W)` `uint8` stack at chip size. `N` may be 0 (a valid empty result) and `N=1` is not squeezed. Instance IDs are assigned by the host (4, `instances` role).

Other keys (`corr_id`, latency, device, `progress`) are informational. Each limit check chooses a scope explicitly; the v1 server has two, chunk bytes and tile bytes, both tile scope (2.8); the backend tests tile-scope and stream-scope failures.

The v1 server never sets `error_code` `backpressure` or `resource_exhausted`: it limits chunk bytes and tile bytes, never the number of buffered chunks, and the host's window of `max_inflight` outstanding tiles bounds the stream, so the window cannot deadlock. Both codes stay in the vocabulary (`contracts.ERROR_CODES`), and a host handles them like any other code. Model-cache exhaustion is a gRPC status (`RESOURCE_EXHAUSTED`, section 3), not a tile `error_code`.

### 2.7 Tile states and the event state machine

Transition table (`contracts.TILE_TRANSITIONS`; `core/status.py` holds the same table, and `tst/unit/contracts` checks that they are equal):

| From | Allowed to |
|---|---|
| pending | pending, in_flight, cancelled, error, ok |
| in_flight | in_flight, ok, error, cancelled |
| ok / error / cancelled | itself only (terminal) |

Producer rules (pipeline area): all manifest tiles start `pending`; `in_flight` when submission of the tile to the stream starts; `ok` only after the response is decoded, validated and written; decode, metadata or write failure gives `error`; user cancel gives `cancelled` for every non-terminal tile; transport or process failure gives `error` with a reason; at stream end every remaining non-terminal tile is reconciled; events are emitted incrementally.

Output consistency: a tile is `ok` only when every output of the job took it. When one writer fails after others took the tile, the tile is invalidated in every output it touched (raster pixels back to 0 with the mask invalid, its detections and embedding file removed) and it becomes `error` with `write_failed`; the job goes on. When that invalidation fails too, the job ends `error` with `write_failed` and deletes its partial outputs, like a stream-scope failure.

Output progress: after each tile that `OutputSet.write` wrote (none for a tile that wrote nothing), the job's thread publishes one `output_progress` event per raster output that exists, in the order prediction (role `prediction` or `instances`), confidence: `outputs` holds that one `OutputRef` (the file, at its final path, still being written) and `message` a JSON object `{"kind", "tiles_written", ...}`: `kind` is `labels` (with `label_values`, the sorted class values written so far, or null once more than 256 were seen; at most 512 entries), `instances` (with `instance_count`, the IDs assigned so far), `values` (a float value map) or `confidence`. The first `output_progress` of a path is how the main thread learns that the file exists. It is not terminal.

Consumer rules (`contracts.JobEventGuard`, used by the Qt UI and by any other consumer): drop events of another job, drop a `seq` not greater than the last accepted, drop everything after the job's single terminal event, drop illegal transitions, drop a repeat of a tile's current state. Fixture `job_event_v1.json` carries a step-by-step guard script.

The tile outline palette, legend and dashed cancelled style (qt-ui area) key on `tile_state`.

### 2.8 Server capabilities, negotiated stream limits and load metadata (v1)

`Capabilities` entries (values are decimal strings):

| Key | Value |
|---|---|
| `stream_context_version` | `1` (2.3) |
| `stream_default_chunk_bytes` | the chunk size used when the host requests none: server variable `NXMNDR_STREAM_MAX_CHUNK_BYTES`, default 8 MiB |
| `stream_max_chunk_bytes` | the gRPC message limit (128 MiB) minus 1 MiB for the message's other fields, 133169152: the largest chunk size a host may request |
| `stream_max_tile_bytes` | the largest tile the server accepts: the smaller of `NXMNDR_STREAM_MAX_TILE_BYTES` (default 128 MiB) and the gRPC message limit |
| `stream_max_inflight` | the server's cap on outstanding tiles per stream: `NXMNDR_STREAM_MAX_INFLIGHT`, default 16 |
| `instance_model_classes` | comma-separated model classes served as instance models: `ultralytics_yolo`, or empty when ultralytics is not installed in the server's environment |
| `pytorch_model_classes` | comma-separated PyTorch model catalog names the server builds and runs: `torchvision:<name>` and `torchgeo:<name>`, ordered by family, then name (so `torchgeo:` first); a family whose package is not installed gives none. Computed once per server process |
| `pytorch_model_input_sizes` | the names of `pytorch_model_classes` whose model takes one square chip size only, as `<name>=<pixels>` (a decimal integer, the chip's height and width), comma-separated, in the order of `pytorch_model_classes`; names without a fixed size are absent, and the value is `''` when there are none (backend `','.join(f'{name}={pixels}' for name, pixels in nxmndr.models.catalog.list_input_sizes())`). Computed once per server process. With torchgeo 0.10.1 and torchvision 0.26.0, 14 entries: `torchgeo:earthloc=320`, `torchgeo:scalemae_large_patch16=224`, `torchgeo:vit_base_patch14_dinov2=518`, `torchgeo:vit_base_patch16_224=224`, `torchgeo:vit_huge_patch14_224=224`, `torchgeo:vit_large_patch16_224=224`, `torchgeo:vit_small_patch14_dinov2=518`, `torchgeo:vit_small_patch16_224=224`, `torchvision:maxvit_t=224`, `torchvision:vit_b_16=224`, `torchvision:vit_b_32=224`, `torchvision:vit_h_14=224`, `torchvision:vit_l_16=224`, `torchvision:vit_l_32=224`; without torchgeo, the 6 torchvision entries. A chip of another size fails its tile (2.6) |

Negotiation at `OpenSession`:

- **Chunk size.** A nonzero `TransportCaps.chunk_bytes` is honored exactly as sent; 0 selects `stream_default_chunk_bytes`; a value below 0 or above `stream_max_chunk_bytes` fails `OpenSession` with `INVALID_ARGUMENT`. `OpenSessionResponse` does not echo the chunk size, so the host sends chunks of the size it requested. A larger chunk is a tile-scope `chunk_too_large`.
- **Outstanding tiles.** `OpenSessionResponse.max_inflight` is the smaller of the requested value (the server default when 0) and `stream_max_inflight`. The host keeps at most that many tiles sent and unanswered.
- **Tile bytes.** `OpenSessionResponse.max_tile_bytes` is the smaller of `stream_max_tile_bytes` and the session option `max_tile_bytes` when given (an integer > 0, otherwise `INVALID_ARGUMENT`). A larger tile is a tile-scope `tile_too_large`.

`LoadModelResponse.effective_metadata`:

| Key | Value |
|---|---|
| `model_cache_hit` | `true` when the load reused a resident cache record, else `false` (`LoadResult.cache_hit`, section 3). `OpenSessionResponse.model_cache_hit` carries the same fact for sessions. |
| `capability.sam` | `sam3`, present only when the loaded model's `config.model_type` is `sam3` or `sam3_tracker`; names, paths and model IDs are never consulted |
| `capability.instances` | `ultralytics_yolo` for a model loaded by the Ultralytics adapter (model class `ultralytics_yolo`, format `PYTORCH` or `ONNX`) |
| `capability.window` | `full_chip` for the same models: the host writes the whole chip (YOLO keeps its full-chip output, 2.2 rule 6) |
| `model_family`, `model_class`, `num_classes`, `in_channels` | a catalog model as the PyTorch worker built it: the family, the catalog name, the class count (`''` for a model without a class-head argument, `0` for a headless build) and the input band count |

Source for 2.6, 2.8 and 2.9: backend `server/server.py` (`Capabilities`, `OpenSession`, `LoadModel`), `server/dispatch.py` (`option_bool`, `shape_result`, `run_prediction`) and `models/sam.py` (`resolve_sam_capability`).

### 2.9 Result options (v1)

- **`return_confidence`**: a boolean option, sent like any other option (unary `Predict.options`, session options, or per tile as `opt.return_confidence`). It applies to segmentation results only. When true, the response is an NPZ bundle (`payload_format=npz`) with `mask` and `confidence` (plus `embeddings` when `return_embeddings` is true) and the metadata `has_confidence=true`, plus `confidence_min`, `confidence_max`, `confidence_mean` when the confidence array is not empty. If the mask cannot be prepared, the result falls back to `raw` with a `task_warning`, as it does without the option. When false or absent, the segmentation mask is `raw` unless embeddings are requested. Off by default. Unary and streaming give the same result, because both call one dispatcher.
- **Boolean option values.** `1`, `true`, `yes`, `on` and `0`, `false`, `no`, `off`, empty string, compared case-insensitively after trimming. Any other value is a `malformed_options` error, never a silent false.
- **Instance models (`ultralytics_yolo`).** Option `drop_group_masks` (boolean, default true) drops masks that contain two or more other instances, server-side. `return_embeddings`, `return_confidence` and an `embedding` task are tile-scope `malformed_options`. Model class `ultralytics_yolo` needs format `PYTORCH` or `ONNX`; Hugging Face and TorchHub formats give `INVALID_ARGUMENT`; a server without ultralytics gives `FAILED_PRECONDITION` at load, and only these models fail. Options `conf` and `iou` (decimals in `[0, 1]`) and `max_det` (integer >= 1) are passed to `YOLO.predict`, defaults 0.1, 0.7 and 300; any other value is a tile-scope `malformed_options`. The plugin sends all three with every `ultralytics_yolo` job (`widgets/inference_job.py` `YOLO_DETECTION_OPTIONS`).

---

## 3. Lease API between `server.py` and `managers.py`

The backend implements these names in `nxmndr/server/managers.py` (the implementation may live in another module, but these names stay importable from `nxmndr.server.managers`). `server.py` calls only these.

```python
# ---- errors (all subclass ModelCacheError) ----
class ModelCacheError(RuntimeError): ...
class CacheExhaustedError(ModelCacheError):   # every slot pinned or reserved; retryable
    retryable = True
class ModelInUseError(ModelCacheError): ...     # unload / overwrite of a pinned record
class UnknownModelError(ModelCacheError, KeyError): ...
class UnknownSessionError(ModelCacheError, KeyError): ...
class SessionConflictError(ModelCacheError): ...  # session_id already bound to another model
class SessionClosedError(ModelCacheError): ...    # closed/cancelled/expired/failed/disconnected/shutdown
class ModelLoadError(ModelCacheError): ...        # loader raised; __cause__ is the original
class CacheShutdownError(ModelCacheError): ...

# ---- keys and records ----
@dataclass(frozen=True)
class ModelCacheKey:
    format: str                 # "onnx" | "pytorch" | "huggingface" | "torchhub"
    source: str                 # path or repo id; "sha256:<hex>" for uploaded artifact bytes
    revision: str               # "" if none
    checksum: str               # "" if none
    model_class: str            # "" if none
    task: str                   # lowercase TaskType name or ""
    load_options: tuple[tuple[str, str], ...]  # sorted; only options that change what is loaded
    auth_scope: str             # "" for public; else opaque and non-reversible; never the token

def cache_key_from_spec(spec: inference_pb2.ModelSpec, *, artifact_sha256: str = "") -> ModelCacheKey: ...

@dataclass
class ModelRecord:              # also has the fields model, backend, metadata, spec, device_models
    model_id: str
    key: ModelCacheKey
    def dispose(self) -> None: ...   # replicas, aux resources, owned temp artifacts; idempotent

@dataclass(frozen=True)
class LoadResult:
    model_id: str
    cache_hit: bool

@dataclass(frozen=True)
class SessionLease:
    session_id: str
    model_id: str
    cache_hit: bool
    reused: bool                # True when an idempotent retry returned the existing lease

class ExecutionLease:
    lease_id: str
    model_id: str
    session_id: str             # "" for sessionless calls
    record: ModelRecord
    def model_for_device(self, device_id: str) -> object: ...
    def resource(self, name: str, factory: Callable[[], object]) -> object: ...
    def release(self) -> None: ...          # idempotent
    def __enter__(self) -> "ExecutionLease": ...
    def __exit__(self, *exc) -> None: ...   # release()

@dataclass(frozen=True)
class CacheStats:
    capacity: int
    resident: int
    reserved: int
    pinned: int

class ModelManager:
    def __init__(self, provider, *, capacity: int = 10, session_ttl_s: float = 3600.0,
                 clock: Callable[[], float] = time.monotonic,
                 loader: Callable[[object, ModelCacheKey, dict, list[dict] | None], ModelRecord] | None = None) -> None: ...
    # LoadModel: resident, not pinned
    def load(self, model_spec, *, key: ModelCacheKey, metadata: dict | None = None,
             device_plan: list[dict] | None = None, overwrite: bool = False) -> LoadResult: ...
    # OpenSession / CloseSession / CancelSession / TTL
    def open_session(self, session_id: str, *, model_id: str = "", model_spec=None,
                     key: ModelCacheKey | None = None, metadata: dict | None = None,
                     device_plan: list[dict] | None = None) -> SessionLease: ...
    def close_session(self, session_id: str, *, reason: str) -> bool: ...
    def touch_session(self, session_id: str) -> None: ...
    def session_state(self, session_id: str) -> str: ...
    def expire_sessions(self) -> list[str]: ...
    # Predict / StreamPredict / shared dispatcher
    def acquire_execution(self, *, model_id: str = "", session_id: str = "") -> ExecutionLease: ...
    # UnloadModel / introspection / shutdown
    def unload(self, model_id: str) -> bool: ...
    def get(self, model_id: str) -> ModelRecord | None: ...
    def list_models(self) -> dict[str, ModelRecord]: ...
    def pin_count(self, model_id: str) -> int: ...
    def stats(self) -> CacheStats: ...
    def register_temp_artifact(self, path: str, *, model_id: str = "") -> None: ...
    def shutdown(self, *, drain_timeout_s: float | None = None) -> None: ...
```

Semantics:

- **Capacity.** `resident + reserved <= capacity` at all times. Device replicas and aux resources do not count. Default 10; the server reads `NXMNDR_MODEL_CACHE_CAPACITY` (default 10).
- **Pins.** `pin_count(model_id)` = open session leases bound to it + unreleased execution leases on it. A pinned record is never evicted, unloaded or overwritten. Holding a Python reference is not a pin.
- **Acquire with load** (`load`, and `open_session` with `model_spec`/`key`). If the key is resident: update recency and return it (`cache_hit=True`); `open_session` pins it under the same lock hold. If another thread is loading the key: wait for that load (coalesced) and get the same `model_id`. Otherwise: if full, choose the least-recently-used **unpinned** record; if there is none, raise `CacheExhaustedError` before loading or evicting anything. Remove the victim from the index, reserve the slot, release the lock, dispose the victim, run the loader, then insert the new record (already pinned for `open_session`) and drop the reservation in one lock hold. On loader failure: drop the reservation, leave no record, raise `ModelLoadError` to the loader and to every waiter.
- **Overwrite.** `load(..., overwrite=True)` on a resident key: pinned gives `ModelInUseError`; unpinned is disposed and loaded again under a new `model_id`.
- **Unload.** Unknown `model_id` returns False. Pinned raises `ModelInUseError`. Otherwise remove, dispose, return True.
- **Recency** updates on successful load, cache hit, `open_session`, `acquire_execution`.
- **Sessions.** `open_session` is idempotent: the same `session_id` with the same model (equal key, or equal `model_id`) returns the existing lease with `reused=True` and the pin count unchanged. The same ID with another model raises `SessionConflictError`. With `model_id` only: unknown raises `UnknownModelError`. A failed open leaves no session and no tombstone, so the caller may retry with the same ID.
- **Close.** `close_session(session_id, reason)` with reason in `closed`, `cancelled`, `expired`, `failed`, `disconnected`, `shutdown`: if open, release the session pin exactly once, record a tombstone with the reason, return True. Already closed or unknown returns False and never raises. Tombstones live `session_ttl_s`. `open_session` or `acquire_execution(session_id=...)` on a tombstoned ID raises `SessionClosedError`.
- **Execution leases.** `acquire_execution` takes exactly one of `model_id` (unary `Predict`, sessionless stream) or `session_id` (session stream). Unknown session: `UnknownSessionError`. Tombstoned session: `SessionClosedError`. Unknown or evicted model: `UnknownModelError`. It pins the record and updates session activity. Running calls keep their execution lease after their session closes, so a close or cancel acknowledgement cannot trigger eviction underneath inference.
- **Aux resources.** `lease.resource(name, factory)` returns a record-scoped resource created once per record (concurrent callers coalesce; the factory runs outside the global lock; a failure is not cached). It is disposed with the record. SAM text and geometry variants are aux resources of the SAM record, named with variant and device, for example `"sam3_tracker@cuda:0"`; they are not separate cache entries and do not use capacity.
- **TTL.** `touch_session` and every execution acquire/release update last activity. `expire_sessions()` closes, with reason `expired`, every open session idle longer than `session_ttl_s` that has no live execution lease, and returns their IDs.
- **Shutdown.** `shutdown(drain_timeout_s)`: new acquisitions raise `CacheShutdownError`; all open sessions close with reason `shutdown`; wait for execution leases to drain (forever if `None`); dispose every record exactly once; records still leased after the timeout are disposed with a logged warning.
- **Threading.** Every public method is thread-safe. No loader, dispose or aux factory call runs while the global lock is held. Each record is disposed exactly once.
- **Credentials.** Keys, `ModelRecord.metadata` and logs hold no token. A token needed after load lives in a record field excluded from `repr` and logs.
- **Tests.** Inject `clock` and `loader` for deterministic tests with barriers, not sleeps.

As implemented (backend `server/model_cache.py`, `server/registry.py`, `server/server.py`):

- **Aux resource disposal.** `ModelRecord.dispose()` calls each aux resource's `dispose()`, or `close()` when it has no `dispose()`, once, in the disposing thread; an exception is logged, not raised. A resource whose factory finishes after its record was disposed is disposed by the thread that created it.
- **`touch_session`** raises `SessionClosedError` or `UnknownSessionError` on a closed or unknown ID. The server maps both, at the stream's first message and in the per-tile touch, to the stream-scope session error (`session_not_open`, or `cancelled` for a cancelled session); a stream that starts on an unknown ID gets `NOT_FOUND` (`unknown_session`).
- **`NXMNDR_CACHE_DIR`** (a path, default `~/.cache/nxmndr`, read on each call): the root of the registry file (`model_registry.json`) and of the default model artifact directory (`models/`). Not a numeric dial, unlike `NXMNDR_MODEL_CACHE_CAPACITY`.
- **`create_server(host='127.0.0.1', port=0, *, model_cache_dir=None, max_cores=4)`** returns `(grpc.Server, bound_port, InferenceService)` without blocking; a bind failure raises `RuntimeError`. **`stop_server(server, service, *, grace)`** stops gRPC with `grace`, then `service.shutdown(grace)`: `model_manager.shutdown(drain_timeout_s=grace)`, then the Torch RPC worker stops, so a later server in the same process cannot serve generic PyTorch models. The plugin's worker (`worker/nxmndr_worker/service.py`) uses both; its own `rpc_manager.shutdown()` afterwards is a no-op. It refuses an nxmndr that lacks either (`ServiceStartError`: rebuild the worker environment from the matched backend); there is no fallback.
- **Generic PyTorch records**: the loader builds the model in the PyTorch RPC worker under the record's model ID, and the record owns it as the aux resource `pytorch_rpc_model` (`managers.RPC_MODEL_RESOURCE`), so eviction, `unload` and `shutdown` free it in the worker. `ModelManager(..., rpc_workers=...)` takes the server's `RpcWorkerManager`; without one a PyTorch spec fails to load. `stop_server`'s cache shutdown frees the worker models; then the worker stops, inside `stop_server` (the plugin's worker service also calls `rpc_manager.shutdown()` afterwards, a no-op).
- **Backend test opt-ins** `NXMNDR_TEST_USE_REMOTE_SERVER=1` (reuse an external server) and `NXMNDR_TEST_HF_HUB=1` (Hugging Face Hub tests with network): required CI leaves both unset.

Server integration (`server.py`):

| RPC or event | Manager call | Error mapping |
|---|---|---|
| `LoadModel` | `cache_key_from_spec(spec, artifact_sha256=...)`, then `load(...)` | `CacheExhaustedError` → `RESOURCE_EXHAUSTED`; `ModelInUseError` → `FAILED_PRECONDITION`; `ModelLoadError` → `INTERNAL` |
| `UnloadModel` | `unload(model_id)` | `ModelInUseError` → `FAILED_PRECONDITION` |
| `OpenSession` | `open_session(...)`; `model_cache_hit = lease.cache_hit` | `SessionConflictError` → `ALREADY_EXISTS`; `SessionClosedError` → `FAILED_PRECONDITION`; exhaustion and load as above |
| `StreamPredict` with `session_id` | `acquire_execution(session_id=...)` at the first message, held for the stream, released in `finally`; check `session_state(...) == "open"` before each dispatch; `touch_session` per tile | `UnknownSessionError` → `NOT_FOUND` (`unknown_session`); `SessionClosedError` → stream-scope `session_not_open` |
| `StreamPredict` without `session_id`, and `Predict` | `acquire_execution(model_id=...)` for the call | `UnknownModelError` → `NOT_FOUND` |
| stream ends by client cancel or disconnect | release the execution lease; `close_session(sid, reason="disconnected")` (v1: one stream per session) | none |
| stream-scope server error | `close_session(sid, reason="failed")` | none |
| `CancelSession` | `close_session(sid, reason="cancelled")`; the active stream stops before its next dispatch | unknown ID: `NOT_FOUND` |
| `CloseSession` | `close_session(sid, reason="closed")` (False after a cancel is normal); server returns its summary | unknown ID: `NOT_FOUND` |
| `_cleanup_stale_sessions` | `expire_sessions()` | none |
| server stop | stop the gRPC server with grace, then `shutdown(drain_timeout_s=grace)`: implemented by `stop_server` | none |
| any `CacheShutdownError` | | `UNAVAILABLE` |

---

## 4. Versioned DTO shapes (`src/contracts/`)

All are frozen dataclasses; construction validates. Exact rules live in the code and fixtures.

**ModelSelection v1** (`contract: "model_selection"`): `source_kind` (`local`, `huggingface`, `url`, `azure_foundry`), `locator` (path, repo ID, URL or endpoint; non-empty), `format` (`""`, `pytorch`, `onnx`, `huggingface`, `torchhub`), `task` (`""`, `classification`, `segmentation`, `object_detection`, `embedding`, `custom`), `model_class` (string: `ultralytics_yolo`, a torchvision constructor name, `other`, or `""`), `revision`, `source_metadata` (string map; credential-like keys rejected), `preferred_provider_id`. Legacy aliases such as `hf` are normalized once by the selector before construction. Azure AI Foundry selections carry no `access_token`.

**ProviderConfig v1** (`"provider_config"`): `provider_id`, `compute_kind` (`local`, `remote`, `cloud`), `timeout_s` (required, > 0), `endpoint`, `cloud_provider` (`openai`, `azure_openai`; cloud only), `connection_mode` (`direct`, `proxy`; cloud only), `model` (model or deployment; required for cloud), `api_version` (Azure only), `organization`, `project` (OpenAI only), `credential_ref` (`""` or `<scheme>:<id>`, scheme `qgis_auth`, `os_keyring` or `memory`). A remote provider needs an endpoint. An endpoint containing `@` is rejected. Local worker launch settings (Python path, device limits, cache dir) are runtime settings, not ProviderConfig.

**JobRequest v1** (`"job_request"`): `job_id`, `operation`, `protocol_version` (= 1), `output_dir`, `model`, `provider`, `input` (InputDescriptor), `tiling` (TilingSpec), `prompts` (PromptSet), `options` (request-wide, unprefixed; reserved context keys, `opt.` keys and credential-like keys rejected).

| operation | requires | forbids | crosses the control channel |
|---|---|---|---|
| `tiled_inference` | model, provider (local or remote), input, tiling, output_dir | cloud provider | no; becomes one gRPC session |
| `cloud_image_edit` | provider (cloud), input (rendered), output_dir | tiling, model | yes, `start_helper` |
| `processing_helper` | input, output_dir, `options["helper"]` | tiling, model, provider, prompts | yes |
| `model_catalog` | nothing (provider optional) | input, tiling, prompts, model | yes |

**InputDescriptor**: `mode` (`native`, `rendered`), `source_uri`, `provider_key`, `crs`, `geotransform`, `width`, `height`, `bands` (1-based, model channel order), `dtype` (dtype of the chip given to the model), `nodata` (number, NaN allowed, or null), `apply_scale_offset`. Rendered input is `uint8`. `apply_scale_offset` needs `float32` or `float64`.

**PromptSet**: `text`, `points` (`[x, y, label]`, label 1 or 0), `box` (one `[x_min, y_min, x_max, y_max]` or null), `coordinate_space` (`map` = input CRS, `pixel` = input grid), `empty_tile_policy` (`skip` or `unprompted`).

**Helper operations (`src/cloud/jobs.py`, `worker/nxmndr_worker/handlers/cloud_image_edit.py`).** `cloud_image_edit` options: `prompt`, `size` (default `1024x1024`), `align` (boolean string), `output_stem`. Its `helper_result`: `outputs` (the returned image, `<output_stem>_api_raw.png`), `size` (`[width, height]`), `cloud_provider`, `connection_mode`, `model`, and, when `align` is true, `alignment` with `status` (`aligned`, `failed` or `unavailable`) plus `path`, `matrix`, `correlation` when aligned, or `reason`. A cloud `model_catalog` (registered as `model_catalog:cloud`) returns `models`, `listing` (`available` or `unavailable`) and `image_edit_verified`; direct Azure also returns `connection` (`ok` or `reachable`) and `reason`. Credentials: direct OpenAI sends its API key; direct Azure's `credential_ref` names the stored sign-in record while the secret sent in `WorkerCommand.secrets` is the current access token; proxy mode sends no credential.

**Selector payload.** `ModelSourceSelector.model_selected(dict)` carries `ModelSelection.to_dict()` under the key `model_selection` (`model_selection.SELECTION_KEY`), beside the allowlisted legacy fields `model_selection.PAYLOAD_FIELDS`. Consumers take the selection with `model_selection.normalize_selection(payload)` (the embedded selection when present); the job builder does so and only replaces `task` with the inference view's task.

**JobEvent v1** (`"job_event"`): `job_id`, `seq` (strictly increasing per job), `kind` (`started`, `progress`, `tile_state`, `output_progress`, `result`, `error`, `cancelled`), `session_id`, `tile_id` and `tile_state` (only on `tile_state`), `progress` (only on `progress`, in `[0, 1]`), `message` (required on `error`; on `output_progress` the JSON object of 2.7), `error_code`, `outputs` (on `result`; exactly one `prediction`, `instances` or `confidence` output on `output_progress`, `contracts.OUTPUT_PROGRESS_KINDS`; none on the other kinds). `output_progress` belongs to v1 without a version bump because JobEvent is produced and read only inside the plugin. `result`, `error`, `cancelled` are terminal; exactly one per job. `error_code` on tile and job events: the server's codes (2.6) pass through unchanged; the host adds `input_read_failed`, `decode_failed`, `write_failed`, `no_response` (the stream ended without an answer for the tile), `timeout` (no response for `ProviderConfig.timeout_s` while tiles were outstanding), `transport_failed` (gRPC or worker failure, or the local worker did not start), `invalid_job`, `no_result` (no tile succeeded), `server_incompatible` (no stream context v1 or no stream limits in `Capabilities`) and `internal` (`inference/orchestrator.py`, `inference/streaming.py`).

**OutputRef**: `path`, `role` (`prediction`, `confidence`, `embedding`, `instances`, `vector`, `quick_labels`), `metadata` limited to `job_id`, `provider_id`, `model_locator`, `model_format`, `task`, `input_mode`, `created_utc`. Tiled-job outputs (`inference/io.py`): GeoTIFFs on the input grid (same CRS and affine transform) whose internal mask marks a pixel valid only when its tile succeeded and its input pixel was valid; label maps (`prediction`) are `uint16`, instance maps (`instances`) `uint32` with IDs unique within the job, per-pixel values `float32`; `confidence` is a second `float32` GeoTIFF with the same mask; detections are a GeoPackage polygon layer named `detections` (`vector`); `embedding` is a directory of `<tile_id>.npy` files plus `manifest.json`, with no layer. GeoTIFFs are written at their final path and carry the GDAL metadata item `NXMNDR_PARTIAL=1`, with the mask in the sidecar `<path>.msk`, until they are finalized; the GeoPackage and the embeddings directory are written under a temporary name and renamed on success; a cancelled or failed job leaves none. On the main thread only, `inference.io.attach_job_outputs` adds a finished job's outputs to the project, and `inference.io.attach_provisional_output` adds a running job's raster that an `output_progress` event names; `attach_job_outputs` then keeps that layer.

**WorkerCommand v1 / WorkerEvent v1 / WorkerReady**: section 5.

**TileManifest v1**: section 2.2.

---

## 5. Process control (worker lifecycle)

- Channel: QProcess stdin (QGIS to worker) and stdout (worker to QGIS), one JSON object per line (`contracts.encode_line` / `decode_line`). stderr carries logs only. Tiles and results never use this channel.
- Handshake: the worker's first stdout line is `WorkerEvent(event="ready", ready=WorkerReady(...))` with `worker_version`, `contracts_version`, `python_version`, `numpy_version`, `grpc_endpoint` (loopback `host:port` of the worker's nxmndr gRPC service), `pid`, `capabilities`. QGIS requires `contracts_version == 1` and a ready line within its bounded startup time (value set by the runtime area), otherwise it terminates the process and reports the reason.
- Commands: `start_helper` (carries a helper `JobRequest`), `cancel` (`target_request_id`), `shutdown`. Every command has a unique `request_id`.
- Events: `helper_progress`, then exactly one of `helper_result`, `helper_error`, `helper_cancelled` per helper request, all with the helper's `request_id`; `cancel_ack` (request_id = the cancelled helper's ID); `shutdown_ack` (request_id = the shutdown command's ID); `fatal` (process-level failure, no request_id).
- Tiled job cancellation does not use this channel: it uses `CancelSession` plus cancelling the active `StreamPredict` call.
- Secrets: `WorkerCommand.secrets` maps the job provider's `credential_ref` to its value, only on `start_helper`, only for that provider's reference. It is excluded from `repr`; log `redacted_dict()` only. No other contract carries a secret. QGIS resolves the secret immediately before sending.
- Shutdown: send `shutdown`, wait for `shutdown_ack` and process exit, then bounded terminate/kill (the runtime area sets the bounds). Restart after a crash starts a fresh handshake.

---

## 6. Raster-source adapter and native versus rendered input (host side, pipeline)

```python
class RasterSourceAdapter(Protocol):          # implemented in core/adapters.py
    def describe(self) -> InputDescriptor: ...
    def read_chip(self, tile: TileSpec, tiling: TilingSpec) -> tuple["numpy.ndarray", "numpy.ndarray"]:
        """(chip [chip_height, chip_width, len(bands)] of descriptor.dtype, valid mask [chip_height, chip_width] bool)."""
    def close(self) -> None: ...
```

- `native`: exact integer windows through QGIS's GDAL (`read_window` placed at `tile.read_offset` in the chip), bands in `descriptor.bands` order, no resampling, no renderer stretch, scale/offset only when `apply_scale_offset`. Nodata pixels and padding are invalid in the mask. The adapter opens its own dataset handle per task; it never touches live project layers off the main thread.
- `rendered`: QGIS renders or exports onto the declared grid (`geotransform`, `width`, `height`); RGB(A) `uint8`. The capture extent uses the map output size, not the widget grab.
- A rasterio reader may exist only as an optional adapter behind the same Protocol.

---

## 7. Cross-component agreements

- **Cancellation.** The host calls `CancelSession(session_id, reason)` and cancels the active `StreamPredict` call. Every non-terminal tile becomes `cancelled` with the reason. The job emits one terminal `cancelled` event. No result layer is attached, and the layers the inference view showed while the job ran leave the project. Partial outputs are deleted. Late responses are dropped by `JobEventGuard` (terminal reached). Order and threads: section 8.
- **File lifetime.** Temporary inputs (captures, rendered exports, helper inputs) live until the job's terminal event and until every helper request that references them reached its terminal worker event. GeoTIFF outputs are written at their final path in `output_dir`, marked partial until they are finalized; the GeoPackage and the embeddings directory are written to a temporary name and renamed into place only on success; a cancelled or failed job deletes them all. Only the main thread adds layers or changes `QgsProject`: a running job's raster layers from its `output_progress` events (removed again when the job is cancelled or fails), the other outputs after a terminal `result`.
- **Output metadata.** `OutputRef.metadata` uses only the keys in section 4. When written as QGIS layer custom properties, each key gets the prefix `nxmndr_`.
- **Vocabulary.** Source kinds, formats, tasks, compute kinds, cloud providers, connection modes, operations, tile states, error codes: exactly the tuples in `src/contracts/`.

---

## 8. Design decisions

Each entry is a default the components share so that they agree. Change an entry only through the contracts area (`docs/OWNERSHIP.md`). An entry that adds a numeric dial says so; the others add none.

1. Tile identity is the string `r{row}_c{col}`; the integer ordinal `TileSpec.index` is not an identity (2.1).
2. v1 tiling requires `stride == window`; halo floor-split left/top (2.2). Reason: other combinations leave gaps or make overlapping writes depend on arrival order.
3. Chips pad out-of-raster pixels with nodata or 0 and mark them invalid (2.2).
4. Per-tile options use the `opt.` prefix on the first message of a tile; all unprefixed context keys are reserved (2.3).
5. Capability key `stream_context_version = "1"` gates tiled sessions (2.3). Reason: an old server would drop prefixed options silently.
6. SAM prompts use a flat chip-pixel encoding; the server converts to model nesting (2.5).
7. Response metadata carries `error_code`, `error_scope` and one `payload_format` key for unary and streaming results (2.6).
8. `StreamPredict` with an unknown `session_id` is rejected, not fabricated (2.3, 3).
9. v1: one `StreamPredict` per session; a client disconnect closes the session (3).
10. Closed session IDs are tombstoned for `session_ttl_s` (3).
11. SAM variants are record-scoped aux resources, not cache entries (3).
12. Server variable `NXMNDR_MODEL_CACHE_CAPACITY`, default 10 (3). It is a numeric dial.
13. Host gains exactly grpcio 1.78.0, protobuf 6.33.6 and the wire distribution, plus typing-extensions 4.16.0 only where the host has none; installed outside the bundle with `--no-deps` and appended to `sys.path` (1.2, 1.3).
14. The PIL-free codec module is `nxmndr.tensor_bundle` (1.5).
15. `credential_ref` schemes are `qgis_auth`, `os_keyring`, `memory` (4).
16. `WorkerCommand.secrets` is the only secret-carrying field (5).
17. The tile transition table is fixed exactly as listed, including `pending -> ok` (2.7). Producers still pass through `in_flight`.
18. `JobEventGuard` drops same-state repeats (2.7).
19. `ProviderConfig.timeout_s` has no default (4).
20. `Capabilities` publishes the stream limits as `stream_default_chunk_bytes`, `stream_max_chunk_bytes` (the gRPC message limit minus 1 MiB), `stream_max_tile_bytes` and `stream_max_inflight` (2.8). Their values come from the server variables listed there.
21. A requested `TransportCaps.chunk_bytes` is honored as sent, up to `stream_max_chunk_bytes` (the gRPC message limit minus 1 MiB); the server does not echo it (2.8).
22. `LoadModelResponse.effective_metadata` carries `model_cache_hit`, and `capability.sam` for SAM 3 architectures (2.8).
23. Response metadata `sam_prompt` is `geometry`, `text` or `none` on SAM 3 models (2.6).
24. Boolean option `return_confidence`, off by default: segmentation results come as an NPZ bundle with `mask` and `confidence`, the same in unary and streaming (2.9).
25. The v1 server never emits `error_code` `backpressure` or `resource_exhausted`; there is no server-side chunk-count limit, and the host's `max_inflight` window bounds outstanding tiles. Both codes stay in the vocabulary (2.6).
26. The wire client ships as the `nxmndr-wire` wheel (backend `nxmndr/wire/build_wire_dist.py`, version = `nxmndr.__version__`), installed into the host-deps directory by the same installer as grpcio and protobuf (1.2, 1.3). The plugin does not vendor it: the built wheel is a GitHub release asset of the plugin repository, and `requirements-host.txt` names it by url with its sha256 (the release-asset entry below; 1.5).
27. `PyQt5`/`PyQt6` in `LOAD_PATH_FORBIDDEN` is a static-import rule. The runtime firewall exempts the host's own binding, forbids the other, and relies on the no-prepended-`sys.path` check for the numpy-2 risk (`contracts.host.runtime_load_forbidden`, 1.4).
28. One runner protocol and one layer attacher. `InferenceController.start_job(manifest, runner)` runs the pipeline area's `widgets.inference_worker.JobRunner`: `start(emit)` hands every `JobEvent` to `emit` from the producing thread inside the tracker's lock (seq order), besides its `job_event` signal; `cancel()` cancels. Outputs are attached by `inference.io.attach_job_outputs` (section 4 roles, custom properties `nxmndr_<key>`); there is no `tile_status(int, str)` path.
29. A local job whose worker is not ready starts it and waits on the main thread (polling at `cloud.runner.READY_POLL_S`); the endpoint is read in state `ready` only, again for every job. The Hugging Face token reaches the job only as `JobRunner(model_token=...)`, called on the main thread just before the task that opens the session is queued; it is never in a `JobRequest`.
30. The worker registers a cloud provider's `model_catalog` handler under `model_catalog:cloud` (`nxmndr_worker.handlers.helper_key`), so an ML model catalog can use `model_catalog` without collision.
31. `metadata.txt` advertises `qgisMinimumVersion=3.40`, `qgisMaximumVersion=4.99` (reasons in `QT_MIGRATION.md`). Tested: QGIS 3.44.9 on macOS arm64, QGIS 3.44.15 and QGIS 4.2.3 on Linux (README, Tested QGIS versions).
32. The `nxmndr-wire` wheel is a GitHub release asset of the plugin repository (tag `nxmndr-wire-<version>`, the backend's `nxmndr.__version__`), never a file in the repository; `requirements-host.txt` names it by url with its sha256, which pip checks at install; `scripts/refresh_wire_wheel.py` builds it with committed line endings, fixed file dates and permissions and a pinned setuptools, so the bytes depend only on the wire sources, and writes that line; it refuses changed sources under an unchanged version, because a published asset never changes; `scripts/release_check.py` compares the backend version at the matched commit, the sha256 of a fresh build and the sha256 of the published asset (1.5).
33. Ultralytics (`ultralytics==8.4.142`, AGPL-3.0, named in the README's dependency table) is in the worker manifest and lock: local YOLO (DelineateAnything) is one of the paper's three workflows. The backend imports it lazily; without it only local YOLO fails, with `FAILED_PRECONDITION`. Because ultralytics declares `opencv-python` and both OpenCV distributions install the same `cv2` package, the worker pins `opencv-python==5.0.0.93` instead of `opencv-python-headless`.
34. The backend keeps its documented `OPENAI_*` environment fallback for standalone use. The plugin's worker receives credentials only through `WorkerCommand.secrets` (5), and the worker environment scrub (`src/runtime/environment.py`) keeps `OPENAI_*`, `HF_TOKEN` and similar variables out of it. The backend's `OpenAIChatGptVisionProvider` takes an optional `project`, because the openai client it builds accepts one.
35. `ModelSpec.preprocessing` and `postprocessing` stay refused with `INVALID_ARGUMENT`; the expected model input is documented in 2.4.
36. The plugin has no segmentation panel (Generate Embeddings, Run Model Decoder): the panel read one embedding file for the whole canvas extent, a tiled job writes one embedding file per tile, and no code joins the two (`docs/UI_SURFACE.md`, Segmentation panel).
37. The Ultralytics YOLO adapter takes `conf`, `iou` and `max_det` as per-request options (2.9). Defaults: `conf` 0.1, the detection confidence threshold of the paper's DelineateAnything run; `iou` 0.7 and `max_det` 300, Ultralytics 8.4.142's own predict defaults (`cfg/default.yaml`), which that run left unchanged. Ultralytics' own `conf` default is 0.25. Backend `nxmndr.models.ultralytics_yolo` (`DEFAULT_CONF`, `DEFAULT_IOU`, `DEFAULT_MAX_DET`) and the plugin's job request carry the same values. The three defaults are numeric dials, each with the source named.
38. The worker package accepts CPython 3.12 and 3.13: `worker/pyproject.toml` `requires-python = ">=3.12,<3.14"`. Reason: the QGIS 4 Debian 13 image runs CPython 3.13.5, and its `linux-x86_64-cp313` lock cannot be frozen or installed under a `<3.13` bound ("3.13.5 not in '<3.13,>=3.12'"); every CPython version below the bound has a lock in `worker/locks`.
39. Tile acceptance is transactional across a tile's outputs (2.7). `OutputSet.write` prepares everything before it touches a writer, then writes prediction, confidence, detections and embeddings in that order; the tile is `ok` only when all of them took it. If one fails, every writer the tile touched, the failing one included, invalidates the tile (`invalidate(tile)` on each writer: GeoTIFF pixels 0 with the mask invalid, the tile's GeoPackage features deleted, its embedding file and manifest entry removed), instance IDs and class values of the tile are not counted, and the tile is `error` with `write_failed`. If an invalidation fails, `OutputInvalidationError` ends the job `error` with `write_failed`: the stream is closed and the partial outputs are deleted. Reason: without it, a tile shown red can keep valid prediction pixels in a finalized output (reproduced with an injected confidence-writer failure).
40. Headless QGIS runs have two start modes (1.6; `docs/HARNESS.md` section 1): `sync`, the scenarios inside the `PYQGIS_STARTUP` script (QGIS 3), and `deferred`, the scenarios from QGIS's event loop after `iface.initializationCompleted`, with `--noplugins`. `auto`, the default, defers on QGIS 4 and later, because QGIS 4.2.3 crashes when a layer is added to `QgsProject.instance()` before its welcome screen exists. A deferred start lets QGIS's own startup finish, so the isolated profile gains the two lines of 1.6 that switch off its news-feed fetch on 4.2.3 and its font download on Linux. Case-study and pipeline host checks are lane-aware: the host NumPy is the one the lane's QGIS build ships (1.x on QGIS 3, 2.x on QGIS 4; exact on the measured lanes), never the worker's. Numeric dials, both harness-only: the deferred start's poll interval (100 ms, the release install driver's) and its start limit (half of the run's timeout).
41. Generic PyTorch models (format `PYTORCH`, model class other than `ultralytics_yolo`) are routed by identity. Backend `server/managers.py` (`RpcWorkerManager`) and `server/rpc_worker.py`:
    - The PyTorch RPC worker holds a registry keyed by the cache record's model ID. `_rpc_load(model_id, spec)` builds the model and returns its device and a fingerprint (sha256 of the class and the state dict), refusing an ID already in use; `_rpc_infer(model_id, tensor, device_hint)` runs exactly that model or raises `rpc_worker.UnknownModelError`; `_rpc_unload(model_id)` frees it; `_rpc_stop` ends the worker. `rpc_sync` receives these function objects, never their names. A failed `_rpc_stop` is logged, then the worker is terminated.
    - A PyTorch `ModelRecord` owns its worker model as the aux resource `pytorch_rpc_model` (section 3), so eviction, `UnloadModel` and shutdown free it in the worker, and two records never share one worker model. Record metadata carries `rpc_device` and `rpc_fingerprint`. The model class is resolved by the names registered in the server process (`nxmndr.models.register_pytorch_model`); an unregistered name fails the load. The model catalog names (`torchvision:<name>`, `torchgeo:<name>`; the model catalog entry below) resolve after the registered ones.
    - Start order: the loader starts the worker on first use. The child, always started with the `spawn` method so it inherits no gRPC or torch threads, reports ready over a loopback socket just before its rendezvous; only then does the server join the two-rank group as the driver. Each of the two phases is bounded by `RPC_STARTUP_TIMEOUT_SECONDS` = 60 s, a numeric dial: torch's default RPC timeout (`torch.distributed.rpc.constants.DEFAULT_RPC_TIMEOUT_SEC`), the bound the RPC group puts on every call. A warm start takes about 0.5 s on macOS arm64. A child that exits or never reports fails `LoadModel` or `OpenSession` with `INTERNAL` (`ModelLoadError`) naming the cause, is terminated, and a later load starts again. In external worker mode (`NXMNDR_RPC_EXTERNAL_WORKER=1`) the server starts no child: it waits, bounded by the same `RPC_STARTUP_TIMEOUT_SECONDS`, for a worker started on any host with `python -m nxmndr.server.rpc_worker --master <addr> --port <port> --device <device>` to report ready over TCP on `MASTER_PORT + 1`, and a load that finds no worker fails with `FAILED_PRECONDITION`, leaving the state idle for a later load.
    - torch cannot join a second RPC group in one process: its store prefixes are numbered per process, so a fresh child never meets a second attempt (measured with torch 2.11: `rpc_prefix_1` against `rpc_prefix_0`, `default_pg/2` against `default_pg/0`). A failure inside the rendezvous, or a worker that exits after it started, therefore disables PyTorch models until the server restarts: `LoadModel` says so, and `Predict` or `StreamPredict` on a resident PyTorch record fails with `UNAVAILABLE` `rpc_worker_not_available`. At exit the server stops the worker before any local RPC shutdown.
42. The endpoint's scheme selects the gRPC transport. The canonical client (backend `nxmndr.client.parse_endpoint`) applies it to every channel it creates; control calls and streams share one channel, rebuilt the same way after a reset:
    - `https://host[:port]`: TLS, default port 443, with `grpc.ssl_channel_credentials()` (the default root certificates) unless the caller passes `credentials`. gRPC validates the server certificate against `host`. An https endpoint never falls back to plaintext.
    - `http://host[:port]` (default port 80), `grpc://host[:port]` and a bare `host:port`: plaintext. The local worker's loopback endpoint (section 5, `grpc_endpoint`) stays plaintext. Other gRPC targets (`unix:`, `dns:`) are dialed as given, in plaintext. A path, query or user in an `https://`, `http://` or `grpc://` endpoint is a `ValueError`.
    - The plugin passes the configured endpoint unchanged to both wire clients (`inference/streaming.py`) and has no TLS logic of its own. It refuses an `https://` endpoint when the installed wire client has no `parse_endpoint` (an older client), because that client would dial it in plaintext.
43. A remote inference provider's endpoint keeps the form the user typed; the plugin never adds a scheme to it, so a plaintext remote gRPC server needs no explicit `http://` URL. With the endpoint-scheme rule above, a bare `host:port` is plaintext and `https://` is the only way to TLS (`http://` and `grpc://` are plaintext too). Cloud HTTP endpoints (Azure proxy, Azure direct endpoint, OpenAI base URL) keep `sanitize_host` and its `https://` default.
    - `plugin_settings.sanitize_grpc_endpoint` normalizes remote provider endpoints: it strips whitespace and trailing slashes, keeps `https://`, `http://` and `grpc://` as typed, and leaves a bare `host:port` or `host` unchanged. It raises `ValueError`, naming the reason, for another scheme, a missing host, or a path, query or user name (a `/`, `?`, `#` or `@` after the `scheme://`, or anywhere in a bare address). Callers: `PluginSettings.remote_inference_providers` (the provider list and the legacy `inference/remote_endpoint` key), `PluginSettings.set_remote_inference_providers` (refuses before it writes anything), `provider_registry._build_registry_from_settings` and the Settings dialog's remote provider rows, which show the reason and save no provider list.
    - Stored endpoints. Entries saved by earlier builds are migrated once (entry 45). A stored endpoint the normalizer refuses (for example `https://grpc://host:port`, an earlier build's prefix on `grpc://`) is returned as stored, so Settings shows it for correction; the registry lists it, and a job on it fails with the `ProviderConfig` or wire-client error.
44. An entry point ships only with an end-to-end proof; work that is not ready is not loaded, and the shipped plugin shows no placeholder. `docs/UI_SURFACE.md` lists every entry point a user can reach (menu actions, docks, dialogs, toolbars, tabs, buttons that start an operation, options that select a backend path) with its status (`kept`, `removed`, `hidden until ready`) and the tests that drive its path to the nxmndr server in the matched worker environment, the worker's cloud helper or a loopback stand-in for an external service. A path without such a proof is removed or hidden: it is not shown disabled with a reason, and it is not listed as unsupported while it is on screen. Placeholder wording is not shipped ("coming soon", "under development", "not implemented", "TODO", "placeholder" anywhere a widget or message box shows text; "unavailable" and "not yet" on a control). Gates: `tst/unit/qt/_qt_case_surface.py` (the Models menu and the docks equal the table's `kept` rows, every located row matches the running plugin, no button or action starts disabled without code that enables it, no text on screen matches the placeholder patterns) and the `ui-placeholders` check of `scripts/release_check.py` over `src/`. Removed under this rule: the segmentation panel (entry 36), the Model Browser's Azure AI Foundry tab (the server refuses its selections), the "Other (torch.load)" model class (the Local tab offers only the classes the server serves; the model catalog entry below), and Debug mode (its documented effect did not exist). Three kept rows have an open proof gap, listed in the table: Settings > Inference Providers and the Hugging Face and Azure AI Foundry sign-ins.
45. Remote provider endpoints saved by earlier builds are migrated once per profile to plaintext `host[:port]`, so a plaintext remote gRPC server needs no explicit `http://` URL there either. Every earlier build, from the initial commit on, saved a typed `host:port` as `https://host:port`, and its wire client removed `https://` and `http://` and dialed plaintext, so such a stored scheme records no choice of TLS; under the typed-endpoint rule above it would dial TLS against a plaintext server.
    - Marker: the integer settings key `inference/remote_providers_schema` (`plugin_settings.INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA`). Absent or 1 is an earlier build's form; 2 (`REMOTE_PROVIDERS_SCHEMA`) is the typed-endpoint form. The value 2 is a schema version, not a numeric dial.
    - `PluginSettings.__init__` runs the migration after the cloud-provider migration, so at plugin load (`ui.py`) and before any read. While the marker is absent or below 2, each endpoint in the provider list (`inference/remote_providers`) and in the legacy `inference/remote_endpoint` key that `sanitize_grpc_endpoint` reads as `https://` or `http://` without a path becomes its bare `host[:port]`: scheme dropped, port kept (none added where none was stored, as the earlier wire client dialed it), other entry fields kept. Each rewrite logs one INFO line on `nxmndr.settings` naming the provider, the old and the new value. Then the marker is written as 2, and the migration does not run again for that profile. A fresh profile gets only the marker. An endpoint the normalizer refuses (a path, a user name, `https://grpc://host:port`) is left as stored, as the typed-endpoint rule reads it.
    - After the migration an endpoint keeps the scheme typed: `https://` is TLS.
    - A profile without the marker is migrated even when an `https://` endpoint in it was typed for TLS: that endpoint becomes plaintext, with its log line, until `https://` is typed again.
46. After a user cancel, only the job's own thread talks to the session. That thread publishes the terminal `cancelled` event, then sends `CancelSession`, waits for its answer, then sends `CloseSession`. The thread that cancels (the `nxmndr-cancel` thread that `_cancel_async` starts for `JobRunner.cancel` and for `TiledInferenceTask.cancel`, the QGIS task manager's cancel; `src/widgets/inference_worker.py:151-159`, `:279-280`) marks the job cancelled and cancels the active `StreamPredict` call in the client; it sends no session RPC.
    - Reason. When the cancelling thread sends `CancelSession` itself (the two-thread order), cancelling the stream call wakes the job's thread, which sends `CloseSession` while `CancelSession` can still be in flight on the same channel. The server serves the two RPCs on different handler threads, and the first `close_session` of an open session records its reason (backend `server/model_cache.py`, `ModelCache.close_session`). `CloseSession` answers `closed` when it closed the session, else the recorded reason (`server/server.py`, `CloseSession`); `CancelSession` answers `cancelled` or the recorded reason (`server.py`, `CancelSession`). So when the server serves `CloseSession` first, the session and the job's `close_status` end `closed` while the job outcome and its tiles are `cancelled`. `CloseSessionRequest` has no reason field (`session_id`, `force`), so the order is fixed on one thread.
    - Plugin rule. `TileTransport.interrupt()`, any thread: cancel the active stream and send nothing; a later `stream()` yields nothing (`src/inference/streaming.py:278-285`). `TileTransport.cancel(reason)`, the job's thread only: `interrupt()`, then `CancelSession` once (`streaming.py:287-302`). `JobControl.cancel()` and `JobControl.bind()` call `interrupt()` only (`src/inference/orchestrator.py:134-154`). The cancelled branch of `run_tiled_job` reconciles the tiles, deletes the partial outputs, publishes the terminal event, then calls `transport.cancel(reason)` and `transport.close()` (`orchestrator.py:351-359`).
    - Promptness: the terminal event comes before any session RPC, so a cancel stays prompt when the server has no free handler thread (`test_cancel_is_prompt_when_the_server_has_no_free_handler_thread`). Cost in that case: the job's thread waits for `CancelSession` and then for `CloseSession`, one after the other instead of on two threads at once; the wire client retries only UNAVAILABLE, so each of the two calls waits up to one `timeout_s`. The terminal event, the tiles and the outputs do not change. The server has at least 32 handler threads whatever `max_cores` is, so the test starts that server with `handler_threads=1` (`tst/fixtures/_harness_servers.start_worker_server`).
    - Close status after a user cancel: `cancelled`; `disconnected` when the server's stream handler ends before `CancelSession` is served (possible because the stream is cancelled first); or a `close_failed` message when the server does not answer. Never `closed`.
    - `JobControl.cancel()` does not wait for the network. `_cancel_async` (`src/widgets/inference_worker.py:156-159`) runs it on its own thread, which is harmless; its docstring says the call sends no RPC.
    - Regression test: `CancelOrderTest` in `tst/unit/pipeline/test_pipeline_streaming.py:269-301` (its doubles `_SessionServer` and `racing_wire` at `:191-266`) runs a job over `GrpcTileSession` with a fake wire client. Its server applies the close rule above; its network delivers a `CancelSession` from any thread but the job's only after the job's `CloseSession` was served, the order that ends a session `closed`. It fails with the two-thread order (close status `closed`) and passes with the current one. Each of its waits is bounded by `HOLD_LIMIT_S` = 10 s, a test-only numeric dial, so that a regression fails instead of hanging (the test takes about 0.05 s).
47. The Local tab offers every PyTorch model catalog class the server serves, plus Ultralytics YOLO, in a combo that filters as the user types. Numeric dials, test-only: the catalog scenario's seeds (2 for resnet18, whose random weights answer 3 classes over its 4 chips; 0 for unet) with 64-pixel chips on 128 x 128 rasters (`tst/integration/case_study/conftest.py`).
    - Backend (`nxmndr/models/catalog.py`). A `ModelSpec` with format `PYTORCH` and `model_class` `torchvision:<name>` or `torchgeo:<name>` is built in the PyTorch RPC worker by that family's `get_model(name, weights=None)` (no pretrained download), with `num_classes` and `in_channels` from `ModelSpec.metadata` when present, else read from the weights file (class-head and stem shapes), else the family's defaults; the weights (a plain state dict) load with `strict=True`, and a mismatch names the class, its arguments and the differing entries. Registered names keep their own path. Served: 104 of the 153 names the two families list: torchvision 86 of 121 (the classification and semantic-segmentation builders), torchgeo 18 of 32; every other name has its reason in `catalog.TORCHVISION_EXCLUDED` or `catalog.TORCHGEO_EXCLUDED` (detection dicts, video clips, optical flow, quantized weights; torchgeo forwards that take more than one tensor, packages outside the geo extra, channels-last features). Each served name loads from a weights file without metadata and runs one chip through the gRPC service and the RPC worker with the result family and values of the direct torch computation (backend `tst/integration/test_model_catalog_service.py::test_every_served_model_class_loads_and_runs`, 104 cases). Request errors at load: `INVALID_ARGUMENT` for a name that is neither registered nor served and for bad or inapplicable arguments, `FAILED_PRECONDITION` for a family whose package is missing; the cache key includes `num_classes` and `in_channels`.
    - Capabilities `pytorch_model_classes` (2.8) lists the served names; `LoadModelResponse.effective_metadata` carries the catalog keys (2.8); responses carry `output_family` (2.6). A class vector becomes a constant tile of its argmax class on the server, the paper's rule.
    - Plugin list (`model_selection.offered_model_classes`): after the no-class item (`Select model class...`, for an ONNX file), `ultralytics_yolo` when the ready worker lists it under `instance_model_classes`, then every catalog name the ready worker lists under `pytorch_model_classes`, in its order. Before a local worker is ready: `ultralytics_yolo` and the names of `src/model_catalog.json`, which `worker/freeze_model_catalog.py` writes from the worker environment of the locks (it imports `nxmndr.models.catalog`, so torchvision and torchgeo, and records each name with the constructor arguments the catalog's `parse_arguments` accepts and, where the class has one, its input size (the chip-size entry below); `--check FILE` compares a file with an environment: names, arguments and input sizes). Items show `<family> / <name>` (`model_selection.class_label`); their data is the catalog name, which the selection carries as `model_class` to `ModelSpec.model_class`.
    - Filter (`widgets/model_class_selector.py`): the combo is editable with insert policy `NoInsert` and a `QCompleter` over its items in popup mode, `MatchContains`, case-insensitive: typing narrows the list to the items whose label contains the text; Enter or a click on the filtered list picks. Text equal to an offered label or catalog name, in any case, selects that item; empty text is the no-class item. Any other text is refused with the reason, under the combo when editing finishes and in the Select Model message box; there is no free-text class and no "Other (torch.load)".
    - Constructor fields: a selected catalog class that takes `num_classes` or `in_channels` (from `src/model_catalog.json`: torchvision classes take `num_classes` only, being RGB) shows an optional integer field for each (at least 1). A filled field goes into the payload and the selection's `source_metadata` (a local key, like the registry keys), which `inference/streaming.model_spec` copies into `ModelSpec.metadata`; an empty one is left to the server. Changing the class clears both.
    - Select Model refuses a `.pt` without a model class and an ONNX file with one; the file dialog offers `*.onnx`, `*.pt` and `*.pth`. The Saved tab lists a PyTorch entry only with YOLO or a name of `src/model_catalog.json` (the Local tab checks against the classes it offers).
    - Worker environment: the manifest's root is `nxmndr[server,geo]==0.2.0` (the geo extra is torchgeo 0.10.1). `antlr4-python3-runtime` 4.9.3 (omegaconf and hydra-core pin 4.9.*) has no wheel on PyPI, so `install_worker_env.py` installs a lock that pins it with `--no-binary=antlr4-python3-runtime` and everything else wheels only (`SOURCE_ONLY`). The worker lock holds `rasterio` (torchgeo requires it); it loads in the worker process only, and the QGIS-process rule of 1.4 holds.
    - A load the server refuses after the request checks (a weights file that does not match the class or the fields, or any other `CatalogError` in the PyTorch RPC worker) fails `LoadModel` and `OpenSession` with `INVALID_ARGUMENT` and one line, `weights file <path> does not match <class>(<args>) (strict load): <first differing entry> (first of <N> differing entries: <counts>)`, without a traceback; a family whose package is missing is `FAILED_PRECONDITION`. The model is built once per request: the wire client retries neither code, and the job ends `error` (`transport_failed`) with that line (backend `server.py` `_cache_error_status` and `_cache_error_details`, `rpc_worker._rpc_load`, which returns the refusal instead of raising it through torch RPC; the plugin side is in the chip-size entry below).
    - Proofs (`docs/UI_SURFACE.md`, Model Browser rows): `qt[_qt_case_surface] LocalClassFilterTest` and `LocalClassesTest`; `tst/integration/case_study/test_case_study_catalog.py` (a torchvision resnet18 and a torchgeo unet typed, picked and run on the plugin-managed worker, values equal to torch's; the fields reaching the server; the list before and after the worker is ready; the frozen list equal to the matched worker's catalog); the backend sweep above for every other listed name.
48. User-visible features of the Saved tab and the job display, and the end-to-end proof rule applied to other controls. `docs/UI_SURFACE.md` names each proof. No numeric dial: the instance palette reuses the label maps' saturation 166 and value 242 and draws only hues, and the tests' bounds are the values of the neighbouring tests (10 s `wait_until`, a 60 s wire-client timeout and a 5 s pump, as in `sam_parity` and `model_browser`).
    - Saved entries keep their tiling. `model_selection.PAYLOAD_FIELDS` (`src/model_selection.py:120`) includes `tiling`, `chip_size`, `stride` and `band_mapping`: plain integers and band indices, which carry no credential. A Saved entry reopens the inference view with the chip size, stride and band mapping it was run with; the view reads them as defaults.
    - Instance maps are styled, as one paletted layer. `OutputSet.finalize` records the number of instance IDs the job assigned (`NXMNDR_INSTANCE_COUNT`, `src/inference/io.py:59`, `:277`), and `attach_job_outputs` gives the `instances` role `style_instance_layer` (`io.py:382`): a paletted renderer with value 0 transparent (`Background`) and IDs 1..N one hue each from `random.Random(job_id)` (`instance_hues`, `io.py:372`), so a job always gets the same colours and an ID's colour does not depend on N. This renderer has no cap: QGIS 3.44.9 builds a 50 000-class paletted renderer and its 50 002 legend nodes in about 0.4 s. There are no separate per-mask layers.
    - The capture bound stays drawn on the canvas while and after a job is shown. `TilingOverlay.show_job` draws the outline of the job manifest's input grid with the preview's helper `_draw_capture_bound` (`src/widgets/tiling.py:205`, `:367`), while the job runs, after it ends and after a canvas CRS change. As in the preview, the bound (white, alpha 180, 5 px) lies under the grid's outer tile edges, so their state colours composite on it (about 25 levels lighter per channel), and a cancelled outline's dashes there differ from the bound between them by 19 levels instead of 136 over a black canvas; the rendered-overlay tests (`tst/integration/qt/test_qt_overlay_render.py`, the `overlay_grpc` scenario) expect that composite.
    - Result layer names, of the rasters and of the detection layer: `<input layer name> <model basename> <role>`, the role word `detections` for the GeoPackage of a detection job (`io.LAYER_ROLE_WORDS`, `io.py:61`, `:328`). The inference view sets the prefix when a job starts and hands the controller its own attacher (`InferenceWidget._attach_job_outputs`, `src/widgets/inference_widget.py:1073`, `:1111`). `OutputRef` roles (section 4) are unchanged.
    - Removed under the end-to-end proof rule: the remote provider row's Optional server cache directory and its Browse. The earlier plugin (commit 83a4d91) sent that value only as `provider_cache_dir` in the LoadModel spec metadata, which no backend reads. Migration without a marker: `PluginSettings.remote_inference_providers` (`src/plugin_settings.py:732`) ignores a stored `model_cache_dir` and `set_remote_inference_providers` never writes one, so the next save drops it. The local cache directory (the worker's `--model-cache-dir`) stays.
    - The Return embeddings checkbox for an Ultralytics YOLO model: the server answers every tile of such a request with `malformed_options` (2.9; backend `tst/integration/test_ultralytics_yolo_grpc.py::test_unavailable_options_and_bad_chips_fail_their_tile_only`), so for an instance model the checkbox starts unticked and disabled with a tooltip that says why, the Embedding Generation task does not tick it, a Saved entry's `return_embeddings` is ignored, and the request carries no `return_embeddings` (`InferenceWidget._is_instance_model`, `inference_widget.py:561`). The end-to-end proof rule's "not shown disabled with a reason" is about entry points without a proof; this control keeps its proof for every other model, and only the combination the server refuses is shown off.
    - Back (or closing the view) while a job runs: `on_back_clicked` (`inference_widget.py:1393`) pushes `Inference cancelled on <layer>: the inference view was closed.` to QGIS's message bar, which stays visible after the view closes, before `back_requested` leads to the cancel (`InferenceController.shutdown`). Closing the Model Browser dock or unloading the plugin still cancels a running job without a message.
    - The embeddings directory: after a job with an embedding output the status line reads `Inference complete for <model> on <layer>. Embeddings written to <directory>` (`inference_widget.py:1124-1130`).
    - The Saved tab's remote registry (a remote provider in the Saved combo): its proof is `tst/integration/required/test_required_scenarios.py::test_saved_tab_lists_restores_and_removes_remote_registry_entries` (a loopback server of the matched backend; the plugin's `ModelRegistry` over the real wire client lists two entries, restores one with provider `remote-0`, evicts the other).
    - Not provided: SAM prompt layers and a per-job layer group. Quick Labels deletes its `_api_raw.png` every time.
49. The chip size follows the model class, and a refused catalog load shows the server's one line. Without the first part, every tile of a fixed-size catalog class fails at the view's default 512 chip. Numeric dials, test-only: the vit_b_16 scenario's seed 2, its 448 x 448 raster of tinted chips and the N(0, 1) redraw of the zero-initialized head (`tst/integration/case_study/conftest.py`; seed 2 answers 3 classes over the 4 chips, while seeds 0 and 6 answer one).
    - Sizes (2.8 `pytorch_model_input_sizes`). `model_selection.required_input_size(model_class, capabilities)` (`src/model_selection.py`): when the ready local worker's Capabilities carry `pytorch_model_input_sizes`, that entry decides (`parse_input_sizes`; an item that is not a catalog name with a positive decimal size is left out); otherwise (no ready worker, or a server without the entry) the `input_size` that `src/model_catalog.json` records. `worker/freeze_model_catalog.py` writes `input_size` for the names of `catalog.list_input_sizes()` and `--check` compares it; the file holds 104 names with their arguments and 14 sizes.
    - View (`src/widgets/inference_widget.py`). `InferenceWidget` takes `worker_capabilities` (from `WorkflowManagerWidget`, which has `ModelBrowserUI.worker_capabilities`) and reads the selected class's size once, when it opens. With a size, the Chip size spin box is set to it and read-only, and the note `<family> / <name> takes only <n> x <n> chips.` stands under it and is its tooltip; a Saved entry's chip size gives way to it. Without one the spin box is free. The class is chosen on the Local tab, so choosing another class is Back, then Select Model, which opens a new view with that class's state. The stride stays free (the window is the stride clamped to the chip, 2.2). The size is the architecture's, so it applies to a remote provider too.
    - Refused load (the plugin side of the model catalog entry's refused-load bullet). The backend answers `INVALID_ARGUMENT` with one line (`FAILED_PRECONDITION` for a missing family package). The plugin has no code of its own for it: the wire client retries neither code (it retries only UNAVAILABLE, `nxmndr.client._RETRYABLE_CODES`), `GrpcTileSession` itself sends `OpenSession` again only on `DEADLINE_EXCEEDED`, at most `OPEN_SESSION_ATTEMPTS` = 3 attempts, `GrpcTileSession._rpc` raises `TransportError("<details> (gRPC StatusCode.INVALID_ARGUMENT)", code="transport_failed")`, the job ends `error` with every tile `error`, and the view's status line reads `Inference failed on <layer>: <that message>`: once, no traceback, no message box, no message-bar entry.
    - The Local tab's file dialog offers `*.pth` (`src/widgets/local_widget.py` `MODEL_FILE_FILTER`), which the server reads with `torch.load` like `*.pt`.
    - Proofs (`docs/UI_SURFACE.md`): `qt[_qt_case_surface] ChipSizeLockTest`; `unit/selector/test_selector_catalog.py::RequiredInputSizeTest`; `tst/integration/case_study/test_case_study_catalog.py::test_torchvision_vit_b_16_runs_at_the_chip_size_its_class_requires` (vit_b_16 from a `.pth` file typed on the Local tab of the plugin's Model Browser, the view locked at 224, Run Inference on the plugin-managed worker, 4 tiles equal to torch's argmax, 3 classes), `::test_a_refused_load_shows_the_servers_one_line_reason_once` (the unet with 7 classes against weights with 3: the status line is the server's line once; the view had opened unlocked at 512), `::test_the_worker_ran_the_jobs_and_qgis_loaded_no_ml_runtime` (OpenSession 4 = 3 streamed jobs + 1 refused, not retried), `::test_the_class_list_before_and_after_the_worker_is_ready` (the worker's 14 sizes equal the frozen ones).
50. Raster outputs are shown while their job runs. The stream delivers the tiles one by one (one `StreamPredict` per job, one response per tile, `inference/streaming.py`; backend `nxmndr/client.py` `StreamPredictCall`, one `stub.StreamPredict` call), and the writers write each tile when it arrives; this entry shows that to the user and needs nothing more on the wire or in the backend. Numeric dials: `core.tiling.MAX_ALIGNED_BLOCK` = 2048 (the largest block aligned with the written windows), `InferenceWidget.PROVISIONAL_REFRESH_MS` = 200 (the coalescing of layer refreshes) and `contracts.OUTPUT_PROGRESS_MAX_LABEL_VALUES` = 512 (the bound on `label_values`; the producer sends at most `inference.io.PALETTE_MAX_CLASSES` = 256, a separate dial).
    - File lifecycle (`core/tiling.py` `GdalRasterWriter`). The GeoTIFF is created at its final path (a file there, and its `.aux.xml` and `.msk`, are removed first) with the GDAL metadata item `NXMNDR_PARTIAL=1`; `finalize` removes the item, closes the file and replaces it with a copy whose mask is internal (next bullet); `abort` closes the dataset and removes the file, its `.aux.xml` and `.msk`, and the copy `.<name>.partial.tif` if a failed `finalize` left one. The GeoPackage and the embeddings directory keep the temporary name and the rename: they are not shown while the job runs. Transactional tile acceptance (above) holds: a tile is written to all of its outputs or to none, and an invalidated window is seen as invalid at the next flush.
    - Mask lifecycle. While the job runs the per-dataset mask is GDAL's external sidecar `<path>.msk` (`CreateMaskBand` under `GDAL_TIFF_INTERNAL_MASK=NO`), a TIFF dataset of its own. At `finalize` the writer closes the image and the sidecar, copies the file block by block to `.<name>.partial.tif` beside it with the same creation options and block size, geotransform, projection, band descriptions and dataset metadata (`LABEL_VALUES` / `INSTANCE_COUNT` are set before), no nodata value, and the mask internal (`GDAL_TIFF_INTERNAL_MASK=YES`, DEFLATE); GDAL's PAM is off for the copy, so statistics a reader saved in `<path>.aux.xml` are not copied into the file. It then checks the copy (`GMF_PER_DATASET` on every band, no `.msk` in its file list, the same size, every block of every band and of the mask byte-equal to the source), `os.replace`s it onto `<path>` and removes `<path>.msk` and `<path>.aux.xml`. The delivered file is one GeoTIFF with an internal per-dataset mask. The copy is block by block, freeing the cached blocks of both files after each block, the image before the mask, because a finalize with `gdal.Translate` and `Band.Checksum` fills GDAL's block cache and exceeds BoundedMemoryTest's bound (memory bullet below). Measured finalize time (macOS, QGIS 3.44.9, one `uint16` band, 512 x 512 blocks, every pixel valid): 1.06 s for 8192 x 8192, 0.08 s for 2048 x 2048. A job killed while it runs leaves `<path>` with `NXMNDR_PARTIAL=1` and `<path>.msk` beside it. On the main thread, `attach_job_outputs` reloads the layer and calls `setDataSource`, which opens the replaced file (the view test checks that the process keeps no handle on the replaced image or its sidecar and has the new file open).
    - Flush. After each tile's write (bands and mask) the writer flushes so that another GDAL handle sees the tile and its mask: the image dataset twice, then the sidecar mask dataset (`GetMaskBand().GetDataset()`) twice. Measured with GDAL 3.12 (QGIS 3.44.9): one `FlushCache` of either dataset leaves its tile unseen by another handle; any order with two flushes of each shows both; the image goes first so that a reader never sees a valid mask over values not yet written.
    - Blocks. When the stride is a multiple of 16 and at most 2048 on both axes, `BLOCKXSIZE`/`BLOCKYSIZE` equal the stride (`core.tiling.aligned_block_size`); otherwise GDAL's default block (256 x 256) stays. Written windows start at multiples of the stride (2.2), so with aligned blocks each tile's write covers whole blocks and a reader never sees a half-written block; GeoTIFF blocks must be multiples of 16. The per-dataset mask (internal in the delivered file) and the other creation options are unchanged.
    - Event. `output_progress` (2.7, 4), published by the job's thread through `TileStateTracker.output_progress` after the tile's `ok`.
    - Main thread (`widgets/inference_controller.py`, `widgets/inference_widget.py`, `inference/io.py`). The controller emits `output_progress(job_id, path, role, info_json, metadata)`. The view keeps, beside `_job_outputs`, a registry per job of the layers it created (`_provisional`); the layers belong to the project, so hiding and showing the view (which disposes and recreates the overlay) leaves them. On the first event for a path, `attach_provisional_output` adds the layer with the name and custom properties of the finished output and a provisional renderer: a label map gets `style_label_layer`'s palette over the class values written so far (0 transparent), an instance map `style_instance_layer`'s palette (seeded with the job ID) for the IDs assigned so far, confidence and value maps QGIS's default renderer. Later events are coalesced by a single-shot timer of `PROVISIONAL_REFRESH_MS` = 200 ms: a human notices tiles arriving on the scale of hundreds of milliseconds and a repaint of a large raster costs tens of milliseconds, so one flush per 200 ms applies the latest state of every output marked since the previous one. A flush reloads the layer's data (`dataProvider().reloadData()`), rebuilds the palette when `label_values` or `instance_count` changed, and repaints.
    - Result. `attach_job_outputs(outputs, provisional=...)` keeps the layer of a path that has one, so no second layer is added: it reloads the layer (its handle on the partial file closes, and GDAL saves the statistics QGIS computed on that file in `<path>.aux.xml`), removes that `.aux.xml`, gives the layer a new data provider (`setDataSource`; QGIS caches statistics per provider) and the renderer a layer created now on the finished file gets, then applies `style_label_layer` / `style_instance_layer` from the finalized metadata, and repaints. The name and custom properties end as those of a finished output. Reason: without these steps a confidence layer keeps the min/max of its first tile, and its `.aux.xml` keeps them for every later session. Outputs without a layer while the job runs (detections, embeddings, the status line) are handled after the terminal `result` (7).
    - Cancel and failure. `OutputSet.abort` deletes the files, so on `job_finished` with `cancelled` or `error` the view first removes the layers it created for that job (`detach_provisional_outputs`, `QgsProject.removeMapLayer`), then the terminal handling runs; closing the view during a job (its `cleanup`) removes them too, since that job's terminal event is never delivered. The job's thread may delete the files before or after; a `.aux.xml` that closing a layer writes beside a raster already deleted is removed. A layer whose file is gone never stays in the project.
    - Memory. `unit/pipeline/test_pipeline_gdal.py::BoundedMemoryTest` writes 256 tiles of 512 x 512 over an 8192 x 8192 raster and bounds the peak RSS growth at 64 MiB. The mask is a sidecar while the job runs because flushing an internal mask after each tile alternates libtiff between the image and mask directories in one file, each switch frees and reallocates the codec state, and the growth then exceeds the bound in some runs; the sidecar mask with the per-tile flushes above and the block-by-block finalize stays under it.
    - Proofs (`docs/UI_SURFACE.md`, Job display and outputs): `qt[_qt_case_view] ViewWiringTest.test_the_result_layer_shows_the_first_tile_while_the_job_runs_and_is_kept_to_the_end` (the real orchestrator, `OutputSet` and GeoTIFF writer behind the inference view, held before its second tile: the layer is in the project on the final path, a fresh GDAL handle reads the first tile and its mask, `NXMNDR_PARTIAL=1`; hide and show keep it; the second tile reaches the layer and its palette; at the end the same layer object, named and styled like a finished job's), `::test_a_cancelled_run_removes_its_layer_and_leaves_no_file`; `integration/pipeline/test_pipeline_qgis_app.py::test_tiled_runs_inside_qgis_local_and_remote` (the real stream inside QGIS: the layer is added at the first `output_progress` while the task runs and is the one the result keeps); `unit/pipeline/test_pipeline_gdal.py::ProgressiveGeoTiffTest`; `unit/pipeline/test_pipeline_orchestrator.py::OutputProgressTest`; `unit/contracts/test_contracts_messages.py::OutputProgressEventTest` and the fixture `job_event_v1.json`.
