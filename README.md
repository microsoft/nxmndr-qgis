# nxmndr-qgis

QGIS plugin ("Anaximander") that runs geospatial deep-learning models from QGIS: tiled inference on a local worker process or on a remote nxmndr server, and Quick Labels, which sends the map view with a legend-derived prompt to an OpenAI or Azure OpenAI image-edit model.

The plugin is the QGIS client of the paper [Anaximander: Interactively Running Geospatial Deep Learning Models on Any Compute Backend](https://arxiv.org/abs/2610.09085) (arXiv:2610.09085). "The paper" in this repository means that paper.

## Design goals

These goals hold for every change. If a change contradicts one of them, stop and raise it with the maintainers.

- **The worker isolates NumPy 2 and the ML packages.** A separate worker process with its own Python environment runs every NumPy 2 or ML dependency. QGIS never imports the worker's NumPy, ML packages or native libraries, and nothing in QGIS's Python is upgraded for the worker.
- **Tiled inference uses one gRPC stream per job.** Local and remote jobs use `OpenSession`, one bidirectional `StreamPredict` for the whole job, and `CloseSession`. There are no HTTP session routes and no per-tile unary `Predict`. Tiles and results never go over the worker's control channel.
- **Quick Labels stays a direct cloud call.** A worker helper sends the HTTP image-edit request. Quick Labels is not a gRPC model type.

## Architecture

- **QGIS side (this plugin).** Widgets, map interaction, raster reads through QGIS's own GDAL, tiling, output assembly, georeferencing and styling. QGIS's Python gains exactly four packages, installed outside the QGIS application: `grpcio`, `protobuf`, `typing-extensions` (only where QGIS ships none) and `nxmndr-wire` (the nxmndr gRPC client, generated stubs and tensor codec, without the ML runtime). QGIS's own NumPy 1.x, GDAL and Qt are never changed.
- **Worker (local compute).** A separate Python 3.12 (or 3.13 on Linux) environment with NumPy 2, PyTorch, torchvision, torchgeo, ONNX Runtime, transformers, OpenCV and the full nxmndr package; Ultralytics (license AGPL-3.0) only when the environment is created with `--with-yolo`. The plugin starts it as a child process when a local job or Quick Labels needs it. It serves nxmndr's gRPC service on a loopback port and runs the Quick Labels cloud request.
- **Plugin load.** The plugin-load path imports only what QGIS ships. While QGIS loads the plugin (`classFactory`, `initGui`, opening Settings), plugin code imports only the standard library, `qgis` (Qt only through `qgis.PyQt`), `numpy`, `osgeo`, `requests` and `urllib3`. `grpc`, `google.protobuf` and `nxmndr` are imported only at first use (the first tiled job, or the Saved tab's first list from a remote server), so a missing host package cannot block the load. `PIL`, `cv2`, `skimage` and `rasterio` are imported only behind an availability check. The ML packages (`torch`, `onnxruntime`, `transformers`, `ultralytics` and others) are never imported in QGIS. `scripts/check_host_imports.py` checks this and fails on a forbidden import; the lists are in `src/contracts/host.py`.
- **Remote compute.** Any nxmndr server of the matched version that QGIS can reach over gRPC.
- **Protocol.** Local and remote tiled jobs use the same stream: `Capabilities`, `OpenSession`, one bidirectional `StreamPredict` for the whole job, `CloseSession`; cancelling sends `CancelSession` and cancels the stream. Tiles never travel over HTTP or over the worker's control channel.

The goals behind this split are in [Design goals](#design-goals), and the stream's details are in [Wire protocol](#wire-protocol).

## Requirements

- QGIS 3.40 to 4.99 (the range in `metadata.txt`). Tested: QGIS 3.44.9 on macOS arm64, QGIS 3.44.15 and QGIS 4.2.3 on Linux (full test suite); see [Tested QGIS versions](#tested-qgis-versions).
- For local compute: a CPython 3.12 (3.13 also works on Linux) that is **not** QGIS's Python (for example from python.org or Homebrew), and a checkout (or wheel) of the nxmndr backend at the commit this plugin release was built against: `BACKEND_REF` in `.github/workflows/qgis-headless.yml` (its version is the `nxmndr-wire` version in `requirements-host.txt`).
- Network access for the installers: PyPI, and GitHub for the `nxmndr-wire` release asset
  (or a copy of that file, see [Host dependencies](#1-host-dependencies)).

> **Do not `pip install` nxmndr, torch, numpy or any ML package into QGIS's Python.**
> QGIS 3.44 ships numpy 1.26.4 together with numpy-1 builds of `pandas` and
> `osgeo.gdal_array`. Installing numpy 2.x into QGIS breaks both, and QGIS then reports
> "A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x" at every start.
> Model code runs in the worker environment instead.
>
> `requirements.txt` and `pyproject.toml` list only the host packages (they include
> `requirements-host.txt`). Install those only with `scripts/install_host_deps.py`; do not
> `pip install -r requirements.txt` into QGIS's Python, because that writes into the QGIS
> application and replaces QGIS's own `typing_extensions`. In earlier versions of the
> plugin, `requirements.txt` installed the full nxmndr backend: if you ran it, or the old
> Settings > Library "Install nxmndr library" button, see
> [Upgrading from an earlier version](#upgrading-from-an-earlier-version).

## Installation

### 1. Host dependencies

Run the installer from this repository with **QGIS's own Python**. It uses QGIS's pip
with `--target` to put `grpcio`, `protobuf`, `typing-extensions` and the `nxmndr-wire`
wheel into a per-user directory **outside** the QGIS application. The plugin appends
that directory to `sys.path` at load time, so QGIS's own packages keep priority and a
QGIS update or reinstall does not remove them.

`nxmndr-wire` (the gRPC client, built from the matched backend commit) is not in this
repository: it is an asset of a GitHub release of this repository.
`requirements-host.txt` names it by url, with its sha256 after the url, and pip refuses a
download whose sha256 differs.

```bash
# macOS: the python inside the QGIS app you installed. The Homebrew casks install
# QGIS-LTR.app (3.44) and QGIS-final-4_2_2.app (4.2); use that name instead of QGIS.app.
/Applications/QGIS.app/Contents/MacOS/python scripts/install_host_deps.py

# Linux: the system python3 that QGIS runs. PEP 668 (externally-managed) does not
# apply to `pip install --target`, so no --break-system-packages is needed.
/usr/bin/python3 scripts/install_host_deps.py
```

On Windows, open the **OSGeo4W Shell** that ships with QGIS and run
`python scripts\install_host_deps.py`. The standalone MSI and "full" OSGeo4W installs
ship pip. A minimal OSGeo4W network install needs the `python3-pip` package selected.

Where GitHub cannot be reached, or the download fails (the installer then names the
url), download that file by hand (a browser works) and pass it with `--wire-wheel`:

```bash
/Applications/QGIS.app/Contents/MacOS/python scripts/install_host_deps.py \
  --wire-wheel ~/Downloads/nxmndr_wire-0.2.0-py3-none-any.whl
```

The file gets the same sha256 check. `--wire-wheel` replaces only that download:
`grpcio`, `protobuf` and `typing-extensions` still come from PyPI (or the index pip is
configured to use).

The script prints the install location and the installed versions. It stops with an
error when another `nxmndr` in QGIS's Python would be imported instead of `nxmndr-wire`.
On Linux and Windows it then imports `grpc` and `protobuf` and checks that the pinned
versions are the ones that load. On macOS that check runs when QGIS loads the plugin:
QGIS's standalone interpreter runs under the hardened runtime and cannot load these
libraries, while the QGIS application can.

The directory is named after QGIS's Python, so a QGIS Python upgrade gets a fresh
install. Every current macOS and OSGeo4W build bundles CPython 3.12. On Linux QGIS uses
the system Python: 3.12 on Ubuntu 24.04, 3.13 on Debian 13 and Ubuntu 25.10.

| OS | Directory |
|---|---|
| macOS | `~/Library/Application Support/nxmndr/host-deps/cpython-312-darwin` |
| Linux | `${XDG_DATA_HOME:-~/.local/share}/nxmndr/host-deps/cpython-312-linux` (or `cpython-313-linux`) |
| Windows | `%LOCALAPPDATA%\nxmndr\host-deps\cpython-312-win32` |

Set `NXMNDR_HOST_DEPS_DIR` to use a different directory. To uninstall, delete it.

**Linux: distro packages win.** The directory is appended to `sys.path`. If the distro
`python3-protobuf` (3.21) or `python3-grpcio` (1.51) is installed in
`/usr/lib/python3/dist-packages`, it loads instead of the pinned copy, and the generated
stubs refuse to import because they need protobuf 6.x. The installer reports this as a
version mismatch and names the copy that loaded. Neither package is a dependency of
QGIS; remove them with apt if nothing else on the machine needs them.

### 2. The plugin

Build the plugin zip and install it through QGIS:

```bash
python3 scripts/build_plugin_zip.py      # writes build/nxmndr_qgis-<version>.zip
```

In QGIS: Plugins > Manage and Install Plugins > Install from ZIP, then enable
"Anaximander" on the Installed tab. The zip holds the plugin package with its
`metadata.txt` and a copy of `worker/` (the worker package, its lock and installer),
which Settings > Runtime uses to create the worker environment.

For development you can copy `src/` instead
(`cp -r src/* <profile>/python/plugins/nxmndr_qgis/` and `metadata.txt` next to it). Such
a copy has no `worker/`; create the worker environment from the command line (step 3).

### 3. The worker runtime (local compute)

Either in QGIS: Models > Settings... > Runtime > **Create the worker environment**. Enter
the base Python (CPython 3.12, or 3.13 on Linux; not QGIS's) and the nxmndr source (the backend checkout's
`nxmndr` directory, the one with `pyproject.toml`, or a wheel), then press the button.
QGIS stays usable while it runs; the output appears in the section. On success, Worker
Python is filled in: press OK to save it, then **Test worker**.

Or from a terminal in this repository:

```bash
python3.12 worker/install_worker_env.py --python "$(command -v python3.12)" --nxmndr ../nxmndr/nxmndr
```

Either way the installer creates a virtual environment (default:
`~/Library/Application Support/nxmndr/worker-env/macos-arm64-cp312` on macOS; `--venv`
chooses another), installs the pinned lock `worker/locks/<os>-<arch>-cp<XY>.txt` (binary
wheels only, except `antlr4-python3-runtime` 4.9.3, a torchgeo dependency that PyPI publishes
only as source), then nxmndr from the given source without dependencies, then the worker
package, and runs the worker's `--check`. Last, it starts the worker's service once and stops
it (`--warm-up`, with the environment the plugin gives the worker), so the plugin's first start
is not the first load of the environment's libraries and finds the font cache that matplotlib
builds in the home directory; this adds about 40 s to the install. It prints
`Worker Python: <path>`; that path goes into Settings > Runtime > Worker Python. Nothing is
installed into QGIS's Python.

Locks exist for `macos-arm64-cp312`, `linux-x86_64-cp312` (Ubuntu 24.04's Python) and
`linux-x86_64-cp313` (Debian 13's); the Linux ones are frozen and tested in the `qgis/qgis`
images (see [Tested QGIS versions](#tested-qgis-versions)). On other platforms `--no-lock`
resolves from nxmndr's own pins; that is unverified.

Local YOLO models (for example DelineateAnything) need `ultralytics`, whose license is
AGPL-3.0. The installer does not install it unless you add `--with-yolo` to the terminal
command:

```bash
python3.12 worker/install_worker_env.py --python "$(command -v python3.12)" --nxmndr ../nxmndr/nxmndr --with-yolo
```

`--with-yolo` installs the pins of `worker/requirements-yolo.txt` together with the lock:
`ultralytics` 8.4.142 and the seven packages that only it requires (`LICENSE-THIRD-PARTY.md`
lists them). The lock's packages keep their versions. The same command adds `ultralytics` to
an environment that exists already. The button in Settings does not pass `--with-yolo`.

The Local tab offers the Ultralytics YOLO class only when the worker environment has
`ultralytics`. Before a local worker is ready, it looks for the package in the environment of
the Worker Python (Settings > Runtime) and starts nothing. When the local worker is ready, it
uses the list that the worker reports. A YOLO model that was saved earlier does not load
without `ultralytics` (FAILED_PRECONDITION).

Worker packages with licenses other than MIT, BSD or Apache (from their installed metadata):

| Package | Version | License | Needed for |
|---|---|---|---|
| `ultralytics` | 8.4.142 | AGPL-3.0 | local YOLO models (DelineateAnything). It is installed only with `--with-yolo` and imported only when such a model loads; without it only those models fail, with FAILED_PRECONDITION. |

The main others: torch 2.13.0 (BSD-3-Clause and others), torchvision 0.28.0 (BSD), torchgeo 0.10.1
(MIT), onnxruntime 1.24.4 (MIT), transformers 5.10.1 (Apache 2.0), huggingface-hub 1.33.0 (Apache-2.0),
opencv-python 5.0.0.93 (Apache 2.0), openai 2.29.0 (Apache-2.0), numpy 2.4.3 (BSD-3-Clause
and others). The full list is the lock file (with `--with-yolo`, also
`worker/requirements-yolo.txt`).

## Usage

After installation a **Models** menu appears in the QGIS menu bar:

- **Browse models**: the Model Browser panel, then the inference view for the selected model.
  - Model sources: Saved (earlier selections), Hugging Face (Hub search) and Local (an ONNX
    file, or a `.pt` or `.pth` checkpoint with its model class: Ultralytics YOLO (in a worker
    environment created with `--with-yolo`) or one of the 104
    torchvision and torchgeo architectures the worker serves, such as `torchvision / resnet50`
    or `torchgeo / unet`, picked from a list that filters as you type; the checkpoint is the
    model's state dict, and its class count and input bands are read from it unless you enter
    them).
  - The inference view runs a segmentation job on a raster
    layer (the view centre, the whole view or the full layer) on the local worker or a
    remote server, with band mapping, chip size and stride, optional per-tile embeddings,
    and SAM point, box and text prompts from the SAM Prompts toolbar. Band mapping: with
    Red, Green and Blue at their defaults a job reads the layer's own bands; once one is
    chosen it reads the three in that order, and a channel left at its default reads the
    band its default entry names (red band 3 with the others at their defaults reads bands
    3, 2 and 3). A layer GDAL cannot read (a web map, for example), and a SAM-style model on
    a raster that is not 8-bit, run on the map as drawn: the bands come from the layer's
    symbology, so the band selectors are disabled with a note saying why, and they apply
    again once the input is read from the file. A SAM-style model on an 8-bit raster reads
    three bands from the file; with every band at its default on a raster that does not
    have three bands, it runs on the map as drawn until you choose bands.
- **Quick Labels**: the Quick Labels panel: labels for the map view from an OpenAI or Azure
  OpenAI image-edit model, optionally with the classes and colors of a categorized vector
  layer, a custom prompt, alignment to the capture and polygons.
- **Settings...**: Authentication (the HuggingFace, OpenAI and Azure AI Foundry sign-ins),
  Inference Providers, Quick Labels and Runtime. On macOS the entry stays in the Models
  menu; the plugin gives it no menu role, so Qt does not move it to the application menu.

While a job runs, the canvas shows one outline per tile coloured by its state (pending
white, in flight yellow, OK green, error red, cancelled dashed grey) and the panel shows
a legend with the counts. The outlines of a job are always drawn; the Tiling options
group's toggle shows or hides the preview grid only. Before a job, the preview grid
outlines the tiles the next run would submit with the view as it is now (layer, capture
area, chip size, stride, band choices and SAM-style model).

### Compute providers

- **Local** (always listed): the worker from step 3. It starts on the first local job
  (or Quick Labels request), announces a loopback gRPC endpoint and stops when the
  plugin unloads. Its model cache is the local cache directory on Settings > Inference
  Providers. If Worker Python is not set, a local job reports that and nothing starts.
  The installer's warm-up (step 3) makes its first start as fast as later ones: 3 s on an
  Apple M4 Max against 42 s without the warm-up, and 20 s against 97 s with the CPU and disk
  throttled; the plugin waits up to 120 s for it, and the inference view's status line
  reads `Starting the local worker...` meanwhile. Its log, startup included, is in the
  nxmndr tab of QGIS's Log Messages panel (View > Panels > Log Messages), each line
  prefixed `[worker]`.
- **Remote**: an nxmndr server started elsewhere, for example
  `python -m nxmndr.server.server --grpc-port 50051` in the backend's environment. The
  server listens on 127.0.0.1 (its own machine) unless it is started with `--host`: reach
  it through an SSH tunnel (next item), or, on a trusted network or VPN only, start it
  with `--host 0.0.0.0`, because every gRPC client can make the server run code it
  supplies (backend README, Security). Add it on Settings > Inference Providers with a
  name and its address. `host:port` is plaintext gRPC (so are `http://` and `grpc://`).
  `https://host:port` is the only way to get TLS, with the certificate
  checked against the default root certificates; the nxmndr server itself listens in
  plaintext, so TLS needs a TLS endpoint in front of it. An address with a path, query or
  user name is refused. An address saved by an earlier plugin version is migrated once
  to plaintext `host:port`, as those versions connected; after that, typing `https://`
  chooses TLS. The server must be the matched version: a
  server that does not advertise `stream_context_version = 1` is refused with an
  explanation.
  Remote providers are listed for Hugging Face models and for models whose saved
  preferred provider is remote. A model file picked on the Local tab is listed for local
  compute only, because a server receives its path, not the file.
- **A GPU host over SSH.** On the host, create a Python 3.12 venv, install the CUDA build
  of the torch and torchvision versions in `worker/locks`, then the backend at the matched
  commit (`BACKEND_REF` in `.github/workflows/qgis-headless.yml`) with
  `pip install -e '<backend>/nxmndr[server,geo]'` (add `ultralytics` if YOLO models should
  run there). Hugging Face models need the host's own token in the server's environment:
  put `export HF_TOKEN=...` in a file only you can read (for example
  `~/.config/nxmndr/env`, mode 600) and source it before starting the server; never put
  the token on an ssh or shell command line, where other users can read it with `ps`.
  Start the server in a tmux session, pinned to one GPU:
  `CUDA_VISIBLE_DEVICES=<gpu> nxmndr-server --grpc-port 50051`. It listens on 127.0.0.1
  only, and PyTorch catalog models run on that GPU. Then open a tunnel on this machine,
  `ssh -N -L 50051:127.0.0.1:50051 user@host`, and add the provider `127.0.0.1:50051`. The
  server can keep its PyTorch worker on yet another host: see the backend README, External
  Worker Mode (`NXMNDR_RPC_EXTERNAL_WORKER=1`, with `MASTER_ADDR` set to an address of the
  server host that the worker can reach, on a trusted network only).

A job's raster output (a GeoTIFF on the input layer's grid, with an internal mask that
marks failed tiles and input nodata as invalid) is added to the project as soon as its
first tile is written and fills in as tiles complete, at most five repaints per second;
its styling is finalized when the job ends. While the job runs the file sits at its final
path with the GDAL metadata item `NXMNDR_PARTIAL=1` and its validity mask in a `.msk`
sidecar beside it; at the end the sidecar is folded into the GeoTIFF, so the delivered
output is one file with an internal mask. A QGIS crash mid-run leaves the partial file and
the sidecar behind; the next job writing the same path removes them. The embeddings
appear when the job ends.
Each layer is named `<input layer> <model file> <role>`: `prediction` (class labels,
one colour per class with 0 transparent up to 256 classes; or values), `instances` (the
instance map of an Ultralytics YOLO model, one colour per instance with 0 transparent),
or `confidence`. Embeddings are files only
(one `.npy` per tile and `manifest.json`); the status line names their directory. A
Saved model reopens with the chip size, stride and band mapping it was run with. A
cancelled or failed job removes its layer and its files; Back while a job runs cancels
it, and QGIS's message bar says so.

### Quick Labels: OpenAI and Azure OpenAI

Settings > Quick Labels chooses the provider and how to reach it:

- **OpenAI, direct**: base URL (default `https://api.openai.com/v1`), model (default
  `gpt-image-1`), optional organization and project. Enter the API key on Settings >
  Authentication > OpenAI (Log in to OpenAI). The key is stored in the QGIS
  authentication database, not in the settings file.
- **Azure OpenAI, direct**: endpoint, deployment and API version. Sign in on Settings >
  Authentication > Azure AI Foundry (device code). The sign-in record is stored in the
  QGIS authentication database; each request sends the current access token.
- **Proxy** (either provider): the nxmndr OpenAI/Azure proxy
  (`python -m nxmndr.server.server --azure-proxy`). The plugin sends no credential; the
  proxy holds them. The proxy has no authentication, so it listens on 127.0.0.1 unless
  started with `--host`; expose it only on a trusted network.

Pressing OK in Settings validates the Quick Labels tab only when its form was changed, so
an untouched tab (the default is Azure OpenAI through a proxy with no proxy URL) never
blocks saving a sign-in or the other tabs. A model or deployment name can be typed when
the endpoint cannot list models. The request itself, and the optional alignment of the returned image to the capture (OpenCV),
run in the worker, so Quick Labels needs Worker Python set. The capture, crop, result
loading, GeoTIFF writing and polygons run in QGIS with QImage and QGIS's own GDAL, so
Quick Labels needs no Pillow or rasterio in QGIS.

### Credentials and the QGIS master password

Stored secrets (the OpenAI API key, the Azure sign-in) live in the QGIS authentication
database, encrypted with the QGIS master password; settings keep only a reference. QGIS
may ask for its master password once per session, the first time the plugin reads a
stored secret. If a secret cannot be stored there, the plugin keeps it for the current QGIS
session only and says so. The Hugging Face token (Settings > Authentication > HuggingFace)
is still kept in the QGIS settings file in plain text.

The first start of a new profile creates the authentication database and, on macOS with
the password helper on (the default), a random master password stored in the login
keychain as an item named `QGIS`. Keep that item: without it the stored secrets cannot be
read and QGIS asks for a password nobody has. Recovery, with QGIS closed: move
`<profile>/qgis-auth.db` aside; the next start creates a fresh database and keychain item,
and the secrets have to be entered again.

Headless use (for example `QT_QPA_PLATFORM=offscreen` in tests or CI): for a profile
whose `qgis-auth.db` has no master-password hash, QGIS 3.44 generates a random master
password at startup, writes it into the macOS login keychain and then waits forever for
the keychain under the offscreen platform. Before the **first** start of a new profile,
put these lines into `<profile>/qgis.org/QGIS3.ini`:

```ini
[authentication]
generate-random-password-for-keychain=false
use_password_helper=false

[auth]
use_password_helper=false
```

A script that needs the authentication database then sets a known master password with
`QgsApplication.authManager().setMasterPassword("<known>", True)`.

## Tested QGIS versions

`metadata.txt` claims QGIS 3.40 to 4.99. What actually ran for this release:

| QGIS | Platform | Qt / Python | What ran | Result |
|---|---|---|---|---|
| 3.44.9 | macOS 26 arm64 | Qt 5.15.18, Python 3.12.11, NumPy 1.26.4 | the plugin test suite with the matched worker (backend `e160567`, lock `macos-arm64-cp312`; plugin `767dcc2`, 2026-10-13), including the release install simulation (`tst/release/_release_install_sim.py`: zip install through QGIS's plugin loader, host dependencies, worker from the lock, local and remote tiled jobs, cancel, settings persisted across restarts, unload) and the bounded-memory gate under QGIS's Python. The QGIS GUI on macOS (UI theme Blend of Gray, Retina) ran the Hugging Face to remote GPU path against a server on a V100 host through an SSH tunnel | passed: 458 passed, 151 skipped, 0 failed (148 subtests) |
| 3.40.5 LTR | macOS, x86_64 bundle under Rosetta | Qt 5.15.2, Python 3.9.5 | the Qt5/Qt6 audit resolves every `src/` name against its bindings; every `src/` file compiles under its Python 3.9; `scripts/install_host_deps.py` installs the four host packages for it (cp39). A headless start was tried: this QGIS build exits with SIGSEGV under `QT_QPA_PLATFORM=offscreen` before Python starts, with or without the plugin | static checks passed; the plugin never ran |
| 3.44.15 | Linux x86_64, Ubuntu 24.04 (Docker image `qgis/qgis:ltr-noble@sha256:497c1629c68ced7735dc25c25e33ada0040f5144099e92b78fae978bdf233466`) | Qt 5.15.13, Python 3.12.3, NumPy 1.26.4 | on GitHub Actions (plugin `13465c1`, 2026-10-13): the full plugin test suite under Xvfb with the matched worker (backend `e160567`, lock `linux-x86_64-cp312`), the boot subset offscreen, and the QProcess transport tests under QGIS's Python | passed: full suite 454 passed, 155 skipped, 0 failed (148 subtests; Quick Labels, the model catalog and progressive rendering included); boot 18 passed, 2 skipped (macOS-only guards) |
| 4.2.3 | Linux x86_64, Debian 13 (Docker image `qgis/qgis:4.2.3-trixie@sha256:56c69c92e316aa679e5c30ebf7fcfd89fd1124ec728106ec0cced1c71a28d877`) | Qt 6.8.2, Python 3.13.5, NumPy 2.2.4 | the same run: the full plugin test suite under Xvfb with the matched worker (backend `e160567`, lock `linux-x86_64-cp313`), its QGIS runs started after QGIS's startup (QGIS 4.2.3 crashes when a startup script adds a layer earlier), the boot subset offscreen and the QProcess transport tests | passed: full suite 453 passed, 156 skipped, 0 failed (148 subtests; the case study, the model catalog, the pipeline scenarios and progressive rendering included); boot 18 passed, 2 skipped |
| any | Windows | | nothing has run on Windows. A risk there: a job's finalize replaces the output GeoTIFF while the provisional layer holds it open, which Windows may refuse; the job would then end with "outputs could not be finalized" | not tested |

## Unsupported combinations

- **Interactive segmentation** (SLIC superpixels or a model decoder on cached embeddings,
  Geo-SAM style prompting in a separate panel): the plugin has no such panel (see
  [Future plans](#future-plans)). SAM prompts work in the inference view.
- **Local model files on a remote provider.** The server receives the file's path, not
  the file, so the path must exist on the server (for example shared storage). Hugging Face
  models work on remote servers.
- **Local PyTorch files other than a `.pt` or `.pth` state dict of an offered class** (whole
  pickled models, `.bin` or `.safetensors` files): the server builds a PyTorch model from
  its class name and loads a state dict into it. The Local tab offers ONNX files (no model
  class) and `.pt` or `.pth` checkpoints with a class from its list; saved models of other
  kinds are not listed. Use ONNX or Hugging Face models.
  Torchvision detection, video, optical-flow and quantized models, and torchgeo models whose
  forward needs more than one image, are not in the list: the server does not serve them
  (backend `nxmndr.models.catalog`).
- **Azure AI Foundry deployments as models.** The server cannot run them (a deployment has
  no model format), so the Model Browser has no Azure AI Foundry tab. The Azure AI Foundry
  sign-in in Settings is for Quick Labels (Azure OpenAI, direct).
- **Models that expect preprocessing** (NCHW layout, scaling, ImageNet normalization): the
  model receives the chip exactly as sent (`[H, W, C]`, the layer's data type) and the
  server refuses `ModelSpec` preprocessing. Export the preprocessing into the model. A
  torchvision or torchgeo class gets the chip as one `[1, C, H, W]` float image, without
  scaling or normalization.
- **Object detection and embedding generation tasks.** The inference view offers
  Segmentation only: it offered every task for every model, and for an Ultralytics YOLO
  model the server fails every tile of an embedding task and answers an object detection
  task with instance masks. A model or Saved entry stored with either task opens and runs
  as segmentation, and its Saved card and model card say segmentation for every task
  spelling the plugin has stored and the Hugging Face tags that name detection or feature
  extraction (such as `zero-shot-object-detection` or `image-feature-extraction`). Hugging
  Face search results keep the Hub's tag,
  which describes the model on the Hub.
- **Embeddings from Ultralytics YOLO models.** The server refuses `return_embeddings`
  for instance models, so Return embeddings is off for them.
- **YOLO detection thresholds are fixed.** Every local YOLO job sends `conf` 0.1 (the
  paper's DelineateAnything run), `iou` 0.7 and `max_det` 300 (Ultralytics' defaults); the
  plugin has no control to change them, and the `model_info` settings of earlier versions are not read.
- **Overlapping tiles.** Stride must equal the output window; a chip larger than its
  window gives context without overlapping writes.
- **QGIS under Rosetta with an arm64 worker** (for example the x86_64 QGIS-LTR 3.40.5 app on
  Apple silicon): untested; the worker is started with QGIS's architecture.

## Future plans

- **Interactive segmentation panel.** SLIC superpixels, a model decoder on cached
  embeddings and Geo-SAM style prompts in a separate panel. The open design question is
  where its embeddings come from: the earlier panel read one embedding file for the whole
  canvas extent, but a tiled job writes one file per tile. One option is a host-side mosaic
  of the per-tile files, built from the job manifest's tile windows (it needs each model's
  stride and a rule for tile borders). The other is a viewport embedding job (one tile the
  size of the viewport, or a worker helper). SLIC needs scikit-image, which QGIS does not
  ship, so it would run in the worker or use another implementation.
- **Object detection and embedding generation in the inference view.** The pipeline
  already writes detections (a GeoPackage) and per-tile embeddings. The view would offer
  each task only for the model classes that run it, each with an end-to-end test, and
  refuse other combinations before the job starts.
- **More test lanes.** QGIS 3.40, the minimum in `metadata.txt`: there is no official
  `qgis/qgis` 3.40 image, and the macOS QGIS-LTR 3.40.5 bundle does not start headless.
  Windows (OSGeo4W): the lane needs a pinned package set, and a check that a job can
  finalize its output while its layer is open. macOS on a GitHub runner: the lane needs a
  pinned QGIS 3.44 installer.

## Upgrading from an earlier version

- If the old Settings > Library button or the old `requirements.txt` put nxmndr into
  QGIS's Python, remove it with that Python (`<QGIS python> -m pip uninstall nxmndr`).
  `scripts/install_host_deps.py` refuses to finish while such a copy shadows `nxmndr-wire`.
- Old copies of the plugin in QGIS profiles (`<profile>/python/plugins/nxmndr_qgis`) import
  the ML stack into QGIS; replace them with the zip from step 2.
- Settings keys of the old Azure direct/proxy configuration are migrated automatically.
- A remote provider's optional server cache directory is no longer a setting: no version
  sent it to a server. A stored value is ignored and dropped the next time Settings is saved.
- The OpenAI API key moved from Settings > Quick Labels to Settings > Authentication
  (Log in to OpenAI). A key stored by an earlier version is still found by its reference;
  there is nothing to re-enter.
- Raster outputs are no longer written under a temporary name: a job's output exists at
  its final path from its first tile, marked `NXMNDR_PARTIAL=1` until the job ends.
- The worker environment no longer includes `ultralytics` (license AGPL-3.0). An environment
  created by an earlier version still has it, and the installer does not remove it when it
  runs again on that environment: delete the environment's directory first, or give another
  `--venv`. A new environment runs local YOLO models only when it is created with
  `--with-yolo` (see [The worker runtime](#3-the-worker-runtime-local-compute)).

## Wire protocol

This section is for people who write or change an nxmndr server that the plugin talks to.
The source of truth is the server's gRPC definition, `nxmndr/src/nxmndr/inference/inference.proto`
in the `microsoft/nxmndr` repository at the matched commit (`BACKEND_REF` in
`.github/workflows/qgis-headless.yml`). This section lists only what the plugin adds on top
of that file and what it relies on. The plugin side is in `src/inference/` (`streaming.py`,
`orchestrator.py`, `prompts.py`), `src/core/decode.py` and `src/contracts/tiles.py`.

### One job

1. `Capabilities`. The plugin goes on only when `stream_context_version` is `1` and
   `stream_default_chunk_bytes` is a decimal integer; otherwise the job fails with
   `server_incompatible`. It reads no `stream_max_*` entry.
2. `OpenSession` with:
   - `session_id`: a new random hex ID that the plugin makes for each job;
   - `spec`: `format`, `name` (the base name of the model path or repo ID), `source`,
     `model_class`, `task`, `version` (the revision), `metadata` (for example a catalog
     model's `num_classes` and `in_channels`) and, for a Hugging Face model, `token`;
   - `manifest`: `total_tiles`, `tile_h`/`tile_w` (the chip size), `stride_h`/`stride_w`,
     `window_h`/`window_w`, `geotransform` and `crs`;
   - `transport`: `streaming` true, `max_inflight` 0 (the server's default) and `chunk_bytes`
     equal to `stream_default_chunk_bytes`, which the server must accept exactly (the
     response does not echo it);
   - `options`: the [session options](#options).

   A response `status` other than `ok` fails the job. The control calls have a deadline of
   `ProviderConfig.timeout_s` (120 s from the inference view). When the `OpenSession` deadline
   passes, the plugin sends the same request again, at most 3 times in total, because a cold
   model load can take longer: a repeated `OpenSession` with the same session ID must join the
   load that runs. When `OpenSession` gets no answer, the plugin sends one `CloseSession` for
   that session ID.
3. One bidirectional `StreamPredict` for all tiles of the job, with no deadline. The plugin
   keeps at most `OpenSessionResponse.max_inflight` tiles sent and not answered. It refuses
   the job before the stream when one chip is larger than `OpenSessionResponse.max_tile_bytes`.
   When no response comes for `timeout_s` while tiles are outstanding, it cancels the stream
   and the job fails with `timeout`.
4. `CloseSession`.

To cancel a job, the plugin cancels the `StreamPredict` call at once. Then the job's thread
sends `CancelSession` with the reason, and then `CloseSession`. A job ends with a result when at
least one tile is `ok`; the outputs mark the failed tiles as invalid. The Saved tab also calls
`ListModelRegistry` and `EvictModelRegistryEntry` on a remote server. The local worker's
`Capabilities` entries `instance_model_classes`, `pytorch_model_classes` and
`pytorch_model_input_sizes` (`<name>=<pixels>`) set the Local tab's model classes and a catalog
model's fixed chip size.

### Tiles

- **Tile identity.** A tile's ID is `r<row>_c<col>` from its grid position, unique in the
  job. The server must treat it as opaque and return it in `metadata["tile_id"]` of the
  tile's response. The wire `TileManifest` has no tile IDs.
- **Messages of one tile.** Data messages of at most `chunk_bytes` bytes each, with `shape`
  and `dtype`, then one message with `end_of_sequence` true and no data. Every message has
  `context["tile_id"]` and `context["session_id"]`. The tile's own options go on its first
  message only, as `context["opt.<name>"]`. The plugin sends no other context key.
- **The chip.** `shape` is `[chip_height, chip_width, bands]`, the bands in the job's order,
  C order, little-endian. `dtype` is the NumPy name of the bytes sent (`uint8`, `uint16`,
  `float32`, ...). A rendered input (the map as drawn) is 3-band `uint8`. Pixels outside the
  raster are padding: the input nodata when it fits the dtype and is finite, else 0. A NaN or
  infinite nodata value is never sent: in a float chip, nodata samples carry the finite fill
  too. The plugin masks padding and nodata in its outputs itself.
- **The grid.** The stride equals the output window. The chip is the window plus a halo (the
  extra pixel of an odd difference goes right or bottom). A spatial result must have the chip's
  height and width; the plugin crops the window from it, and another size fails the tile.
- **Tile states.** `pending`, `in_flight`, `ok`, `error` and `cancelled`
  (`nxmndr.session_protocol.TileStatus`). A tile is `in_flight` when its first message is about
  to go out, `ok` after its result is decoded and written, `error` after a tile-scope error or a
  host failure, and `cancelled` after a user cancel or a prompt skip. A tile with no answer at
  the end of the stream becomes `error` with `no_response`.

### Options

| Session option (`OpenSessionRequest.options`) | Sent when | Value |
|---|---|---|
| `task_type` | the job has a task | the task; the inference view sends `segmentation` |
| `sam_text_prompt` | a SAM text prompt is set | the text |
| `sam_conf_threshold`, `sam_mask_threshold` | SAM-style input is on and the inference settings hold a value | a decimal |
| `return_embeddings` | Return embeddings is on | `true` |
| `conf`, `iou`, `max_det` | the model class is `ultralytics_yolo` | `0.1`, `0.7`, `300` |

The plugin never sends `max_tile_bytes`, `batch_size`, `return_confidence` or
`drop_group_masks`. It relies on the server to run each tile with the session options
updated by that tile's `opt.*` options, with nothing kept from the tile before.

SAM geometry goes per tile as compact JSON in chip pixels: `x` is the column and `y` the row,
with the origin at the top-left corner of the chip's top-left pixel. All points and the box
form one object prompt.

| Per-tile option | Value |
|---|---|
| `sam_input_points` | `[[x, y], ...]` |
| `sam_input_labels` | `[1, 0, ...]`: 1 positive, 0 negative, one per point; sent only with points |
| `sam_input_bbox` | `[x_min, y_min, x_max, y_max]`, with `x_min < x_max` and `y_min < y_max` |

A tile gets the points inside its read window (the part of the chip that holds raster data)
and the box clipped to that window. In a job with points or a box, a tile with no positive point
and no box left is not sent; it ends `cancelled`. SAM prompts go only with 3-band `uint8` chips.

### Responses

| Metadata key | How the plugin uses it |
|---|---|
| `tile_id` | the tile that the response answers; a response for a tile that is not outstanding is ignored |
| `session_id` | a response for another session is ignored |
| `error` | its presence means failure; the text becomes the tile's or the job's reason |
| `error_scope` | `tile`: only that tile fails and the stream goes on; `stream`: the job ends with an error. When absent: `tile` if `tile_id` is set, else `stream` |
| `error_code` | copied to the tile's or the job's event (`internal` when a stream error has none) |
| `payload_format` | `raw` (default): `output` is one array described by `shape` and `dtype`; `npz`: a tensor bundle (`nxmndr.tensor_bundle`) that holds `mask` (optionally with `confidence`), or `detections`, or only `embeddings`; `embeddings` can also come with `mask` or `detections`; another value fails the tile |
| `bundle_keys` | `npz` only: the comma-separated array names; a missing name fails the tile |
| `result_type` | with `H` and `W` the chip's size: `segmentation_mask`, `[H, W]` class labels in `0..65535` or `[N, H, W]` instance masks (`N` may be 0); `bounding_boxes`, `[K, 6]` rows of `batch_index, class_id, x_min, y_min, x_max, y_max`; `embeddings`; `raw` (default), `[H, W]` labels (integers) or values (floats), `[C, H, W]` or `[1, C, H, W]` class scores, or `[C]` or `[1, C]` one score vector for the chip |
| `sam_prompt` | present on a SAM 3 response; then, as for an `ultralytics_yolo` model, a `[H, W]` mask is one instance |

## Development

### Running the tests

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

### The isolated-profile rule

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

### Adding a scenario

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

### Test options and variables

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

### Releases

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

### Repository layout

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

## License

MIT License - see [LICENSE](LICENSE) for details.
