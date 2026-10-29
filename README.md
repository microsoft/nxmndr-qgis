# nxmndr-qgis

QGIS plugin ("Anaximander") that runs geospatial deep-learning models from QGIS: tiled inference on a local worker process or on a remote nxmndr server, and Quick Labels, which sends the map view with a legend-derived prompt to an OpenAI or Azure OpenAI image-edit model.

The plugin is the QGIS client of the paper [Anaximander: Interactively Running Geospatial Deep Learning Models on Any Compute Backend](https://arxiv.org/abs/2610.09085) (arXiv:2610.09085). "The paper" in this repository means that paper.

## Architecture

- **QGIS side (this plugin).** Widgets, map interaction, raster reads through QGIS's own GDAL, tiling, output assembly, georeferencing and styling. QGIS's Python gains exactly four packages, installed outside the QGIS application: `grpcio`, `protobuf`, `typing-extensions` (only where QGIS ships none) and `nxmndr-wire` (the nxmndr gRPC client, generated stubs and tensor codec, without the ML runtime). QGIS's own NumPy 1.x, GDAL and Qt are never changed.
- **Worker (local compute).** A separate Python 3.12 (or 3.13 on Linux) environment with NumPy 2, PyTorch, torchvision, torchgeo, ONNX Runtime, transformers, Ultralytics, OpenCV and the full nxmndr package. The plugin starts it as a child process when a local job or Quick Labels needs it. It serves nxmndr's gRPC service on a loopback port and runs the Quick Labels cloud request.
- **Remote compute.** Any nxmndr server of the matched version that QGIS can reach over gRPC.
- **Protocol.** Local and remote tiled jobs use the same stream: `Capabilities`, `OpenSession`, one bidirectional `StreamPredict` for the whole job, `CloseSession`; cancelling sends `CancelSession` and cancels the stream. Tiles never travel over HTTP or over the worker's control channel.

Details: `docs/CONTRACTS.md`.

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

Worker packages with licenses other than MIT, BSD or Apache (from their installed metadata):

| Package | Version | License | Needed for |
|---|---|---|---|
| `ultralytics` | 8.4.142 | AGPL-3.0 | local YOLO models (DelineateAnything). It is imported only when such a model loads; without it only those models fail, with FAILED_PRECONDITION. |

The main others: torch 2.11.0 (BSD-3-Clause), torchvision 0.26.0 (BSD), torchgeo 0.10.1
(MIT), onnxruntime 1.24.4 (MIT), transformers 5.3.0 (Apache 2.0), huggingface-hub 1.30.0 (Apache-2.0),
opencv-python 5.0.0.93 (Apache 2.0), openai 2.29.0 (Apache-2.0), numpy 2.4.3 (BSD-3-Clause
and others). The full list is the lock file.

## Usage

After installation a **Models** menu appears in the QGIS menu bar:

- **Browse models**: the Model Browser panel, then the inference view for the selected model.
  - Model sources: Saved (earlier selections), Hugging Face (Hub search) and Local (an ONNX
    file, or a `.pt` or `.pth` checkpoint with its model class: Ultralytics YOLO or one of the 104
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

Every entry point, and the test that proves its path, is listed in `docs/UI_SURFACE.md`.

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
| 4.2.3 | Linux x86_64, Debian 13 (Docker image `qgis/qgis:4.2.3-trixie@sha256:56c69c92e316aa679e5c30ebf7fcfd89fd1124ec728106ec0cced1c71a28d877`) | Qt 6.8.2, Python 3.13.5, NumPy 2.2.4 | the same run: the full plugin test suite under Xvfb with the matched worker (backend `e160567`, lock `linux-x86_64-cp313`), its QGIS runs started after QGIS's startup (QGIS 4.2.3 crashes when a startup script adds a layer earlier; `docs/HARNESS.md` sections 1 and 6), the boot subset offscreen and the QProcess transport tests | passed: full suite 453 passed, 156 skipped, 0 failed (148 subtests; the case study, the model catalog, the pipeline scenarios and progressive rendering included); boot 18 passed, 2 skipped |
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
  forward needs more than one image, are not in the list (`docs/CONTRACTS.md`,
  section 8, item 47).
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

## Development

Tests run with pytest in a separate environment, and start QGIS as a subprocess for the
headless cases. The backend checkout and a worker environment built from the matched
backend commit are inputs:

```bash
NXMNDR_TEST_WORKER_PYTHON=<worker-env>/bin/python \
  python -m pytest tst --backend-root <backend checkout>/nxmndr
```

The worker environment must come from the matched backend: the worker refuses an nxmndr
without `create_server`, so an environment built from an older backend fails the
real-service tests.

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

```
nxmndr-qgis/
├── metadata.txt            # QGIS plugin metadata (the zip puts it in the package)
├── requirements-host.txt   # the only packages QGIS's Python gains (nxmndr-wire by release url and sha256)
├── scripts/                # install_host_deps, build_plugin_zip, refresh_wire_wheel, release_check,
│                           # third_party_licenses, check_host_imports, check_ownership
├── src/                    # the plugin package (classFactory in __init__.py)
├── worker/                 # the worker package, its locks and install_worker_env.py
├── ci/                     # lane scripts: Linux (.github/workflows/qgis-headless.yml runs it), macOS (local)
├── docs/                   # contracts, test harness, UI surface, file ownership, Qt5/Qt6 rules
└── tst/                    # tests
```

## License

MIT License - see [LICENSE](LICENSE) for details.
