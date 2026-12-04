# Anaximander for QGIS (nxmndr-qgis)

A QGIS plugin that runs geospatial deep-learning models on your map layers. It runs tiled
inference on a local worker process or on a remote [nxmndr](https://github.com/microsoft/nxmndr)
server, and makes Quick Labels with an OpenAI or Azure OpenAI image-edit model.

It is the QGIS client described in the paper
[Anaximander: Interactively Running Geospatial Deep Learning Models on Any Compute Backend](https://arxiv.org/abs/2610.09085).

## How it works

- **QGIS side.** The plugin adds four small packages to QGIS's Python (`grpcio`, `protobuf`,
  `typing-extensions` and the `nxmndr-wire` client), in a per-user folder outside the QGIS app.
- **Local compute.** Models run in a separate worker Python environment that the plugin starts
  when needed. You only need it for local jobs and Quick Labels.
- **Remote compute.** Any nxmndr server of the matched version that QGIS can reach over gRPC.

> **Never `pip install` nxmndr, torch, numpy or any ML package into QGIS's Python.** QGIS ships
> NumPy 1.x builds of pandas and GDAL, and NumPy 2 breaks them. ML packages belong in the worker.

## Requirements

- QGIS 3.40 to 4.x. Tested on QGIS 3.44 (macOS arm64, Linux x86_64) and 4.2 (Linux x86_64).
  Windows is untested.
- For local compute: CPython 3.12 (3.13 also works on Linux) that is **not** QGIS's Python, for
  example from python.org or Homebrew.
- The nxmndr backend at tag `v0.2.0`, for local compute or a remote server.
- Network access to PyPI and GitHub during install.

## Install

**1. Clone this repository.**

```bash
git clone https://github.com/microsoft/nxmndr-qgis
cd nxmndr-qgis
```

**2. Install the host packages with QGIS's own Python.**

```bash
# macOS (use QGIS-LTR.app or your app's name if it differs)
/Applications/QGIS.app/Contents/MacOS/python scripts/install_host_deps.py
# Linux
/usr/bin/python3 scripts/install_host_deps.py
# Windows: in the OSGeo4W Shell that ships with QGIS
python scripts\install_host_deps.py
```

If GitHub is blocked, download the `nxmndr-wire` wheel named in `requirements-host.txt` by hand
and add `--wire-wheel <path to the .whl>`.

**3. Build the plugin and install it in QGIS.**

```bash
python3 scripts/build_plugin_zip.py      # writes build/nxmndr_qgis-<version>.zip
```

In QGIS, open Plugins > Manage and Install Plugins > Install from ZIP, then enable
**Anaximander**. A **Models** menu appears.

**4. Create the worker environment (local compute and Quick Labels only).** Skip this step if
you only use a remote server.

```bash
git clone --branch v0.2.0 https://github.com/microsoft/nxmndr ../nxmndr
python3.12 worker/install_worker_env.py --python "$(command -v python3.12)" \
    --nxmndr ../nxmndr/nxmndr            # the nxmndr/ subfolder, not the repository root
```

The installer takes a few minutes and prints `Worker Python: <path>`. In QGIS, paste that path
into Models > Settings... > Runtime > Worker Python, press OK, then **Test worker**. Pinned
locks exist for macOS arm64 and Linux x86_64. On other platforms, add `--no-lock` (untested).

## Local YOLO models (AGPL-3.0)

Local YOLO models (for example DelineateAnything) need [Ultralytics](https://github.com/ultralytics/ultralytics),
which is licensed under **AGPL-3.0**. The installer does not install it unless you ask:

```bash
python3.12 worker/install_worker_env.py --python "$(command -v python3.12)" \
    --nxmndr ../nxmndr/nxmndr --with-yolo
```

Ultralytics is loaded only when a YOLO model runs. Its license and those of every other
dependency are listed in [LICENSE-THIRD-PARTY.md](LICENSE-THIRD-PARTY.md).

## Quick start

**On the local worker.** Open a raster layer. Choose Models > Browse models, pick a model
(Hugging Face, or a local ONNX or `.pt` file on the Local tab), press **Select Model**, choose
the layer and the **Local** provider, then press **Run Inference**. The result is added to the
project as it is computed, tile by tile.

**On a remote server**, for example a GPU machine:

```bash
# on the server, in a Python 3.12 environment with the nxmndr backend at v0.2.0
pip install -e '<nxmndr clone>/nxmndr[server,geo]'
nxmndr-server --grpc-port 50051          # listens on 127.0.0.1 only
# on your machine
ssh -N -L 50051:127.0.0.1:50051 user@server
```

In QGIS, add the provider `127.0.0.1:50051` in Models > Settings... > Inference Providers, then
pick it in the inference view. Do not expose the server beyond a trusted network: any gRPC
client can make it run code.

## Quick Labels

Models > Quick Labels labels the map view with an OpenAI or Azure OpenAI image-edit model.
Choose the provider in Settings > Quick Labels and sign in on Settings > Authentication. Quick
Labels needs the worker environment from step 4.

## Documentation

- [Usage](docs/usage.md): the Models menu, compute providers, Quick Labels, credentials and
  install details.
- [Limitations](docs/limitations.md): tested QGIS versions and unsupported combinations.
- [Architecture](docs/architecture.md): design goals and the wire protocol for server authors.
- [Development](docs/development.md): running the tests and making releases.

## Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.

## Citation

```bibtex
@article{soman2026anaximander,
  title   = {Anaximander: Interactively Running Geospatial Deep Learning Models on Any Compute Backend},
  author  = {Soman, Satej S. and Zaytar, Akram and Tadesse, Girmaw A. and Hacheme, Gilles Q. and
             Danish, Muhammad S. and Becker-Reshef, Inbal and Dodhia, Rahul and Lavista Ferres, Juan},
  journal = {arXiv preprint arXiv:2610.09085},
  year    = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE). Third-party licenses are in [LICENSE-THIRD-PARTY.md](LICENSE-THIRD-PARTY.md).
