# Third-Party Licenses

This project uses third-party open-source packages, each under its own license. This file lists every package that the plugin's installers put into an environment, transitive dependencies included, with its pinned version, its license and a link to the license.

- `scripts/install_host_deps.py` installs the packages under [QGIS's Python](#qgiss-python) (`requirements-host.txt`) into a per-user directory outside the QGIS application.
- `worker/install_worker_env.py` installs the packages under [Worker environment](#worker-environment) (`worker/locks/*.txt`, plus nxmndr itself) into the separate worker environment. Where the locks pin different versions, the lock is named: macOS is `worker/locks/macos-arm64-cp312.txt`, Linux is `worker/locks/linux-x86_64-cp312.txt` and `worker/locks/linux-x86_64-cp313.txt`.
- With `--with-yolo`, `worker/install_worker_env.py` also installs the packages under [Local YOLO models (optional)](#local-yolo-models-optional) (`worker/requirements-yolo.txt`). Without that option it installs none of them.

Licenses are SPDX expressions, taken from each package's metadata (License-Expression, or a short License field), else from its license classifiers or license file. The full license texts also ship in each installed package's `<name>-<version>.dist-info` directory (its `licenses/` subdirectory, or its LICENSE, COPYING and NOTICE files). `scripts/third_party_licenses.py` checks this file against the pins; `pip-licenses --python <worker environment's python> --with-urls` lists the same packages from an installed environment.

## QGIS's Python

- **grpcio** 1.78.0: Apache-2.0
  - https://github.com/grpc/grpc/blob/master/LICENSE
- **nxmndr-wire** 0.2.0: MIT
  - https://github.com/microsoft/nxmndr/blob/main/LICENSE
- **protobuf** 6.33.6: BSD-3-Clause
  - https://github.com/protocolbuffers/protobuf/blob/main/LICENSE
- **typing-extensions** 4.16.0: PSF-2.0
  - https://github.com/python/typing_extensions/blob/main/LICENSE

## Worker environment

- **affine** 3.0.1: BSD-3-Clause
  - https://github.com/rasterio/affine/blob/main/LICENSE.txt
- **aiohappyeyeballs** 2.7.1: PSF-2.0
  - https://github.com/aio-libs/aiohappyeyeballs/blob/main/LICENSE
- **aiohttp** 3.14.3: Apache-2.0 AND MIT
  - https://github.com/aio-libs/aiohttp/blob/master/LICENSE.txt
- **aiosignal** 1.4.0: Apache-2.0
  - https://github.com/aio-libs/aiosignal/blob/master/LICENSE
- **annotated-doc** 0.0.7: MIT
  - https://github.com/fastapi/annotated-doc/blob/main/LICENSE
- **annotated-types** 0.8.0: MIT
  - https://github.com/annotated-types/annotated-types/blob/main/LICENSE
- **antlr4-python3-runtime** 4.9.3: BSD-3-Clause
  - https://github.com/antlr/antlr4/blob/dev/LICENSE.txt
- **anyio** 4.16.0: MIT
  - https://github.com/agronholm/anyio/blob/master/LICENSE
- **attrs** 26.1.0: MIT
  - https://github.com/python-attrs/attrs/blob/main/LICENSE
- **azure-core** 1.41.0: MIT
  - https://github.com/Azure/azure-sdk-for-python/blob/main/LICENSE
- **azure-identity** 1.25.3: MIT
  - https://github.com/Azure/azure-sdk-for-python/blob/main/LICENSE
- **certifi** 2026.11.20: MPL-2.0
  - https://github.com/certifi/python-certifi/blob/master/LICENSE
- **cffi** 2.1.1: MIT-0
  - https://github.com/python-cffi/cffi/blob/main/LICENSE
- **charset-normalizer** 3.5.3: MIT
  - https://github.com/jawah/charset_normalizer/blob/master/LICENSE
- **click** 8.5.1: BSD-3-Clause
  - https://github.com/pallets/click/blob/main/LICENSE.txt
- **contourpy** 1.4.0: BSD-3-Clause
  - https://github.com/contourpy/contourpy/blob/main/LICENSE
- **cryptography** 50.0.2: Apache-2.0 OR BSD-3-Clause
  - https://github.com/pyca/cryptography/blob/main/LICENSE
- **cycler** 0.12.1: BSD-3-Clause
  - https://github.com/matplotlib/cycler/blob/main/LICENSE
- **distro** 1.9.0: Apache-2.0
  - https://github.com/python-distro/distro/blob/master/LICENSE
- **docstring-parser** 0.18.0: MIT
  - https://github.com/rr-/docstring_parser/blob/master/LICENSE.md
- **einops** 0.8.2: MIT
  - https://github.com/arogozhnikov/einops/blob/main/LICENSE
- **filelock** 4.3.2: MIT
  - https://github.com/tox-dev/filelock/blob/main/LICENSE
- **flatbuffers** 25.12.19: Apache-2.0
  - https://github.com/google/flatbuffers/blob/master/LICENSE
- **fonttools** 4.69.1: MIT
  - https://github.com/fonttools/fonttools/blob/main/LICENSE
- **frozenlist** 1.8.0: Apache-2.0
  - https://github.com/aio-libs/frozenlist/blob/master/LICENSE
- **fsspec** 2026.9.0: BSD-3-Clause
  - https://github.com/fsspec/filesystem_spec/blob/master/LICENSE
- **geopandas** 1.2.1: BSD-3-Clause
  - https://github.com/geopandas/geopandas/blob/main/LICENSE.txt
- **grpcio** 1.78.0: Apache-2.0
  - https://github.com/grpc/grpc/blob/master/LICENSE
- **h11** 0.16.0: MIT
  - https://github.com/python-hyper/h11/blob/master/LICENSE.txt
- **hf-xet** 1.8.0: Apache-2.0
  - https://github.com/huggingface/xet-core/blob/main/LICENSE
- **httpcore** 1.0.9: BSD-3-Clause
  - https://github.com/encode/httpcore/blob/master/LICENSE.md
- **httpx** 0.29.0: BSD-3-Clause
  - https://github.com/encode/httpx/blob/master/LICENSE.md
- **huggingface-hub** 1.33.0: Apache-2.0
  - https://github.com/huggingface/huggingface_hub/blob/main/LICENSE
- **hydra-core** 1.3.8: MIT
  - https://github.com/hydra-ecosystem/hydra/blob/main/LICENSE
- **idna** 3.20: BSD-3-Clause
  - https://github.com/kjd/idna/blob/master/LICENSE.md
- **imageio** 2.38.2: BSD-2-Clause
  - https://github.com/imageio/imageio/blob/master/LICENSE
- **jinja2** 3.1.6: BSD-3-Clause
  - https://github.com/pallets/jinja/blob/main/LICENSE.txt
- **jiter** 0.19.0: MIT
  - https://github.com/pydantic/jiter/blob/main/LICENSE
- **jsonargparse** 4.53.0: MIT
  - https://github.com/mauvilsa/jsonargparse/blob/main/LICENSE.rst
- **jsonnet** 0.22.0: Apache-2.0
  - https://github.com/google/jsonnet/blob/master/LICENSE
- **kiwisolver** 1.5.1: BSD-3-Clause
  - https://github.com/nucleic/kiwi/blob/main/LICENSE
- **kornia** 0.9.2: Apache-2.0
  - https://github.com/kornia/kornia/blob/main/LICENSE
- **kornia-rs** 0.2.0: Apache-2.0
  - https://github.com/kornia/kornia-rs/blob/main/LICENSE
- **lazy-loader** 0.6: BSD-3-Clause
  - https://github.com/scientific-python/lazy-loader/blob/main/LICENSE.md
- **lightly** 1.6.1: MIT
  - https://github.com/lightly-ai/lightly/blob/master/LICENSE.txt
- **lightning** 2.6.6: Apache-2.0
  - https://github.com/Lightning-AI/pytorch-lightning/blob/master/LICENSE
- **lightning-utilities** 0.15.3: Apache-2.0
  - https://github.com/Lightning-AI/utilities/blob/main/LICENSE
- **markdown-it-py** 4.3.0: MIT
  - https://github.com/executablebooks/markdown-it-py/blob/master/LICENSE
- **markupsafe** 3.0.4: BSD-3-Clause
  - https://github.com/pallets/markupsafe/blob/main/LICENSE.txt
- **matplotlib** 3.11.2: Matplotlib License (based on PSF-2.0)
  - https://github.com/matplotlib/matplotlib/blob/main/LICENSE/LICENSE
- **mdurl** 0.1.2: MIT
  - https://github.com/executablebooks/mdurl/blob/master/LICENSE
- **mpmath** 1.3.0: BSD-3-Clause
  - https://github.com/mpmath/mpmath/blob/master/LICENSE
- **msal** 1.39.0: MIT
  - https://github.com/AzureAD/microsoft-authentication-library-for-python/blob/dev/LICENSE
- **msal-extensions** 1.3.1: MIT
  - https://github.com/AzureAD/microsoft-authentication-extensions-for-python/blob/main/LICENSE
- **multidict** 6.9.1: Apache-2.0
  - https://github.com/aio-libs/multidict/blob/master/LICENSE
- **networkx** 3.7: BSD-3-Clause
  - https://github.com/networkx/networkx/blob/main/LICENSE.txt
- **numpy** 2.4.3: BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0
  - https://github.com/numpy/numpy/blob/main/LICENSE.txt
- **nxmndr** 0.2.0: MIT
  - https://github.com/microsoft/nxmndr/blob/main/LICENSE
- **omegaconf** 2.3.1: BSD-3-Clause
  - https://github.com/hydra-ecosystem/omegaconf/blob/main/LICENSE
- **onnxruntime** 1.24.4: MIT
  - https://github.com/microsoft/onnxruntime/blob/main/LICENSE
- **openai** 2.29.0: Apache-2.0
  - https://github.com/openai/openai-python/blob/main/LICENSE
- **opencv-python** 5.0.0.93: Apache-2.0
  - https://github.com/opencv/opencv/blob/5.x/LICENSE
  - https://github.com/opencv/opencv-python/blob/4.x/LICENSE-3RD-PARTY.txt
- **packaging** 26.4: Apache-2.0 OR BSD-2-Clause
  - https://github.com/pypa/packaging/blob/main/LICENSE
- **pandas** 3.1.2: BSD-3-Clause
  - https://github.com/pandas-dev/pandas/blob/main/LICENSE
- **pillow** 12.3.0: MIT-CMU
  - https://github.com/python-pillow/Pillow/blob/main/LICENSE
- **propcache** 0.5.4: Apache-2.0
  - https://github.com/aio-libs/propcache/blob/master/LICENSE
- **protobuf** 6.33.6: BSD-3-Clause
  - https://github.com/protocolbuffers/protobuf/blob/main/LICENSE
- **pycocotools** 2.0.11: BSD-2-Clause-Views
  - https://github.com/ppwwyyxx/cocoapi/blob/master/license.txt
- **pycparser** 3.12: BSD-3-Clause
  - https://github.com/eliben/pycparser/blob/main/LICENSE
- **pydantic** 2.14.4: MIT
  - https://github.com/pydantic/pydantic/blob/main/LICENSE
- **pydantic-core** 2.50.5: MIT
  - https://github.com/pydantic/pydantic/blob/main/LICENSE
- **pygments** 2.21.0: BSD-2-Clause
  - https://github.com/pygments/pygments/blob/master/LICENSE
- **pyjwt** 2.15.1: MIT
  - https://github.com/jpadilla/pyjwt/blob/master/LICENSE
- **pyogrio** 0.13.0: MIT
  - https://github.com/geopandas/pyogrio/blob/main/LICENSE
- **pyparsing** 3.3.3: MIT
  - https://github.com/pyparsing/pyparsing/blob/master/LICENSE
- **pyproj** 3.8.0: MIT
  - https://github.com/pyproj4/pyproj/blob/main/LICENSE
- **python-dateutil** 4.0.0: Apache-2.0 AND BSD-3-Clause
  - https://github.com/dateutil/dateutil/blob/master/LICENSE
- **pytorch-lightning** 2.6.6: Apache-2.0
  - https://github.com/Lightning-AI/pytorch-lightning/blob/master/LICENSE
- **pyyaml** 6.0.4: MIT
  - https://github.com/yaml/pyyaml/blob/main/LICENSE
- **rasterio** 1.5.2: BSD-3-Clause
  - https://github.com/rasterio/rasterio/blob/main/LICENSE.txt
- **regex** 2026.12.2: Apache-2.0 AND CNRI-Python
  - https://github.com/mrabarnett/mrab-regex/blob/hg/LICENSE.txt
- **requests** 2.34.2: Apache-2.0
  - https://github.com/psf/requests/blob/main/LICENSE
- **rich** 15.0.0: MIT
  - https://github.com/Textualize/rich/blob/main/LICENSE
- **safetensors** 0.8.0: Apache-2.0
  - https://github.com/safetensors/safetensors/blob/main/LICENSE
- **scikit-image** 0.26.0: BSD-3-Clause
  - https://github.com/scikit-image/scikit-image/blob/main/LICENSE.txt
- **scipy** 1.18.1: BSD-3-Clause
  - https://github.com/scipy/scipy/blob/main/LICENSE.txt
- **segmentation-models-pytorch** 0.6.0: MIT
  - https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/LICENSE
- **setuptools** 84.2.1: MIT
  - https://github.com/pypa/setuptools/blob/main/LICENSE
- **shapely** 2.2.0: BSD-3-Clause
  - https://github.com/shapely/shapely/blob/main/LICENSE.txt
- **shellingham** 1.5.4: ISC
  - https://github.com/sarugaku/shellingham/blob/master/LICENSE
- **sniffio** 1.3.1: MIT OR Apache-2.0
  - https://github.com/python-trio/sniffio/blob/master/LICENSE
- **sympy** 1.14.0: BSD-3-Clause
  - https://github.com/sympy/sympy/blob/master/LICENSE
- **tifffile** 2026.11.26: BSD-3-Clause
  - https://github.com/cgohlke/tifffile/blob/master/LICENSE
- **timm** 1.0.31: Apache-2.0
  - https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE
- **tokenizers** 0.22.2: Apache-2.0
  - https://github.com/huggingface/tokenizers/blob/main/LICENSE
- **torch** 2.13.0 (macOS), 2.13.0+cpu (Linux): Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT
  - https://github.com/pytorch/pytorch/blob/main/LICENSE
- **torchgeo** 0.10.1: MIT
  - https://github.com/torchgeo/torchgeo/blob/main/LICENSE
- **torchmetrics** 1.9.0: Apache-2.0
  - https://github.com/Lightning-AI/torchmetrics/blob/master/LICENSE
- **torchvision** 0.28.0 (macOS), 0.28.0+cpu (Linux): BSD-3-Clause
  - https://github.com/pytorch/vision/blob/main/LICENSE
- **tqdm** 4.70.1: MPL-2.0 AND MIT
  - https://github.com/tqdm/tqdm/blob/master/LICENCE
- **transformers** 5.10.1: Apache-2.0
  - https://github.com/huggingface/transformers/blob/main/LICENSE
- **typer** 0.29.3: MIT
  - https://github.com/fastapi/typer/blob/master/LICENSE
- **typeshed-client** 2.15.0: MIT
  - https://github.com/JelleZijlstra/typeshed_client/blob/master/LICENSE
- **typing-extensions** 4.16.0: PSF-2.0
  - https://github.com/python/typing_extensions/blob/main/LICENSE
- **typing-inspection** 0.4.5: MIT
  - https://github.com/pydantic/typing-inspection/blob/main/LICENSE
- **tzdata** 2026.6: Apache-2.0
  - https://github.com/python/tzdata/blob/master/LICENSE
- **urllib3** 2.8.0: MIT
  - https://github.com/urllib3/urllib3/blob/main/LICENSE.txt
- **yarl** 1.25.1: Apache-2.0
  - https://github.com/aio-libs/yarl/blob/master/LICENSE

## Local YOLO models (optional)

`worker/install_worker_env.py` installs these packages only when it is run with `--with-yolo`: ultralytics, for local YOLO models, and the packages that only ultralytics requires. No lock has them, so a worker environment created without that option has none of them.

- **cloudpickle** 3.1.2: BSD-3-Clause
  - https://github.com/cloudpipe/cloudpickle/blob/master/LICENSE
- **nvidia-ml-py** 13.615.71: BSD-3-Clause
  - https://pypi.org/project/nvidia-ml-py/ (the license text is the header of pynvml.py)
- **polars** 1.44.2: MIT
  - https://github.com/pola-rs/polars/blob/main/LICENSE
- **polars-runtime-32** 1.44.2: MIT
  - https://github.com/pola-rs/polars/blob/main/LICENSE
- **psutil** 7.2.2: BSD-3-Clause
  - https://github.com/giampaolo/psutil/blob/master/LICENSE
- **ultralytics** 8.4.142: AGPL-3.0-only
  - https://github.com/ultralytics/ultralytics/blob/main/LICENSE
- **ultralytics-platform** 0.1.72: AGPL-3.0-only
  - https://github.com/ultralytics/sdk/blob/main/LICENSE
- **ultralytics-thop** 2.2.1: AGPL-3.0-only
  - https://github.com/ultralytics/thop/blob/main/LICENSE

## Bundled components

Some packages bundle native libraries, fonts and vendored code under their own licenses, whose texts ship in the same dist-info directory: for example OpenBLAS and the GCC runtime in scipy, GEOS in shapely, PROJ in pyproj, fonts, FreeType and Qhull in matplotlib, the latex2sympy parser (MIT) in sympy, vendored Apache-2.0, MIT and PSF code in pandas, and single files under BSD-2-Clause and MIT in scikit-image. opencv-python bundles FFmpeg, which its LICENSE-3RD-PARTY.txt gives as LGPL: in the Linux wheel (manylinux_2_28 x86_64) the FFmpeg libraries report LGPL version 2.1 or later, next to Qt 5 (LGPL); in the macOS wheel they report GPL version 3 or later (configured with `--enable-gpl` and `--enable-version3`) and link the x264 and x265 encoders, which, with libpostproc, that file does not list.

In the macOS worker environment five packages have no license file in their dist-info directory: onnxruntime keeps it in its package directory (`onnxruntime/LICENSE` and `onnxruntime/ThirdPartyNotices.txt`); antlr4-python3-runtime, flatbuffers, pycocotools and tokenizers state their license only in the metadata or in source file headers, and the links above lead to the full text. The same is true of nvidia-ml-py, which `--with-yolo` adds.

## Adapted code

- **Geo-SAM** (MIT, Copyright (c) 2023 coolzhao): the SAM canvas tools in `src/widgets/sam_toolbar.py` are based on `tools/canvasTool.py` of Geo-SAM.
  - https://github.com/coolzhao/Geo-SAM/blob/main/LICENSE

  ```
  MIT License

  Copyright (c) 2023 coolzhao

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
  ```

## Notes

- **ultralytics**, **ultralytics-platform** and **ultralytics-thop** are AGPL-3.0. They are installed only with `--with-yolo` and imported only when a local YOLO model is loaded (see the README, Local YOLO models). The License field of ultralytics and ultralytics-thop says `AGPL-3.0`, which this file writes as `AGPL-3.0-only`, while their classifiers say "AGPLv3 or later".
- **python-dateutil** 4.0.0 gives `BSD-3-Clause` as its License-Expression. Its LICENSE file puts the contributions after 2017-12-01 under Apache-2.0 and the older ones under BSD-3-Clause, which this file writes as `Apache-2.0 AND BSD-3-Clause`.
- **torch** 2.13.0 declares the licenses of the components it bundles in its License-Expression (its own code is BSD-3-Clause). Their texts are in the `licenses/third_party` directory of its dist-info directory.
- The plugin runs inside QGIS (GPL-2.0-or-later, https://qgis.org), which is not distributed with this repository.
