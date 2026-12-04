# Limitations

## Tested QGIS versions

`metadata.txt` claims QGIS 3.40 to 4.99. What actually ran for this release:

| QGIS | Platform | Qt / Python | What ran | Result |
|---|---|---|---|---|
| 3.44.9 | macOS 26 arm64 | Qt 5.15.18, Python 3.12.11, NumPy 1.26.4 | the plugin test suite with the matched worker (backend `e160567`, lock `macos-arm64-cp312`), including the release install simulation (`tst/release/_release_install_sim.py`: zip install through QGIS's plugin loader, host dependencies, worker from the lock, local and remote tiled jobs, cancel, settings persisted across restarts, unload) and the bounded-memory gate under QGIS's Python. The QGIS GUI on macOS (UI theme Blend of Gray, Retina) ran the Hugging Face to remote GPU path against a server on a V100 host through an SSH tunnel | passed: 458 passed, 151 skipped, 0 failed (148 subtests) |
| 3.40.5 LTR | macOS, x86_64 bundle under Rosetta | Qt 5.15.2, Python 3.9.5 | the Qt5/Qt6 audit resolves every `src/` name against its bindings; every `src/` file compiles under its Python 3.9; `scripts/install_host_deps.py` installs the four host packages for it (cp39). A headless start was tried: this QGIS build exits with SIGSEGV under `QT_QPA_PLATFORM=offscreen` before Python starts, with or without the plugin | static checks passed; the plugin never ran |
| 3.44.15 | Linux x86_64, Ubuntu 24.04 (Docker image `qgis/qgis:ltr-noble@sha256:497c1629c68ced7735dc25c25e33ada0040f5144099e92b78fae978bdf233466`) | Qt 5.15.13, Python 3.12.3, NumPy 1.26.4 | on GitHub Actions (2026-10-13): the full plugin test suite under Xvfb with the matched worker (backend `e160567`, lock `linux-x86_64-cp312`), the boot subset offscreen, and the QProcess transport tests under QGIS's Python | passed: full suite 454 passed, 155 skipped, 0 failed (148 subtests; Quick Labels, the model catalog and progressive rendering included); boot 18 passed, 2 skipped (macOS-only guards) |
| 4.2.3 | Linux x86_64, Debian 13 (Docker image `qgis/qgis:4.2.3-trixie@sha256:56c69c92e316aa679e5c30ebf7fcfd89fd1124ec728106ec0cced1c71a28d877`) | Qt 6.8.2, Python 3.13.5, NumPy 2.2.4 | the same run: the full plugin test suite under Xvfb with the matched worker (backend `e160567`, lock `linux-x86_64-cp313`), its QGIS runs started after QGIS's startup (QGIS 4.2.3 crashes when a startup script adds a layer earlier), the boot subset offscreen and the QProcess transport tests | passed: full suite 453 passed, 156 skipped, 0 failed (148 subtests; the case study, the model catalog, the pipeline scenarios and progressive rendering included); boot 18 passed, 2 skipped |
| any | Windows | | nothing has run on Windows. A risk there: a job's finalize replaces the output GeoTIFF while the provisional layer holds it open, which Windows may refuse; the job would then end with "outputs could not be finalized" | not tested |

## Unsupported combinations

- **Interactive segmentation** (SLIC superpixels or a model decoder on cached embeddings,
  Geo-SAM style prompting in a separate panel): the plugin has no such panel. SAM prompts work in the inference view.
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
