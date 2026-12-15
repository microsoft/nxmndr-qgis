# Architecture

## Design goals

These goals hold for every change. If a change contradicts one of them, stop and raise it with the maintainers.

- **The worker isolates NumPy 2 and the ML packages.** A separate worker process with its own Python environment runs every NumPy 2 or ML dependency. QGIS never imports the worker's NumPy, ML packages or native libraries, and nothing in QGIS's Python is upgraded for the worker.
- **Tiled inference uses one gRPC stream per job.** Local and remote jobs use `OpenSession`, one bidirectional `StreamPredict` for the whole job, and `CloseSession`. There are no HTTP session routes and no per-tile unary `Predict`. Tiles and results never go over the worker's control channel.
- **Quick Labels stays a direct cloud call.** A worker helper sends the HTTP image-edit request. Quick Labels is not a gRPC model type.

## Components

- **QGIS side (this plugin).** Widgets, map interaction, raster reads through QGIS's own GDAL, tiling, output assembly, georeferencing and styling. QGIS's Python gains exactly four packages, installed outside the QGIS application: `grpcio`, `protobuf`, `typing-extensions` (only where QGIS ships none) and `nxmndr-wire` (the nxmndr gRPC client, generated stubs and tensor codec, without the ML runtime). QGIS's own NumPy 1.x, GDAL and Qt are never changed.
- **Worker (local compute).** A separate Python 3.12 (or 3.13 on Linux) environment with NumPy 2, PyTorch, torchvision, torchgeo, ONNX Runtime, transformers, OpenCV and the full nxmndr package; Ultralytics (license AGPL-3.0) only when the environment is created with `--with-yolo`. The plugin starts it as a child process when a local job or Quick Labels needs it. It serves nxmndr's gRPC service on a loopback port and runs the Quick Labels cloud request.
- **Plugin load.** The plugin-load path imports only what QGIS ships. While QGIS loads the plugin (`classFactory`, `initGui`, opening Settings), plugin code imports only the standard library, `qgis` (Qt only through `qgis.PyQt`), `numpy`, `osgeo`, `requests` and `urllib3`. `grpc`, `google.protobuf` and `nxmndr` are imported only at first use (the first tiled job, or the Saved tab's first list from a remote server), so a missing host package cannot block the load. `PIL`, `cv2`, `skimage` and `rasterio` are imported only behind an availability check. The ML packages (`torch`, `onnxruntime`, `transformers`, `ultralytics` and others) are never imported in QGIS. `scripts/check_host_imports.py` checks this and fails on a forbidden import; the lists are in `src/contracts/host.py`.
- **Remote compute.** Any nxmndr server of the matched version that QGIS can reach over gRPC.
- **Protocol.** Local and remote tiled jobs use the same stream: `Capabilities`, `OpenSession`, one bidirectional `StreamPredict` for the whole job, `CloseSession`; cancelling sends `CancelSession` and cancels the stream. Tiles never travel over HTTP or over the worker's control channel.

The goals behind this split are in [Design goals](#design-goals), and the stream's details are in [Wire protocol](#wire-protocol).


## Wire protocol

This section is for people who write or change an nxmndr server that the plugin talks to.
The source of truth is the server's gRPC definition, `nxmndr/src/nxmndr/inference/inference.proto`
in the `microsoft/nxmndr` repository at the matched version (tag `v0.2.0`; `BACKEND_REF` in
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
