# Open design questions

Questions the rebuild left open on purpose. Nothing here is built; each entry says what is not loaded until a design is agreed.

## 1. Where the segmentation panel's embeddings come from

**State.** The segmentation panel is not loaded until this question is answered: no user action can open it, and its package (`src/widgets/segmentation/`) is deleted (branch `rebuild/ui-readiness`; `docs/rebuild/UI_SURFACE.md`, Segmentation panel). Before that, its Generate Embeddings and Run Model Decoder actions were disabled with a reason on screen (wiring pass, wave3-wiring.md done [5]; CONTRACTS.md decision 37), its Interactive Prompts mode was a Coming Soon placeholder, and its SLIC path needed scikit-image, which QGIS does not ship. The last version with every mode is `20858c0:src/widgets/segmentation/`.

**Why they cannot simply be re-enabled.** The panel's decoder and SNIC-with-embeddings path read one viewport embedding file (`.npz`) for the whole canvas extent. The rebuilt pipeline produces embeddings per tile: a tiled job with `options {"task_type": "embedding"}` writes an `embedding` output directory holding `<tile_id>.npy` files and a `manifest.json` (CONTRACTS.md section 4, `inference/io.py`). No code joins the two, and the old call (`InferenceWorker(model_info=, iface=).start_task(payload)`) never existed in a working form (wave2-chunk-3.md interface request [3]).

**The question.** Which of these should the panel consume, and who owns the join?

- (a) A per-tile `.npy` mosaic: the panel reads the tiled job's embedding directory and assembles the embeddings it needs from the manifest's tile windows (host-side, NumPy only). Cost: embedding tensors are model-shaped (not pixel-shaped), so the mosaic needs the model's stride per tile and a rule for tile borders.
- (b) A viewport embedding job: a new helper or job kind that returns one embedding for the rendered viewport, as the panel expected. Cost: a second embedding path beside the tiled one, and a decision on whether it is a gRPC job (one tile the size of the viewport) or a worker helper.

**Decision needed from.** The pipeline area (3) for the output shape, the qt-ui area (6) for the panel. Until then the panel is not loaded. Loading it again needs an end-to-end test of the chosen path and its row in `docs/rebuild/UI_SURFACE.md`; the SLIC step also needs a home outside QGIS's Python (the worker) or a scikit-image-free implementation.
