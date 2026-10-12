# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tiny-model helpers run as subprocesses (never imported by pytest or QGIS).

``wrap`` (in the export Python, which has ``onnx``): the seeded ExampleModel export takes NCHW
``[1, 3, 32, 32]``; the rebuilt server hands a model the chip exactly as the host sends it,
``[H, W, C]`` (backend wave3-adapters: preprocessing belongs in the model). Two nodes are
prepended, Transpose (HWC -> CHW) and Reshape to ``[1, 3, 32, 32]``; the ExampleModel graph and
weights are unchanged.

``labels`` (in the matched worker Python, which has onnxruntime): the expected class of each
32 x 32 chip of an input array, by running the wrapped model directly (row-major chips).

``catalog`` (in the matched worker Python, which has torchvision and torchgeo): a catalog model
(``torchvision:<name>`` or ``torchgeo:<name>``, backend ``nxmndr.models.catalog``) built by its
family's ``get_model(name, weights=None, ...)`` with random weights (seeded), its state dict saved
for the plugin to load, and the model run directly on each chip of an input array as the
server's catalog model runs it (``[H, W, C]`` float32 as ``[1, C, H, W]``, no scaling): the
expected label raster (a class vector's argmax fills its chip; logits give the per-pixel argmax).
``--redraw PREFIX`` draws the parameters whose names start with PREFIX from N(0, 1) after the
seeded build (torchvision's ViT zero-initializes its head, so every chip would answer class 0).
The weights file is saved under the name given (``.pt`` or ``.pth``; torch.save writes the same
bytes). No pretrained weights are downloaded.
"""

import argparse
import json
import sys


def wrap(src, dst, height=32, width=32, channels=3):
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(src, load_external_data=True)
    graph = model.graph
    original = graph.input[0].name
    graph.initializer.append(helper.make_tensor("harness_nchw_shape", TensorProto.INT64, [4],
                                                [1, channels, height, width]))
    nodes = [
        helper.make_node("Transpose", ["chip"], ["harness_chw"], perm=[2, 0, 1]),
        helper.make_node("Reshape", ["harness_chw", "harness_nchw_shape"], [original]),
    ]
    del graph.input[0]
    graph.input.insert(0, helper.make_tensor_value_info("chip", TensorProto.FLOAT, [height, width, channels]))
    for node in reversed(nodes):
        graph.node.insert(0, node)
    onnx.checker.check_model(model)
    onnx.save(model, dst)


def labels(model_path, input_npy, chip):
    import numpy as np
    import onnxruntime as ort

    arr = np.load(input_npy)
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    out = {}
    for r in range(0, arr.shape[0], chip):
        for c in range(0, arr.shape[1], chip):
            logits = session.run(None, {name: np.ascontiguousarray(arr[r:r + chip, c:c + chip])})[0]
            out[f"r{r // chip}_c{c // chip}"] = int(np.argmax(logits.reshape(-1)))
    return {"labels": out, "onnxruntime": ort.__version__, "numpy": np.__version__}


def catalog(model_class, arguments, seed, input_npy, chip, weights_out, labels_out, redraw=()):
    import importlib
    import inspect

    import numpy as np
    import torch

    family, name = model_class.split(":", 1)
    models = importlib.import_module(f"{family}.models")
    kwargs = {"weights": None, **arguments}
    if family == "torchvision" and "weights_backbone" in inspect.signature(models.get_model_builder(name)).parameters:
        kwargs["weights_backbone"] = None
    torch.manual_seed(seed)
    model = models.get_model(name, **kwargs).eval()
    redrawn = [key for key, param in model.named_parameters() if key.startswith(tuple(redraw))] if redraw else []
    with torch.no_grad():
        for key, param in model.named_parameters():
            if key in redrawn:
                torch.nn.init.normal_(param)
    torch.save(model.state_dict(), weights_out)
    arr = np.load(input_npy).astype(np.float32)
    labels = np.zeros(arr.shape[:2], np.uint16)
    tiles = {}
    with torch.no_grad():
        for r in range(0, arr.shape[0], chip):
            for c in range(0, arr.shape[1], chip):
                x = torch.from_numpy(np.ascontiguousarray(arr[r:r + chip, c:c + chip])).permute(2, 0, 1)[None]
                out = model(x)
                out = (out["out"] if isinstance(out, dict) else out).numpy()[0]
                if out.ndim == 1:  # a class vector: its argmax fills the chip
                    tiles[f"r{r // chip}_c{c // chip}"] = int(np.argmax(out))
                    labels[r:r + chip, c:c + chip] = int(np.argmax(out))
                else:  # per-pixel logits [K, H, W]
                    labels[r:r + chip, c:c + chip] = np.argmax(out, axis=0)
    np.save(labels_out, labels)
    return {"model_class": model_class, "arguments": arguments, "seed": seed, "redrawn": redrawn, "tiles": tiles,
            "torch": torch.__version__, family: importlib.import_module(family).__version__}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wrap")
    w.add_argument("--src", required=True)
    w.add_argument("--dst", required=True)
    lab = sub.add_parser("labels")
    lab.add_argument("--model", required=True)
    lab.add_argument("--input", required=True)
    lab.add_argument("--chip", type=int, default=32)
    lab.add_argument("--out", required=True)
    cat = sub.add_parser("catalog")
    cat.add_argument("--model-class", required=True)
    cat.add_argument("--arguments", required=True, help="builder keyword arguments as JSON")
    cat.add_argument("--seed", type=int, required=True)
    cat.add_argument("--input", required=True)
    cat.add_argument("--chip", type=int, required=True)
    cat.add_argument("--weights", required=True)
    cat.add_argument("--labels", required=True)
    cat.add_argument("--out", required=True)
    cat.add_argument("--redraw", action="append", default=[], metavar="PREFIX",
                     help="draw the parameters whose names start with PREFIX from N(0, 1)")
    args = parser.parse_args(argv)
    if args.cmd == "wrap":
        wrap(args.src, args.dst)
        return 0
    if args.cmd == "catalog":
        facts = catalog(args.model_class, json.loads(args.arguments), args.seed, args.input, args.chip,
                        args.weights, args.labels, redraw=args.redraw)
        with open(args.out, "w") as fh:
            json.dump(facts, fh)
        return 0
    with open(args.out, "w") as fh:
        json.dump(labels(args.model, args.input, args.chip), fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
