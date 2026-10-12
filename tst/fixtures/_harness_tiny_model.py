# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Seeded, deterministic export of the backend's tiny test model (runs in the WORKER Python).

Never imported by pytest or QGIS: it imports torch. The fixture in
``tst/integration/conftest.py`` runs it as a subprocess of the worker interpreter:

    <worker-python> -B _harness_tiny_model.py --example-dir <backend>/tst/example_model \
        --out <dir> --seed 0 --result <dir>/tiny_model.json

The backend's ``export(target_dir, seed=None)`` (``tst/example_model/modeling_exampleconv.py``,
backend 872efc1) calls ``torch.manual_seed(seed)`` before it builds the model (plan r2
item 22). This wrapper copies the module into ``<out>/module`` (so nothing is written into
the backend checkout), calls ``export(target, seed=seed)`` twice and checks that the two
exports carry identical weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = ("example_model.pth", "pytorch_model.bin", "example_model.onnx")
MODULE_FILES = ("modeling_exampleconv.py", "config.json", "preprocessor_config.json")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_dicts_equal(torch, path_a, path_b):
    a = torch.load(path_a, weights_only=True)
    b = torch.load(path_b, weights_only=True)
    return sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)


def _onnx_initializers_equal(path_a, path_b):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    def load(path):
        model = onnx.load(path, load_external_data=True)
        return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}

    a, b = load(path_a), load(path_b)
    return sorted(a) == sorted(b) and all(np.array_equal(a[k], b[k]) for k in a)


def run(example_dir, out_dir, seed):
    sys.path.insert(0, HERE)
    import _harness_hygiene as hygiene

    hygiene.scrub_environ()
    guard = hygiene.NetworkGuard().install()
    report = {"seed": seed, "ok": False, "network_violations": guard.violations}

    module_dir = os.path.join(out_dir, "module")
    os.makedirs(module_dir, exist_ok=True)
    for name in MODULE_FILES:
        src = os.path.join(example_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, module_dir)
    report["source_sha256"] = _sha256(os.path.join(module_dir, "modeling_exampleconv.py"))
    sys.path.insert(0, module_dir)

    import torch

    report["torch"] = torch.__version__
    from modeling_exampleconv import export

    exports = {}
    for tag in ("a", "b"):
        target = os.path.join(out_dir, f"export_{tag}")
        export(target, seed=seed)
        exports[tag] = target
        report[f"export_{tag}"] = {name: _sha256(os.path.join(target, name)) for name in ARTIFACTS}

    identical = {
        "example_model.pth": _state_dicts_equal(torch, *(os.path.join(exports[t], "example_model.pth") for t in "ab")),
        "pytorch_model.bin": _state_dicts_equal(torch, *(os.path.join(exports[t], "pytorch_model.bin") for t in "ab")),
        "example_model.onnx": _onnx_initializers_equal(*(os.path.join(exports[t], "example_model.onnx") for t in "ab")),
    }
    report["identical"] = identical
    report["artifact_dir"] = exports["a"]
    report["ok"] = all(identical.values()) and not guard.violations
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--example-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    try:
        report = run(os.path.abspath(args.example_dir), os.path.abspath(args.out), args.seed)
    except BaseException as exc:  # noqa: BLE001 - reported to the fixture
        report = {
            "ok": False,
            "seed": args.seed,
            "error": {
                "type": type(exc).__name__,
                "module_name": getattr(exc, "name", None) if isinstance(exc, ImportError) else None,
                "message": str(exc)[:1000],
                "traceback": traceback.format_exc()[-4000:],
            },
        }
    with open(args.result, "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
