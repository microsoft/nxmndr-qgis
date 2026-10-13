# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The backend's tiny test model, exported with a pinned seed (plan r2 item 22).

Runs the backend's own ``export()`` twice in the worker Python, seeding torch before each
call, and requires identical weights in every artifact. Needs ``--backend-root``.
"""

import pytest

pytestmark = pytest.mark.worker


def test_tiny_model_export_is_seeded_and_deterministic(tiny_model, record_testsuite_property):
    record_testsuite_property("tiny_model_torch", tiny_model["torch"])
    record_testsuite_property("tiny_model_seed", tiny_model["seed"])
    for name, digest in tiny_model["export_a"].items():
        record_testsuite_property(f"tiny_model_sha256_{name}", digest)
    assert tiny_model["network_violations"] == []
    assert tiny_model["identical"] == {
        "example_model.pth": True,
        "pytorch_model.bin": True,
        "example_model.onnx": True,
    }
    assert tiny_model["ok"] is True
