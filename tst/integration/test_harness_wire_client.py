# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The nxmndr-wire client inside QGIS.app against the matched worker service (wave2-backend-followup [4]).

QGIS's Python (NumPy 1.x) loads grpcio, protobuf and the wire client from the appended host-deps
directory and talks to a real nxmndr gRPC server in the matched worker environment (NumPy 2.x)
that runs the backend's YOLO and SAM doubles (wave3-adapters [5]). Proves the client-only
install in the host, the tensor exchange across NumPy majors, and that no ML runtime or
incompatible native module enters the QGIS process.
"""

import os
import sys

import pytest

import _harness_qgis
import _harness_servers as servers

pytestmark = [pytest.mark.qgis, pytest.mark.worker]

SAM_DOUBLE_REPO = "nxmndr-test/sam3-double"  # backend tst/support/worker_doubles.SAM_DOUBLE_REPO


def test_wire_client_inside_qgis_against_the_matched_worker(qgis_run, worker_server, matched_worker, host_deps_dir,
                                                             tmp_path, run_manifest):
    server = worker_server("doubles", doubles=True)
    checkpoint = servers.write_yolo_double_checkpoint(matched_worker, str(tmp_path / "yolo_double.pt"))
    run = qgis_run(
        [{"name": "wire_client", "endpoint": server.endpoint, "host_deps_py": os.path.join(_harness_qgis.SRC, "host_deps.py"),
          "yolo_checkpoint": checkpoint, "sam_repo": SAM_DOUBLE_REPO}],
        name="wire_client",
        job_env={"NXMNDR_HOST_DEPS_DIR": host_deps_dir},
    )
    wire = run.scenario("wire_client")
    stats = server.stats()

    assert wire["activated"] and wire["appended_last"], wire["status"]
    # The host's own NumPy, unchanged: 1.x on macOS and ltr-noble, 2.2.4 on Debian 13's QGIS 4 (plan r8:
    # record the actual host NumPy), where the exchange is 2.x to 2.x.
    assert wire["numpy_after"] == wire["numpy"]
    if sys.platform == "darwin":  # the NumPy-1 ABI host that motivates the rebuild: a 1.x to 2.x exchange
        assert wire["numpy"].startswith("1."), wire["numpy"]
    run_manifest["lane"]["wire_client_host_numpy"] = wire["numpy"]
    assert wire["versions"] == {"grpc": "1.78.0", "protobuf": "6.33.6"}
    assert wire["origins_in_host_deps"], wire["origins"]
    assert wire["capabilities"]["stream_context_version"] == "1"
    assert wire["capabilities"]["instance_model_classes"] == "ultralytics_yolo"
    assert wire["yolo_effective_metadata"]["capability.instances"] == "ultralytics_yolo"
    assert wire["yolo_effective_metadata"]["capability.window"] == "full_chip"
    assert wire["yolo_open"] == "ok" and wire["yolo_masks_equal"] is True
    assert wire["yolo_empty_shape"] == [0, 16, 16] and wire["yolo_close_ok_tiles"] == 2
    assert wire["sam_capability"] == "sam3" and wire["sam_open"] == "ok"
    assert wire["sam_prompts"] == {"text": "text", "box": "geometry"}
    assert wire["sam_box_pixels"] > 0 and wire["sam_close_ok_tiles"] == 2
    assert len(wire["list_models"]) == 2, wire["list_models"]
    assert wire["forbidden_after"] == []
    # every tile went over StreamPredict; no unary Predict
    calls = stats["rpc_calls"]
    assert calls.get("Predict", 0) == 0 and calls["StreamPredict"] == 2 and calls["OpenSession"] == 2
    assert calls["CloseSession"] == 2 and calls["ListModels"] == 1
    assert stats["doubles"]["yolo_checkpoints_opened"] == [checkpoint]
    assert stats["doubles"]["sam_models_built"] == 1
    assert run.returncode == 0, run.describe()
