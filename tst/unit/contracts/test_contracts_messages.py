# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Rules on requests, events, process-control messages and the host contract data."""

import json
import math
import unittest

import _contracts_support  # noqa: F401

from contracts import (
    ContractError,
    InputDescriptor,
    JobEvent,
    JobEventGuard,
    JobRequest,
    ModelSelection,
    OutputRef,
    ProviderConfig,
    WorkerCommand,
    decode_sam_prompt_options,
    encode_line,
    encode_sam_prompt_options,
    encode_tile_context,
)
from contracts.fixtures import load_fixture
from contracts.host import (
    FORBIDDEN_AFTER_TILED_RUN,
    HOST_FALLBACK_REQUIREMENTS,
    HOST_FORBIDDEN,
    HOST_REQUIREMENTS,
    LOAD_PATH_FORBIDDEN,
    forbidden_loaded,
    qt_binding_for,
    runtime_load_forbidden,
    runtime_tiled_forbidden,
)

GT = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)


class InputDescriptorTest(unittest.TestCase):
    def test_nan_nodata_roundtrip(self):
        desc = InputDescriptor(mode="native", source_uri="/d.tif", provider_key="gdal", crs="EPSG:4326",
                               geotransform=GT, width=4, height=4, bands=(1,), dtype="float32", nodata=math.nan)
        data = desc.to_dict()
        self.assertEqual(data["nodata"], "nan")
        text = json.dumps(data, allow_nan=False)  # must be strict JSON
        back = InputDescriptor.from_dict(json.loads(text))
        self.assertTrue(math.isnan(back.nodata))

    def test_bands_and_dtype(self):
        with self.assertRaises(ContractError):
            InputDescriptor(mode="native", source_uri="/d.tif", provider_key="gdal", crs="", geotransform=GT,
                            width=4, height=4, bands=(), dtype="uint8")
        with self.assertRaises(ContractError):
            InputDescriptor(mode="native", source_uri="/d.tif", provider_key="gdal", crs="", geotransform=GT,
                            width=4, height=4, bands=(0,), dtype="uint8")
        with self.assertRaises(ContractError):
            InputDescriptor(mode="native", source_uri="/d.tif", provider_key="gdal", crs="", geotransform=GT,
                            width=4, height=4, bands=(1,), dtype="complex64")


class SelectionTest(unittest.TestCase):
    def test_no_credentials(self):
        with self.assertRaises(ContractError):
            ModelSelection(source_kind="huggingface", locator="a/b", source_metadata={"token": "x"})
        with self.assertRaises(ContractError):
            ProviderConfig(provider_id="p", compute_kind="remote", endpoint="u:p@host:1", timeout_s=1.0)
        with self.assertRaises(ContractError):
            ProviderConfig.from_dict({"contract": "provider_config", "version": 1, "provider_id": "p",
                                      "compute_kind": "local", "timeout_s": 1.0, "api_key": "x"})

    def test_frozen(self):
        sel = ModelSelection(source_kind="local", locator="/m.onnx", format="onnx")
        with self.assertRaises(Exception):
            sel.locator = "/other.onnx"  # type: ignore[misc]


class WorkerCommandTest(unittest.TestCase):
    def setUp(self):
        valid = load_fixture("worker_messages_v1")["valid"]
        self.with_secret = next(v for v in valid if v.get("secrets"))

    def test_secret_hidden_from_repr_and_redacted_dict(self):
        cmd = WorkerCommand.from_dict(self.with_secret)
        secret = next(iter(self.with_secret["secrets"].values()))
        self.assertNotIn(secret, repr(cmd))
        self.assertNotIn(secret, json.dumps(cmd.redacted_dict()))
        self.assertIn(secret, encode_line(cmd))  # it must still cross the private pipe

    def test_secret_needs_matching_provider_ref(self):
        data = dict(self.with_secret, secrets={"memory:someone-else": "x"})
        with self.assertRaises(ContractError):
            WorkerCommand.from_dict(data)


class JobRequestTest(unittest.TestCase):
    def test_model_catalog_takes_no_input(self):
        base = load_fixture("job_request_v1")["valid"]
        catalog = next(v for v in base if v["operation"] == "model_catalog")
        tiled = next(v for v in base if v["operation"] == "tiled_inference")
        with self.assertRaises(ContractError):
            JobRequest.from_dict(dict(catalog, input=tiled["input"]))

    def test_processing_helper_names_helper(self):
        base = load_fixture("job_request_v1")["valid"]
        helper = next(v for v in base if v["operation"] == "processing_helper")
        with self.assertRaises(ContractError):
            JobRequest.from_dict(dict(helper, options={}))


class JobEventGuardTest(unittest.TestCase):
    def test_new_job_ignores_late_events_of_old_job(self):
        old = JobEventGuard("job-a")
        self.assertTrue(old.accept(JobEvent(job_id="job-a", seq=0, kind="started")))
        new = JobEventGuard("job-b")
        late = JobEvent(job_id="job-a", seq=5, kind="tile_state", tile_id="r0_c0", tile_state="ok")
        self.assertFalse(new.accept(late))
        self.assertEqual(new.tile_state("r0_c0"), "pending")

    def test_exactly_one_terminal(self):
        guard = JobEventGuard("j")
        self.assertTrue(guard.accept(JobEvent(job_id="j", seq=0, kind="cancelled", message="user")))
        self.assertFalse(guard.accept(JobEvent(job_id="j", seq=1, kind="result")))
        self.assertFalse(guard.accept(JobEvent(job_id="j", seq=2, kind="error", message="late")))
        self.assertEqual(guard.terminal, "cancelled")


class OutputProgressEventTest(unittest.TestCase):
    """output_progress (CONTRACTS.md 2.7, decision 51): one raster output and a JSON message."""

    def event(self, message, role="prediction"):
        return JobEvent(job_id="j", seq=3, kind="output_progress", message=json.dumps(message),
                        outputs=(OutputRef(path="/out/m_j_prediction.tif", role=role),))

    def test_label_values_up_to_the_bound_validate_and_beyond_it_do_not(self):
        self.assertFalse(self.event({"kind": "labels", "tiles_written": 1, "label_values": list(range(512))}).is_terminal)
        with self.assertRaises(ContractError):
            self.event({"kind": "labels", "tiles_written": 1, "label_values": list(range(513))})

    def test_each_role_takes_its_own_kinds(self):
        self.event({"kind": "values", "tiles_written": 2})
        self.event({"kind": "instances", "tiles_written": 2, "instance_count": 0}, role="instances")
        self.event({"kind": "confidence", "tiles_written": 2}, role="confidence")
        with self.assertRaises(ContractError):
            self.event({"kind": "labels", "tiles_written": 2, "label_values": [1]}, role="instances")

    def test_outputs_stay_off_the_other_non_result_events(self):
        with self.assertRaises(ContractError):
            JobEvent(job_id="j", seq=0, kind="progress", progress=0.5,
                     outputs=(OutputRef(path="/out/m_j_prediction.tif", role="prediction"),))


class StreamOptionTest(unittest.TestCase):
    def test_reserved_names_cannot_be_options(self):
        for bad in ("tile_id", "session_id", "batch_size", "opt.x", "Bad", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(ContractError):
                    encode_tile_context(tile_id="r0_c0", options={bad: "1"})

    def test_sam_roundtrip(self):
        opts = encode_sam_prompt_options(text="field", points=[(1.5, 2.0), (3.0, 4.0)], labels=[1, 0],
                                         box=(0.0, 0.0, 10.0, 10.0))
        prompt = decode_sam_prompt_options(opts)
        self.assertEqual(prompt.points, ((1.5, 2.0), (3.0, 4.0)))
        self.assertEqual(prompt.labels, (1, 0))
        self.assertEqual(prompt.box, (0.0, 0.0, 10.0, 10.0))
        self.assertEqual(prompt.text, "field")
        with self.assertRaises(ContractError):
            encode_sam_prompt_options(points=[(1.0, 2.0)], labels=[])


class HostContractTest(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(dict(HOST_REQUIREMENTS), {"grpcio": "1.78.0", "protobuf": "6.33.6"})
        self.assertEqual(dict(HOST_FALLBACK_REQUIREMENTS), {"typing-extensions": "4.16.0"})

    def test_forbidden_loaded(self):
        mods = ["torch", "torch.nn", "torchvision_extra", "nxmndr", "nxmndr.client", "nxmndr.models.sam", "PIL.Image"]
        self.assertEqual(forbidden_loaded(mods, HOST_FORBIDDEN), ["nxmndr.models.sam", "torch", "torch.nn"])
        self.assertIn("PIL.Image", forbidden_loaded(mods, LOAD_PATH_FORBIDDEN))
        self.assertIn("rasterio", FORBIDDEN_AFTER_TILED_RUN)

    def test_runtime_lists_exempt_only_the_host_qt_binding(self):
        for host, other in (("PyQt5", "PyQt6"), ("PyQt6", "PyQt5")):
            load = runtime_load_forbidden(host)
            self.assertNotIn(host, load)
            self.assertIn(other, load)
            self.assertEqual(load, tuple(n for n in LOAD_PATH_FORBIDDEN + HOST_FORBIDDEN if n != host))
            self.assertEqual(runtime_tiled_forbidden(host), FORBIDDEN_AFTER_TILED_RUN)
        self.assertNotIn("numpy", runtime_load_forbidden("PyQt5"))
        mods = ["PyQt5", "PyQt5.QtCore", "PyQt6.QtCore", "numpy"]
        self.assertEqual(forbidden_loaded(mods, runtime_load_forbidden("PyQt5")), ["PyQt6.QtCore"])
        with self.assertRaises(ValueError):
            runtime_load_forbidden("PySide6")

    def test_qt_binding_for(self):
        self.assertEqual(qt_binding_for("5.15.10"), "PyQt5")
        self.assertEqual(qt_binding_for("6.9.1"), "PyQt6")
        with self.assertRaises(ValueError):
            qt_binding_for("7.0")


if __name__ == "__main__":
    unittest.main()
