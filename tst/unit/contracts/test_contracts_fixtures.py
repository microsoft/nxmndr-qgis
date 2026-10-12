# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Every fixture payload round-trips exactly; every invalid payload is rejected."""

import json
import unittest

import _contracts_support  # noqa: F401

from contracts import (
    ContractError,
    JobEvent,
    JobEventGuard,
    JobRequest,
    ModelSelection,
    ProviderConfig,
    TileManifest,
    decode_line,
    decode_sam_prompt_options,
    decode_tile_context,
    effective_tile_options,
    encode_line,
    encode_tile_context,
)
from contracts.fixtures import FIXTURE_NAMES, load_fixture
from contracts.tiles import (
    ERROR_CODES,
    ERROR_SCOPES,
    PAYLOAD_FORMATS,
    RESERVED_CONTEXT_KEYS,
    SESSION_CONTROL_OPTION_KEYS,
    TILE_OPTION_PREFIX,
)

SIMPLE = {
    "model_selection_v1": ModelSelection,
    "provider_config_v1": ProviderConfig,
    "job_request_v1": JobRequest,
    "job_event_v1": JobEvent,
    "tile_manifest_v1": TileManifest,
}


def _json_roundtrip(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


class FixtureRoundTripTest(unittest.TestCase):
    def test_all_fixture_files_load(self):
        for name in FIXTURE_NAMES:
            with self.subTest(name=name):
                self.assertIsInstance(load_fixture(name), dict)

    def test_simple_contracts(self):
        for name, cls in SIMPLE.items():
            data = load_fixture(name)
            self.assertTrue(data["valid"], name)
            for idx, payload in enumerate(data["valid"]):
                with self.subTest(name=name, valid=idx):
                    obj = cls.from_dict(payload)
                    self.assertEqual(obj.to_dict(), payload)
                    self.assertEqual(cls.from_dict(_json_roundtrip(obj.to_dict())).to_dict(), payload)
            self.assertTrue(data["invalid"], name)
            for case in data["invalid"]:
                with self.subTest(name=name, reason=case["reason"]):
                    with self.assertRaises(ContractError):
                        cls.from_dict(case["payload"])

    def test_worker_messages_as_ndjson(self):
        data = load_fixture("worker_messages_v1")
        for idx, payload in enumerate(data["valid"]):
            with self.subTest(valid=idx):
                line = json.dumps(payload) + "\n"
                msg = decode_line(line)
                self.assertEqual(msg.to_dict(), payload)
                encoded = encode_line(msg)
                self.assertTrue(encoded.endswith("\n"))
                self.assertEqual(encoded.count("\n"), 1)
                self.assertEqual(decode_line(encoded).to_dict(), payload)
        for case in data["invalid"]:
            with self.subTest(reason=case["reason"]):
                with self.assertRaises(ContractError):
                    decode_line(json.dumps(case["payload"]))

    def test_manifest_wire_fields(self):
        data = load_fixture("tile_manifest_v1")
        manifest = TileManifest.from_dict(data["valid"][0])
        self.assertEqual(manifest.to_wire_manifest(), data["wire_manifest"])

    def test_job_event_guard_script(self):
        script = load_fixture("job_event_v1")["guard_script"]
        guard = JobEventGuard(script["job_id"])
        for idx, step in enumerate(script["steps"]):
            with self.subTest(step=idx):
                self.assertEqual(guard.accept(JobEvent.from_dict(step["event"])), step["accepted"])
        self.assertEqual(guard.terminal, "error")


class StreamContextFixtureTest(unittest.TestCase):
    def setUp(self):
        self.data = load_fixture("stream_context_v1")

    def test_constants_match_module(self):
        self.assertEqual(self.data["reserved_context_keys"], list(RESERVED_CONTEXT_KEYS))
        self.assertEqual(self.data["tile_option_prefix"], TILE_OPTION_PREFIX)
        self.assertEqual(self.data["session_control_option_keys"], list(SESSION_CONTROL_OPTION_KEYS))
        self.assertEqual(self.data["error_codes"], list(ERROR_CODES))
        self.assertEqual(self.data["error_scopes"], list(ERROR_SCOPES))
        self.assertEqual(self.data["payload_formats"], list(PAYLOAD_FORMATS))

    def test_tile_contexts(self):
        session_opts = self.data["session_options"]
        for tile in self.data["tiles"]:
            with self.subTest(tile=tile["tile_id"]):
                first = encode_tile_context(tile_id=tile["tile_id"], session_id="sess-sam-1", options=tile["tile_options"])
                self.assertEqual(first, tile["first_message_context"])
                later = encode_tile_context(tile_id=tile["tile_id"], session_id="sess-sam-1")
                self.assertEqual(later, tile["later_message_context"])
                decoded = decode_tile_context(first)
                self.assertEqual(decoded.tile_id, tile["tile_id"])
                self.assertEqual(decoded.options, tile["tile_options"])
                self.assertEqual(decoded.unknown_keys, ())
                self.assertEqual(effective_tile_options(session_opts, decoded.options), tile["effective_options"])

    def test_no_option_leakage_between_tiles(self):
        first, second = self.data["tiles"][0], self.data["tiles"][1]
        self.assertIn("sam_input_points", first["effective_options"])
        self.assertNotIn("sam_input_points", second["effective_options"])
        self.assertNotIn("max_tile_bytes", second["effective_options"])

    def test_sam_options(self):
        for case in self.data["sam_options_valid"]:
            decode_sam_prompt_options(case["options"])
        for case in self.data["sam_options_invalid"]:
            with self.subTest(reason=case["reason"]):
                with self.assertRaises(ContractError):
                    decode_sam_prompt_options(case["options"])

    def test_invalid_contexts(self):
        for case in self.data["context_invalid"]:
            with self.subTest(reason=case["reason"]):
                with self.assertRaises(ContractError):
                    decode_tile_context(case["context"])

    def test_response_metadata_examples_use_frozen_vocabulary(self):
        for case in self.data["response_metadata_examples"]:
            meta = case["metadata"]
            if "error" in meta:
                self.assertIn(meta["error_code"], ERROR_CODES)
                self.assertIn(meta["error_scope"], ERROR_SCOPES)
                self.assertEqual("tile_id" in meta, meta["error_scope"] == "tile")
            else:
                self.assertIn(meta["payload_format"], PAYLOAD_FORMATS)
                self.assertIn("tile_id", meta)


if __name__ == "__main__":
    unittest.main()
