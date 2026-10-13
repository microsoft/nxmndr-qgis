# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""normalize_selection, selection_payload and the Hugging Face transition spec (no Qt)."""

import json
import unittest

import _selector_support as support  # noqa: F401  (registers the nxmndr_qgis package)
from nxmndr_qgis.contracts import ContractError, ModelSelection
from nxmndr_qgis.contracts.fixtures import load_fixture
from nxmndr_qgis.model_selection import (
    SELECTION_KEY,
    HfArtifactSpec,
    hf_artifact_spec,
    is_secret_key,
    normalize_selection,
    sanitize_payload,
    selection_payload,
    shown_task_label,
    unserved_reason,
)

SECRET = "hf_TEST_VALUE_NOT_A_SECRET"


class _Opaque:
    """A non-JSON object whose repr would leak a credential if stringified."""

    def __repr__(self):
        return f"HuggingFaceModelSpec(repo_id='org/m', token='{SECRET}')"


def _assert_clean(test, payload):
    text = json.dumps(payload)  # no default=: callables and objects would raise
    test.assertNotIn(SECRET, text)
    test.assertEqual([k for k in support.json_keys(payload) if is_secret_key(k.split(".")[-1])], [])


class EverySourceTest(unittest.TestCase):
    """The payload each tab emits becomes a valid ModelSelection v1."""

    def test_local_pytorch_with_torchvision_class(self):
        sel = normalize_selection({"source": "local", "path": "/m/resnet.pth", "model_class": "resnet18"})
        self.assertEqual(
            (sel.source_kind, sel.locator, sel.format, sel.model_class), ("local", "/m/resnet.pth", "pytorch", "resnet18")
        )

    def test_local_ultralytics_yolo(self):
        sel = normalize_selection({"source": "local", "path": "/m/delineate.pt", "model_class": "ultralytics_yolo"})
        self.assertEqual((sel.format, sel.model_class), ("pytorch", "ultralytics_yolo"))

    def test_local_other_and_no_class(self):
        self.assertEqual(normalize_selection({"source": "local", "path": "/m/a.pt", "model_class": "other"}).model_class, "other")
        self.assertEqual(normalize_selection({"source": "local", "path": "/m/a.pt", "model_class": None}).model_class, "")

    def test_local_onnx_and_other_extensions(self):
        self.assertEqual(normalize_selection({"source": "local", "path": "/m/tiny.onnx"}).format, "onnx")
        for ext in (".bin", ".safetensors"):
            self.assertEqual(normalize_selection({"source": "local", "path": f"/m/w{ext}"}).format, "pytorch")
        self.assertEqual(normalize_selection({"source": "local", "path": "/m/readme.txt"}).format, "")

    def test_huggingface_search_result_with_legacy_alias(self):
        payload = {
            "source": "hf",
            "name": "org/model",
            "model_id": "org/model",
            "repo_id": "org/model",
            "pipeline": "image-segmentation",
            "downloads": 3,
            "likes": 1,
            "url": "https://huggingface.co/org/model",
            "weight_filename": "model.safetensors",
            "hf_has_inference": False,
        }
        sel = normalize_selection(payload)
        self.assertEqual(sel.source_kind, "huggingface")  # never the legacy "hf"
        self.assertEqual((sel.locator, sel.format, sel.task), ("org/model", "huggingface", "segmentation"))
        self.assertEqual(sel.source_metadata, {"weight_filename": "model.safetensors"})

    def test_huggingface_revision_and_cache_options_preserved(self):
        sel = normalize_selection(
            {
                "source": "huggingface",
                "repo_id": "org/model",
                "hf_revision": "v2",
                "hf_local_files_only": "true",
                "cache_dir": "/cache/hf",
            }
        )
        self.assertEqual(sel.revision, "v2")
        self.assertEqual(sel.source_metadata, {"local_files_only": "true", "cache_dir": "/cache/hf"})

    def test_huggingface_token_fields_never_reach_the_selection(self):
        payload = {"source": "hf", "repo_id": "org/m", "token": SECRET, "hf_token": SECRET,
                   "huggingface_token": SECRET, "model_spec": _Opaque()}
        sel = normalize_selection(payload)
        self.assertNotIn(SECRET, json.dumps(sel.to_dict()))
        _assert_clean(self, selection_payload(payload, sel))

    def test_url_onnx(self):
        sel = normalize_selection({"source": "url", "url": "https://example.org/models/tiny.onnx?x=1"})
        self.assertEqual((sel.source_kind, sel.format), ("url", "onnx"))

    def test_azure_foundry_carries_no_access_token(self):
        payload = {
            "source": "azure_foundry",
            "endpoint": "https://example.inference.ml.azure.com/score",
            "access_token": SECRET,
            "model_name": "segformer",
            "workspace": "ws",
            "resource_group": "rg",
            "deployment_name": "blue",
            "model_version": "3",
            "endpoint_name": "ep",
        }
        sel = normalize_selection(payload)
        self.assertEqual(sel.source_kind, "azure_foundry")
        self.assertEqual(
            sel.source_metadata,
            {"deployment_name": "blue", "model_name": "segformer", "model_version": "3",
             "endpoint_name": "ep", "workspace": "ws", "resource_group": "rg"},
        )
        emitted = selection_payload(payload, sel)
        self.assertNotIn("access_token", emitted)
        _assert_clean(self, emitted)

    def test_remote_registry_entries(self):
        hf = normalize_selection({"model_id": "m-1", "name": "SAM 3", "source": "facebook/sam3", "format": "HUGGINGFACE",
                                  "preferred_provider_id": "remote-0", "registry_entry_id": "e1",
                                  "metadata": {"api_key": SECRET}})
        self.assertEqual((hf.source_kind, hf.locator, hf.preferred_provider_id), ("huggingface", "facebook/sam3", "remote-0"))
        self.assertEqual(hf.source_metadata, {"registry_entry_id": "e1", "model_id": "m-1"})
        onnx = normalize_selection({"model_id": "m-2", "source": "/srv/models/tiny.onnx", "format": "onnx"})
        self.assertEqual((onnx.source_kind, onnx.locator, onnx.format), ("local", "/srv/models/tiny.onnx", "onnx"))

    def test_tasks_map_onto_the_contract_vocabulary(self):
        cases = {"object-detection": "object_detection", "embedding_generation": "embedding",
                 "image-feature-extraction": "embedding", "CLASSIFICATION": "classification",
                 "text-generation": "", "Unknown task": ""}
        for label, task in cases.items():
            self.assertEqual(normalize_selection({"source": "local", "path": "/m/a.onnx", "pipeline": label}).task, task, label)

    def test_a_card_shows_a_hidden_task_as_segmentation(self):
        # Object detection and embedding generation are not offered by the inference view, which
        # runs a saved entry that names one of them as segmentation. Every spelling counts: the
        # payload labels, the short alias, the combo's former texts and the Hugging Face tags.
        for label in ("object_detection", "OBJECT_DETECTION", "object-detection", "embedding",
                      "embedding_generation", "feature-extraction", "image-feature-extraction",
                      "detection", "Detection", "Object Detection", "Embedding Generation",
                      "zero-shot-object-detection"):
            self.assertEqual(shown_task_label(label), "segmentation", label)
        # Hub tags that name neither hidden task keep their spelling.
        for label in ("segmentation", "image-segmentation", "image-classification", "depth-estimation",
                      "keypoint-detection", "voice-activity-detection", "local", "Unknown task", ""):
            self.assertEqual(shown_task_label(label), label, label)

    def test_payload_without_a_model_is_rejected(self):
        for payload in ({}, {"source": "local"}, {"source": "hf"}, {"source": "azure_foundry"}, {"downloads": 3}):
            with self.assertRaises(ContractError, msg=str(payload)):
                normalize_selection(payload)
        with self.assertRaises(ContractError):
            normalize_selection(["not", "a", "mapping"])


class IdempotenceAndProviderTest(unittest.TestCase):
    def test_normalizing_an_emitted_payload_returns_the_same_selection(self):
        first = normalize_selection({"source": "hf", "repo_id": "org/m", "revision": "main"})
        payload = selection_payload({"source": "hf", "repo_id": "org/m"}, first)
        self.assertEqual(normalize_selection(payload), first)

    def test_every_valid_contract_fixture_is_a_fixed_point(self):
        for data in load_fixture("model_selection_v1")["valid"]:
            sel = ModelSelection.from_dict(data)
            self.assertEqual(normalize_selection({SELECTION_KEY: data}), sel)

    def test_preferred_provider_precedence(self):
        base = normalize_selection({"source": "local", "path": "/m/a.onnx", "preferred_provider_id": "local"})
        self.assertEqual(base.preferred_provider_id, "local")
        payload = selection_payload({}, base)
        self.assertEqual(normalize_selection({**payload, "preferred_provider_id": "remote-1"}).preferred_provider_id, "remote-1")
        self.assertEqual(normalize_selection(payload, preferred_provider_id="remote-2").preferred_provider_id, "remote-2")
        self.assertEqual(payload["preferred_provider_id"], "local")


class PayloadSerializationTest(unittest.TestCase):
    def test_allowlist_drops_objects_callables_provider_options_and_credentials(self):
        raw = {
            "source": "hf",
            "repo_id": "org/m",
            "name": "org/m",
            "model_spec": _Opaque(),
            "model_spec_dict": {"repo_id": "org/m", "token": SECRET},
            "model_class": print,
            "provider_options": [{"id": "local"}],
            "default_provider": "local",
            "preview_image": b"\x89PNG",
            "access_token": SECRET,
            "metadata": {"artifact_path": "/srv/a", "nested": {"password": SECRET, "ok": 1}, "bad": float("nan")},
            "return_embeddings": True,
            "unknown_key": "dropped",
        }
        clean = sanitize_payload(raw)
        self.assertEqual(
            clean,
            {"source": "hf", "repo_id": "org/m", "name": "org/m",
             "metadata": {"artifact_path": "/srv/a", "nested": {"ok": 1}}, "return_embeddings": True},
        )
        _assert_clean(self, selection_payload(raw, normalize_selection(raw)))


class ServedSelectionTest(unittest.TestCase):
    """unserved_reason: the paths the rebuilt pipeline runs (docs/rebuild/UI_SURFACE.md, Model Browser)."""

    def test_served_paths(self):
        for payload in ({"source": "local", "path": "/m/tiny.onnx"},
                        {"source": "local", "path": "/m/delineate.pt", "model_class": "ultralytics_yolo"},
                        {"source": "local", "path": "/m/resnet18.pt", "model_class": "torchvision:resnet18"},
                        {"source": "local", "path": "/m/unet.pt", "model_class": "torchgeo:unet"},
                        {"source": "hf", "repo_id": "org/m", "pipeline_tag": "image-segmentation"}):
            self.assertEqual(unserved_reason(normalize_selection(payload)), "", payload)

    def test_the_offered_catalog_decides(self):
        selection = normalize_selection({"source": "local", "path": "/m/a.pt", "model_class": "torchvision:resnet18"})
        self.assertEqual(unserved_reason(selection, catalog_classes=("torchvision:resnet18",)), "")
        self.assertIn("is not a model class", unserved_reason(selection, catalog_classes=("torchgeo:unet",)))
        unserved = normalize_selection({"source": "local", "path": "/m/a.pt", "model_class": "torchvision:raft_large"})
        self.assertIn("is not a model class", unserved_reason(unserved))  # listed by torchvision, not served
        self.assertIn("needs its model class", unserved_reason(normalize_selection({"source": "local", "path": "/m/a.pt"})))

    def test_constructor_arguments_reach_the_selection(self):
        payload = {"source": "local", "path": "/m/unet.pt", "model_class": "torchgeo:unet", "num_classes": "3",
                   "in_channels": 4}
        selection = normalize_selection(payload)
        self.assertEqual(selection.source_metadata, {"num_classes": "3", "in_channels": "4"})
        self.assertEqual(ModelSelection.from_dict(selection_payload(payload, selection)[SELECTION_KEY]), selection)

    def test_generic_pytorch_and_formatless_selections_are_refused_with_a_reason(self):
        for payload in ({"source": "local", "path": "/m/resnet.pth", "model_class": "resnet18"},
                        {"source": "local", "path": "/m/a.pt", "model_class": "other"},
                        {"source": "local", "path": "/m/a.pt"},
                        {"source": "local", "path": "/m/w.safetensors"},
                        {"source": "local", "path": "/m/yolo.onnx", "model_class": "ultralytics_yolo"},
                        {"source": "local", "path": "/m/tiny.onnx", "model_class": "resnet18"},
                        {"source": "azure_foundry", "endpoint": "https://e.inference.ml.azure.com/score"}):
            reason = unserved_reason(normalize_selection(payload))
            self.assertTrue(reason.endswith("."), (payload, reason))


class HfArtifactSpecTest(unittest.TestCase):
    """Bug 6 transition spec: pure data under the attribute names backends.py reads."""

    def test_spec_from_selection(self):
        sel = normalize_selection({"source": "hf", "repo_id": "org/m", "revision": "v1",
                                   "weight_filename": "model.safetensors", "local_files_only": True})
        spec = hf_artifact_spec(sel, cache_dir="/settings/cache")
        self.assertEqual(spec, HfArtifactSpec("org/m", "model.safetensors", "v1", "/settings/cache", True))
        self.assertFalse(hasattr(spec, "token"))
        self.assertEqual(hf_artifact_spec(normalize_selection({"source": "hf", "repo_id": "o/m"})).filename, "pytorch_model.bin")

    def test_explicit_cache_dir_wins_and_non_hf_is_rejected(self):
        sel = normalize_selection({"source": "hf", "repo_id": "o/m", "cache_dir": "/own"})
        self.assertEqual(hf_artifact_spec(sel, cache_dir="/settings").cache_dir, "/own")
        with self.assertRaises(ContractError):
            hf_artifact_spec(normalize_selection({"source": "local", "path": "/m/a.onnx"}))


if __name__ == "__main__":
    unittest.main()
