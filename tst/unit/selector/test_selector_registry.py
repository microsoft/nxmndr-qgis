# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""ModelRegistry: allowlisted, credential-free persistence, deduplication and restoration (no Qt)."""

import json
import unittest

import _selector_support as support
from nxmndr_qgis.contracts import ModelSelection
from nxmndr_qgis.model_registry import ModelRegistry, ModelUsageRegistryMixin
from nxmndr_qgis.model_selection import SELECTION_KEY, is_secret_key, normalize_selection, selection_payload

SECRET = "hf_TEST_VALUE_NOT_A_SECRET"


def _registry(settings=None, **kwargs):
    settings = settings or support.FakeSettings()
    return settings, ModelRegistry(settings, provider_registry=support.FakeProviderRegistry(), **kwargs)


def _record(registry, payload, slot=("local", "Local (this machine)")):
    selection = normalize_selection(payload)
    return registry.record_selection(slot[0], slot[1], selection, display=payload)


def _assert_no_secret(test, settings):
    text = settings.stored_registry_json
    test.assertNotIn(SECRET, text)
    keys = [k.split(".")[-1] for k in support.json_keys(json.loads(text or "{}"))]
    test.assertEqual([k for k in keys if is_secret_key(k)], [])


class RecordAndRestoreTest(unittest.TestCase):
    def test_restored_entry_carries_the_selection_and_display_fields(self):
        settings, registry = _registry()
        payload = {"source": "hf", "repo_id": "org/m", "name": "org/m", "pipeline": "image-segmentation",
                   "downloads": 7, "weight_filename": "model.safetensors"}
        self.assertTrue(_record(registry, payload, ("huggingface", "Hugging Face")))

        restored = ModelRegistry(settings, provider_registry=support.FakeProviderRegistry())
        entries = restored.list_models("huggingface")
        self.assertEqual(len(entries), 1)
        model = entries[0]["model"]
        self.assertEqual(ModelSelection.from_dict(model[SELECTION_KEY]), normalize_selection(payload))
        self.assertEqual((model["name"], model["pipeline"], model["downloads"]), ("org/m", "image-segmentation", 7))
        self.assertEqual(entries[0]["provider_label"], "Hugging Face")
        providers = {p["id"]: p for p in restored.providers()}
        self.assertEqual(len(providers["huggingface"]["entries"]), 1)
        self.assertEqual(providers["local"]["entries"], [])

    def test_same_locator_is_deduplicated_and_moved_to_the_front(self):
        settings, registry = _registry()
        _record(registry, {"source": "local", "path": "/m/a.onnx"})
        _record(registry, {"source": "local", "path": "/m/b.onnx"})
        _record(registry, {"source": "local", "path": "/m/a.onnx", "model_class": ""})
        keys = [entry["key"] for entry in registry.list_models("local")]
        self.assertEqual(keys, ["/m/a.onnx", "/m/b.onnx"])

    def test_entries_per_provider_are_bounded(self):
        settings, registry = _registry(max_entries_per_provider=2)
        for name in ("a", "b", "c"):
            _record(registry, {"source": "local", "path": f"/m/{name}.onnx"})
        self.assertEqual([e["key"] for e in registry.list_models("local")], ["/m/c.onnx", "/m/b.onnx"])

    def test_remove_model(self):
        settings, registry = _registry()
        _record(registry, {"source": "local", "path": "/m/a.onnx"})
        self.assertTrue(registry.remove_model("local", "/m/a.onnx"))
        self.assertFalse(registry.remove_model("local", "/m/a.onnx"))
        self.assertEqual(registry.list_models("local"), [])

    def test_remote_providers_are_not_written_locally(self):
        settings, registry = _registry()
        selection = normalize_selection({"source": "hf", "repo_id": "org/m"})
        self.assertFalse(registry.record_selection("remote-0", "GPU box", selection))
        self.assertEqual(settings.registry_writes, 0)

    def test_only_model_selection_objects_are_accepted(self):
        settings, registry = _registry()
        with self.assertRaises(TypeError):
            registry.record_selection("local", "Local", {"source": "local", "path": "/m/a.onnx"})


class CredentialFreeSerializationTest(unittest.TestCase):
    def test_new_entries_hold_no_credentials_callables_or_objects(self):
        settings, registry = _registry()
        payload = {
            "source": "hf",
            "repo_id": "org/m",
            "token": SECRET,
            "hf_token": SECRET,
            "huggingface_token": SECRET,
            "access_token": SECRET,
            "api_key": SECRET,
            "model_spec": object(),
            "model_class": len,
            "metadata": {"credentials": {"client_secret": SECRET}, "artifact_path": "/srv/a"},
        }
        _record(registry, payload, ("huggingface", "Hugging Face"))
        _assert_no_secret(self, settings)
        model = registry.list_models("huggingface")[0]["model"]
        self.assertEqual(model["metadata"], {"artifact_path": "/srv/a"})
        self.assertNotIn("model_spec", model)

    def test_legacy_entries_are_cleaned_on_read_and_purged_on_the_next_write(self):
        legacy = {
            "providers": {
                "huggingface": {
                    "label": "Hugging Face",
                    "entries": [
                        {
                            "key": "org/old",
                            "last_used": 1.0,
                            "model": {
                                "source": "hf",
                                "repo_id": "org/old",
                                "name": "org/old",
                                "token": SECRET,
                                "model_spec": f"HuggingFaceModelSpec(repo_id='org/old', token='{SECRET}')",
                                "model_spec_dict": {"repo_id": "org/old", "hf_token": SECRET},
                                "preferred_provider_id": "huggingface",
                            },
                        }
                    ],
                }
            }
        }
        settings = support.FakeSettings(registry_json=json.dumps(legacy))
        _, registry = _registry(settings)
        model = registry.list_models("huggingface")[0]["model"]
        self.assertEqual(model, {"source": "hf", "repo_id": "org/old", "name": "org/old",
                                 "preferred_provider_id": "huggingface"})
        self.assertEqual(normalize_selection(model).locator, "org/old")  # still restorable

        _record(registry, {"source": "local", "path": "/m/a.onnx"})
        _assert_no_secret(self, settings)
        self.assertEqual(len(registry.list_models("huggingface")), 1)

    def test_legacy_flat_mapping_is_still_read(self):
        flat = {"local": {"label": "Local", "entries": [{"key": "/m/x.onnx", "last_used": 2.0,
                                                          "model": {"source": "local", "path": "/m/x.onnx"}}]}}
        _, registry = _registry(support.FakeSettings(registry_json=json.dumps(flat)))
        self.assertEqual([e["key"] for e in registry.list_models("local")], ["/m/x.onnx"])


class _Signal:
    def __init__(self):
        self.count = 0

    def emit(self):
        self.count += 1


class _View(ModelUsageRegistryMixin):
    def __init__(self, registry, model_info, inference_settings):
        self.model_registry = registry
        self.model_info = model_info
        self.inference_settings = inference_settings
        self.registry_updated = _Signal()


class UsageRecorderTest(unittest.TestCase):
    """The inference view's recorder goes through the same allowlisted path."""

    def _prepared_info(self):
        base = {"source": "local", "path": "/m/delineate.pt", "model_class": "ultralytics_yolo"}
        selection = normalize_selection(base)
        info = selection_payload(base, selection)
        # Keys prepare_model_info and the view add at run time.
        info.update(provider_options=[{"id": "local"}], default_provider="local", local_cache_dir="/cache",
                    model_spec=object(), return_embeddings=False, provider_cache_dir="/cache/p", token=SECRET)
        return info

    def test_usage_is_recorded_with_provider_and_task(self):
        settings, registry = _registry()
        view = _View(registry, self._prepared_info(), {"task_type": "segmentation", "pipeline": "segmentation",
                                                       "huggingface_token": SECRET})
        view._register_model_usage("local", "Local (this machine)")
        self.assertEqual(view.registry_updated.count, 1)
        model = registry.list_models("local")[0]["model"]
        selection = ModelSelection.from_dict(model[SELECTION_KEY])
        self.assertEqual((selection.preferred_provider_id, selection.model_class), ("local", "ultralytics_yolo"))
        self.assertEqual((model["task_type"], model["pipeline"], model["model_id"]),
                         ("segmentation", "segmentation", "/m/delineate.pt"))
        self.assertIs(model["return_embeddings"], False)
        # provider_cache_dir: the removed server cache directory's job setting (decision 49)
        for dropped in ("provider_options", "default_provider", "local_cache_dir", "model_spec", "token",
                        "provider_cache_dir"):
            self.assertNotIn(dropped, model)
        _assert_no_secret(self, settings)

    def test_tiling_is_stored_and_restored_with_the_entry(self):
        # Audit row "Chip size, stride and band mapping stored with the saved entry" (decision 49): the
        # keys _apply_tiling_config writes into model_info before the run records usage.
        settings, registry = _registry()
        info = self._prepared_info()
        tiling = {"band_mapping": {"red": 3, "green": 2, "blue": 1}, "chip_size": [384, 384], "stride": [256, 256]}
        info.update(tiling=tiling, band_mapping=tiling["band_mapping"], chip_size=tiling["chip_size"],
                    stride=tiling["stride"])
        view = _View(registry, info, {"task_type": "segmentation"})
        view._register_model_usage("local", "Local (this machine)")

        restored = ModelRegistry(settings, provider_registry=support.FakeProviderRegistry())
        model = restored.list_models("local")[0]["model"]
        self.assertEqual(model["tiling"], tiling)
        self.assertEqual((model["band_mapping"], model["chip_size"], model["stride"]),
                         ({"red": 3, "green": 2, "blue": 1}, [384, 384], [256, 256]))
        self.assertEqual(normalize_selection(model).locator, "/m/delineate.pt")  # still restorable
        _assert_no_secret(self, settings)

    def test_remote_provider_usage_is_not_recorded(self):
        settings, registry = _registry()
        view = _View(registry, self._prepared_info(), {})
        view._register_model_usage("remote-0", "GPU box")
        self.assertEqual(view.registry_updated.count, 0)
        self.assertEqual(settings.registry_writes, 0)

    def test_unusable_model_info_is_ignored(self):
        settings, registry = _registry()
        view = _View(registry, {"downloads": 1}, {})
        view._register_model_usage("local", "Local")
        self.assertEqual(view.registry_updated.count, 0)


if __name__ == "__main__":
    unittest.main()
