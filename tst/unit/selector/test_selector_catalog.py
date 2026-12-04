# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Model catalog data the host uses without ML imports (no Qt).

The Local tab's model classes and the Hugging Face HTTP search, against a loopback
server (no outbound network).
"""

import os
import unittest

import _selector_support as support
from nxmndr_qgis.model_selection import (
    CATALOG_FILE,
    LOCAL_MODEL_CLASS_MODULES,
    LOCAL_MODEL_CLASSES,
    ULTRALYTICS_YOLO,
    catalog_class_arguments,
    catalog_model_classes,
    class_label,
    is_catalog_name,
    offered_model_classes,
    parse_input_sizes,
    required_input_size,
)

search = support.import_search_module()


class LocalModelClassesTest(unittest.TestCase):
    """Model Browser: the Local tab offers the classes the backend serves."""

    def test_without_a_ready_worker_the_frozen_catalog_is_offered(self):
        self.assertEqual(LOCAL_MODEL_CLASSES, (ULTRALYTICS_YOLO,))
        catalog = catalog_model_classes()
        self.assertEqual(offered_model_classes(None), catalog)
        # src/model_catalog.json, frozen by worker/freeze_model_catalog.py from the locked worker
        self.assertTrue(os.path.isfile(CATALOG_FILE))
        self.assertEqual(len(catalog), 104)
        self.assertTrue(all(is_catalog_name(name) for name in catalog), catalog)
        self.assertEqual(list(catalog), sorted(catalog, key=lambda n: tuple(n.split(":", 1))))  # family, then name
        self.assertIn("torchvision:resnet18", catalog)
        self.assertIn("torchgeo:unet", catalog)

    def test_without_a_ready_worker_an_instance_class_needs_its_package(self):
        catalog = catalog_model_classes()
        self.assertEqual(LOCAL_MODEL_CLASS_MODULES, {ULTRALYTICS_YOLO: "ultralytics"})
        self.assertEqual(set(LOCAL_MODEL_CLASS_MODULES), set(LOCAL_MODEL_CLASSES))
        # nothing known about the worker environment: the catalog only
        self.assertEqual(offered_model_classes(), catalog)
        self.assertEqual(offered_model_classes(None), catalog)
        self.assertEqual(offered_model_classes(None, []), catalog)
        # the worker environment has ultralytics
        self.assertEqual(offered_model_classes(None, [ULTRALYTICS_YOLO]), (ULTRALYTICS_YOLO,) + catalog)
        self.assertEqual(offered_model_classes(None, ["resnet18"]), catalog)  # only a class of LOCAL_MODEL_CLASSES
        # a ready worker's own list decides, whatever the environment looks like
        bare = {"instance_model_classes": "", "pytorch_model_classes": ""}
        self.assertEqual(offered_model_classes(bare, [ULTRALYTICS_YOLO]), ())

    def test_a_ready_worker_offers_what_it_advertises(self):
        advertised = {"instance_model_classes": "ultralytics_yolo",
                      "pytorch_model_classes": "torchgeo:unet,torchvision:resnet18"}
        self.assertEqual(offered_model_classes(advertised), (ULTRALYTICS_YOLO, "torchgeo:unet", "torchvision:resnet18"))
        # the worker's Python has no ultralytics and no catalog family: the backend lists nothing
        self.assertEqual(offered_model_classes({"instance_model_classes": "", "pytorch_model_classes": ""}), ())
        self.assertEqual(offered_model_classes({}), ())
        # only the worker's catalog names; an instance class without an end-to-end test here and a
        # name outside the two catalog families are not offered
        self.assertEqual(offered_model_classes({"instance_model_classes": "resnet18, ultralytics_yolo",
                                                "pytorch_model_classes": "timm:vit, resnet18, torchvision:vgg11"}),
                         (ULTRALYTICS_YOLO, "torchvision:vgg11"))

    def test_labels_and_constructor_arguments(self):
        self.assertEqual(class_label("torchvision:resnet50"), "torchvision / resnet50")
        self.assertEqual(class_label("torchgeo:farseg"), "torchgeo / farseg")
        self.assertEqual(class_label(ULTRALYTICS_YOLO), "Ultralytics YOLO")
        self.assertEqual(catalog_class_arguments("torchvision:resnet18"), ("num_classes",))  # RGB only
        self.assertEqual(catalog_class_arguments("torchgeo:unet"), ("num_classes", "in_channels"))
        self.assertEqual(catalog_class_arguments("torchgeo:tilenet"), ("in_channels",))  # embeddings, no head
        self.assertEqual(catalog_class_arguments(ULTRALYTICS_YOLO), ())
        self.assertEqual(catalog_class_arguments(None), ())
        self.assertFalse(is_catalog_name("resnet18") or is_catalog_name("torchvision:") or is_catalog_name(None))


# The 14 fixed-size classes of the backend catalog with torchgeo 0.10.1 and torchvision 0.28.0:
# its Capabilities entry pytorch_model_input_sizes.
FIXED_SIZES = {
    "torchgeo:earthloc": 320, "torchgeo:scalemae_large_patch16": 224, "torchgeo:vit_base_patch14_dinov2": 518,
    "torchgeo:vit_base_patch16_224": 224, "torchgeo:vit_huge_patch14_224": 224, "torchgeo:vit_large_patch16_224": 224,
    "torchgeo:vit_small_patch14_dinov2": 518, "torchgeo:vit_small_patch16_224": 224, "torchvision:maxvit_t": 224,
    "torchvision:vit_b_16": 224, "torchvision:vit_b_32": 224, "torchvision:vit_h_14": 224,
    "torchvision:vit_l_16": 224, "torchvision:vit_l_32": 224,
}


class RequiredInputSizeTest(unittest.TestCase):
    """The chip size a catalog class requires: the ready worker's Capabilities, else the
    sizes frozen in src/model_catalog.json."""

    def test_without_a_ready_worker_the_frozen_sizes_apply(self):
        frozen = {name: required_input_size(name) for name in catalog_model_classes()}
        self.assertEqual({name: size for name, size in frozen.items() if size is not None}, FIXED_SIZES)
        for name in ("torchvision:resnet18", "torchgeo:unet", ULTRALYTICS_YOLO, "", None):
            self.assertIsNone(required_input_size(name), name)

    def test_the_ready_worker_entry_decides(self):
        advertised = {"pytorch_model_input_sizes": ",".join(f"{n}={s}" for n, s in FIXED_SIZES.items())}
        self.assertEqual(parse_input_sizes(advertised["pytorch_model_input_sizes"]), FIXED_SIZES)
        self.assertEqual(required_input_size("torchvision:vit_b_16", advertised), 224)
        self.assertIsNone(required_input_size("torchvision:resnet18", advertised))
        # the worker's entry wins over the frozen file, also when it lists no size
        self.assertEqual(required_input_size("torchvision:resnet18", {"pytorch_model_input_sizes": "torchvision:resnet18=96"}), 96)
        self.assertIsNone(required_input_size("torchvision:vit_b_16", {"pytorch_model_input_sizes": ""}))
        # a server from before the entry: the frozen sizes
        self.assertEqual(required_input_size("torchvision:vit_b_16", {"pytorch_model_classes": "torchvision:vit_b_16"}), 224)

    def test_malformed_items_are_left_out(self):
        self.assertEqual(parse_input_sizes(" torchvision:vit_b_16 = 224 ,resnet18=224,torchgeo:earthloc=x,"
                                           "torchvision:vit_b_32=0,torchvision:vit_l_16,torchvision:maxvit_t=224"),
                         {"torchvision:vit_b_16": 224, "torchvision:maxvit_t": 224})
        self.assertEqual(parse_input_sizes(None), {})


class HuggingFaceSearchTest(unittest.TestCase):
    def test_search_request_paging_and_token_header(self):
        with support.LoopbackHub(support.hub_models(4)) as hub:
            response = search.search_huggingface_models("seg", limit=3, offset=0, auth_token="hf_TEST_VALUE")
        self.assertIsNone(response.error)
        self.assertEqual(len(response.models), 3)
        self.assertTrue(response.has_more)  # one extra item was returned
        request = hub.requests[0]
        self.assertEqual(request["path"], "/api/models")
        self.assertEqual(request["query"]["search"], ["seg"])
        self.assertEqual(request["query"]["limit"], ["4"])
        self.assertEqual(request["query"]["full"], ["true"])
        self.assertEqual(request["authorization"], "Bearer hf_TEST_VALUE")

    def test_total_count_header_decides_has_more(self):
        with support.LoopbackHub(support.hub_models(2), total=2):
            response = search.search_huggingface_models("seg", limit=2)
        self.assertEqual((response.total, response.has_more), (2, False))

    def test_parse_and_weight_file_choice(self):
        parsed = search.parse_hf_search_results(support.hub_models(1) + [{"no": "id"}, "junk"])
        self.assertEqual([r.repo_id for r in parsed], ["org/model-0"])
        self.assertEqual(parsed[0].primary_weight_file(), "weights.pt")  # .pt ranks above .onnx
        self.assertEqual(search.select_primary_weight_file([{"rfilename": "a.bin"}, {"rfilename": "model.safetensors"}]),
                         "model.safetensors")
        empty = search.HFModelSearchResult(repo_id="org/empty")
        self.assertIsNone(empty.primary_weight_file())
        self.assertEqual(empty.primary_weight_file(require_weights=False), "pytorch_model.bin")

    def test_http_error_is_reported_not_raised(self):
        saved = search.HF_MODELS_API_URL
        search.HF_MODELS_API_URL = support.closed_loopback_url()
        try:
            response = search.search_huggingface_models("seg", timeout=5)
        finally:
            search.HF_MODELS_API_URL = saved
        self.assertTrue(response.error)
        self.assertEqual(response.models, [])


if __name__ == "__main__":
    unittest.main()
