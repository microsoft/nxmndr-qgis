# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""ModelSourceSelector and its tabs, driven in an offscreen QApplication.

Needs QGIS's Python (``qgis.PyQt``) and the nxmndr-wire wheel on the host-deps path
(see ``_selector_support``); skipped elsewhere. No outbound network: Hugging Face search
runs against a loopback stub.
"""

import dataclasses
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import _selector_support as support

SKIP_REASON = support.qt_skip_reason()
if not SKIP_REASON:
    from qgis.PyQt.QtWidgets import QMessageBox

    from nxmndr_qgis import provider_registry
    from nxmndr_qgis.contracts import ModelSelection
    from nxmndr_qgis.model_registry import ModelRegistry
    from nxmndr_qgis.model_selection import (
        SELECTION_KEY,
        catalog_model_classes,
        class_label,
        is_secret_key,
        normalize_selection,
        prepare_model_info,
    )
    from nxmndr_qgis.widgets.model_class_selector import ModelClassSelector
    from nxmndr_qgis.widgets import local_widget as local_widget_module
    from nxmndr_qgis.widgets import search_result as search_result_module
    from nxmndr_qgis.widgets.model_source_selector import ModelSourceSelector
    from nxmndr_qgis.widgets.search_result import SearchResultWidget

TOKEN = "hf_TEST_VALUE_NOT_A_SECRET"
AZURE_TOKEN = "azure-TEST-VALUE-NOT-A-SECRET"


def _result_widgets(layout):
    widgets = []
    for index in range(layout.count()):
        widget = layout.itemAt(index).widget()
        if isinstance(widget, SearchResultWidget):
            widgets.append(widget)
    return widgets


@unittest.skipIf(SKIP_REASON, SKIP_REASON)
class SelectorTestCase(unittest.TestCase):
    def setUp(self):
        self.app = support.qt_app()
        self.dialogs = []
        self._saved_boxes = {}
        for name in ("warning", "information", "critical", "question"):
            self._saved_boxes[name] = getattr(QMessageBox, name)
            setattr(QMessageBox, name, staticmethod(lambda *a, _n=name, **k: self.dialogs.append((_n, a[1:3]))))
        self.settings = support.FakeSettings(hf_token=TOKEN)
        self.registry = ModelRegistry(self.settings, provider_registry=support.FakeProviderRegistry())
        self.tmp = tempfile.mkdtemp(prefix="nxmndr-selector-")

    def tearDown(self):
        for name, value in self._saved_boxes.items():
            setattr(QMessageBox, name, value)
        support.wait_until(lambda: True, 0.05)

    def make_selector(self, **kwargs):
        options = dict(settings=self.settings, model_registry=self.registry)
        options.update(kwargs)
        selector = ModelSourceSelector(None, **options)
        emitted = []
        selector.model_selected.connect(emitted.append)
        self.addCleanup(self._dispose, selector)
        return selector, emitted

    @staticmethod
    def _dispose(selector):
        selector.cleanup()
        selector.deleteLater()
        support.wait_until(lambda: True, 0.05)

    def assert_clean_payload(self, payload, *secrets):
        text = json.dumps(payload)  # plain JSON: no callables, spec objects or Qt objects
        for secret in (TOKEN, AZURE_TOKEN) + secrets:
            self.assertNotIn(secret, text)
        keys = [k.split(".")[-1] for k in support.json_keys(payload)]
        self.assertEqual([k for k in keys if is_secret_key(k)], [])
        return ModelSelection.from_dict(payload[SELECTION_KEY])

    def worker_env_with_ultralytics(self):
        """Point the settings at a worker environment that has the ultralytics package."""
        self.settings.worker_python = support.fake_worker_env(os.path.join(self.tmp, "worker-env"), "ultralytics")

    def model_file(self, name):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as fh:
            fh.write(b"not a real model")
        return path


class TabsTest(SelectorTestCase):
    def test_tabs_order_and_labels(self):
        selector, _ = self.make_selector()
        labels = [selector.tabs.tabText(i) for i in range(selector.tabs.count())]
        self.assertEqual(labels, ["Saved", "Hugging Face", "Local"])  # no Azure AI Foundry tab

    def test_class_selector_offers_the_served_classes(self):
        class_selector = ModelClassSelector()
        combo = class_selector.combo
        texts = [combo.itemText(i) for i in range(combo.count())]
        catalog = catalog_model_classes()
        self.assertEqual(texts, ["Select model class..."] + [class_label(n) for n in catalog])
        self.assertEqual(class_selector.offered_classes(), catalog)
        self.assertIn("torchvision / resnet18", texts)
        self.assertNotIn("torchvision", sys.modules)  # the list is data: no ML import in QGIS
        with_yolo = ModelClassSelector(classes=("ultralytics_yolo",) + catalog)
        self.assertEqual(with_yolo.combo.itemText(1), "Ultralytics YOLO")


class EverySourceEmitsOnceTest(SelectorTestCase):
    def test_local_file(self):
        self.worker_env_with_ultralytics()
        selector, emitted = self.make_selector()
        path = self.model_file("delineate.pt")
        selector.local_widget.file_path.setText(path)
        selector.local_widget.model_class_selector.set_selected_class("ultralytics_yolo")
        selector.local_widget._on_select()
        self.assertEqual(len(emitted), 1)
        selection = self.assert_clean_payload(emitted[0])
        self.assertEqual((selection.source_kind, selection.locator, selection.format, selection.model_class),
                         ("local", path, "pytorch", "ultralytics_yolo"))
        self.assertEqual(emitted[0]["path"], path)
        self.assertEqual([e["key"] for e in self.registry.list_models("local")], [path])

    def test_hugging_face_search_and_select(self):
        selector, emitted = self.make_selector()
        hf = selector.hf_widget
        raw = []
        hf.model_selected.connect(raw.append)
        with support.LoopbackHub(support.hub_models(3)) as hub:
            hf.search_input.setText("seg")
            hf.perform_search()
            self.assertTrue(support.wait_until(lambda: len(_result_widgets(hf.result_list.content_layout)) == 3))
        self.assertEqual(hub.requests[0]["authorization"], f"Bearer {TOKEN}")
        self.assertTrue(support.wait_until(lambda: hf.search_manager._current_thread is None))
        _result_widgets(hf.result_list.content_layout)[1]._on_select()
        self.assertEqual(len(emitted), 1)
        selection = self.assert_clean_payload(emitted[0])
        self.assertEqual((selection.source_kind, selection.locator, selection.task),
                         ("huggingface", "org/model-1", "segmentation"))
        self.assertEqual(selection.source_metadata, {"weight_filename": "weights.pt"})
        self.assertNotIn("model_spec", emitted[0])
        self.assertEqual(len(raw), 1)
        json.dumps(raw[0])  # the tab's own payload is plain data too (no spec object)
        self.assertEqual([e["key"] for e in self.registry.list_models("huggingface")], ["org/model-1"])

    def test_next_and_previous_page_the_results(self):
        # Hugging Face tab: 15 results per page, one more requested to see a next page.
        selector, _ = self.make_selector()
        hf = selector.hf_widget

        def first_card():
            cards = _result_widgets(hf.result_list.content_layout)
            return cards[0].model_info["repo_id"] if cards else None

        def settled(repo_id):  # the page is shown and its search thread is gone
            return first_card() == repo_id and hf.search_manager._current_thread is None

        with support.LoopbackHub(support.hub_models(40)) as hub:
            hf.search_input.setText("seg")
            hf.search_button.click()
            self.assertTrue(support.wait_until(lambda: settled("org/model-0")))
            self.assertTrue(hf.next_button.isEnabled())
            self.assertFalse(hf.prev_button.isEnabled())
            hf.next_button.click()
            self.assertTrue(support.wait_until(lambda: settled("org/model-15")))
            self.assertTrue(hf.prev_button.isEnabled())
            self.assertEqual(len(_result_widgets(hf.result_list.content_layout)), 15)
            hf.prev_button.click()
            self.assertTrue(support.wait_until(lambda: settled("org/model-0")))
        self.assertEqual([r["query"]["limit"] for r in hub.requests], [["16"], ["31"], ["16"]])

    def test_open_in_browser_opens_the_model_page(self):
        selector, _ = self.make_selector()
        hf = selector.hf_widget
        with support.LoopbackHub(support.hub_models(2)):
            hf.search_input.setText("seg")
            hf.perform_search()
            self.assertTrue(support.wait_until(lambda: len(_result_widgets(hf.result_list.content_layout)) == 2))
            self.assertTrue(support.wait_until(lambda: hf.search_manager._current_thread is None))
        card = _result_widgets(hf.result_list.content_layout)[1]
        with mock.patch.object(search_result_module.QDesktopServices, "openUrl") as open_url:
            card.open_button.click()
        (url,), _ = open_url.call_args
        self.assertEqual(url.toString(), "https://huggingface.co/org/model-1")

    def test_payload_without_a_model_emits_nothing(self):
        selector, emitted = self.make_selector()
        selector._on_source_selected({"downloads": 1})
        selector._on_source_selected("not a dict")
        self.assertEqual(emitted, [])


class LocalTabTest(SelectorTestCase):
    """Model Browser: the Local tab offers and accepts only served paths."""

    def test_a_pytorch_checkpoint_needs_a_model_class(self):
        self.worker_env_with_ultralytics()
        selector, emitted = self.make_selector()
        local = selector.local_widget
        local.file_path.setText(self.model_file("resnet.pt"))
        local._on_select()  # no model class: the server cannot build the checkpoint
        self.assertEqual(emitted, [])
        self.assertEqual([(kind, title) for kind, (title, _text) in self.dialogs], [("warning", "Model cannot run")])
        self.assertIn("needs its model class", self.dialogs[0][1][1])
        for model_class in ("ultralytics_yolo", "torchvision:resnet18"):
            local.model_class_selector.set_selected_class(model_class)
            local._on_select()
            self.assertEqual(self.assert_clean_payload(emitted[-1]).model_class, model_class)
        self.assertEqual(len(emitted), 2)

    def test_unknown_class_text_is_refused_with_the_reason(self):
        selector, emitted = self.make_selector()
        local = selector.local_widget
        local.file_path.setText(self.model_file("resnet.pt"))
        local.model_class_selector.combo.setEditText("resnet9000")
        local._on_select()
        self.assertEqual(emitted, [])
        self.assertIn("No offered model class is named 'resnet9000'", self.dialogs[-1][1][1])

    def test_constructor_arguments_reach_the_payload(self):
        selector, emitted = self.make_selector()
        local = selector.local_widget
        classes = local.model_class_selector
        local.file_path.setText(self.model_file("unet.pt"))
        classes.set_selected_class("torchgeo:unet")
        self.assertEqual((classes.num_classes_edit.isHidden(), classes.in_channels_edit.isHidden()), (False, False))
        classes.num_classes_edit.setText("3")
        classes.in_channels_edit.setText("4")
        local._on_select()
        selection = self.assert_clean_payload(emitted[-1])
        self.assertEqual((selection.model_class, selection.source_metadata),
                         ("torchgeo:unet", {"num_classes": "3", "in_channels": "4"}))
        classes.set_selected_class("torchvision:resnet18")  # RGB only: no band field; values cleared
        self.assertEqual((classes.num_classes_edit.isHidden(), classes.in_channels_edit.isHidden()), (False, True))
        self.assertEqual(classes.num_classes_edit.text(), "")
        local._on_select()  # empty fields: the server infers the values from the weights file
        self.assertEqual(self.assert_clean_payload(emitted[-1]).source_metadata, {})

    def test_an_onnx_file_takes_no_model_class(self):
        self.worker_env_with_ultralytics()
        selector, emitted = self.make_selector()
        local = selector.local_widget
        local.file_path.setText(self.model_file("yolo.onnx"))
        local.model_class_selector.set_selected_class("ultralytics_yolo")
        local._on_select()
        self.assertEqual((emitted, len(self.dialogs)), ([], 1))
        local.model_class_selector.combo.setCurrentIndex(0)
        local._on_select()
        self.assertEqual(len(emitted), 1)
        selection = self.assert_clean_payload(emitted[0])
        self.assertEqual((selection.format, selection.model_class), ("onnx", ""))

    def test_the_file_dialog_offers_onnx_pt_and_pth_only(self):
        selector, emitted = self.make_selector()
        with mock.patch.object(local_widget_module.QFileDialog, "getOpenFileName", return_value=("", "")) as dialog:
            selector.local_widget.browse_button.click()
        self.assertEqual(dialog.call_args.args[3], "Model files (*.onnx *.pt *.pth)")
        self.assertFalse(selector.local_widget.select_button.isEnabled())  # nothing chosen yet
        # a .pth state dict picked in the dialog is a PyTorch checkpoint of the selected class
        path = self.model_file("resnet18.pth")
        with mock.patch.object(local_widget_module.QFileDialog, "getOpenFileName", return_value=(path, "")):
            selector.local_widget.browse_button.click()
        self.assertTrue(selector.local_widget.select_button.isEnabled())
        selector.local_widget.model_class_selector.set_selected_class("torchvision:resnet18")
        selector.local_widget.select_button.click()
        selection = self.assert_clean_payload(emitted[-1])
        self.assertEqual((selection.locator, selection.format, selection.model_class),
                         (path, "pytorch", "torchvision:resnet18"))

    def test_yolo_is_offered_only_when_the_worker_environment_has_ultralytics(self):
        selector, emitted = self.make_selector()  # no Worker Python is set
        local = selector.local_widget
        classes = local.model_class_selector
        self.assertEqual(classes.offered_classes(), catalog_model_classes())
        local.file_path.setText(self.model_file("delineate.pt"))
        classes.combo.setEditText("Ultralytics YOLO")  # typed: there is no such item
        local._on_select()
        self.assertEqual(emitted, [])
        self.assertIn("No offered model class is named 'Ultralytics YOLO'", self.dialogs[-1][1][1])
        classes.combo.setCurrentIndex(0)
        # an environment without the package, then one that has it; the tab reads it when it is shown
        self.settings.worker_python = support.fake_worker_env(os.path.join(self.tmp, "bare-env"))
        selector.tabs.setCurrentIndex(0)
        selector.tabs.setCurrentIndex(2)
        self.assertEqual(classes.offered_classes(), catalog_model_classes())
        self.worker_env_with_ultralytics()
        selector.tabs.setCurrentIndex(0)
        selector.tabs.setCurrentIndex(2)
        self.assertEqual(classes.offered_classes(), ("ultralytics_yolo",) + catalog_model_classes())
        classes.set_selected_class("ultralytics_yolo")
        local._on_select()
        self.assertEqual(self.assert_clean_payload(emitted[-1]).model_class, "ultralytics_yolo")

    def test_a_worker_python_changed_in_settings_updates_the_shown_local_tab(self):
        selector, _ = self.make_selector()
        selector.tabs.setCurrentIndex(2)  # the Local tab stays the current tab
        classes = selector.local_widget.model_class_selector
        self.assertEqual(classes.offered_classes(), catalog_model_classes())
        self.worker_env_with_ultralytics()
        selector.refresh_from_settings()  # what the plugin calls when the Settings dialog closes
        self.assertEqual(classes.offered_classes(), ("ultralytics_yolo",) + catalog_model_classes())
        self.settings.worker_python = ""
        selector.refresh_from_settings()
        self.assertEqual(classes.offered_classes(), catalog_model_classes())

    def test_the_class_list_follows_the_ready_worker(self):
        self.worker_env_with_ultralytics()
        capabilities = {"value": None}
        selector, _ = self.make_selector(worker_capabilities=lambda: capabilities["value"])
        classes = selector.local_widget.model_class_selector
        self.assertEqual(classes.offered_classes(), ("ultralytics_yolo",) + catalog_model_classes())  # no worker ready
        # a bare worker: its own list decides, though the environment's directories have ultralytics
        capabilities["value"] = {"instance_model_classes": "", "pytorch_model_classes": ""}
        selector.tabs.setCurrentIndex(2)
        self.assertEqual(classes.offered_classes(), ())
        selector.tabs.setCurrentIndex(0)
        capabilities["value"] = {"instance_model_classes": "ultralytics_yolo",
                                 "pytorch_model_classes": "torchvision:resnet18,torchvision:vgg11"}
        selector.tabs.setCurrentIndex(2)
        self.assertEqual(classes.offered_classes(), ("ultralytics_yolo", "torchvision:resnet18", "torchvision:vgg11"))


class SavedTabTest(SelectorTestCase):
    def _saved_widgets(self, selector):
        return _result_widgets(selector.previous_widget.result_list.content_layout)

    def test_restoration_with_preferred_provider_and_no_duplicates(self):
        path = self.model_file("tiny.onnx")
        other = ModelRegistry(self.settings, provider_registry=support.FakeProviderRegistry())
        base = {"source": "local", "path": path, "task_type": "segmentation"}
        other.record_selection("local", "Local (this machine)",
                               normalize_selection(base, preferred_provider_id="remote-0"), display=base)
        selector, emitted = self.make_selector()
        widgets = self._saved_widgets(selector)
        self.assertEqual(len(widgets), 1)
        widgets[0]._on_select()
        self.assertEqual(len(emitted), 1)
        selection = self.assert_clean_payload(emitted[0])
        self.assertEqual((selection.locator, selection.preferred_provider_id), (path, "remote-0"))
        self.assertEqual(emitted[0]["preferred_provider_id"], "remote-0")
        self.assertEqual(emitted[0]["task_type"], "segmentation")
        self.assertEqual(len(self.registry.list_models("local")), 1)  # not saved again (remote preference)

        remote = provider_registry.ProviderRegistry([
            provider_registry.ProviderRecord(id="local", label="Local", is_remote=False),
            provider_registry.ProviderRecord(id="remote-0", label="GPU", is_remote=True, endpoint="127.0.0.1:1"),
        ])
        provider_registry.set_provider_registry(remote)
        self.addCleanup(provider_registry.set_provider_registry, None)
        prepared = prepare_model_info(emitted[0], settings=self.settings)
        self.assertEqual(prepared["default_provider"], "remote-0")

    def test_remove_button_deletes_the_entry(self):
        selector, emitted = self.make_selector()
        for name in ("a.onnx", "b.onnx"):
            selector.local_widget.file_path.setText(self.model_file(name))
            selector.local_widget._on_select()
        cards = self._saved_widgets(selector)
        self.assertEqual(len(cards), 2)
        doomed = cards[1].model_info["path"]
        cards[1].remove_button.click()
        self.assertEqual([e["key"] for e in self.registry.list_models("local")], [self.model_file("b.onnx")])
        self.assertNotIn(doomed, [c.model_info["path"] for c in self._saved_widgets(selector)])
        self.assertEqual(len(emitted), 2)  # removing selects nothing

    def test_unserved_entries_are_not_listed(self):
        # An entry saved by an earlier plugin version with a bare torchvision name.
        other = ModelRegistry(self.settings, provider_registry=support.FakeProviderRegistry())
        served = {"source": "local", "path": self.model_file("tiny.onnx")}
        catalog = {"source": "local", "path": self.model_file("resnet18.pt"), "model_class": "torchvision:resnet18"}
        legacy = {"source": "local", "path": self.model_file("resnet.pth"), "model_class": "resnet18"}
        for payload in (legacy, catalog, served):
            other.record_selection("local", "Local (this machine)", normalize_selection(payload), display=payload)
        selector, _ = self.make_selector()
        self.assertEqual([w.model_info.get("path") for w in self._saved_widgets(selector)],
                         [served["path"], catalog["path"]])
        self.assertEqual(len(self.registry.list_models("local")), 3)  # kept in the registry, not listed

    def test_an_entry_saved_with_a_hidden_task_is_labelled_segmentation(self):
        # Entries an earlier version saved after an Object Detection or Embedding Generation run;
        # the inference view now runs them as segmentation, so the card says so, in any spelling.
        other = ModelRegistry(self.settings, provider_registry=support.FakeProviderRegistry())
        tasks = ("object_detection", "embedding", "segmentation", "detection", "Object Detection",
                 "Embedding Generation")
        for number, task in enumerate(tasks):
            payload = {"source": "local", "path": self.model_file(f"m{number}.onnx"), "task_type": task,
                       "pipeline": task}
            other.record_selection("local", "Local (this machine)", normalize_selection(payload), display=payload)
        selector, _ = self.make_selector()
        self.assertEqual([w.pipeline_label.text() for w in self._saved_widgets(selector)],
                         ["Pipeline: segmentation - Local (this machine)"] * len(tasks))

    def test_a_hub_result_keeps_its_tag_and_its_saved_card_says_segmentation(self):
        # The search result describes the model on the Hub; the Saved card describes what the
        # inference view runs, which is segmentation for a tag that names a hidden task.
        tags = ("object-detection", "zero-shot-object-detection", "feature-extraction", "image-feature-extraction")
        models = support.hub_models(len(tags))
        for model, tag in zip(models, tags):
            model["pipeline_tag"] = tag
        selector, emitted = self.make_selector()
        hf = selector.hf_widget
        with support.LoopbackHub(models):
            hf.search_input.setText("det")
            hf.perform_search()
            self.assertTrue(support.wait_until(lambda: len(_result_widgets(hf.result_list.content_layout)) == len(tags)))
        self.assertTrue(support.wait_until(lambda: hf.search_manager._current_thread is None))
        results = _result_widgets(hf.result_list.content_layout)
        self.assertEqual([w.pipeline_label.text() for w in results], [f"Pipeline: {tag}" for tag in tags])
        for result in results:
            result._on_select()
        self.assertEqual(len(emitted), len(tags))
        providers = selector.previous_widget.provider_combo
        providers.setCurrentIndex(providers.findData("huggingface"))
        self.assertEqual([w.pipeline_label.text() for w in self._saved_widgets(selector)],
                         ["Pipeline: segmentation - Hugging Face"] * len(tags))

    def test_selecting_a_saved_entry_again_moves_it_to_the_front(self):
        selector, emitted = self.make_selector()
        first, second = self.model_file("a.onnx"), self.model_file("b.onnx")
        for path in (first, second):
            selector.local_widget.file_path.setText(path)
            selector.local_widget._on_select()
        self.assertEqual([e["key"] for e in self.registry.list_models("local")], [second, first])
        saved = self._saved_widgets(selector)
        self.assertEqual(len(saved), 2)
        saved[1]._on_select()  # the older entry
        self.assertEqual(len(emitted), 3)
        self.assertEqual([e["key"] for e in self.registry.list_models("local")], [first, second])
        self.assertEqual(len(self._saved_widgets(selector)), 2)


class PreparedSpecHandoffTest(SelectorTestCase):
    """The constructed Hugging Face spec reaches ``model_spec``."""

    def setUp(self):
        super().setUp()
        provider_registry.set_provider_registry(provider_registry.ProviderRegistry([
            provider_registry.ProviderRecord(id="local", label="Local", is_remote=False),
            provider_registry.ProviderRecord(id="remote-0", label="GPU", is_remote=True, endpoint="127.0.0.1:1"),
        ]))
        self.addCleanup(provider_registry.set_provider_registry, None)

    def test_hugging_face_selection_gets_a_pure_data_spec(self):
        self.settings.cache_dir = "/settings/cache"
        payload = {"source": "hf", "repo_id": "org/m", "revision": "v1", "weight_filename": "model.safetensors"}
        selection = normalize_selection(payload)
        info = prepare_model_info({**payload, SELECTION_KEY: selection.to_dict()}, settings=self.settings)
        spec = info["model_spec"]
        # A dataclass with a repo_id: the spec prepare_model_info builds for a Hugging Face selection.
        self.assertTrue(dataclasses.is_dataclass(spec) and getattr(spec, "repo_id", None))
        self.assertEqual((spec.repo_id, spec.filename, spec.revision, spec.cache_dir),
                         ("org/m", "model.safetensors", "v1", "/settings/cache"))
        self.assertFalse(hasattr(spec, "token"))
        self.assertNotIn("model_spec_dict", info)
        self.assertIn("remote-0", [p["id"] for p in info["provider_options"]])
        self.assertEqual(ModelSelection.from_dict(info[SELECTION_KEY]), selection)

    def test_existing_local_file_is_pointed_at_the_local_provider(self):
        path = self.model_file("tiny.onnx")
        info = prepare_model_info({"model_id": "m", "source": "facebook/sam3", "format": "huggingface", "path": path})
        self.assertEqual((info["source"], info["original_source"]), ("local", "facebook/sam3"))
        selection = ModelSelection.from_dict(info[SELECTION_KEY])
        self.assertEqual((selection.source_kind, selection.locator, selection.format), ("local", path, "onnx"))
        self.assertNotIn("model_spec", info)


class SettingsRefreshTest(SelectorTestCase):
    def test_refresh_updates_hugging_face_token_and_saved_models(self):
        selector, _ = self.make_selector()
        self.settings.hf_token = "hf_NEW_TEST_VALUE"
        other = ModelRegistry(self.settings, provider_registry=support.FakeProviderRegistry())
        base = {"source": "local", "path": self.model_file("new.onnx")}
        other.record_selection("local", "Local (this machine)", normalize_selection(base), display=base)
        selector.refresh_from_settings()
        self.assertEqual(selector.hf_widget.auth_token, "hf_NEW_TEST_VALUE")
        self.assertEqual(selector.hf_widget.search_manager._auth_token, "hf_NEW_TEST_VALUE")
        widgets = _result_widgets(selector.previous_widget.result_list.content_layout)
        self.assertEqual(len(widgets), 1)

    def test_owned_registry_follows_the_provider_registry(self):
        selector, _ = self.make_selector(model_registry=None)
        replacement = provider_registry.ProviderRegistry([])
        provider_registry.set_provider_registry(replacement)
        self.addCleanup(provider_registry.set_provider_registry, None)
        selector.refresh_from_settings()
        self.assertIs(selector.model_registry._provider_registry, replacement)


class TabHooksTest(SelectorTestCase):
    def test_hooks_fire_for_the_tabs_that_change(self):
        selector, _ = self.make_selector()
        calls = []
        selector.hf_widget.on_tab_activated = lambda: calls.append("hf+")
        selector.hf_widget.on_tab_deactivated = lambda: calls.append("hf-")
        selector.local_widget.on_tab_activated = lambda: calls.append("local+")
        selector.local_widget.on_tab_deactivated = lambda: calls.append("local-")
        selector.tabs.setCurrentIndex(1)
        selector.tabs.setCurrentIndex(1)
        selector.tabs.setCurrentIndex(2)
        selector.tabs.setCurrentIndex(0)
        self.assertEqual(calls, ["hf+", "hf-", "local+", "local-"])

class OpenCloseTest(SelectorTestCase):
    def test_repeated_open_close_and_idempotent_cleanup(self):
        for _ in range(3):
            selector, emitted = self.make_selector()
            selector.show()
            support.wait_until(lambda: True, 0.05)
            selector.close()
            selector.cleanup()
            selector.cleanup()
            selector.show()
            selector.local_widget.file_path.setText(self.model_file("again.onnx"))
            selector.local_widget._on_select()
            self.assertEqual(len(emitted), 1)
            selector.close()
            selector.close()

    def test_close_during_a_search_stops_the_thread(self):
        selector, _ = self.make_selector()
        hf = selector.hf_widget
        with support.LoopbackHub(support.hub_models(2), delay_s=0.5):
            selector.show()
            hf.search_input.setText("slow")
            hf.perform_search()
            self.assertTrue(support.wait_until(lambda: hf.search_manager._current_thread is not None, 2))
            selector.close()
            self.assertIsNone(hf.search_manager._current_thread)
            selector.cleanup()


if __name__ == "__main__":
    unittest.main()
