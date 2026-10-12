# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""provider_registry as the source of ProviderConfig v1, and secret-free registry data.

Needs QGIS's Python (``qgis.PyQt``, ``qgis.core``); skipped in the dev venv. QSettings
are redirected to a temporary directory; credentials use a fake auth database.
"""

import json
import shutil
import tempfile
import unittest

import _cloud_support as support
from _cloud_support import AZURE_TOKEN, HAVE_QGIS, OPENAI_KEY

SETTINGS_DIR = None


def setUpModule():
    global SETTINGS_DIR
    if HAVE_QGIS:
        SETTINGS_DIR = tempfile.mkdtemp(prefix="nxmndr-c5-registry-")
        support.isolate_qsettings(SETTINGS_DIR)


def tearDownModule():
    if SETTINGS_DIR:
        shutil.rmtree(SETTINGS_DIR, ignore_errors=True)


@unittest.skipUnless(HAVE_QGIS, "qgis not importable; run with QGIS's Python")
class ProviderRegistryTest(unittest.TestCase):
    def setUp(self):
        from qgis.core import QgsSettings

        QgsSettings().remove("plugins/nxmndr")
        from nxmndr_qgis import plugin_settings, provider_registry

        self.registry_mod = provider_registry
        self.settings = plugin_settings.PluginSettings(credential_vault=support.fake_auth_vault())

    def test_local_and_remote_provider_configs(self):
        from nxmndr_qgis.contracts import ProviderConfig

        self.settings.set_remote_inference_providers([
            {"name": "GPU box", "url": "https://gpu.example.org:50051", "model_cache_dir": "/cache"}])
        registry = self.registry_mod.initialize_provider_registry(self.settings)
        local = registry.provider_config("local", timeout_s=120.0)
        remote = registry.provider_config("remote-0", timeout_s=30.0)
        self.assertEqual(local, ProviderConfig(provider_id="local", compute_kind="local", timeout_s=120.0))
        self.assertEqual((remote.compute_kind, remote.endpoint, remote.timeout_s),
                         ("remote", "https://gpu.example.org:50051", 30.0))
        self.assertEqual(ProviderConfig.from_dict(remote.to_dict()), remote)
        # decision 49: a stored server cache directory reaches no provider record
        self.assertEqual([p for p in registry.all() if "model_cache_dir" in p], [])
        with self.assertRaises(KeyError):
            registry.provider_config("remote-9", timeout_s=1.0)
        with self.assertRaises(TypeError):
            registry.provider_config("local")  # no default timeout (CONTRACTS decision 19)

    def test_the_implicit_local_provider_is_known(self):
        # A registry built without a local record still lists one; get() and provider_config() know it too.
        registry = self.registry_mod.ProviderRegistry([self.registry_mod.ProviderRecord(
            id="remote-a", label="A", is_remote=True, endpoint="127.0.0.1:65000")])
        self.assertEqual([p["id"] for p in registry.all()], ["local", "remote-a"])
        self.assertEqual(registry.get("local")["id"], "local")
        self.assertEqual(registry.provider_config("local", timeout_s=5.0).compute_kind, "local")

    def test_a_bare_host_port_provider_has_an_endpoint_without_a_scheme(self):
        # CONTRACTS decision 44: a bare host:port is plaintext; no https:// is added.
        self.settings.set_remote_inference_providers([{"name": "GPU box", "url": "gpu.example.org:50051"}])
        registry = self.registry_mod.initialize_provider_registry(self.settings)
        remote = registry.provider_config("remote-0", timeout_s=30.0)
        self.assertEqual((remote.compute_kind, remote.endpoint), ("remote", "gpu.example.org:50051"))
        self.assertEqual(registry.get("remote-0")["label"], "GPU box (gpu.example.org:50051)")

    def test_remote_endpoint_with_credentials_is_refused(self):
        with self.assertRaises(ValueError):  # by the settings (decision 44)
            self.settings.set_remote_inference_providers([{"name": "x", "url": "https://user:pw@gpu.example.org"}])
        # A value an earlier build stored is listed as stored and refused by ProviderConfig.
        from qgis.core import QgsSettings

        from nxmndr_qgis.plugin_settings import INFERENCE_KEY_REMOTE_PROVIDERS

        raw = QgsSettings()
        raw.setValue(f"plugins/nxmndr/{INFERENCE_KEY_REMOTE_PROVIDERS}",
                     json.dumps([{"name": "x", "url": "https://user:pw@gpu.example.org"}]))
        raw.sync()
        registry = self.registry_mod.initialize_provider_registry(self.settings)
        with self.assertRaises(ValueError):
            registry.provider_config("remote-0", timeout_s=5.0)

    def test_cloud_provider_config_and_registry_data_hold_no_secret(self):
        self.settings.set_quick_labels_cloud_provider("openai")
        self.settings.set_quick_labels_connection_mode("direct")
        key_ref, _, _ = self.settings.set_openai_api_key(OPENAI_KEY)
        self.settings.set_azure_auth({"access_token": AZURE_TOKEN, "refresh_token": "refresh-SENTINEL"})
        cfg = self.registry_mod.cloud_provider_config(self.settings, model="gpt-image-1")
        self.assertEqual((cfg.cloud_provider, cfg.credential_ref, cfg.model), ("openai", key_ref, "gpt-image-1"))
        registry = self.registry_mod.initialize_provider_registry(self.settings)
        dumped = json.dumps([registry.all(), cfg.to_dict(), self.settings.cloud_settings().__dict__,
                             self.settings.model_registry()])
        self.assertNotIn("SENTINEL", dumped)


if __name__ == "__main__":
    unittest.main()
