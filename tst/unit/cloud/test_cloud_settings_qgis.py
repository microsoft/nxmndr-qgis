# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""PluginSettings with real QgsSettings: save/reload/reset, migration, secrets by reference.

Needs QGIS's Python (``qgis.core``); skipped in the dev venv. Every QSettings of the
process is redirected to a temporary directory in setUpModule, and the credential
store is the in-memory one, so neither the user's QGIS settings nor the QGIS
authentication database are touched.

    cd tst/unit/cloud && arch -arm64 /Applications/QGIS.app/Contents/MacOS/python -B \\
        -m unittest test_cloud_settings_qgis
"""

import os
import shutil
import tempfile
import unittest

import _cloud_support as support
from _cloud_support import AZURE_TOKEN, HAVE_QGIS, OPENAI_KEY

SETTINGS_DIR = None

if HAVE_QGIS:
    from nxmndr_qgis.cloud import (
        CLOUD_AZURE,
        CLOUD_OPENAI,
        CloudSettings,
        CredentialVault,
        MemoryStore,
        QgisAuthStore,
        resolve_provider_secrets,
    )
    from nxmndr_qgis.runtime import RuntimeSettings


def setUpModule():
    global SETTINGS_DIR
    if HAVE_QGIS:
        SETTINGS_DIR = tempfile.mkdtemp(prefix="nxmndr-cloud-settings-")
        support.isolate_qsettings(SETTINGS_DIR)


def tearDownModule():
    if SETTINGS_DIR:
        shutil.rmtree(SETTINGS_DIR, ignore_errors=True)


@unittest.skipUnless(HAVE_QGIS, "qgis.core not importable; run with QGIS's Python")
class PluginSettingsTest(unittest.TestCase):
    def setUp(self):
        from qgis.core import QgsSettings

        self.raw = QgsSettings()
        self.raw.remove("plugins/nxmndr")
        self.raw.sync()
        from nxmndr_qgis import plugin_settings

        self.mod = plugin_settings
        self.vault = support.fake_auth_vault()

    def settings(self, vault=None):
        return self.mod.PluginSettings(credential_vault=vault or self.vault)

    def raw_value(self, key):
        self.raw.sync()
        return self.raw.value(f"plugins/nxmndr/{key}", None)

    def settings_file_text(self):
        self.raw.sync()
        with open(self.raw.fileName(), encoding="utf-8", errors="replace") as fh:
            return fh.read()

    # ------------------------------------------------------------ defaults and migration

    def test_fresh_profile_defaults_write_nothing(self):
        s = self.settings()
        cloud = s.cloud_settings()
        self.assertEqual(cloud, CloudSettings(
            cloud_provider=CLOUD_AZURE, connection_mode="proxy", proxy_url="",
            azure_endpoint="", azure_api_version=self.mod.DEFAULT_AZURE_DIRECT_API_VERSION,
            azure_deployment=self.mod.DEFAULT_GPT_IMAGE_DEPLOYMENT, azure_auth_ref="",
            openai_base_url="https://api.openai.com/v1", openai_model="gpt-image-1",
            openai_organization="", openai_project="", openai_key_ref="", timeout_s=90.0))
        self.assertIsNone(self.raw_value("quick_labels/cloud_provider"))

    def test_old_direct_values_become_the_azure_configuration(self):
        legacy = {
            "quick_labels/connection_mode": "direct",
            "quick_labels/direct_endpoint": "https://res.openai.azure.com",
            "quick_labels/direct_api_version": "2025-04-01-preview",
            "network/default_deployment": "labels-deployment",
            "network/azure_shim_host": "https://proxy.example.org",
        }
        for key, value in legacy.items():
            self.raw.setValue(f"plugins/nxmndr/{key}", value)
        self.raw.sync()
        cloud = self.settings().cloud_settings()
        self.assertEqual(self.raw_value("quick_labels/cloud_provider"), CLOUD_AZURE)
        for key, value in legacy.items():
            self.assertEqual(self.raw_value(key), value, key)  # old keys kept as they were
        self.assertEqual((cloud.cloud_provider, cloud.connection_mode), (CLOUD_AZURE, "direct"))
        cfg = cloud.provider_config()
        self.assertEqual((cfg.endpoint, cfg.api_version, cfg.model),
                         ("https://res.openai.azure.com", "2025-04-01-preview", "labels-deployment"))

    def test_old_proxy_value_becomes_an_azure_proxy_configuration(self):
        self.raw.setValue("plugins/nxmndr/network/azure_shim_host", "proxy.example.org")
        cfg = self.settings().cloud_settings().provider_config()
        self.assertEqual((cfg.cloud_provider, cfg.connection_mode, cfg.endpoint, cfg.credential_ref),
                         (CLOUD_AZURE, "proxy", "https://proxy.example.org", ""))

    def test_migration_does_not_override_an_explicit_identity(self):
        self.raw.setValue("plugins/nxmndr/quick_labels/cloud_provider", CLOUD_OPENAI)
        self.raw.setValue("plugins/nxmndr/quick_labels/connection_mode", "direct")
        self.assertEqual(self.settings().quick_labels_cloud_provider(), CLOUD_OPENAI)

    # ------------------------------------------------------------ save, reload, reset

    def configure_openai(self, s):
        s.set_quick_labels_cloud_provider(CLOUD_OPENAI)
        s.set_quick_labels_connection_mode("direct")
        s.set_openai_base_url("http://127.0.0.1:9999/v1")
        s.set_openai_model("gpt-image-1-mini")
        s.set_openai_organization("org-1")
        s.set_openai_project("proj-1")
        s.set_quick_labels_timeout_s(45)
        ref, persistent, error = s.set_openai_api_key(OPENAI_KEY)
        self.assertTrue(persistent, error)
        return ref

    def test_save_reload_roundtrip(self):
        ref = self.configure_openai(self.settings())
        reloaded = self.settings().cloud_settings()
        self.assertEqual(reloaded, CloudSettings(
            cloud_provider=CLOUD_OPENAI, connection_mode="direct", proxy_url="",
            azure_endpoint="", azure_api_version=self.mod.DEFAULT_AZURE_DIRECT_API_VERSION,
            azure_deployment=self.mod.DEFAULT_GPT_IMAGE_DEPLOYMENT, azure_auth_ref="",
            openai_base_url="http://127.0.0.1:9999/v1", openai_model="gpt-image-1-mini",
            openai_organization="org-1", openai_project="proj-1", openai_key_ref=ref, timeout_s=45.0))
        self.assertEqual(self.vault.get(ref), OPENAI_KEY)
        self.assertNotIn("SENTINEL", self.settings_file_text())

    def test_reset_restores_connection_defaults_and_keeps_credentials(self):
        s = self.settings()
        ref = self.configure_openai(s)
        s.set_azure_auth({"access_token": AZURE_TOKEN, "refresh_token": "r-SENTINEL"})
        s.set_quick_labels_align_output(False)
        s.reset_cloud_settings()
        cloud = self.settings().cloud_settings()
        self.assertEqual((cloud.cloud_provider, cloud.connection_mode, cloud.openai_base_url, cloud.openai_model,
                          cloud.openai_organization, cloud.timeout_s),
                         (CLOUD_AZURE, "proxy", "https://api.openai.com/v1", "gpt-image-1", "", 90.0))
        self.assertEqual(cloud.openai_key_ref, ref)
        self.assertTrue(cloud.azure_auth_ref)
        self.assertFalse(self.settings().quick_labels_align_output())

    # ------------------------------------------------------------ credentials

    def test_openai_key_is_stored_by_reference_replaced_and_cleared(self):
        s = self.settings()
        ref = self.configure_openai(s)
        self.assertEqual(self.raw_value("openai/api_key_ref"), ref)
        ref2, _, _ = s.set_openai_api_key("sk-test-second-SENTINEL")
        self.assertEqual(ref2, ref)  # updated in place
        self.assertEqual(self.vault.get(ref), "sk-test-second-SENTINEL")
        s.clear_openai_api_key()
        self.assertEqual(s.openai_api_key_ref(), "")
        self.assertIsNone(self.vault.get(ref))
        self.assertNotIn("SENTINEL", self.settings_file_text())

    def test_key_kept_for_the_session_when_the_auth_database_refuses_it(self):
        failing = CredentialVault({"qgis_auth": QgisAuthStore(_DisabledAuthManager()), "memory": MemoryStore()},
                                  "qgis_auth")
        ref, persistent, error = self.settings(failing).set_openai_api_key(OPENAI_KEY)
        self.assertFalse(persistent)
        self.assertIn("disabled", error)
        self.assertTrue(ref.startswith("memory:"))
        self.assertNotIn("SENTINEL", self.settings_file_text())

    def test_a_session_only_key_is_not_saved_and_is_gone_after_a_restart(self):
        # A saved reference to the memory store would outlive its key: after a restart Settings
        # would report a login, and the run would fail only when the key is resolved.
        s = self.settings(_session_only_vault())
        ref, persistent, _ = s.set_openai_api_key(OPENAI_KEY)
        self.assertFalse(persistent)
        self.assertEqual(s.openai_api_key_ref(), ref)  # usable in this session
        self.assertEqual(s.credential_vault.get(s.cloud_settings().openai_key_ref), OPENAI_KEY)
        self.assertIsNone(self.raw_value("openai/api_key_ref"))
        restarted = self.settings(_session_only_vault())
        self.assertEqual(restarted.openai_api_key_ref(), "")
        restarted.set_quick_labels_cloud_provider(CLOUD_OPENAI)
        restarted.set_quick_labels_connection_mode("direct")
        self.assertIn("OpenAI API key", restarted.cloud_settings().missing())
        s.clear_openai_api_key()
        self.assertEqual(s.openai_api_key_ref(), "")
        self.assertIsNone(s.credential_vault.get(ref))

    def test_a_session_only_azure_sign_in_is_not_saved_and_is_gone_after_a_restart(self):
        s = self.settings(_session_only_vault())
        s.set_azure_auth({"access_token": AZURE_TOKEN, "refresh_token": "refresh-SENTINEL"})
        self.assertTrue(s.azure_auth_ref().startswith("memory:"))
        self.assertEqual(s.azure_auth()["access_token"], AZURE_TOKEN)
        self.assertIsNone(self.raw_value("azure/auth_ref"))
        restarted = self.settings(_session_only_vault())
        self.assertEqual((restarted.azure_auth_ref(), restarted.azure_auth()), ("", {}))
        restarted.set_quick_labels_connection_mode("direct")
        self.assertIn("Azure AI Foundry login (Settings > Authentication)", restarted.cloud_settings().missing())
        s.clear_azure_auth()
        self.assertEqual((s.azure_auth_ref(), s.azure_auth()), ("", {}))

    def test_a_saved_memory_reference_counts_as_no_credential(self):
        # Earlier builds saved session-only references; their secrets ended with that session.
        self.raw.setValue("plugins/nxmndr/openai/api_key_ref", "memory:OpenAI API key-0123abcd")
        self.raw.setValue("plugins/nxmndr/azure/auth_ref", "memory:Azure AI Foundry sign-in-0123abcd")
        self.raw.sync()
        s = self.settings()
        self.assertEqual((s.openai_api_key_ref(), s.azure_auth_ref(), s.azure_auth()), ("", "", {}))
        ref, persistent, _ = s.set_openai_api_key(OPENAI_KEY)
        self.assertTrue(persistent)
        self.assertEqual(self.raw_value("openai/api_key_ref"), ref)

    def test_azure_sign_in_is_stored_by_reference(self):
        s = self.settings()
        s.set_azure_auth({"access_token": AZURE_TOKEN, "refresh_token": "refresh-SENTINEL", "expires_in": 3600,
                          "scope": "x"})
        self.assertIsNone(self.raw_value("azure/auth_state"))
        ref = self.raw_value("azure/auth_ref")
        self.assertTrue(ref.startswith("qgis_auth:"))
        record = self.settings().azure_auth()
        self.assertEqual((record["access_token"], record["refresh_token"], record["expires_in"]),
                         (AZURE_TOKEN, "refresh-SENTINEL", 3600.0))
        self.assertNotIn("SENTINEL", self.settings_file_text())
        s.clear_azure_auth()
        self.assertEqual(self.settings().azure_auth(), {})
        self.assertIsNone(self.vault.get(ref))

    def test_legacy_plaintext_sign_in_moves_into_the_store(self):
        self.raw.setValue("plugins/nxmndr/azure/auth_state", f'{{"access_token": "{AZURE_TOKEN}"}}')
        self.raw.sync()
        s = self.settings()
        self.assertEqual(s.azure_auth()["access_token"], AZURE_TOKEN)
        self.assertIsNone(self.raw_value("azure/auth_state"))
        self.assertTrue(s.azure_auth_ref())
        self.assertNotIn("SENTINEL", self.settings_file_text())

    def test_legacy_sign_in_stays_when_the_store_cannot_persist_it(self):
        self.raw.setValue("plugins/nxmndr/azure/auth_state", f'{{"access_token": "{AZURE_TOKEN}"}}')
        failing = CredentialVault({"qgis_auth": QgisAuthStore(_DisabledAuthManager()), "memory": MemoryStore()},
                                  "qgis_auth")
        s = self.settings(failing)
        self.assertEqual(s.azure_auth()["access_token"], AZURE_TOKEN)  # the sign-in is not lost
        self.assertIsNotNone(self.raw_value("azure/auth_state"))
        self.assertEqual(self.raw_value("azure/auth_ref"), None)

    def test_switching_provider_never_sends_the_other_credential(self):
        s = self.settings()
        key_ref = self.configure_openai(s)
        s.set_azure_auth({"access_token": AZURE_TOKEN})
        s.set_azure_direct_endpoint("https://res.openai.azure.com")
        token = lambda: AZURE_TOKEN  # noqa: E731  (what the plugin's token provider returns)

        openai_cfg = s.cloud_settings().provider_config()
        s.set_quick_labels_cloud_provider(CLOUD_AZURE)
        azure_cfg = s.cloud_settings().provider_config()
        s.set_quick_labels_cloud_provider(CLOUD_OPENAI)
        again_cfg = s.cloud_settings().provider_config()

        self.assertEqual(resolve_provider_secrets(openai_cfg, vault=self.vault, azure_token=token),
                         {key_ref: OPENAI_KEY})
        azure_secrets = resolve_provider_secrets(azure_cfg, vault=self.vault, azure_token=token)
        self.assertEqual(list(azure_secrets.values()), [AZURE_TOKEN])
        self.assertNotEqual(azure_cfg.credential_ref, key_ref)
        self.assertEqual(again_cfg, openai_cfg)
        self.assertEqual((azure_cfg.organization, azure_cfg.project), ("", ""))
        self.assertEqual(openai_cfg.api_version, "")
        s.set_quick_labels_connection_mode("proxy")
        s.set_azure_shim_host("https://proxy.example.org")
        self.assertEqual(resolve_provider_secrets(s.cloud_settings().provider_config(), vault=self.vault,
                                                  azure_token=token), {})

    def test_last_selected_model_is_kept_per_identity(self):
        s = self.settings()
        s.set_last_selected_model("azure-deployment", CLOUD_AZURE)
        s.set_last_selected_model("gpt-image-1-mini", CLOUD_OPENAI)
        self.assertEqual(s.last_selected_model(CLOUD_AZURE), "azure-deployment")
        self.assertEqual(s.last_selected_model(CLOUD_OPENAI), "gpt-image-1-mini")
        self.assertEqual(self.raw_value("quick_labels/last_selected_model"), "azure-deployment")  # old key kept

    # ------------------------------------------------------------ runtime section

    def test_runtime_settings_use_runtime_keys_and_one_cache_directory(self):
        from qgis.core import QgsSettings

        s = self.settings()
        self.assertEqual(s.runtime_settings(), RuntimeSettings())  # nothing configured
        s.set_local_model_cache_dir("/data/nxmndr-models")
        s.set_runtime_settings(RuntimeSettings(worker_python="/opt/worker/bin/python", worker_source_dir="",
                                               model_cache_dir="/data/nxmndr-models", max_cores=4))
        loaded = RuntimeSettings.load(QgsSettings().value)  # what the plugin's launcher reads
        self.assertEqual(loaded, RuntimeSettings(worker_python="/opt/worker/bin/python",
                                                 model_cache_dir="/data/nxmndr-models", max_cores=4))
        self.assertEqual(self.settings().runtime_settings(), loaded)
        self.assertEqual(self.raw_value("runtime/worker_python"), "/opt/worker/bin/python")


class _DisabledAuthManager:
    def isDisabled(self):
        return True


def _session_only_vault():
    """A production-shaped vault whose QGIS authentication database refuses every secret; each
    call stands for a new QGIS session, with an empty memory store."""

    return CredentialVault({"qgis_auth": QgisAuthStore(_DisabledAuthManager()), "memory": MemoryStore()},
                           "qgis_auth")


if __name__ == "__main__":
    unittest.main()
