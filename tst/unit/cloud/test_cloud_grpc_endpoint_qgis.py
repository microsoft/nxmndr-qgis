# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Remote inference provider endpoints: ``sanitize_grpc_endpoint`` and how settings store them.

CONTRACTS.md decision 44: a bare ``host:port`` is plaintext and ``https://`` is the only
way to TLS, so the normalizer never adds a scheme; cloud HTTP endpoints keep
``sanitize_host`` and its ``https://`` default. Decision 46: endpoints an earlier build
saved lose an ``https://`` or ``http://`` prefix once, and are plaintext as that build
dialed them. Needs QGIS's Python (``qgis.core``); skipped in the dev venv. QSettings are
redirected to a temporary directory.

    cd tst/unit/cloud && arch -arm64 /Applications/QGIS.app/Contents/MacOS/python -B \\
        -m unittest test_cloud_grpc_endpoint_qgis
"""

import json
import shutil
import tempfile
import unittest

import _cloud_support as support
from _cloud_support import HAVE_QGIS

SETTINGS_DIR = None


def setUpModule():
    global SETTINGS_DIR
    if HAVE_QGIS:
        SETTINGS_DIR = tempfile.mkdtemp(prefix="nxmndr-c5-grpc-endpoint-")
        support.isolate_qsettings(SETTINGS_DIR)


def tearDownModule():
    if SETTINGS_DIR:
        shutil.rmtree(SETTINGS_DIR, ignore_errors=True)


@unittest.skipUnless(HAVE_QGIS, "qgis.core not importable; run with QGIS's Python")
class SanitizeGrpcEndpointTest(unittest.TestCase):
    def setUp(self):
        from nxmndr_qgis.plugin_settings import sanitize_grpc_endpoint, sanitize_host

        self.norm = sanitize_grpc_endpoint
        self.sanitize_host = sanitize_host

    def test_a_bare_host_port_or_host_is_unchanged(self):
        for value in ("gpu.example.org:50051", "10.0.0.5:50051", "[::1]:50051", "gpu-box"):
            self.assertEqual(self.norm(value), value)

    def test_each_scheme_is_kept_as_typed(self):
        for value in ("https://gpu.example.org:8443", "http://gpu.example.org:50051",
                      "grpc://gpu.example.org:50051", "HTTPS://gpu.example.org", "https://[::1]:8443"):
            self.assertEqual(self.norm(value), value)

    def test_whitespace_and_trailing_slashes_are_stripped(self):
        self.assertEqual(self.norm("  gpu.example.org:50051/ "), "gpu.example.org:50051")
        self.assertEqual(self.norm("https://gpu.example.org:8443//"), "https://gpu.example.org:8443")
        self.assertEqual(self.norm("grpc://gpu.example.org:50051/"), "grpc://gpu.example.org:50051")

    def test_empty_is_empty(self):
        for value in (None, "", "   "):
            self.assertEqual(self.norm(value), "")

    def test_refused_forms_name_the_reason(self):
        cases = {
            "gpu.example.org:50051/v1": "path, query or user name",
            "https://gpu.example.org:8443/v1": "path, query or user name",
            "http://gpu.example.org:50051?x=1": "path, query or user name",
            "gpu.example.org:50051#frag": "path, query or user name",
            "https://user:pw@gpu.example.org": "path, query or user name",
            "user@gpu.example.org:50051": "path, query or user name",
            "https://grpc://gpu.example.org:50051": "path, query or user name",  # an earlier build's prefix
            "ftp://gpu.example.org:21": "unsupported scheme",
            "unix:///tmp/nxmndr.sock": "unsupported scheme",
            "https://": "names no host",
            "/": "names no host",
        }
        for value, reason in cases.items():
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as ctx:
                    self.norm(value)
                self.assertIn(reason, str(ctx.exception))
                self.assertIn("host:port", str(ctx.exception))

    def test_cloud_http_endpoints_keep_the_https_default(self):
        self.assertEqual(self.sanitize_host("api.example.org/v1"), "https://api.example.org/v1")


@unittest.skipUnless(HAVE_QGIS, "qgis.core not importable; run with QGIS's Python")
class RemoteProviderSettingsTest(unittest.TestCase):
    def setUp(self):
        from qgis.core import QgsSettings

        self.raw = QgsSettings()
        self.raw.remove("plugins/nxmndr")
        self.raw.sync()
        from nxmndr_qgis import plugin_settings

        self.mod = plugin_settings
        self.settings = plugin_settings.PluginSettings(credential_vault=support.fake_auth_vault())

    def stored(self, key):
        self.raw.sync()
        return self.raw.value(f"plugins/nxmndr/{key}", None)

    def store(self, key, value):
        self.raw.setValue(f"plugins/nxmndr/{key}", value)
        self.raw.sync()

    def load(self):
        return self.mod.PluginSettings(credential_vault=support.fake_auth_vault())

    def earlier_build_profile(self, values):
        """Settings as a build before decision 44 left them: no schema marker."""

        self.raw.remove("plugins/nxmndr")
        for key, value in values.items():
            self.store(key, value)

    def test_a_bare_host_port_is_stored_and_read_without_a_scheme(self):
        self.settings.set_remote_inference_providers([{"name": "GPU box", "url": " gpu.example.org:50051/ "}])
        self.assertEqual(json.loads(self.stored(self.mod.INFERENCE_KEY_REMOTE_PROVIDERS)),
                         [{"name": "GPU box", "url": "gpu.example.org:50051"}])
        self.assertEqual(self.settings.remote_inference_providers(),
                         [{"name": "GPU box", "url": "gpu.example.org:50051"}])

    def test_an_earlier_builds_http_and_https_prefixes_are_dropped_once(self):
        # Decision 46: an earlier build saved a typed host:port as https://host:port and dialed it in plaintext.
        self.earlier_build_profile({self.mod.INFERENCE_KEY_REMOTE_PROVIDERS: json.dumps([
            {"name": "old", "url": "https://gpu.example.org:50051", "model_cache_dir": "/cache"},
            {"name": "old http", "url": "http://gpu.example.org:5000"},
            {"name": "with path", "url": "https://gpu.example.org:50051/v1"}])})
        with self.assertLogs("nxmndr.settings", "INFO") as logs:
            settings = self.load()
        migrated = [{"name": "old", "url": "gpu.example.org:50051", "model_cache_dir": "/cache"},
                    {"name": "old http", "url": "gpu.example.org:5000"},
                    {"name": "with path", "url": "https://gpu.example.org:50051/v1"}]  # refused form: as stored
        self.assertEqual(json.loads(self.stored(self.mod.INFERENCE_KEY_REMOTE_PROVIDERS)), migrated)
        # decision 49: the stored server cache directory is read as absent
        self.assertEqual(settings.remote_inference_providers(),
                         [{k: v for k, v in entry.items() if k != "model_cache_dir"} for entry in migrated])
        self.assertEqual(int(self.stored(self.mod.INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA)), 2)
        self.assertEqual(len(logs.output), 2)
        for line, old, new in zip(logs.output, ("https://gpu.example.org:50051", "http://gpu.example.org:5000"),
                                  ("gpu.example.org:50051", "gpu.example.org:5000")):
            self.assertIn(f"{old!r}", line)
            self.assertIn(f"is now {new!r}", line)

    def test_the_legacy_key_from_an_earlier_build_is_migrated_too(self):
        for old, new in (("https://gpu.example.org:50051", "gpu.example.org:50051"),
                         ("http://gpu.example.org:5000", "gpu.example.org:5000")):
            with self.subTest(old=old):
                self.earlier_build_profile({self.mod.INFERENCE_KEY_REMOTE_ENDPOINT: old})
                with self.assertLogs("nxmndr.settings", "INFO") as logs:
                    settings = self.load()
                self.assertEqual(self.stored(self.mod.INFERENCE_KEY_REMOTE_ENDPOINT), new)
                self.assertEqual(settings.remote_inference_providers(), [{"name": "Remote Provider", "url": new}])
                self.assertEqual(int(self.stored(self.mod.INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA)), 2)
                self.assertEqual(len(logs.output), 1)
                self.assertIn(f"{old!r}", logs.output[0])

    def test_a_second_load_changes_nothing(self):
        self.earlier_build_profile({
            self.mod.INFERENCE_KEY_REMOTE_PROVIDERS: json.dumps([{"name": "old", "url": "https://gpu.example.org:50051"}]),
            self.mod.INFERENCE_KEY_REMOTE_ENDPOINT: "https://gpu.example.org:50052"})
        self.load()
        keys = (self.mod.INFERENCE_KEY_REMOTE_PROVIDERS, self.mod.INFERENCE_KEY_REMOTE_ENDPOINT,
                self.mod.INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA)
        before = [self.stored(key) for key in keys]
        with self.assertNoLogs("nxmndr.settings", "INFO"):
            providers = self.load().remote_inference_providers()
        self.assertEqual([self.stored(key) for key in keys], before)
        self.assertEqual(providers, [{"name": "old", "url": "gpu.example.org:50051"}])

    def test_an_https_endpoint_saved_after_the_migration_keeps_its_scheme(self):
        self.earlier_build_profile({self.mod.INFERENCE_KEY_REMOTE_PROVIDERS: json.dumps(
            [{"name": "old", "url": "https://gpu.example.org:50051"}])})
        self.load().set_remote_inference_providers([{"name": "tls", "url": "https://gpu.example.org:8443"}])
        with self.assertNoLogs("nxmndr.settings", "INFO"):
            reloaded = self.load()
        self.assertEqual(reloaded.remote_inference_providers(), [{"name": "tls", "url": "https://gpu.example.org:8443"}])
        reloaded.set_remote_inference_providers([])
        self.store(self.mod.INFERENCE_KEY_REMOTE_ENDPOINT, "https://gpu.example.org:8443/")  # the legacy key too
        self.assertEqual(self.load().remote_inference_endpoint(), "https://gpu.example.org:8443")

    def test_a_fresh_profile_only_gets_the_marker(self):
        self.raw.remove("plugins/nxmndr")
        self.raw.sync()
        with self.assertNoLogs("nxmndr.settings", "INFO"):
            settings = self.load()
        self.raw.sync()
        self.assertEqual([key for key in self.raw.allKeys() if key.startswith("plugins/nxmndr/")],
                         [f"plugins/nxmndr/{self.mod.INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA}"])
        self.assertEqual(int(self.stored(self.mod.INFERENCE_KEY_REMOTE_PROVIDERS_SCHEMA)), 2)
        self.assertEqual(settings.remote_inference_providers(), [])

    def test_a_stored_server_cache_directory_is_ignored_and_dropped_on_save(self):
        # Decision 49: the removed "Optional server cache directory" field; no code sent it to a server.
        self.store(self.mod.INFERENCE_KEY_REMOTE_PROVIDERS, json.dumps(
            [{"name": "GPU box", "url": "gpu.example.org:50051", "model_cache_dir": "/var/cache/nxmndr"}]))
        settings = self.load()
        providers = settings.remote_inference_providers()
        self.assertEqual(providers, [{"name": "GPU box", "url": "gpu.example.org:50051"}])
        settings.set_remote_inference_providers(providers + [
            {"name": "other", "url": "gpu2.example.org:50051", "model_cache_dir": "/cache"}])
        self.assertEqual(json.loads(self.stored(self.mod.INFERENCE_KEY_REMOTE_PROVIDERS)),
                         [{"name": "GPU box", "url": "gpu.example.org:50051"},
                          {"name": "other", "url": "gpu2.example.org:50051"}])

    def test_the_legacy_single_endpoint_keeps_its_form(self):
        self.store(self.mod.INFERENCE_KEY_REMOTE_ENDPOINT, "gpu.example.org:50051")
        self.assertEqual(self.settings.remote_inference_providers(),
                         [{"name": "Remote Provider", "url": "gpu.example.org:50051"}])

    def test_an_invalid_stored_url_is_read_back_as_stored(self):
        # Shown in Settings for correction rather than dropped.
        self.store(self.mod.INFERENCE_KEY_REMOTE_PROVIDERS,
                   json.dumps([{"name": "old", "url": " https://grpc://gpu.example.org:50051 "}]))
        self.assertEqual(self.settings.remote_inference_providers(),
                         [{"name": "old", "url": "https://grpc://gpu.example.org:50051"}])

    def test_the_setter_refuses_an_invalid_url_and_writes_nothing(self):
        self.settings.set_remote_inference_providers([{"name": "a", "url": "gpu.example.org:50051"}])
        with self.assertRaises(ValueError):
            self.settings.set_remote_inference_providers([
                {"name": "b", "url": "gpu2.example.org:50051"}, {"name": "c", "url": "gpu.example.org/v1"}])
        self.assertEqual(self.settings.remote_inference_endpoint(), "gpu.example.org:50051")


if __name__ == "__main__":
    unittest.main()
