# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Settings dialog: OpenAI beside Azure, the Runtime section, asynchronous checks.

Needs QGIS's Python with an offscreen Qt platform; skipped in the dev venv.

    cd tst/unit/cloud && QT_QPA_PLATFORM=offscreen arch -arm64 \\
        /Applications/QGIS.app/Contents/MacOS/python -B -m unittest test_cloud_dialog_qgis

QSettings go to a temporary directory; credentials to a fake QGIS auth database;
message boxes are patched so nothing blocks.
"""

import json
import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

import _cloud_support as support
from _cloud_support import AZURE_TOKEN, HAVE_QGIS, OPENAI_KEY, FakeSupervisor

SETTINGS_DIR = None
APP = None


def setUpModule():
    global SETTINGS_DIR, APP
    if not HAVE_QGIS:
        return
    SETTINGS_DIR = tempfile.mkdtemp(prefix="nxmndr-c5-dialog-")
    support.isolate_qsettings(SETTINGS_DIR)
    support.bare_subpackage("widgets")  # skip chunk 6's widgets/__init__.py (imports every widget)
    from qgis.PyQt.QtWidgets import QApplication

    APP = QApplication.instance() or QApplication([])


def tearDownModule():
    if SETTINGS_DIR:
        shutil.rmtree(SETTINGS_DIR, ignore_errors=True)


def spin(predicate, timeout=10.0):
    from qgis.PyQt.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    return predicate()


class _DialogCase(unittest.TestCase):
    def setUp(self):
        from qgis.core import QgsSettings

        QgsSettings().remove("plugins/nxmndr")
        from nxmndr_qgis import plugin_settings
        from nxmndr_qgis.widgets import plugin_settings_dialog as dialog_mod

        self.dialog_mod = dialog_mod
        self.vault = support.fake_auth_vault()
        self.settings = plugin_settings.PluginSettings(credential_vault=self.vault)
        patcher = mock.patch.object(dialog_mod, "QMessageBox")
        self.message_box = patcher.start()
        self.addCleanup(patcher.stop)

    def dialog(self, **kwargs):
        kwargs.setdefault("on_login_openai", self.log_in_openai)
        dlg = self.dialog_mod.PluginSettingsDialog(settings=self.settings, **kwargs)
        self.addCleanup(dlg.deleteLater)
        return dlg

    login_key = OPENAI_KEY

    def log_in_openai(self, parent=None):
        """Stands in for ModelBrowserUI.login_openai: stores the key the user pasted."""

        self.settings.set_openai_api_key(self.login_key)
        return True

    def reload(self):
        from nxmndr_qgis import plugin_settings

        return plugin_settings.PluginSettings(credential_vault=self.vault)


@unittest.skipUnless(HAVE_QGIS, "qgis not importable; run with QGIS's Python (offscreen)")
class SettingsDialogTest(_DialogCase):
    # ------------------------------------------------------------ opening, pages

    def test_opens_without_a_worker_and_shows_the_runtime_section(self):
        dlg = self.dialog()
        titles = [dlg.tabs.tabText(i) for i in range(dlg.tabs.count())]
        self.assertIn("Runtime", titles)
        self.assertIn("No worker is running", dlg.worker_state_label.text())
        self.assertEqual(dlg.worker_python_edit.text(), "")
        dlg.test_worker_button.click()  # no interpreter configured: answered at once
        self.assertIn("No worker Python is configured", dlg.worker_probe_label.text())
        self.assertTrue(dlg.test_worker_button.isEnabled())

    def test_identity_and_mode_select_their_own_fields(self):
        dlg = self.dialog()
        self.assertTrue(dlg.azure_radio.isChecked() and dlg.proxy_radio.isChecked())
        self.assertEqual(dlg.endpoint_stack.currentIndex(), 0)
        dlg.direct_radio.setChecked(True)
        self.assertEqual(dlg.endpoint_stack.currentIndex(), 1)
        self.assertFalse(dlg.azure_model_widget.isHidden())
        self.assertTrue(dlg.openai_model_widget.isHidden())
        dlg.openai_radio.setChecked(True)
        self.assertEqual(dlg.endpoint_stack.currentIndex(), 2)
        self.assertTrue(dlg.azure_model_widget.isHidden())
        self.assertFalse(dlg.openai_model_widget.isHidden())
        dlg.proxy_radio.setChecked(True)
        self.assertEqual(dlg.endpoint_stack.currentIndex(), 0)

    # ------------------------------------------------------------ save and reload

    def fill_openai(self, dlg, key=OPENAI_KEY):
        dlg.openai_radio.setChecked(True)
        dlg.direct_radio.setChecked(True)
        dlg.openai_base_url_edit.setText("http://127.0.0.1:9999/v1")
        dlg.openai_model_edit.setText("gpt-image-1-mini")
        dlg.openai_org_edit.setText("org-1")
        if key:  # through the Authentication tab, as a user does
            self.login_key = key
            dlg.openai_login_button.click()
        dlg.timeout_spin.setValue(45)
        dlg.proxy_host_edit.setText("https://proxy.example.org")

    def test_openai_settings_save_and_the_key_is_stored_by_reference(self):
        dlg = self.dialog()
        self.fill_openai(dlg)
        dlg.worker_python_edit.setText("/opt/worker/bin/python")
        dlg.worker_cores_spin.setValue(3)
        dlg.accept()
        self.message_box.warning.assert_not_called()
        s = self.reload()
        cloud = s.cloud_settings()
        self.assertEqual((cloud.cloud_provider, cloud.connection_mode, cloud.openai_base_url, cloud.openai_model,
                          cloud.openai_organization, cloud.timeout_s),
                         ("openai", "direct", "http://127.0.0.1:9999/v1", "gpt-image-1-mini", "org-1", 45.0))
        self.assertEqual(self.vault.get(cloud.openai_key_ref), OPENAI_KEY)
        runtime = s.runtime_settings()
        self.assertEqual((runtime.worker_python, runtime.max_cores), ("/opt/worker/bin/python", 3))
        from qgis.core import QgsSettings

        with open(QgsSettings().fileName(), encoding="utf-8") as fh:
            self.assertNotIn("SENTINEL", fh.read())

        # Reopened, both tabs say a key is stored.
        again = self.dialog()
        self.assertEqual(again.openai_key_hint_label.text(), "Stored (see the Authentication tab)")
        self.assertEqual(again.openai_status_label.text(), "Status: Logged in to OpenAI")
        self.assertTrue(again.openai_radio.isChecked() and again.direct_radio.isChecked())

    def test_openai_login_and_logout_follow_the_stored_key(self):
        dlg = self.dialog()
        self.assertEqual(dlg.tabs.tabText(dlg.tabs.indexOf(dlg._auth_tab)), "Authentication")
        self.assertTrue(dlg.openai_login_button.isEnabled())
        self.assertEqual(dlg.openai_login_button.text(), "Log in to OpenAI")
        self.assertEqual(dlg.openai_status_label.text(), "Status: Not logged in")
        self.assertFalse(dlg.openai_logout_button.isEnabled())
        self.assertEqual(dlg.openai_key_hint_label.text(), "Not set. Log in to OpenAI in the Authentication tab.")
        dlg.openai_login_button.click()
        self.assertEqual(self.vault.get(self.settings.openai_api_key_ref()), OPENAI_KEY)  # stored before OK
        self.assertEqual(dlg.openai_login_button.text(), "Refresh OpenAI login")
        self.assertEqual(dlg.openai_status_label.text(), "Status: Logged in to OpenAI")
        self.assertTrue(dlg.openai_logout_button.isEnabled())
        self.assertEqual(dlg.openai_key_hint_label.text(), "Stored (see the Authentication tab)")

        no_login = self.dialog(on_login_openai=None)
        self.assertFalse(no_login.openai_login_button.isEnabled())

    def test_switching_to_azure_keeps_the_openai_key_out_of_azure(self):
        dlg = self.dialog()
        self.fill_openai(dlg)
        dlg.accept()
        key_ref = self.reload().openai_api_key_ref()
        self.settings.set_azure_auth({"access_token": AZURE_TOKEN})

        dlg = self.dialog()
        dlg.azure_radio.setChecked(True)
        dlg.direct_endpoint_edit.setText("https://res.openai.azure.com")
        dlg.default_deployment_edit.setText("labels-deployment")
        dlg.accept()
        cloud = self.reload().cloud_settings()
        cfg = cloud.provider_config()
        self.assertEqual((cfg.cloud_provider, cfg.model, cfg.endpoint), ("azure_openai", "labels-deployment",
                                                                        "https://res.openai.azure.com"))
        self.assertNotEqual(cfg.credential_ref, key_ref)
        self.assertEqual(cloud.openai_key_ref, key_ref)  # still stored for when OpenAI is chosen again
        self.assertEqual(cloud.openai_model, "gpt-image-1-mini")

    def test_log_out_of_openai_removes_the_key(self):
        dlg = self.dialog()
        self.fill_openai(dlg)
        dlg.accept()
        ref = self.reload().openai_api_key_ref()
        dlg = self.dialog()
        dlg.openai_logout_button.click()
        self.assertEqual(self.reload().openai_api_key_ref(), "")  # at once, as Log out of HuggingFace
        self.assertIsNone(self.vault.get(ref))
        self.message_box.information.assert_called_once_with(dlg, "OpenAI", "OpenAI API key removed.")
        self.assertEqual(dlg.openai_status_label.text(), "Status: Not logged in")
        self.assertFalse(dlg.openai_logout_button.isEnabled())
        self.assertEqual(dlg.openai_key_hint_label.text(), "Not set. Log in to OpenAI in the Authentication tab.")

    def test_direct_openai_without_a_key_is_refused_and_lands_on_the_login(self):
        from qgis.PyQt.QtWidgets import QDialog

        dlg = self.dialog()
        self.fill_openai(dlg, key="")
        dlg.tabs.setCurrentIndex(dlg.tabs.indexOf(dlg.endpoint_stack.parentWidget()))
        dlg.accept()
        self.message_box.warning.assert_called_once()
        self.assertIn("Log in to OpenAI in the Authentication tab first.", self.message_box.warning.call_args[0][2])
        self.assertIs(dlg.tabs.currentWidget(), dlg._auth_tab)
        self.assertIs(dlg.focusWidget(), dlg.openai_login_button)
        self.assertNotEqual(dlg.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(self.reload().quick_labels_cloud_provider(), "azure_openai")  # nothing saved

    def test_a_key_kept_for_one_session_is_not_a_login_after_a_restart(self):
        # The QGIS authentication database refused the key, so it lived in memory for that session.
        from nxmndr_qgis import plugin_settings
        from nxmndr_qgis.cloud import CredentialVault, MemoryStore, QgisAuthStore

        def session():
            self.vault = CredentialVault({"qgis_auth": QgisAuthStore(support.FakeAuthManager(disabled=True),
                                                                     support.FakeAuthConfig),
                                          "memory": MemoryStore()}, "qgis_auth")
            self.settings = plugin_settings.PluginSettings(credential_vault=self.vault)

        session()
        dlg = self.dialog()
        dlg.openai_login_button.click()
        self.assertEqual(dlg.openai_status_label.text(), "Status: Logged in to OpenAI")
        session()  # QGIS restarted
        dlg = self.dialog()
        self.assertEqual(dlg.openai_status_label.text(), "Status: Not logged in")
        self.assertEqual(dlg.openai_key_hint_label.text(), "Not set. Log in to OpenAI in the Authentication tab.")
        self.fill_openai(dlg, key="")
        dlg.accept()
        self.message_box.warning.assert_called_once()
        self.assertIn("missing: API key", self.message_box.warning.call_args[0][2])

    def test_an_untouched_quick_labels_tab_does_not_block_ok(self):
        # Log in on the Authentication tab, then OK. The Quick Labels form was not changed, so
        # its default (Azure via a proxy with no proxy URL) is neither validated nor written.
        from qgis.PyQt.QtWidgets import QDialog

        dlg = self.dialog()
        dlg.openai_login_button.click()
        self.assertFalse(dlg.quick_labels_changed())
        dlg.accept()
        self.message_box.warning.assert_not_called()
        self.assertEqual(dlg.result(), QDialog.DialogCode.Accepted)
        reloaded = self.reload()
        self.assertTrue(reloaded.openai_api_key_ref())
        self.assertEqual(reloaded.azure_shim_host(), "")
        self.assertEqual(reloaded.quick_labels_connection_mode(), self.dialog_mod.QUICK_LABELS_CONNECTION_PROXY)
        # Touching the tab brings the validation back.
        dlg = self.dialog()
        dlg.timeout_spin.setValue(dlg.timeout_spin.value() + 5)
        self.assertTrue(dlg.quick_labels_changed())
        dlg.accept()
        self.message_box.warning.assert_called_once()
        self.assertIn("proxy service URL", self.message_box.warning.call_args[0][2])

    def test_restore_defaults_fills_the_form_and_keeps_credentials(self):
        dlg = self.dialog()
        self.fill_openai(dlg)
        dlg.accept()
        ref = self.reload().openai_api_key_ref()
        dlg = self.dialog()
        dlg.restore_cloud_defaults_button.click()
        self.assertTrue(dlg.azure_radio.isChecked() and dlg.proxy_radio.isChecked())
        self.assertEqual(dlg.openai_model_edit.text(), "gpt-image-1")
        self.assertEqual(dlg.timeout_spin.value(), 90)
        dlg.proxy_host_edit.setText("https://proxy.example.org")
        dlg.accept()
        cloud = self.reload().cloud_settings()
        self.assertEqual((cloud.cloud_provider, cloud.connection_mode, cloud.openai_model, cloud.timeout_s),
                         ("azure_openai", "proxy", "gpt-image-1", 90.0))
        self.assertEqual(cloud.openai_key_ref, ref)

    # ------------------------------------------------------------ remote inference providers

    def test_a_bare_host_port_provider_is_saved_without_a_scheme(self):
        # CONTRACTS decision 44: host:port is plaintext gRPC; the dialog adds no https://.
        dlg = self.dialog()
        dlg.proxy_host_edit.setText("https://proxy.example.org")
        row = dlg.remote_provider_rows[0]
        row["name_edit"].setText("GPU box")
        row["url_edit"].setText("host:1234")
        dlg.accept()
        self.message_box.warning.assert_not_called()
        self.assertEqual(self.reload().remote_inference_providers(), [{"name": "GPU box", "url": "host:1234"}])
        self.assertEqual(self.dialog().remote_provider_rows[0]["url_edit"].text(), "host:1234")

    def test_provider_rows_have_no_server_cache_directory(self):
        # Decision 49 (decision 45 applied): the field and its Browse had no effect, so they are removed;
        # a value an earlier build stored is not shown and the save drops it.
        from qgis.core import QgsSettings
        from qgis.PyQt.QtWidgets import QLineEdit

        from nxmndr_qgis.plugin_settings import INFERENCE_KEY_REMOTE_PROVIDERS

        raw = QgsSettings()
        raw.setValue(f"plugins/nxmndr/{INFERENCE_KEY_REMOTE_PROVIDERS}", json.dumps(
            [{"name": "GPU box", "url": "host:1234", "model_cache_dir": "/var/cache/nxmndr"}]))
        raw.sync()
        dlg = self.dialog()
        (row,) = dlg.remote_provider_rows
        self.assertEqual(set(row), {"container", "name_edit", "url_edit", "remove_button"})
        self.assertEqual([e.placeholderText() for e in row["container"].findChildren(QLineEdit)],
                         ["Friendly name", "host:port, or https://host:port for TLS"])
        texts = [e.text() for e in dlg.findChildren(QLineEdit)]
        self.assertNotIn("/var/cache/nxmndr", texts)
        dlg.proxy_host_edit.setText("https://proxy.example.org")
        dlg.accept()
        self.message_box.warning.assert_not_called()
        raw.sync()
        self.assertEqual(json.loads(raw.value(f"plugins/nxmndr/{INFERENCE_KEY_REMOTE_PROVIDERS}")),
                         [{"name": "GPU box", "url": "host:1234"}])

    def test_a_provider_url_with_a_path_is_refused_with_the_reason(self):
        dlg = self.dialog()
        dlg.proxy_host_edit.setText("https://proxy.example.org")
        dlg.remote_provider_rows[0]["url_edit"].setText("https://host:1234/v1")
        dlg.accept()
        self.message_box.warning.assert_called_once()
        self.assertIn("path, query or user name", self.message_box.warning.call_args[0][2])
        self.assertEqual(self.reload().remote_inference_providers(), [])

    # ------------------------------------------------------------ asynchronous checks

    def test_connection_check_is_asynchronous(self):
        from nxmndr_qgis.contracts import WorkerEvent
        from nxmndr_qgis.runtime.qt import QtScheduler

        scheduler = QtScheduler()
        answered = []

        def answer(rid, job, secrets):
            answered.append((job, dict(secrets)))
            return WorkerEvent("helper_result", request_id=rid,
                               result={"models": ["gpt-image-1", "dall-e-2"], "listing": "available",
                                       "image_edit_verified": False})

        sup = FakeSupervisor(scheduler, ready_after=0.2, answer=answer)
        dlg = self.dialog(worker_supervisor=lambda: sup)
        self.fill_openai(dlg)
        started = time.monotonic()
        dlg.test_connection_button.click()
        self.assertLess(time.monotonic() - started, 0.5)  # returned at once
        self.assertIn("Checking", dlg.connection_status_label.text())
        self.assertFalse(dlg.test_connection_button.isEnabled())
        self.assertTrue(spin(lambda: "Connected" in dlg.connection_status_label.text()),
                        dlg.connection_status_label.text())
        self.assertIn("2 model(s) listed", dlg.connection_status_label.text())
        self.assertIn("not every listed model supports image edits", dlg.connection_status_label.text())
        self.assertTrue(dlg.test_connection_button.isEnabled())
        (job, secrets), = answered
        self.assertEqual((job.operation, job.provider.cloud_provider, job.provider.endpoint),
                         ("model_catalog", "openai", "http://127.0.0.1:9999/v1"))
        self.assertEqual(job.provider.credential_ref, self.settings.openai_api_key_ref())  # the stored key
        self.assertEqual(secrets, {job.provider.credential_ref: OPENAI_KEY})

    def test_connection_check_reports_errors_and_missing_worker(self):
        from nxmndr_qgis.contracts import WorkerEvent
        from nxmndr_qgis.runtime.qt import QtScheduler

        dlg = self.dialog()
        self.fill_openai(dlg)
        dlg.test_connection_button.click()
        self.assertIn("Worker Python", dlg.connection_status_label.text())

        scheduler = QtScheduler()
        sup = FakeSupervisor(scheduler, ready_after=0.0, answer=lambda rid, job, secrets: WorkerEvent(
            "helper_error", request_id=rid, error_code="auth_failed", message="authentication failed (HTTP 401)"))
        dlg = self.dialog(worker_supervisor=sup)
        self.fill_openai(dlg)
        dlg.test_connection_button.click()
        self.assertTrue(spin(lambda: "failed" in dlg.connection_status_label.text()))
        self.assertIn("HTTP 401", dlg.connection_status_label.text())

        dlg = self.dialog(worker_supervisor=sup)
        dlg.azure_radio.setChecked(True)
        dlg.direct_radio.setChecked(True)
        dlg.direct_endpoint_edit.setText("https://res.openai.azure.com")
        dlg.test_connection_button.click()  # not signed in to Azure
        self.assertIn("Azure AI Foundry login", dlg.connection_status_label.text())

    def test_worker_probe_runs_off_the_ui_thread(self):
        import threading

        seen = {}

        def fake_probe(spec, timeout_s=60.0):
            seen["thread"] = threading.current_thread().name
            seen["argv"] = spec.argv()
            time.sleep(0.2)
            return {"ok": True, "problems": [], "python_version": "3.12.0", "numpy_version": "2.4.3"}

        python = shutil.which("python3") or "/usr/bin/python3"
        with mock.patch.object(self.dialog_mod, "probe_worker", fake_probe):
            dlg = self.dialog()
            dlg.worker_python_edit.setText(python)
            started = time.monotonic()
            dlg.test_worker_button.click()
            self.assertLess(time.monotonic() - started, 0.15)
            self.assertIn("Checking", dlg.worker_probe_label.text())
            self.assertTrue(spin(lambda: "OK" in dlg.worker_probe_label.text()), dlg.worker_probe_label.text())
        self.assertEqual(seen["thread"], "nxmndr-worker-probe")
        self.assertEqual(seen["argv"][0], python)
        self.assertIn("NumPy 2.4.3", dlg.worker_probe_label.text())

    def test_worker_errors_are_surfaced(self):
        from nxmndr_qgis.runtime import WorkerError
        from nxmndr_qgis.runtime.qt import SupervisorSignals

        signals = SupervisorSignals()
        dlg = self.dialog(worker_signals=signals)
        signals.stateChanged.emit("failed", WorkerError("startup_failed", "The worker failed to start: boom",
                                                        details="Traceback tail"))
        self.assertIn("failed", dlg.worker_state_label.text())
        self.assertIn("The worker failed to start: boom", dlg.worker_state_label.text())
        self.assertIn("Traceback tail", dlg.worker_state_label.text())


@unittest.skipUnless(HAVE_QGIS and os.environ.get("NXMNDR_TEST_WORKER_PYTHON"),
                     "needs QGIS's Python and NXMNDR_TEST_WORKER_PYTHON")
class RealWorkerProbeTest(_DialogCase):
    """The Test worker button against a real worker environment (from source)."""

    def test_real_probe(self):
        dlg = self.dialog()
        dlg.worker_python_edit.setText(os.environ["NXMNDR_TEST_WORKER_PYTHON"])
        dlg.worker_source_edit.setText(support.WORKER_SRC)
        dlg.test_worker_button.click()
        self.assertTrue(spin(lambda: dlg.test_worker_button.isEnabled(), 90.0))
        self.assertTrue(dlg.worker_probe_label.text().startswith("Worker environment"),
                        dlg.worker_probe_label.text())


if __name__ == "__main__":
    unittest.main()
