# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""ui.py: the worker supervisor is created lazily on first local use and stopped at unload.

Chunk 2's wave-1 request [1]. Runs in QGIS's own Python through test_qt_cases.py. The
running-worker case uses chunk 2's stub worker bootstrap (tst/unit/runtime/
_runtime_worker_boot.py --stub: a loopback socket in place of the gRPC service) through a
throwaway worker source directory, so the production launch spec built from Runtime
settings is what starts it.
"""

import os
import stat
import tempfile
import unittest
from unittest import mock

from _qt_support import REPO_ROOT, register_plugin_package

register_plugin_package()

from qgis.testing import start_app  # noqa: E402

APP = start_app()

from qgis.core import QgsApplication, QgsSettings  # noqa: E402
from qgis.gui import QgisInterface, QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402

from nxmndr_qgis.runtime import WorkerLaunchError, WorkerSupervisor  # noqa: E402
from nxmndr_qgis.runtime.settings import SETTINGS_KEYS, SETTINGS_PREFIX  # noqa: E402
from nxmndr_qgis.ui import ModelBrowserUI  # noqa: E402

BOOT = os.path.join(REPO_ROOT, "tst", "unit", "runtime", "_runtime_worker_boot.py")
WORKER_SRC = os.path.join(REPO_ROOT, "worker")


def _set_runtime(**values):
    settings = QgsSettings()
    for name, key in SETTINGS_KEYS.items():
        settings.setValue(f"{SETTINGS_PREFIX}/{key}", values.get(name, ""))


def _make_ui():
    main_window = QMainWindow()
    iface = mock.Mock(spec=QgisInterface)
    iface.mainWindow.return_value = main_window
    iface.mapCanvas.return_value = QgsMapCanvas(main_window)
    ui = ModelBrowserUI(main_window, iface)
    ui._test_keep = (main_window, iface)
    return ui


def _stub_worker_source():
    """A throwaway worker source directory whose run_worker.py starts the stub worker bootstrap."""

    source = tempfile.mkdtemp(prefix="c6-worker-src-")
    with open(os.path.join(source, "run_worker.py"), "w") as fh:
        fh.write(
            "import runpy, sys\n"
            f"sys.argv = [{BOOT!r}, '--worker-src', {WORKER_SRC!r}, '--stub', '--'] + sys.argv[1:]\n"
            f"runpy.run_path({BOOT!r}, run_name='__main__')\n"
        )
    return source


def _message_log_signal():
    """QGIS's message log signal that carries (message, tag, level), selected without a type index.

    ``messageReceived[str, str, Qgis.MessageLevel]`` needs the binding to map a scoped enum in a
    signal signature, which this suite has seen work on PyQt5 only. QGIS 4 has
    ``messageReceivedWithFormat`` (message, tag, level, format), which is not overloaded, and
    deprecates the three-argument ``messageReceived``. Before QGIS 4, the unindexed
    ``messageReceived`` is that three-argument overload, the one QGIS declares before
    ``messageReceived(bool)`` (QGIS 3.44 with PyQt5 binds it so).
    """

    log = QgsApplication.messageLog()
    if hasattr(log, "messageReceivedWithFormat"):
        return log.messageReceivedWithFormat
    return log.messageReceived


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class WorkerSupervisorWiringTest(unittest.TestCase):
    def setUp(self):
        _set_runtime()
        self.addCleanup(_set_runtime)

    def test_not_created_at_init_gui(self):
        ui = _make_ui()
        ui.initGui()
        self.assertIsNone(ui._worker_supervisor)
        ui.unload()
        self.assertIsNone(ui._worker_supervisor)

    def test_created_once_with_a_private_work_dir(self):
        ui = _make_ui()
        sup = ui.worker_supervisor()
        self.assertIsInstance(sup, WorkerSupervisor)
        self.assertIs(ui.worker_supervisor(), sup)
        self.assertEqual(sup.state, "idle")
        work_dir = os.path.join(QgsApplication.qgisSettingsDirPath(), "nxmndr", "worker")
        self.assertTrue(os.path.isdir(work_dir))
        self.assertEqual(stat.S_IMODE(os.stat(work_dir).st_mode), 0o700)
        ui.unload()

    def test_launch_spec_follows_runtime_settings_per_launch(self):
        ui = _make_ui()
        sup = ui.worker_supervisor()
        with self.assertRaises(WorkerLaunchError) as caught:
            sup._spec_factory()
        self.assertEqual(caught.exception.error.kind, "missing_interpreter")
        python = os.environ["C6_STUB_PYTHON"]
        _set_runtime(worker_python=python)
        spec = sup._spec_factory()
        self.assertEqual(spec.program, python)
        self.assertEqual(spec.cwd, os.path.join(QgsApplication.qgisSettingsDirPath(), "nxmndr", "worker"))
        self.assertEqual(spec.args[:6], ("-E", "-s", "-B", "-u", "-m", "nxmndr_worker"))
        ui.unload()

    def test_launch_spec_uses_the_plugin_runtime_settings(self):
        # wave2-chunk-5 [0]: the model cache directory is the Inference tab's local cache directory.
        cache = tempfile.mkdtemp(prefix="c6-cache-")
        _set_runtime(worker_python=os.environ["C6_STUB_PYTHON"])
        ui = _make_ui()
        previous = ui.plugin_settings.local_model_cache_dir()
        ui.plugin_settings.set_local_model_cache_dir(cache)
        self.addCleanup(ui.plugin_settings.set_local_model_cache_dir, previous or None)
        spec = ui.worker_supervisor()._spec_factory()
        index = spec.args.index("--model-cache-dir")
        self.assertEqual(spec.args[index + 1], cache)
        ui.unload()

    def test_settings_dialog_gets_the_worker_and_the_azure_token(self):
        # wave2-chunk-5 [0]
        ui = _make_ui()
        with mock.patch("nxmndr_qgis.ui.PluginSettingsDialog") as dialog_cls:
            dialog_cls.return_value.exec.return_value = 0
            ui.show_settings_dialog()
        kwargs = dialog_cls.call_args.kwargs
        self.assertEqual(kwargs["worker_supervisor"], ui.worker_supervisor)
        self.assertIs(kwargs["worker_signals"], ui.worker_signals())
        self.assertEqual(kwargs["azure_token_provider"], ui.get_azure_token)
        sup = ui.worker_supervisor()
        self.assertIs(sup._listener, ui.worker_signals())  # the dialog follows this supervisor's state
        ui.unload()

    def test_quick_labels_gets_the_worker_supervisor(self):
        # wave2-chunk-5 [0], wave2-chunk-6 [6]
        from qgis.PyQt.QtWidgets import QWidget

        from nxmndr_qgis.widgets import quick_labels_widget

        seen = {}

        def factory(**kwargs):
            seen.update(kwargs)
            return QWidget()

        ui = _make_ui()
        with mock.patch.object(quick_labels_widget, "QuickLabelsWidget", side_effect=factory):
            ui.show_quick_labels_panel()
        self.assertEqual(seen["worker_supervisor"], ui.worker_supervisor)
        self.assertEqual(seen["azure_token_provider"], ui.get_azure_token)
        ui.unload()

    def test_unload_stops_the_supervisor(self):
        ui = _make_ui()
        sup = ui.worker_supervisor()
        with mock.patch.object(sup, "stop", wraps=sup.stop) as stop:
            ui.unload()
        stop.assert_called_once_with()
        self.assertIsNone(ui._worker_supervisor)

    def test_unload_stops_a_running_worker(self):
        _set_runtime(worker_python=os.environ["C6_STUB_PYTHON"], worker_source_dir=_stub_worker_source())
        ui = _make_ui()
        ui.initGui()
        sup = ui.worker_supervisor()
        sup.start()
        self.assertTrue(sup.wait_ready(60), (sup.state, sup.error, sup.stderr_tail()))
        pid = sup.pid
        self.assertTrue(pid and _alive(pid))
        self.assertTrue(sup.endpoint.startswith("127.0.0.1:"))
        ui.unload()
        self.assertIsNone(ui._worker_supervisor)
        self.assertEqual(sup.state, "idle")
        self.assertFalse(_alive(pid), f"worker {pid} still running after unload")

    def test_the_worker_log_reaches_the_qgis_log_panel(self):
        """Every stderr line of the worker, its startup included, goes to the nxmndr tab of QGIS's
        Log Messages panel, so a failed start can be read whole there."""

        received = []

        def sink(message, tag, level, *_format):
            received.append((tag, message))

        signal = _message_log_signal()
        signal.connect(sink)
        self.addCleanup(signal.disconnect, sink)
        _set_runtime(worker_python=os.environ["C6_STUB_PYTHON"], worker_source_dir=_stub_worker_source())
        ui = _make_ui()
        ui.initGui()
        sup = ui.worker_supervisor()
        sup.start()
        self.assertTrue(sup.wait_ready(60), (sup.state, sup.error, sup.stderr_tail()))
        ui.unload()
        worker_lines = [message for tag, message in received if tag == "nxmndr" and "[worker] " in message]
        self.assertTrue(any("nxmndr worker starting" in line for line in worker_lines), received[-20:])


def _fake_login_dialog(key, result):
    """Stands in for OpenAILoginDialog: on exec() it emits ``key`` (when given) and returns ``result``."""

    class FakeLoginDialog:
        instances = []

        def __init__(self, parent=None):
            self.parent = parent
            self.slots = []
            self.token_received = mock.Mock()
            self.token_received.connect.side_effect = self.slots.append
            FakeLoginDialog.instances.append(self)

        def exec(self):
            if key:
                for slot in self.slots:
                    slot(key)
            return result

    return FakeLoginDialog


class OpenAILoginWiringTest(unittest.TestCase):
    """ModelBrowserUI.login_openai, the Settings Authentication tab's Log in to OpenAI."""

    def setUp(self):
        self.ui = _make_ui()
        self.addCleanup(self.ui.unload)
        patcher = mock.patch("nxmndr_qgis.ui.QMessageBox")
        self.message_box = patcher.start()
        self.addCleanup(patcher.stop)

    def login(self, key, result, stored=("vault:ref", True, "")):
        from qgis.PyQt.QtWidgets import QDialog

        dialog_cls = _fake_login_dialog(key, getattr(QDialog.DialogCode, result))
        with mock.patch("nxmndr_qgis.ui.OpenAILoginDialog", dialog_cls), \
                mock.patch.object(self.ui.plugin_settings, "set_openai_api_key", return_value=stored) as store:
            returned = self.ui.login_openai(parent=None)
        self.assertIs(dialog_cls.instances[0].parent, self.ui.main_window)
        return returned, store

    def test_settings_dialog_gets_the_openai_login(self):
        with mock.patch("nxmndr_qgis.ui.PluginSettingsDialog") as dialog_cls:
            dialog_cls.return_value.exec.return_value = 0
            self.ui.show_settings_dialog()
        self.assertEqual(dialog_cls.call_args.kwargs["on_login_openai"], self.ui.login_openai)

    def test_an_accepted_key_is_stored_and_reported(self):
        returned, store = self.login("sk-test-SENTINEL", "Accepted")
        self.assertIs(returned, True)
        store.assert_called_once_with("sk-test-SENTINEL")
        self.message_box.information.assert_called_once_with(self.ui.main_window, "OpenAI Login",
                                                             "OpenAI API key saved.")
        self.message_box.warning.assert_not_called()

    def test_a_session_only_key_is_reported_as_such(self):
        returned, store = self.login("sk-test-SENTINEL", "Accepted", stored=("memory:1", False, "auth db locked"))
        self.assertIs(returned, True)
        store.assert_called_once_with("sk-test-SENTINEL")
        self.message_box.information.assert_not_called()
        (parent, title, text), _ = self.message_box.warning.call_args
        self.assertEqual(title, "OpenAI Login")
        self.assertIn("auth db locked", text)
        self.assertIn("kept for this QGIS session only", text)

    def test_a_dismissed_dialog_stores_nothing(self):
        returned, store = self.login(None, "Rejected")
        self.assertIs(returned, False)
        store.assert_not_called()
        self.message_box.information.assert_not_called()


if __name__ == "__main__":
    unittest.main()
