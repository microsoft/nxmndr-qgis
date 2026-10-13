# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Settings > Runtime worker setup, run under QGIS's Python (offscreen) by test_release_runtime_setup.py.

    QT_QPA_PLATFORM=offscreen arch -arm64 /Applications/QGIS.app/Contents/MacOS/python -B \\
        tst/release/_release_dialog_case.py <work dir> <base python>

QSettings go to <work dir>; credentials to an in-memory store (the QGIS authentication
database is never opened). The installer is a stand-in script run by <base python>,
exactly as the dialog runs the real one. Prints one JSON line with the observations.
"""

import json
import os
import sys
import time
import types
from unittest import mock

WORK, BASE = sys.argv[1], sys.argv[2]
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(REPO, "src")
package = types.ModuleType("nxmndr_qgis")
package.__path__ = [SRC]
sys.modules["nxmndr_qgis"] = package

from qgis.PyQt.QtCore import QCoreApplication, QSettings  # noqa: E402

for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
    QSettings.setPath(QSettings.Format.IniFormat, scope, os.path.join(WORK, "settings"))
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QCoreApplication.setOrganizationName("nxmndr-release-test")

from qgis.PyQt.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from nxmndr_qgis.cloud import CredentialVault, MemoryStore  # noqa: E402
from nxmndr_qgis.plugin_settings import PluginSettings  # noqa: E402
from nxmndr_qgis.widgets import plugin_settings_dialog as dialog_mod  # noqa: E402

out = {}
vault = CredentialVault({"memory": MemoryStore()}, "memory")

# Where the dialog finds the installer: next to src/ in this checkout, inside the plugin
# directory in an installed zip.
out["installer_in_checkout"] = dialog_mod.worker_installer_path()
zip_like = os.path.join(WORK, "plugins", "nxmndr_qgis")
os.makedirs(os.path.join(zip_like, "worker"))
open(os.path.join(zip_like, "worker", "install_worker_env.py"), "w").close()
out["installer_in_zip_layout"] = dialog_mod.worker_installer_path(zip_like)
out["installer_absent"] = dialog_mod.worker_installer_path(os.path.join(WORK, "plugins"))
out["command"] = dialog_mod.worker_setup_command("/i/install_worker_env.py", "/b/python3.12", "/s/nxmndr")

# A stand-in installer: records its argv and environment, prints the real installer's last line.
fake = os.path.join(WORK, "fake_installer.py")
record = os.path.join(WORK, "fake_installer.json")
with open(fake, "w") as fh:
    fh.write(
        "import json, os, sys\n"
        f"json.dump({{'argv': sys.argv, 'pythonpath': os.environ.get('PYTHONPATH'),"
        f" 'pythonhome': os.environ.get('PYTHONHOME')}}, open({record!r}, 'w'))\n"
        "print('$ creating the environment')\n"
        "print('Worker Python: /fake/worker-env/bin/python')\n"
    )

with mock.patch.object(dialog_mod, "QMessageBox"), mock.patch.object(dialog_mod, "worker_installer_path",
                                                                     return_value=fake):
    settings = PluginSettings(credential_vault=vault)
    dialog = dialog_mod.PluginSettingsDialog(settings=settings)
    out["tabs"] = [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())]
    out["button_enabled"] = dialog.setup_worker_button.isEnabled()
    dialog.setup_base_python_edit.setText(BASE)
    dialog.setup_nxmndr_edit.setText(WORK)
    dialog._handle_setup_worker()
    deadline = time.monotonic() + 60
    while dialog._setup_process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    out["worker_python"] = dialog.worker_python_edit.text()
    out["status"] = dialog.setup_worker_status.text()
    out["log"] = dialog.setup_worker_log.toPlainText()
    dialog.proxy_radio.setChecked(True)  # a complete Quick Labels configuration, so OK saves
    dialog.proxy_host_edit.setText("http://127.0.0.1:9")
    dialog.accept()
    out["accept_warnings"] = [str(c) for c in dialog_mod.QMessageBox.warning.call_args_list]
    out["saved_nxmndr_source"] = PluginSettings(credential_vault=vault).nxmndr_library_path()
    out["saved_worker_python"] = PluginSettings(credential_vault=vault).runtime_settings().worker_python
with open(record) as fh:
    out["installer_run"] = json.load(fh)
print(json.dumps(out))
