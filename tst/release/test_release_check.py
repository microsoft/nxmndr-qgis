# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""scripts/release_check.py, scripts/refresh_wire_wheel.py and scripts/build_plugin_zip.py.

Each gate passes on this checkout and fails on a copy with the defect it guards
against, so none of them is vacuous. Offline; the rebuild case needs ``--backend-root``
pointing into a git checkout of the backend.
"""

import os
import subprocess
import sys
import zipfile

import pytest

from _harness_plugin import missing_prerequisite
from _release_support import REPO, copy_repo, run_script, statuses


def check(*args):
    result = run_script("release_check.py", *args)
    return result, statuses(result.stdout)


def test_this_checkout_passes_the_offline_gates():
    result, found = check()
    assert result.returncode == 0, result.stdout + result.stderr
    for gate in ("wire-wheel", "metadata", "host-manifests", "qt-imports", "numpy-shims", "ui-placeholders"):
        assert found[gate][0] == "PASS", result.stdout


def test_a_changed_wheel_fails(tmp_path):
    root = copy_repo(str(tmp_path))
    wheel = next(n for n in os.listdir(os.path.join(root, "wheels")) if n.endswith(".whl"))
    with open(os.path.join(root, "wheels", wheel), "ab") as fh:
        fh.write(b"\0")
    result, found = check("--root", root)
    assert result.returncode == 1
    assert found["wire-wheel"] == ["FAIL"]
    assert "sha256" in result.stdout


def test_requirements_host_must_name_the_wheel(tmp_path):
    root = copy_repo(str(tmp_path))
    path = os.path.join(root, "requirements-host.txt")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text.replace("wheels/nxmndr_wire-", "wheels/old/nxmndr_wire-"))
    result, found = check("--root", root)
    assert found["wire-wheel"] == ["FAIL"], result.stdout


def test_metadata_range_is_the_decided_one(tmp_path):
    root = copy_repo(str(tmp_path))
    path = os.path.join(root, "metadata.txt")
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text.replace("qgisMinimumVersion=3.40", "qgisMinimumVersion=3.22"))
    result, found = check("--root", root)
    assert found["metadata"][0] == "FAIL", result.stdout


def test_a_direct_pyqt_import_fails(tmp_path):
    root = copy_repo(str(tmp_path))
    with open(os.path.join(root, "src", "widgets", "_release_probe.py"), "w", encoding="utf-8") as fh:
        fh.write("from PyQt5.QtCore import QTimer\n")
    result, found = check("--root", root)
    assert result.returncode == 1
    assert found["qt-imports"] == ["FAIL"]
    assert "_release_probe.py:1" in result.stdout


def test_a_numpy_abi_shim_fails(tmp_path):
    root = copy_repo(str(tmp_path))
    with open(os.path.join(root, "worker", "nxmndr_worker", "_release_probe.py"), "w", encoding="utf-8") as fh:
        fh.write("import sys, numpy\nsys.modules['numpy._core'] = numpy.core\n")
    result, found = check("--root", root)
    assert result.returncode == 1
    assert found["numpy-shims"] == ["FAIL"], result.stdout


def test_placeholder_text_in_the_ui_fails(tmp_path):
    # CONTRACTS.md decision 45: the segmentation panel's "Coming Soon" button and "Unavailable: ..."
    # reason are what this gate stops; a message box reporting what happened is not a placeholder.
    root = copy_repo(str(tmp_path))
    with open(os.path.join(root, "src", "widgets", "_release_probe.py"), "w", encoding="utf-8") as fh:
        fh.write(
            "from qgis.PyQt.QtWidgets import QMessageBox, QPushButton\n"
            "REASON = \"Unavailable: this needs a design\"\n"
            "def build(parent):\n"
            "    button = QPushButton(\"Coming Soon\", parent)\n"
            "    button.setToolTip(REASON)\n"
            "    QMessageBox.warning(parent, \"Layer unavailable\", \"The layer is not in the project.\")\n"
            "    QMessageBox.information(parent, \"Segmentation\", \"This mode is under development.\")\n"
        )
    result, found = check("--root", root)
    assert result.returncode == 1
    assert found["ui-placeholders"] == ["FAIL"], result.stdout
    for line in ("_release_probe.py:4", "_release_probe.py:5", "_release_probe.py:7"):
        assert line in result.stdout, (line, result.stdout)
    assert "_release_probe.py:6" not in result.stdout, result.stdout


def test_ml_runtime_in_a_host_manifest_fails(tmp_path):
    root = copy_repo(str(tmp_path))
    with open(os.path.join(root, "requirements-host.txt"), "a", encoding="utf-8") as fh:
        fh.write("torch==2.11.0\n")
    result, found = check("--root", root)
    assert found["host-manifests"] == ["FAIL"], result.stdout
    assert "torch (requirements-host.txt)" in result.stdout


def test_plugin_zip_layout(tmp_path):
    built = run_script("build_plugin_zip.py", "--out", str(tmp_path))
    assert built.returncode == 0, built.stderr
    archive = built.stdout.strip().splitlines()[-1]
    result, found = check("--zip", archive)
    assert found["plugin-zip"] == ["PASS"], result.stdout
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert "nxmndr_qgis/metadata.txt" in names
    assert "nxmndr_qgis/widgets/model_source_selector.py" in names
    assert "nxmndr_qgis/worker/locks/macos-arm64-cp312.txt" in names
    assert not any("__pycache__" in n or n.startswith("nxmndr_qgis/docs/") for n in names)

    polluted = str(tmp_path / "polluted.zip")
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(polluted, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        dst.writestr("nxmndr_qgis/__pycache__/ui.cpython-312.pyc", b"")
    result, found = check("--zip", polluted)
    assert found["plugin-zip"] == ["FAIL"], result.stdout


def _backend_checkout(config):
    backend = config.getoption("--backend-root")
    if not backend:
        missing_prerequisite(config, "needs --backend-root (the matched backend checkout's nxmndr directory)")
    probe = subprocess.run(["git", "-C", backend, "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if probe.returncode != 0:
        missing_prerequisite(config, f"--backend-root {backend} is not inside a git checkout")
    # A shallow clone grafts its oldest commit, which then "touches" every wire input, so the rebuild
    # takes SOURCE_DATE_EPOCH from the wrong commit and cannot reproduce the recorded sha256 (seen as
    # 9081bd81... against 290dfe34... with actions/checkout's default depth 1, qgis-headless run
    # 36401732142; the same shallow clone gives 9081bd81... on macOS too).
    shallow = subprocess.run(["git", "-C", backend, "rev-parse", "--is-shallow-repository"], capture_output=True,
                             text=True).stdout.strip()
    if shallow == "true":
        missing_prerequisite(config, f"--backend-root {backend} is a shallow clone: the wire rebuild needs the "
                             "backend's history (clone it in full, e.g. actions/checkout fetch-depth: 0)")
    return backend


def test_recorded_backend_commit_and_rebuild(request):
    backend = _backend_checkout(request.config)
    import refresh_wire_wheel

    recorded = refresh_wire_wheel.read_provenance(os.path.join(REPO, "wheels", "PROVENANCE.txt"))
    commit = recorded["backend_commit"]
    have = subprocess.run(["git", "-C", backend, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
    if have.returncode != 0:
        missing_prerequisite(request.config, f"backend checkout lacks the recorded commit {commit}")
    parent = subprocess.run(["git", "-C", backend, "rev-parse", f"{commit}~1"], capture_output=True, text=True)
    result, found = check("--backend", backend, "--ref", parent.stdout.strip())
    assert found["wire-backend"] == ["FAIL"], result.stdout

    setuptools_version = subprocess.run([sys.executable, "-c", "import setuptools; print(setuptools.__version__)"],
                                        capture_output=True, text=True).stdout.strip()
    if setuptools_version != recorded["builder_setuptools"]:
        pytest.skip(f"setuptools {setuptools_version} here, the wheel was built with {recorded['builder_setuptools']}")
    result, found = check("--backend", backend, "--ref", commit, "--rebuild")
    assert found["wire-backend"] == ["PASS"], result.stdout
    assert "reproduces the sha256" in result.stdout
