# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""scripts/release_check.py, scripts/refresh_wire_wheel.py and scripts/build_plugin_zip.py.

Each gate passes on this checkout and fails on a copy with the defect it guards
against, so none of them is vacuous. Offline (the ``--fetch`` check downloads from a
loopback server in this process); the backend cases need ``--backend-root`` pointing
into a git checkout of the matched backend, and the rebuilds also need the setuptools
refresh_wire_wheel.py pins.
"""

import os
import re
import subprocess
import sys
import zipfile

import pytest

from _harness_plugin import missing_prerequisite
from _release_support import REPO, copy_repo, fake_wire_wheel, run_script, serve, statuses


def check(*args):
    result = run_script("release_check.py", *args)
    return result, statuses(result.stdout)


def test_this_checkout_passes_the_offline_gates():
    result, found = check()
    assert result.returncode == 0, result.stdout + result.stderr
    for gate in ("wire-wheel", "tracked-binaries", "metadata", "host-manifests", "qt-imports", "numpy-shims",
                 "ui-placeholders"):
        assert found[gate][0] == "PASS", result.stdout


def _edit_requirements(root, edit):
    path = os.path.join(root, "requirements-host.txt")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(edit(text))


@pytest.mark.parametrize("edit, message", [
    # the tag does not follow the version in the wheel's name
    (lambda t: re.sub(r"/download/nxmndr-wire-[^/]+/", "/download/nxmndr-wire-0.0.1/", t), "is not the release asset url"),
    # another repository
    (lambda t: t.replace("github.com/microsoft/nxmndr-qgis/", "github.com/someone/nxmndr-qgis/"), "is not the release asset url"),
    # no sha256 for pip to check
    (lambda t: re.sub(r"#sha256=[0-9a-f]{64}", "", t), "is not 'nxmndr-wire @ https://...#sha256=<hex>'"),
    # two lines, or none
    (lambda t: t + "nxmndr-wire==0.2.0\n", "has 2 nxmndr-wire lines"),
    (lambda t: re.sub(r"^nxmndr-wire @ .*\n", "", t, flags=re.M), "has 0 nxmndr-wire lines"),
])
def test_a_wrong_wire_line_fails(tmp_path, edit, message):
    root = copy_repo(str(tmp_path))
    _edit_requirements(root, edit)
    result, found = check("--root", root)
    assert result.returncode == 1
    assert found["wire-wheel"] == ["FAIL"], result.stdout
    assert message in result.stdout


def test_a_tracked_binary_fails(tmp_path):
    root = copy_repo(str(tmp_path / "repo"))
    if subprocess.run(["git", "-C", root, "rev-parse"], capture_output=True).returncode != 0:
        result, found = check("--root", root)
        assert found["tracked-binaries"] == ["SKIP"], result.stdout
    with open(os.path.join(root, "src", "icon.png"), "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    for cmd in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", "-C", root, *cmd], check=True, capture_output=True)
    result, found = check("--root", root)
    assert result.returncode == 1
    assert found["tracked-binaries"] == ["FAIL"], result.stdout
    assert "src/icon.png" in result.stdout
    # Deleted on disk but still staged: git still tracks it, so the check reads the index, not the file.
    os.remove(os.path.join(root, "src", "icon.png"))
    result, found = check("--root", root)
    assert found["tracked-binaries"] == ["FAIL"], result.stdout
    assert "src/icon.png" in result.stdout
    subprocess.run(["git", "-C", root, "add", "-A"], check=True, capture_output=True)
    result, found = check("--root", root)
    assert found["tracked-binaries"] == ["PASS"], result.stdout


def test_fetch_compares_the_published_asset(tmp_path):
    import refresh_wire_wheel
    import release_check

    wheel = "nxmndr_wire-0.1.0-py3-none-any.whl"
    site = tmp_path / "site" / "nxmndr-wire-0.1.0"
    site.mkdir(parents=True)
    published = fake_wire_wheel(str(site / wheel), b"published")
    digest = refresh_wire_wheel.sha256(published)
    seen = []

    def report(status, gate, detail):
        seen.append((status, gate, detail))

    with serve(str(tmp_path / "site")) as base:
        url = f"{base}/nxmndr-wire-0.1.0/{wheel}"
        for recorded, status, text in (({"url": url, "sha256": digest}, "PASS", "downloads with the recorded sha256"),
                                       ({"url": url, "sha256": "0" * 64}, "FAIL", "Expected sha256 " + "0" * 64),
                                       ({"url": url.replace("nxmndr-wire-0.1.0", "missing"), "sha256": digest}, "FAIL",
                                        "404")):
            seen.clear()
            release_check.check_wire_asset(recorded, True, sys.executable, report)
            assert [(s, g) for s, g, _ in seen] == [(status, "wire-asset")], seen
            assert text in seen[0][2], seen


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
    # No placeholder UI: the segmentation panel's "Coming Soon" button and "Unavailable: ..."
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
    return backend


def _builder_or_skip():
    import refresh_wire_wheel

    found = subprocess.run([sys.executable, "-c", "import setuptools; print(setuptools.__version__)"],
                           capture_output=True, text=True).stdout.strip()
    if found != refresh_wire_wheel.BUILDER_SETUPTOOLS:
        pytest.skip(f"setuptools {found} here, the wheel is built with {refresh_wire_wheel.BUILDER_SETUPTOOLS}")


def test_the_matched_backend_rebuilds_the_recorded_wheel(request):
    backend = _backend_checkout(request.config)
    _builder_or_skip()
    result, found = check("--backend", backend, "--ref", "HEAD", "--rebuild")
    assert found["wire-backend"] == ["PASS"], result.stdout
    assert "a build reproduces the recorded sha256" in result.stdout


def test_a_backend_of_another_version_fails(request, tmp_path):
    backend = _backend_checkout(request.config)
    root = copy_repo(str(tmp_path / "repo"))
    _edit_requirements(root, lambda t: re.sub(r"nxmndr-wire-([^/]+)/nxmndr_wire-\1-", "nxmndr-wire-9.9.9/nxmndr_wire-9.9.9-", t))
    result, found = check("--root", root, "--backend", backend, "--ref", "HEAD")
    assert found["wire-wheel"] == ["PASS"], result.stdout
    assert found["wire-backend"] == ["FAIL"], result.stdout
    assert "names nxmndr-wire 9.9.9" in result.stdout


def test_refresh_no_write_only_builds(request, tmp_path):
    backend = _backend_checkout(request.config)
    _builder_or_skip()
    import refresh_wire_wheel

    path = os.path.join(REPO, "requirements-host.txt")
    with open(path, "rb") as fh:
        before = fh.read()
    recorded = refresh_wire_wheel.read_requirement(path)
    built = run_script("refresh_wire_wheel.py", "--backend", backend, "--ref", "HEAD", "--out", str(tmp_path / "wire"),
                       "--no-write")
    assert built.returncode == 0, built.stdout + built.stderr
    with open(path, "rb") as fh:
        assert fh.read() == before
    assert os.listdir(tmp_path / "wire") == [recorded["wheel"]]
    assert f"sha256             : {recorded['sha256']}" in built.stdout
    assert "gh release" not in built.stdout


def test_the_wheel_bytes_do_not_depend_on_file_modes_or_the_platform(tmp_path):
    """setuptools copies each file's mode and the zip creator from the build machine (umask,
    Python version, Windows); refresh_wire_wheel.normalize_wheel makes them fixed."""

    import stat

    import refresh_wire_wheel

    def wheel(path, mode, creator):
        with zipfile.ZipFile(path, "w") as zf:
            for name, data in (("nxmndr/__init__.py", b"x = 1\n"), ("nxmndr_wire-0.1.0.dist-info/METADATA", b"Name: x\n"),
                               ("nxmndr_wire-0.1.0.dist-info/RECORD", b"")):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = creator
                info.external_attr = (stat.S_IFREG | mode) << 16
                zf.writestr(info, data)
        return str(path)

    built = [wheel(tmp_path / f"in{i}.whl", mode, creator) for i, (mode, creator) in enumerate(((0o644, 3), (0o664, 3), (0o666, 0)))]
    assert len({refresh_wire_wheel.sha256(p) for p in built}) == 3
    out = []
    for i, path in enumerate(built):
        refresh_wire_wheel.normalize_wheel(path, str(tmp_path / f"out{i}.whl"))
        out.append(str(tmp_path / f"out{i}.whl"))
    assert len({refresh_wire_wheel.sha256(p) for p in out}) == 1
    with zipfile.ZipFile(out[0]) as zf:
        modes = {i.filename: (i.external_attr >> 16, i.create_system) for i in zf.infolist()}
    assert modes["nxmndr/__init__.py"] == (stat.S_IFREG | 0o644, 3)
    assert modes["nxmndr_wire-0.1.0.dist-info/RECORD"] == (stat.S_IFREG | 0o664, 3)
