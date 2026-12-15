# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""scripts/install_host_deps.py: where nxmndr-wire comes from and the sha256 that guards it.

The wheel is a GitHub release asset; requirements-host.txt names it by url with its sha256,
which pip checks. ``--wire-wheel`` swaps the url for a local file and keeps the sha256.
Offline: pip installs with --no-index from local files, downloads go to a loopback server
in this process, and the wheels are small fakes pip accepts.
"""

import importlib.util
import os
import subprocess
import sys

from _release_support import REPO, fake_wire_wheel, serve


def _installer(tmp_path, requirements_text):
    spec = importlib.util.spec_from_file_location("install_host_deps", os.path.join(REPO, "scripts", "install_host_deps.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "requirements-host.txt"
    path.write_text(requirements_text, encoding="utf-8")
    module.REQUIREMENTS = str(path)
    return module


def _sha256(path):
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import refresh_wire_wheel

    return refresh_wire_wheel.sha256(path)


def _pip_install(tmp_path, lines):
    req = tmp_path / "req.txt"
    req.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check",
                           "--target", str(tmp_path / "target"), "-r", str(req)], capture_output=True, text=True)


def test_without_wire_wheel_the_lines_are_the_file_as_written(tmp_path):
    text = "grpcio==1.78.0\nnxmndr-wire @ https://example.invalid/x/nxmndr_wire-0.1.0-py3-none-any.whl#sha256=" + "a" * 64 + "\n"
    installer = _installer(tmp_path, text)
    assert installer.requirement_lines() == text.splitlines()
    assert installer.wire_url() == "https://example.invalid/x/nxmndr_wire-0.1.0-py3-none-any.whl"


def test_a_local_wire_wheel_replaces_the_url_and_keeps_the_sha256(tmp_path):
    local = fake_wire_wheel(str(tmp_path / "nxmndr_wire-0.1.0-py3-none-any.whl"), b"published")
    digest = _sha256(local)
    installer = _installer(tmp_path, "grpcio==1.78.0\nnxmndr-wire @ https://example.invalid/x/"
                           f"nxmndr_wire-0.1.0-py3-none-any.whl#sha256={digest}\n")
    lines = installer.requirement_lines(local)
    assert lines[0] == "grpcio==1.78.0"
    assert lines[1] == f"nxmndr-wire @ file://{os.path.abspath(local)}#sha256={digest}"
    installed = _pip_install(tmp_path, lines[1:])
    assert installed.returncode == 0, installed.stdout + installed.stderr
    assert os.path.isdir(tmp_path / "target" / "nxmndr_wire-0.1.0.dist-info")


def test_a_local_copy_with_another_sha256_is_refused(tmp_path):
    published = fake_wire_wheel(str(tmp_path / "published.whl"), b"published")
    tampered = fake_wire_wheel(str(tmp_path / "nxmndr_wire-0.1.0-py3-none-any.whl"), b"tampered")
    installer = _installer(tmp_path, "nxmndr-wire @ https://example.invalid/x/nxmndr_wire-0.1.0-py3-none-any.whl"
                           f"#sha256={_sha256(published)}\n")
    installed = _pip_install(tmp_path, installer.requirement_lines(tampered))
    assert installed.returncode != 0
    assert "DO NOT MATCH THE HASHES" in installed.stdout + installed.stderr
    assert not (tmp_path / "target" / "nxmndr_wire-0.1.0.dist-info").exists()


def test_a_missing_wire_wheel_file_stops_before_pip(tmp_path, capsys):
    installer = _installer(tmp_path, "grpcio==1.78.0\n")
    assert installer.main(["--wire-wheel", str(tmp_path / "missing.whl")]) == 2
    assert "no such file" in capsys.readouterr().err


def test_a_failed_download_names_the_url_and_the_offline_route(tmp_path, monkeypatch, capsys):
    (tmp_path / "site").mkdir()
    with serve(str(tmp_path / "site")) as base:
        url = f"{base}/nxmndr-wire-0.1.0/nxmndr_wire-0.1.0-py3-none-any.whl"
        installer = _installer(tmp_path, f"nxmndr-wire @ {url}#sha256={'0' * 64}\n")
        monkeypatch.setenv("NXMNDR_HOST_DEPS_DIR", str(tmp_path / "host-deps"))
        assert installer.main([]) != 0
    err = capsys.readouterr().err
    assert url in err and "--wire-wheel" in err, err
