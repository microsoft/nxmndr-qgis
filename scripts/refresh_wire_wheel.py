# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Build the nxmndr-wire wheel from a backend commit and name it in requirements-host.txt.

    python scripts/refresh_wire_wheel.py --backend <backend checkout>/nxmndr [--ref <commit>]
                                         [--python <builder>] [--out <dir>] [--no-write]

nxmndr-wire is the host-side part of the backend: the gRPC client, the generated
stubs and the tensor-bundle codec, with no ML runtime. It is not kept in this
repository. It is a GitHub release asset of microsoft/nxmndr-qgis, tag
``nxmndr-wire-<version>``, and requirements-host.txt names it by url with its sha256:

    nxmndr-wire @ https://github.com/microsoft/nxmndr-qgis/releases/download/<tag>/<wheel>#sha256=<hex>

pip checks that sha256 when scripts/install_host_deps.py installs the line. This script:

1. resolves ``--ref`` (default HEAD) in the backend repository to a full commit and
   exports it with ``git archive`` (line endings as committed, whatever core.autocrlf
   says), so uncommitted edits cannot reach the wheel;
2. runs the backend's ``wire/build_wire_dist.py`` with ``--python`` (it needs exactly
   setuptools ``BUILDER_SETUPTOOLS``: another version writes other metadata, so other
   bytes) and ``SOURCE_DATE_EPOCH`` fixed at 1980-01-01, the earliest zip date, then
   rewrites the zip entries with fixed permissions (0644; RECORD 0664, as the wheel
   writer stamps it) and a Unix creator, which setuptools otherwise takes from the
   file system (umask, Python version); so the bytes do not depend on those or on the
   commit that holds the sources. Windows (CRLF METADATA) and zlib-ng builds still differ;
3. writes the wheel to ``--out`` (default build/wire/) and, unless ``--no-write``, the
   url and sha256 line of requirements-host.txt, then prints the gh command that
   publishes the release.

The wheel's version is the backend's ``nxmndr.__version__``. Sources that changed under
an unchanged version are refused: a published release asset never changes, so the
backend version must be bumped first. scripts/release_check.py checks the line, and with
``--rebuild`` that a build of the matched backend commit has the recorded sha256.
Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REQUIREMENTS = os.path.join(ROOT, "requirements-host.txt")
RELEASE_REPOSITORY = "microsoft/nxmndr-qgis"
SOURCE_DATE_EPOCH = "315532800"  # 1980-01-01T00:00:00Z
BUILDER_SETUPTOOLS = "81.0.0"
REQUIREMENT_LINE = re.compile(r"^nxmndr-wire @ (?P<url>https://\S+?)#sha256=(?P<sha256>[0-9a-f]{64})$")
WHEEL_NAME = re.compile(r"^nxmndr_wire-(?P<version>[^-/]+)-py3-none-any\.whl$")


def git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout.strip()


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wheel_version(path: str) -> str:
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
        for line in zf.read(name).decode("utf-8").splitlines():
            if line.startswith("Version:"):
                return line.split(":", 1)[1].strip()
    raise ValueError(f"{path}: no Version in METADATA")


def release_tag(version: str) -> str:
    return f"nxmndr-wire-{version}"


def asset_url(wheel: str, version: str) -> str:
    return f"https://github.com/{RELEASE_REPOSITORY}/releases/download/{release_tag(version)}/{wheel}"


def requirement_line(wheel: str, version: str, digest: str) -> str:
    return f"nxmndr-wire @ {asset_url(wheel, version)}#sha256={digest}"


def read_requirement(path: str = REQUIREMENTS) -> dict:
    """The nxmndr-wire line of requirements-host.txt as url, sha256, wheel, version and tag.

    Raises ValueError unless there is exactly one such line, in the form above."""

    with open(path, encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if re.match(r"^\s*nxmndr[-_.]wire\b", line, re.I)]
    if len(lines) != 1:
        raise ValueError(f"{os.path.basename(path)} has {len(lines)} nxmndr-wire lines, expected one")
    match = REQUIREMENT_LINE.match(lines[0])
    if not match:
        raise ValueError(f"nxmndr-wire line {lines[0]!r} is not 'nxmndr-wire @ https://...#sha256=<hex>'")
    url = match["url"]
    wheel = url.rsplit("/", 1)[-1]
    name = WHEEL_NAME.match(wheel)
    if not name:
        raise ValueError(f"nxmndr-wire url {url!r} does not end with nxmndr_wire-<version>-py3-none-any.whl")
    return {"url": url, "sha256": match["sha256"], "wheel": wheel, "version": name["version"],
            "tag": release_tag(name["version"])}


def set_requirement_line(line: str, path: str = REQUIREMENTS) -> None:
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    if any(REQUIREMENT_LINE.match(old.strip()) for old in lines):
        lines = [line if REQUIREMENT_LINE.match(old.strip()) else old for old in lines]
    else:
        lines.append(line)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def normalize_wheel(src: str, dst: str) -> None:
    """Copy wheel ``src`` to ``dst`` with machine-independent zip entry attributes.

    Contents, names, order, dates and compression stay; every entry gets a Unix creator and
    mode 0644, except RECORD, which keeps the 0664 the wheel writer gives it everywhere."""

    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            entry = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            entry.compress_type = info.compress_type
            entry.create_system = 3
            mode = 0o664 if info.filename.endswith(".dist-info/RECORD") else 0o644
            entry.external_attr = (stat.S_IFREG | mode) << 16
            zout.writestr(entry, zin.read(info.filename))


def build(backend: str, ref: str, python: str, out_dir: str) -> dict:
    """Build the wheel for ``ref`` into ``out_dir``; return path, wheel, sha256, version and the commit."""

    probe = subprocess.run(
        [python, "-c", "import platform, setuptools; print(platform.python_version(), setuptools.__version__)"],
        capture_output=True, text=True)
    if probe.returncode != 0:
        raise SystemExit(f"error: {python} cannot import setuptools:\n{probe.stderr}")
    builder_python, builder_setuptools = probe.stdout.split()
    if builder_setuptools != BUILDER_SETUPTOOLS:
        raise SystemExit(f"error: {python} has setuptools {builder_setuptools}; the wheel is built with "
                         f"setuptools {BUILDER_SETUPTOOLS} (another version gives other bytes)")
    backend = os.path.abspath(backend)
    top = git(backend, "rev-parse", "--show-toplevel")
    prefix = os.path.relpath(os.path.realpath(backend), os.path.realpath(top)).replace(os.sep, "/")
    commit = git(top, "rev-parse", "--verify", f"{ref}^{{commit}}")
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nxmndr-wire-export-") as tmp, \
            tempfile.TemporaryDirectory(prefix="nxmndr-wire-out-") as built:
        archive = subprocess.run(["git", "-C", top, "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive",
                                  "--format=tar", commit, prefix], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            if sys.version_info >= (3, 12):
                tar.extractall(tmp, filter="data")
            else:
                tar.extractall(tmp)
        script = os.path.join(tmp, prefix, "wire", "build_wire_dist.py")
        env = dict(os.environ, SOURCE_DATE_EPOCH=SOURCE_DATE_EPOCH, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([python, script, "--out", built], env=env, capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"error: build_wire_dist.py failed:\n{result.stdout}\n{result.stderr}")
        produced = result.stdout.strip().splitlines()[-1]
        wheel_path = os.path.join(out_dir, os.path.basename(produced))
        normalize_wheel(produced, wheel_path)
    return {
        "path": wheel_path,
        "wheel": os.path.basename(wheel_path),
        "sha256": sha256(wheel_path),
        "version": wheel_version(wheel_path),
        "backend_commit": commit,
        "builder_python": builder_python,
        "builder_setuptools": builder_setuptools,
    }


def publish_command(info: dict) -> str:
    version = info["version"]
    notes = (f"The gRPC client, generated stubs and tensor-bundle codec of the nxmndr backend {version}, without "
             f"the ML runtime. scripts/install_host_deps.py installs it into QGIS's Python. sha256: {info['sha256']}")
    return (f"gh release create {release_tag(version)} {info['path']} --repo {RELEASE_REPOSITORY} --target main "
            f"--latest=false --title \"nxmndr-wire {version}\" --notes \"{notes}\"")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", required=True,
                        help="the nxmndr project directory in a backend git checkout (it holds wire/build_wire_dist.py)")
    parser.add_argument("--ref", default="HEAD", help="backend commit to build (default HEAD)")
    parser.add_argument("--python", default=sys.executable,
                        help=f"interpreter that runs the build (needs setuptools {BUILDER_SETUPTOOLS})")
    parser.add_argument("--out", default=os.path.join(ROOT, "build", "wire"), help="output directory (default build/wire/)")
    parser.add_argument("--no-write", action="store_true", help="build only; leave requirements-host.txt as it is")
    args = parser.parse_args(argv)

    info = build(args.backend, args.ref, args.python, os.path.abspath(args.out))
    for key in ("path", "sha256", "version", "backend_commit", "builder_python", "builder_setuptools"):
        print(f"{key:<19}: {info[key]}")
    if args.no_write:
        return 0
    try:
        recorded = read_requirement()
    except ValueError:
        recorded = {}
    if recorded.get("sha256") == info["sha256"]:
        print(f"requirements-host.txt already names this build ({recorded['tag']}); no new release is needed")
        return 0
    if recorded.get("version") == info["version"]:
        print(f"error: the wire sources changed but the version is still {info['version']}, whose release asset "
              f"has sha256 {recorded['sha256']}. Bump nxmndr.__version__ in the backend, then rebuild.",
              file=sys.stderr)
        return 1
    set_requirement_line(requirement_line(info["wheel"], info["version"], info["sha256"]))
    print(f"requirements-host.txt now names {asset_url(info['wheel'], info['version'])}")
    print("publish the release asset before merging:\n  " + publish_command(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
