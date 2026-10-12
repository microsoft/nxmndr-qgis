# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Rebuild the nxmndr-wire wheel in wheels/ from a backend commit and record its provenance.

    python scripts/refresh_wire_wheel.py --backend <backend checkout>/nxmndr [--ref <commit>] [--python <builder>]

nxmndr-wire is the host-side part of the backend: the gRPC client, the generated
stubs and the tensor-bundle codec, with no ML runtime. scripts/install_host_deps.py
installs it from wheels/ into the host-deps directory; requirements-host.txt names it
by relative path. This script:

1. resolves ``--ref`` (default HEAD) in the backend repository to a full commit;
2. exports that commit with ``git archive``, so uncommitted edits in the backend
   working tree cannot reach the wheel;
3. sets SOURCE_DATE_EPOCH to the commit time of the last commit at or before it that
   touched the wire inputs (``wire/`` and the ``WIRE_FILES`` of
   ``wire/build_wire_dist.py``), so the same commit and the same builder give the
   same bytes;
4. runs the backend's ``wire/build_wire_dist.py`` with ``--python`` (it needs setuptools);
5. replaces ``wheels/nxmndr_wire-*.whl``, writes ``wheels/PROVENANCE.txt`` and points the
   wheel line of ``requirements-host.txt`` at the new file.

scripts/release_check.py compares the wheel's sha256 and the recorded backend commit;
the version string alone cannot tell two backend commits apart. The builder's
setuptools version is recorded because another setuptools writes other wheel metadata
and therefore another sha256. Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WHEELS = os.path.join(ROOT, "wheels")
PROVENANCE = os.path.join(WHEELS, "PROVENANCE.txt")
REQUIREMENTS = os.path.join(ROOT, "requirements-host.txt")
WHEEL_GLOB = re.compile(r"^nxmndr_wire-[^/]+\.whl$")
REQUIREMENT_LINE = re.compile(r"^wheels/nxmndr_wire-[^/\s]+\.whl$")
PROVENANCE_KEYS = (
    "wheel",
    "sha256",
    "version",
    "backend_commit",
    "wire_inputs_commit",
    "source_date_epoch",
    "builder_python",
    "builder_setuptools",
)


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


def wire_files(build_script: str) -> list:
    """``WIRE_FILES`` of build_wire_dist.py, read with ast (backend code is not executed here)."""

    with open(build_script, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=build_script)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "WIRE_FILES" for t in node.targets):
            return [ast.literal_eval(elt) for elt in node.value.elts]
    raise ValueError(f"{build_script}: no WIRE_FILES")


def read_provenance(path: str = PROVENANCE) -> dict:
    values = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


def write_provenance(values: dict, path: str = PROVENANCE) -> None:
    lines = [
        "# nxmndr-wire wheel provenance. Written by scripts/refresh_wire_wheel.py and checked by",
        "# scripts/release_check.py; do not edit by hand.",
    ]
    lines += [f"{key} = {values[key]}" for key in PROVENANCE_KEYS]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def requirement_lines(path: str = REQUIREMENTS) -> list:
    with open(path, encoding="utf-8") as fh:
        return [line.strip() for line in fh if REQUIREMENT_LINE.match(line.strip())]


def set_requirement_line(wheel: str, path: str = REQUIREMENTS) -> None:
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    new = f"wheels/{wheel}"
    if any(REQUIREMENT_LINE.match(line.strip()) for line in lines):
        lines = [new if REQUIREMENT_LINE.match(line.strip()) else line for line in lines]
    else:
        lines.append(new)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def build(backend: str, ref: str, python: str, out_dir: str) -> dict:
    """Build the wheel for ``ref`` into ``out_dir``; return its provenance (``path`` included)."""

    backend = os.path.abspath(backend)
    top = git(backend, "rev-parse", "--show-toplevel")
    prefix = os.path.relpath(os.path.realpath(backend), os.path.realpath(top)).replace(os.sep, "/")
    commit = git(top, "rev-parse", "--verify", f"{ref}^{{commit}}")
    with tempfile.TemporaryDirectory(prefix="nxmndr-wire-export-") as tmp:
        archive = subprocess.run(["git", "-C", top, "archive", "--format=tar", commit, prefix],
                                 check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            if sys.version_info >= (3, 12):
                tar.extractall(tmp, filter="data")
            else:
                tar.extractall(tmp)
        project = os.path.join(tmp, prefix)
        script = os.path.join(project, "wire", "build_wire_dist.py")
        inputs = [f"{prefix}/wire"] + [f"{prefix}/src/{rel}" for rel in wire_files(script)]
        stamp = git(top, "log", "-1", "--format=%H %ct", commit, "--", *inputs).split()
        if len(stamp) != 2:
            raise SystemExit(f"error: no commit at or before {commit} touches the wire inputs")
        inputs_commit, epoch = stamp
        env = dict(os.environ, SOURCE_DATE_EPOCH=epoch, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([python, script, "--out", out_dir], env=env, capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"error: build_wire_dist.py failed:\n{result.stdout}\n{result.stderr}")
        wheel_path = result.stdout.strip().splitlines()[-1]
    probe = subprocess.run(
        [python, "-c", "import platform, setuptools; print(platform.python_version(), setuptools.__version__)"],
        check=True, capture_output=True, text=True).stdout.split()
    return {
        "path": wheel_path,
        "wheel": os.path.basename(wheel_path),
        "sha256": sha256(wheel_path),
        "version": wheel_version(wheel_path),
        "backend_commit": commit,
        "wire_inputs_commit": inputs_commit,
        "source_date_epoch": epoch,
        "builder_python": probe[0],
        "builder_setuptools": probe[1],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", required=True,
                        help="the nxmndr project directory in a backend git checkout (it holds wire/build_wire_dist.py)")
    parser.add_argument("--ref", default="HEAD", help="backend commit to build (default HEAD)")
    parser.add_argument("--python", default=sys.executable, help="interpreter that runs the build (needs setuptools)")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="nxmndr-wire-out-") as out:
        info = build(args.backend, args.ref, args.python, out)
        os.makedirs(WHEELS, exist_ok=True)
        for name in os.listdir(WHEELS):
            if WHEEL_GLOB.match(name):
                os.remove(os.path.join(WHEELS, name))
        shutil.copy2(info["path"], os.path.join(WHEELS, info["wheel"]))
    write_provenance(info)
    set_requirement_line(info["wheel"])
    for key in PROVENANCE_KEYS:
        print(f"{key:<19}: {info[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
