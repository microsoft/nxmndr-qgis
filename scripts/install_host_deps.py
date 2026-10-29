# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Install nxmndr-qgis host dependencies into QGIS's Python, outside the app bundle.

Run this file with QGIS's OWN Python, so pip resolves wheels for QGIS's interpreter:

    macOS:   /Applications/QGIS.app/Contents/MacOS/python scripts/install_host_deps.py
             (Homebrew casks: QGIS-LTR.app for 3.44, QGIS-final-4_2_2.app for 4.2)
    Linux:   /usr/bin/python3 scripts/install_host_deps.py   (the system python3 QGIS runs)
    Windows: in the OSGeo4W Shell:  python scripts\\install_host_deps.py

    Offline, with the nxmndr-wire wheel downloaded by hand from the url in
    requirements-host.txt:  <QGIS's python> scripts/install_host_deps.py --wire-wheel <file>

It installs requirements-host.txt with ``pip install --target`` into the directory
reported by src/host_deps.py: grpcio, protobuf, typing-extensions and nxmndr-wire (the
gRPC client without the ML runtime). nxmndr-wire is a GitHub release asset, which pip
downloads from the url in requirements-host.txt and checks against the sha256 there;
``--wire-wheel`` installs a local copy under the same check. Then it checks the
installed versions, that the nxmndr package QGIS would import is that wheel, and,
outside macOS, that grpc and protobuf import from there. It never writes into the
QGIS application bundle and never installs NumPy.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import host_deps  # noqa: E402  (single source of truth for the directory)

REQUIREMENTS = os.path.join(ROOT, "requirements-host.txt")
WIRE_LINE_PREFIX = "nxmndr-wire @ "


def requirement_lines(wire_wheel: str = "") -> list:
    """requirements-host.txt's lines; with ``wire_wheel``, its nxmndr-wire url is that local file.

    The sha256 after the url stays, so pip refuses a local copy that is not the published wheel."""

    with open(REQUIREMENTS, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    if not wire_wheel:
        return lines
    out = []
    for line in lines:
        if line.startswith(WIRE_LINE_PREFIX) and "#sha256=" in line:
            digest = line.rsplit("#sha256=", 1)[1]
            line = f"{WIRE_LINE_PREFIX}{pathlib.Path(os.path.abspath(wire_wheel)).as_uri()}#sha256={digest}"
        out.append(line)
    return out


def wire_url() -> str:
    return next((line[len(WIRE_LINE_PREFIX):].split("#", 1)[0] for line in requirement_lines()
                 if line.startswith(WIRE_LINE_PREFIX)), "")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wire-wheel", default="", help="a local copy of the nxmndr-wire wheel (offline installs); "
                        "default: pip downloads the url in requirements-host.txt")
    args = parser.parse_args(argv)
    if args.wire_wheel and not os.path.isfile(args.wire_wheel):
        print(f"error: --wire-wheel {args.wire_wheel}: no such file", file=sys.stderr)
        return 2

    exe = os.path.basename(sys.executable).lower()
    if "python" not in exe:
        # Inside the QGIS GUI, sys.executable is the QGIS binary, not a Python.
        print(f"error: run this with QGIS's Python interpreter, not {sys.executable}", file=sys.stderr)
        return 2

    target = host_deps.host_deps_dir()
    os.makedirs(target, exist_ok=True)
    print(f"interpreter : {sys.executable} (Python {sys.version.split()[0]})")
    print(f"target      : {target}")

    cmd = [
        sys.executable, "-m", "pip", "install",
        "--target", target,
        "--only-binary=:all:",  # binary wheels only; never compile against the host
        # nxmndr-wire declares numpy and requests; QGIS's own copies meet them.
        "--no-deps",            # install exactly the pinned set, nothing transitive
        "--upgrade",            # replace an existing install in the target
        "--disable-pip-version-check",
    ]
    with tempfile.TemporaryDirectory(prefix="nxmndr-host-deps-") as tmp:
        requirements = os.path.join(tmp, "requirements-host.txt")
        with open(requirements, "w", encoding="utf-8") as fh:
            fh.write("\n".join(requirement_lines(args.wire_wheel)) + "\n")
        result = subprocess.run(cmd + ["-r", requirements])
    if result.returncode != 0:
        print("error: pip install failed", file=sys.stderr)
        if not args.wire_wheel:
            print(f"If pip could not download nxmndr-wire (no network, or no access to {wire_url()}), "
                  f"download that file by hand and run:\n  {sys.executable} {os.path.abspath(__file__)} "
                  "--wire-wheel <path to the downloaded file>", file=sys.stderr)
        return result.returncode

    # Verify the installed versions from package metadata (no native code is loaded).
    import importlib.metadata as md
    import re

    def norm(name: str) -> str:  # PEP 503: typing-extensions == typing_extensions
        return re.sub(r"[-_.]+", "-", name).lower()

    pins = {}
    with open(REQUIREMENTS) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if "==" in line:
                name, version = line.split("==", 1)
                pins[name.strip()] = version.strip()
            elif line.startswith(WIRE_LINE_PREFIX):  # .../nxmndr_wire-<version>-<tags>.whl#sha256=...
                name, version = line.split("#", 1)[0].rsplit("/", 1)[1].split("-")[:2]
                pins[name.replace("_", "-")] = version
    found = {norm(d.metadata["Name"]): d.version for d in md.distributions(path=[target])}
    wrong = {n: (v, found.get(norm(n))) for n, v in pins.items() if found.get(norm(n)) != v}
    if wrong:
        print(f"error: installed versions do not match requirements-host.txt: {wrong}", file=sys.stderr)
        return 1
    print("installed   : " + ", ".join(f"{n}=={v}" for n, v in pins.items()))

    # The directory is appended to sys.path, so an nxmndr installed in QGIS's own Python
    # (the Settings > Library button of earlier plugin versions ran `pip install -e <nxmndr>`
    # there) would be imported instead of nxmndr-wire. find_spec locates without importing.
    probe = ("import sys, importlib.util; sys.path.append(%r); "
             "print(importlib.util.find_spec('nxmndr').origin)" % target)
    found_at = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True).stdout.strip()
    if not found_at.startswith(os.path.join(target, "")):
        print(f"error: QGIS would import nxmndr from {found_at}, not from {target}. Remove that "
              "copy from QGIS's Python (for example `pip uninstall nxmndr` with QGIS's Python); "
              "the full package pulls the ML runtime into QGIS.", file=sys.stderr)
        return 1
    print(f"nxmndr-wire : {pins.get('nxmndr-wire', '?')} from {os.path.dirname(os.path.dirname(found_at))}")

    if sys.platform == "darwin":
        # QGIS's standalone python3.12 runs under the hardened runtime without
        # disable-library-validation, so it cannot load pip's ad-hoc-signed grpc library
        # ("different Team IDs"). The QGIS application process can, and that is the only
        # process that loads these packages. The import is therefore checked at plugin load.
        print("note        : on macOS the grpc import is verified when QGIS loads the plugin")
        return 0

    # Elsewhere there is no library validation: check the import directly, with the
    # directory APPENDED exactly as the plugin does. Because it is appended, a copy that
    # sits earlier on sys.path (a distro python3-protobuf or python3-grpcio in
    # dist-packages) wins over the pinned one, so compare the versions that actually load.
    probe = (
        "import sys; sys.path.append(%r); import grpc, google.protobuf; "
        "print(grpc.__version__, grpc.__file__); "
        "print(google.protobuf.__version__, google.protobuf.__file__)" % target
    )
    check = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    if check.returncode != 0:
        print("error: installed packages do not import:\n" + check.stderr, file=sys.stderr)
        return 1
    loaded = dict(zip(("grpcio", "protobuf"), check.stdout.strip().splitlines()))
    shadowed = {n: v for n, v in loaded.items() if v.split(" ", 1)[0] != pins.get(n)}
    if shadowed:
        print("error: another copy loads instead of the pinned one (the host-deps directory is "
              "appended to sys.path, so a distro python3-protobuf/python3-grpcio wins):\n  "
              + "\n  ".join(f"{n}: {v}" for n, v in shadowed.items()), file=sys.stderr)
        return 1
    print("verified    : " + "; ".join(f"{n} {v}" for n, v in loaded.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
