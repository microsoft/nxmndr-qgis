# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Build the installable plugin zip: ``<out>/nxmndr_qgis-<version>.zip``.

    python scripts/build_plugin_zip.py [--out DIR]

The archive holds one directory, ``nxmndr_qgis/``, as QGIS's "Install from ZIP"
expects: the plugin package (``src/``), the root ``metadata.txt`` at the package
root, and ``worker/`` (the worker package, its manifest, lock and
``install_worker_env.py``), so Settings > Runtime can create the worker environment
from an installed plugin. Caches and build leftovers are left out. The version in
the file name is metadata.txt's. Standard library only.
"""

from __future__ import annotations

import argparse
import configparser
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PACKAGE = "nxmndr_qgis"
SKIP_DIRS = ("__pycache__", "build", ".pytest_cache")


def metadata_version(root: str = ROOT) -> str:
    parser = configparser.ConfigParser(interpolation=None)
    with open(os.path.join(root, "metadata.txt"), encoding="utf-8") as fh:
        parser.read_file(fh)
    return parser["general"]["version"].strip()


def entries(root: str = ROOT):
    """(source path, archive name) pairs, sorted by archive name."""

    pairs = [(os.path.join(root, name), f"{PACKAGE}/{name}") for name in ("metadata.txt", "LICENSE", "LICENSE-THIRD-PARTY.md")]
    for top, prefix in (("src", PACKAGE), ("worker", f"{PACKAGE}/worker")):
        base = os.path.join(root, top)
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info"))
            for name in sorted(filenames):
                if name.endswith((".pyc", ".pyo")) or name == ".DS_Store":
                    continue
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, base).replace(os.sep, "/")
                pairs.append((path, f"{prefix}/{rel}"))
    return sorted(pairs, key=lambda pair: pair[1])


def build(out_dir: str, root: str = ROOT) -> str:
    os.makedirs(out_dir, exist_ok=True)
    target = os.path.join(out_dir, f"{PACKAGE}-{metadata_version(root)}.zip")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, name in entries(root):
            zf.write(path, name)
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join(ROOT, "build"), help="output directory (default: build/)")
    args = parser.parse_args(argv)
    print(build(os.path.abspath(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
