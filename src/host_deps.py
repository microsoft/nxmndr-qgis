# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Locate and activate the plugin's host dependencies (grpcio, protobuf).

QGIS's Python does not ship grpcio or protobuf, which the plugin needs to reach the
isolated nxmndr worker over gRPC. They are installed with QGIS's own pip into a
per-user directory OUTSIDE the QGIS application bundle (scripts/install_host_deps.py),
and this module APPENDS that directory to ``sys.path``. Appending means packages QGIS
ships always win, so the host's numpy-1 stack can never be shadowed.

The directory lives outside the bundle because a QGIS update or reinstall replaces the
bundle, and because installing into the bundle is what broke QGIS before. It is not
``~/.local/lib/python3.X/site-packages``, which sits ahead of the bundle on ``sys.path``
and is shared by every Python of that version on the machine.

Standard library only: this runs before anything else in the plugin is imported.
"""

from __future__ import annotations

import importlib.util
import os
import sys

# Overrides the location; used by tests and CI to install into a throwaway directory.
ENV_OVERRIDE = "NXMNDR_HOST_DEPS_DIR"


def abi_tag() -> str:
    """Interpreter tag for the directory name, e.g. ``cpython-312-darwin``.

    The tag changes when QGIS moves to a new Python minor version, so a stale install
    is never loaded into an incompatible interpreter. macOS wheels are universal2, so
    the CPU architecture is not part of the tag.
    """
    return f"{sys.implementation.cache_tag}-{sys.platform}"


def base_dir() -> str:
    """Per-user data root for host dependencies (not on sys.path by default)."""
    if sys.platform == "darwin":
        root = os.path.expanduser("~/Library/Application Support")
    elif sys.platform.startswith("win"):
        root = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
    else:
        root = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(root, "nxmndr", "host-deps")


def host_deps_dir() -> str:
    """Directory the host dependencies are installed into and loaded from."""
    override = os.environ.get(ENV_OVERRIDE)
    if override:
        return override
    return os.path.join(base_dir(), abi_tag())


def activate() -> bool:
    """Append the host-deps directory to ``sys.path`` if it exists. Idempotent.

    Returns True when the directory exists. A missing directory is not an error here:
    the plugin must still load so the user can reach Settings and run the installer.
    """
    path = host_deps_dir()
    if not os.path.isdir(path):
        return False
    if path not in sys.path:
        sys.path.append(path)
    return True


def status() -> dict:
    """Report where each host dependency resolves from, without importing it."""
    report = {"dir": host_deps_dir(), "dir_exists": os.path.isdir(host_deps_dir()), "packages": {}}
    for name in ("grpc", "google.protobuf", "typing_extensions"):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        report["packages"][name] = spec.origin if spec is not None else None
    report["ready"] = all(report["packages"][n] for n in ("grpc", "google.protobuf"))
    return report
