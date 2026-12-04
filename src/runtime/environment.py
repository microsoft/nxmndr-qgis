# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Scrubbed environment for the worker process (standard library only).

The worker gets an allowlisted copy of the QGIS process environment. Everything not
on the list is dropped, which removes inherited Python paths (PYTHONPATH,
PYTHONHOME, PYTHONSTARTUP, ...), QGIS and Qt settings (QGIS_*, QT_*, PYQGIS_*),
the host's GDAL/PROJ data paths, and dynamic-linker overrides. Search-path
variables that the worker genuinely needs (PATH everywhere, LD_LIBRARY_PATH on
Linux for CUDA) are kept with every entry inside a QGIS-private prefix removed,
so the worker never loads QGIS's native libraries. Credentials in the environment
(HF_TOKEN, OPENAI_API_KEY, ...) are not on the list: secrets reach the worker only
through ``WorkerCommand.secrets``. No function here logs environment values.
"""

from __future__ import annotations

import ntpath
import posixpath
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Kept on every platform when present.
COMMON_KEEP = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TZ", "TMPDIR", "TEMP", "TMP",
    # GPU selection and threading the worker's ML runtime reads.
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_HOME", "CUDA_PATH",
    "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ENABLE_MPS_FALLBACK",
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    # Model caches and offline switches.
    "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
    "TRANSFORMERS_CACHE", "TRANSFORMERS_OFFLINE", "TORCH_HOME", "XDG_CACHE_HOME",
    # Network egress configuration (downloads behind a proxy / private CA).
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
)
PLATFORM_KEEP = {
    "darwin": (),
    "linux": ("XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "LD_LIBRARY_PATH"),
    "win32": (
        "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE", "USERNAME",
        "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES",
        "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)",
        "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "OS", "COMPUTERNAME",
    ),
}
KEEP_PREFIXES = ("LC_", "NXMNDR_")
# Host-only variables under a kept prefix.
HOST_ONLY = ("NXMNDR_HOST_DEPS_DIR",)
# Kept, but each entry inside a QGIS-private prefix is removed.
PATH_LISTS = ("PATH", "LD_LIBRARY_PATH")
# Kept only when the value is outside every QGIS-private prefix.
SINGLE_PATHS = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "CUDA_HOME", "CUDA_PATH")
# Same markers as contracts.common.SECRET_KEY_MARKERS: a prefixed name that looks like a
# credential is dropped even under NXMNDR_.
SECRET_MARKERS = (
    "token", "secret", "password", "passwd", "api_key", "apikey", "credential", "authorization", "bearer",
    "private_key",
)
SYSTEM_PREFIXES = ("/", "/usr", "/usr/local")


def platform_key(platform: str = sys.platform) -> str:
    if platform.startswith("win"):
        return "win32"
    if platform == "darwin":
        return "darwin"
    return "linux"


def _pathmod(platform: str):
    return ntpath if platform_key(platform) == "win32" else posixpath


def _norm(path: str, platform: str) -> str:
    mod = _pathmod(platform)
    path = mod.normpath(path)
    return path.lower() if platform_key(platform) == "win32" else path


def _inside(path: str, prefixes: Sequence[str], platform: str) -> bool:
    if not path:
        return False
    p = _norm(path, platform)
    sep = _pathmod(platform).sep
    return any(p == pre or p.startswith(pre.rstrip(sep) + sep) for pre in prefixes)


def qgis_private_prefixes(
    *, platform: str = sys.platform, sys_prefix: str = sys.prefix, executable: str = sys.executable,
    extra: Iterable[str] = (),
) -> Tuple[str, ...]:
    """Directories that belong to the QGIS installation and must not leak into the worker.

    macOS: the ``.app`` bundle. Windows: the Python prefix and the OSGeo4W-style root
    above its ``apps`` directory. Linux: the Python prefix unless it is the system
    prefix (``/usr``), which a system QGIS shares with the rest of the OS. ``extra``
    adds known roots, e.g. ``QgsApplication.prefixPath()`` from the Qt side.
    """

    key = platform_key(platform)
    mod = _pathmod(platform)
    found: List[str] = []
    for path in (sys_prefix, executable, *extra):
        if not path:
            continue
        is_exe = path == executable
        path = mod.normpath(path)
        if key == "darwin" and ".app/Contents" in path:
            found.append(path.split(".app/Contents", 1)[0] + ".app")
        elif key == "win32":
            found.append(mod.dirname(path) if is_exe else path)
            parts = path.split(mod.sep)
            lowered = [part.lower() for part in parts]
            if "apps" in lowered:
                found.append(mod.sep.join(parts[: lowered.index("apps")]))
        elif is_exe:
            continue  # a bare interpreter path says nothing about the install prefix
        elif path not in SYSTEM_PREFIXES:
            found.append(path)
    out = []
    for path in found:
        norm = _norm(path, platform)
        if norm and norm not in SYSTEM_PREFIXES and norm not in out:
            out.append(norm)
    return tuple(out)


@dataclass(frozen=True)
class WorkerEnvironment:
    """The scrubbed environment plus a names-only report of what was removed."""

    env: Dict[str, str] = field(repr=False)
    dropped: Tuple[str, ...]
    filtered_path_entries: Dict[str, int]

    def report(self) -> dict:
        return {
            "kept": sorted(self.env),
            "dropped": list(self.dropped),
            "filtered_path_entries": dict(self.filtered_path_entries),
        }


def build_worker_env(
    parent: Mapping[str, str],
    *,
    platform: str = sys.platform,
    private_prefixes: Optional[Sequence[str]] = None,
) -> WorkerEnvironment:
    """Allowlisted copy of ``parent`` for the worker process."""

    key = platform_key(platform)
    prefixes = tuple(private_prefixes) if private_prefixes is not None else qgis_private_prefixes(platform=platform)
    keep = set(COMMON_KEEP) | set(PLATFORM_KEEP[key])
    upper = key == "win32"  # Windows variable names are case-insensitive
    if upper:
        keep = {name.upper() for name in keep}
    sep = ";" if key == "win32" else ":"

    env: Dict[str, str] = {}
    dropped: List[str] = []
    filtered: Dict[str, int] = {}
    for name, value in parent.items():
        cmp = name.upper() if upper else name
        allowed = cmp in keep or any(cmp.startswith(p) for p in KEEP_PREFIXES)
        if cmp in HOST_ONLY or any(m in cmp.lower() for m in SECRET_MARKERS):
            allowed = False
        if allowed and cmp in PATH_LISTS:
            entries = [e for e in value.split(sep) if e]
            kept = [e for e in entries if not _inside(e, prefixes, platform)]
            if len(kept) != len(entries):
                filtered[name] = len(entries) - len(kept)
            if not kept:
                allowed = False
            value = sep.join(kept)
        if allowed and cmp in SINGLE_PATHS and _inside(value, prefixes, platform):
            allowed = False
        if allowed:
            env[name] = value
        else:
            dropped.append(name)
    return WorkerEnvironment(env=env, dropped=tuple(sorted(dropped)), filtered_path_entries=filtered)


__all__ = ["WorkerEnvironment", "build_worker_env", "platform_key", "qgis_private_prefixes"]
