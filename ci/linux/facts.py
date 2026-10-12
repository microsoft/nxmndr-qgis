# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Stage ``facts`` of the Linux lanes (ci/lane_linux_docker.sh): what a qgis/qgis image actually ships.

Run with the image's system python3 (the interpreter QGIS embeds on Linux):

    python3 ci/linux/facts.py OUT.json > OUT.md

Prints a Markdown table and writes the same facts as JSON. Records, does not judge:
nothing here fails except a crash of the script itself. Imports numpy, rasterio and
osgeo only in this throwaway process, never inside QGIS.
"""

from __future__ import annotations

import glob
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig


def run(cmd):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"
    return (proc.stdout.strip() or proc.stderr.strip()).splitlines()[0] if (proc.stdout or proc.stderr) else f"exit {proc.returncode}"


def dist(name):
    try:
        found = md.distribution(name)
    except md.PackageNotFoundError:
        return None
    return f"{found.version} ({found.locate_file('')})"


def origin(name):
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError) as exc:
        return f"error: {exc}"
    return spec.origin if spec else None


def imported(name, attr="__version__"):
    try:
        module = __import__(name, fromlist=["_"])
    except Exception as exc:  # noqa: BLE001 - recorded
        return f"not importable: {type(exc).__name__}: {exc}"
    return f"{getattr(module, attr, '?')} ({getattr(module, '__file__', '?')})"


def gdal_version():
    try:
        from osgeo import gdal
    except Exception as exc:  # noqa: BLE001
        return f"not importable: {type(exc).__name__}: {exc}"
    return f"{gdal.VersionInfo('RELEASE_NAME')} ({gdal.__file__})"


def qgis_versions():
    try:
        from qgis.core import Qgis
        from qgis.PyQt.QtCore import PYQT_VERSION_STR, QT_VERSION_STR
    except Exception as exc:  # noqa: BLE001
        return {"qgis": f"not importable: {type(exc).__name__}: {exc}"}
    return {"qgis": Qgis.QGIS_VERSION, "qt": QT_VERSION_STR, "pyqt": PYQT_VERSION_STR,
            "qgis_core_file": sys.modules["qgis.core"].__file__}


def dpkg(packages):
    out = {}
    for name in packages:
        proc = subprocess.run(["dpkg-query", "-W", "-f", "${Status}|${Version}", name], capture_output=True, text=True)
        status, _, version = proc.stdout.partition("|")
        out[name] = version if proc.returncode == 0 and "install ok installed" in status else None
    return out


def os_release():
    try:
        with open("/etc/os-release") as fh:
            pairs = dict(line.rstrip("\n").split("=", 1) for line in fh if "=" in line)
        return pairs.get("PRETTY_NAME", "").strip('"')
    except OSError as exc:
        return f"unavailable: {exc}"


# Strings in the QGIS libraries around these needles: which settings keys can switch off QGIS's own
# startup network use once a deferred driver start lets that startup run (qgis-headless run
# 36433346678: https://github.com on both images, https://feed.qgis.org on QGIS 4.2.3).
STRING_NEEDLES = ("feed.qgis.org", "news-feed", "newsfeed", "NewsFeed", "github.com/google/fonts",
                  "downloadMissingFonts", "/disabled")
STRING_LIMIT = 40  # per library and needle, to keep the log readable
CONTEXT_NEEDLE, CONTEXT_BYTES = "feed.qgis.org", 1500  # every string this close to the feed URL


def _printable_run(data, start, end, step):
    """Widen ``data[start:end]`` to the whole run of printable characters (step 1: ASCII, 2: UTF-16LE)."""

    def printable(i):
        return 0 <= i and i + step <= len(data) and 0x20 <= data[i] <= 0x7E and (step == 1 or data[i + 1] == 0)

    while printable(start - step):
        start -= step
    while printable(end):
        end += step
    return data[start:end]


def library_strings(needles=STRING_NEEDLES):
    """{library: sorted strings containing a needle}: ASCII and UTF-16LE (QStringLiteral) runs."""

    libs = sorted(set(glob.glob("/usr/lib/libqgis_*.so*") + glob.glob("/usr/lib/*/libqgis_*.so*")))
    libs = [lib for lib in libs if not os.path.islink(lib)]
    out = {}
    for lib in libs:
        try:
            with open(lib, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            out[lib] = [f"unreadable: {exc}"]
            continue
        found = set()
        for needle in needles:
            for encoding, step in (("ascii", 1), ("utf-16-le", 2)):
                raw = needle.encode(encoding)
                at, count = data.find(raw), 0
                while at >= 0 and count < STRING_LIMIT:
                    found.add(_printable_run(data, at, at + len(raw), step).decode(encoding, "replace")[:300])
                    at, count = data.find(raw, at + 1), count + 1
        for encoding, step in (("ascii", 1), ("utf-16-le", 2)):
            at = data.find(CONTEXT_NEEDLE.encode(encoding))
            if at >= 0:
                chunk = data[max(0, at - CONTEXT_BYTES):at + CONTEXT_BYTES]
                pattern = rb"[\x20-\x7e]{3,}" if step == 1 else rb"(?:[\x20-\x7e]\x00){3,}"
                near = [m.group(0).decode(encoding) for m in re.finditer(pattern, chunk)]
                found.add(f"near {CONTEXT_NEEDLE} ({encoding}): " + " | ".join(near)[:3000])
        if found:
            out[os.path.basename(lib)] = sorted(found)
    return out


def main(out_path):
    stdlib = sysconfig.get_path("stdlib") or ""
    facts = {
        "os_release": os_release(),
        "uid": os.getuid(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "python_realpath": os.path.realpath(sys.executable),
        "cache_tag": sys.implementation.cache_tag,
        "host_deps_abi_tag": f"{sys.implementation.cache_tag}-{sys.platform}",
        "machine": platform.machine(),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "pip": run([sys.executable, "-m", "pip", "--version"]),
        "externally_managed_markers": sorted(glob.glob("/usr/lib/python3*/EXTERNALLY-MANAGED")),
        "externally_managed_for_this_python": bool(stdlib) and os.path.exists(os.path.join(stdlib, "EXTERNALLY-MANAGED")),
        "ensurepip_importable": importlib.util.find_spec("ensurepip") is not None,
        "numpy": imported("numpy"),
        "rasterio": imported("rasterio"),
        "gdal": gdal_version(),
        "system_grpc_origin": origin("grpc"),
        "system_google_protobuf_origin": origin("google.protobuf"),
        "system_typing_extensions_origin": origin("typing_extensions"),
        "system_dist_grpcio": dist("grpcio"),
        "system_dist_protobuf": dist("protobuf"),
        "system_dist_typing_extensions": dist("typing_extensions"),
        "setuptools": dist("setuptools"),
        "wheel": dist("wheel"),
        "packaging": dist("packaging"),
        "pytest_system": dist("pytest"),
        "qgis_bin": shutil.which("qgis"),
        "xvfb_run": shutil.which("xvfb-run"),
        "timeout_bin": shutil.which("timeout"),
        "ps_bin": shutil.which("ps"),
        "git": shutil.which("git"),
        "sys_path": sys.path,
        "dpkg": dpkg(["qgis", "python3-qgis", "python3-numpy", "python3-protobuf", "python3-grpcio",
                      "python3-typing-extensions", "python3-pip", "python3-venv", "python3-setuptools",
                      "python3-wheel", "python3-pytest", "python3-rasterio", "python3-gdal", "xvfb", "procps"]),
    }
    facts.update(qgis_versions())
    facts["qgis_library_strings"] = library_strings()
    for lib, strings in facts["qgis_library_strings"].items():  # stderr: the workflow keeps it in the step log
        for text in strings:
            sys.stderr.write(f"facts: {lib}: {text}\n")
    with open(out_path, "w") as fh:
        json.dump(facts, fh, indent=2, default=str)

    print("| fact | value |")
    print("|---|---|")
    for key, value in facts.items():
        if key in ("sys_path", "dpkg", "qgis_library_strings"):
            continue
        text = json.dumps(value) if not isinstance(value, str) else value
        print(f"| {key} | `{text}` |")
    for name, version in facts["dpkg"].items():
        print(f"| dpkg {name} | `{version or 'not installed'}` |")
    print(f"| sys.path | `{json.dumps(facts['sys_path'])}` |")
    print()


if __name__ == "__main__":
    main(sys.argv[1])
