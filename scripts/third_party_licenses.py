# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Check LICENSE-THIRD-PARTY.md against the pinned packages.

    python scripts/third_party_licenses.py [--root <repository root>]

LICENSE-THIRD-PARTY.md lists every package the installers put into an environment, one
entry each: ``- **<name>** <version>: <license>`` followed by at least one ``  - <link>``
line. Under ``## QGIS's Python`` it must list exactly the ``==`` pins of
requirements-host.txt plus nxmndr-wire at the version of its release url; under
``## Worker environment`` exactly the pins of worker/locks/*.txt plus nxmndr at the version
worker/requirements-worker.txt names; under ``## Local YOLO models (optional)`` exactly the
pins of worker/requirements-yolo.txt. Where the locks disagree, or a package is in some
locks only, the version names the lock: ``<macOS version> (macOS), <Linux version> (Linux)``. Names are compared PEP 503-normalized.
Exit status 1, naming each problem, when an entry is missing, has another version, has no
link, or names a package nothing pins. Standard library only.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FILE = "LICENSE-THIRD-PARTY.md"
SECTIONS = {"## QGIS's Python": "host", "## Worker environment": "worker", "## Local YOLO models (optional)": "yolo"}
ENTRY = re.compile(r"^- \*\*(?P<name>[^*]+)\*\* (?P<versions>.+?): (?P<license>\S.*)$")
LOCK_LABELS = {"macos": "macOS", "linux": "Linux"}


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(path: str) -> dict:
    """``name==version`` lines of a requirements or lock file, by canonical name."""

    pins = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?==([^\s;]+)", line)
            if match:
                pins[canonical(match.group(1))] = match.group(3)
    return pins


def expected(root: str) -> dict:
    """{"host": {name: version text}, "worker": {...}, "yolo": {...}} from the pins."""

    host = read_pins(os.path.join(root, "requirements-host.txt"))
    with open(os.path.join(root, "requirements-host.txt"), encoding="utf-8") as fh:
        wire = re.search(r"^nxmndr-wire @ \S+/nxmndr_wire-([^-/]+)-py3-none-any\.whl#sha256=", fh.read(), re.M)
    host["nxmndr-wire"] = wire.group(1) if wire else "?"
    per_label = {}
    for path in sorted(glob.glob(os.path.join(root, "worker", "locks", "*.txt"))):
        label = LOCK_LABELS.get(os.path.basename(path).split("-", 1)[0], os.path.basename(path))
        for name, version in read_pins(path).items():
            per_label.setdefault(name, {}).setdefault(label, set()).add(version)
    worker, all_labels = {}, set().union(*(labels.keys() for labels in per_label.values())) if per_label else set()
    for name, labels in per_label.items():
        versions = set().union(*labels.values())
        if len(versions) == 1 and set(labels) == all_labels:
            worker[name] = versions.pop()
        else:
            worker[name] = ", ".join(f"{'/'.join(sorted(v))} ({label})" for label, v in sorted(labels.items(),
                                     key=lambda item: list(LOCK_LABELS.values()).index(item[0])
                                     if item[0] in LOCK_LABELS.values() else 99))
    worker["nxmndr"] = read_pins(os.path.join(root, "worker", "requirements-worker.txt")).get("nxmndr", "?")
    yolo = read_pins(os.path.join(root, "worker", "requirements-yolo.txt"))
    return {"host": host, "worker": worker, "yolo": yolo}


def listed(root: str) -> tuple:
    """({"host": {...}, "worker": {...}, "yolo": {...}} of name -> version text, problems found while parsing)."""

    found, problems, section, last = {"host": {}, "worker": {}, "yolo": {}}, [], None, None
    with open(os.path.join(root, FILE), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    for number, line in enumerate(lines, 1):
        if line.startswith("## "):
            section, last = SECTIONS.get(line.strip()), None
            continue
        match = ENTRY.match(line)
        if section and match:
            name = canonical(match["name"])
            if name in found[section]:
                problems.append(f"{FILE}:{number}: {match['name']} is listed twice under {section}")
            found[section][name] = match["versions"]
            has_link = number < len(lines) and lines[number].startswith("  - http")
            if not has_link:
                problems.append(f"{FILE}:{number}: {match['name']} has no license link on the next line")
            last = name
        elif section and line.startswith("- "):
            problems.append(f"{FILE}:{number}: not an entry ('- **<name>** <version>: <license>'): {line}")
    return found, problems


def check(root: str = ROOT) -> list:
    try:
        want = expected(root)
        have, problems = listed(root)
    except OSError as exc:
        return [str(exc)]
    for section in ("host", "worker", "yolo"):
        for name, version in sorted(want[section].items()):
            if name not in have[section]:
                problems.append(f"{section}: {name} {version} is pinned but not in {FILE}")
            elif have[section][name] != version:
                problems.append(f"{section}: {name} is pinned at {version}, {FILE} lists {have[section][name]}")
        for name in sorted(set(have[section]) - set(want[section])):
            problems.append(f"{section}: {FILE} lists {name}, which nothing pins")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=ROOT, help="repository root (default: this checkout)")
    args = parser.parse_args(argv)
    problems = check(os.path.abspath(args.root))
    for problem in problems:
        print(problem)
    print(f"{FILE}: {'FAILED' if problems else 'OK'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
