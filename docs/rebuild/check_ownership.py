#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Fail if any src/**/*.py file is unowned or double-owned in OWNERSHIP.md.

Reads only the rows between the ownership-table markers (| path | key | area | ...).
Also fails on an unknown key, a key whose area name disagrees, and a row for a
path that does not exist (rows outside src/ may name directories). Standard library
only. Usage: python docs/rebuild/check_ownership.py [repo_root]
"""

from __future__ import annotations

import collections
import os
import re
import sys

# Maintenance areas by key (the keys are the rebuild's chunk numbers; see OWNERSHIP.md rule 2).
AREAS = {"0": "contracts", "2": "runtime", "3": "pipeline", "4": "selector", "5": "cloud",
         "6": "qt-ui", "7": "harness", "8": "release"}
OWNERS = tuple(AREAS)
START = "<!-- ownership-table:start -->"
END = "<!-- ownership-table:end -->"
ROW = re.compile(r"^\|\s*`(?P<path>[^`]+)`\s*\|\s*(?P<owner>[^|\s]+)\s*\|\s*(?P<area>[^|\s]+)\s*\|")


def source_files(repo_root):
    found = []
    for root, dirs, files in os.walk(os.path.join(repo_root, "src")):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if name.endswith(".py"):
                found.append(os.path.relpath(os.path.join(root, name), repo_root).replace(os.sep, "/"))
    return sorted(found)


def table_rows(doc_path):
    with open(doc_path, "r", encoding="utf-8") as handle:
        text = handle.read()
    if text.count(START) != 1 or text.count(END) != 1:
        raise SystemExit(f"{doc_path}: expected exactly one {START} and one {END}")
    body = text.split(START, 1)[1].split(END, 1)[0]
    rows = []
    for line in body.splitlines():
        match = ROW.match(line.strip())
        if match:
            rows.append((match.group("path"), match.group("owner"), match.group("area")))
    return rows


def check(repo_root):
    doc = os.path.join(repo_root, "docs", "rebuild", "OWNERSHIP.md")
    rows = table_rows(doc)
    files = source_files(repo_root)
    owners = collections.defaultdict(list)
    for path, owner, _area in rows:
        owners[path].append(owner)
    errors = []
    for path in files:
        if not owners.get(path):
            errors.append(f"unowned: {path}")
        elif len(owners[path]) > 1:
            errors.append(f"double-owned: {path} -> {owners[path]}")
    for path, owner, area in rows:
        if owner not in OWNERS:
            errors.append(f"invalid key {owner!r}: {path}")
        elif AREAS[owner] != area:
            errors.append(f"key {owner} is area {AREAS[owner]!r}, row says {area!r}: {path}")
        if path.startswith("src/") and path.endswith(".py"):
            if path not in files:
                errors.append(f"row for missing file: {path}")
        elif not os.path.exists(os.path.join(repo_root, path.rstrip("/"))):
            errors.append(f"row for missing path: {path}")
    return files, rows, errors


def main(argv):
    repo_root = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
    files, rows, errors = check(repo_root)
    counts = collections.Counter(owner for path, owner, _area in rows if path in files)
    print(f"{len(files)} source files, {len(rows)} table rows")
    print("src files per area: " + ", ".join(f"{AREAS[o]}={counts.get(o, 0)}" for o in OWNERS))
    for err in errors:
        print(f"ERROR {err}")
    print("OK" if not errors else f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
