#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Fail if any src/**/*.py file is unowned or double-owned in OWNERSHIP.md.

Reads only the rows between the ownership-table markers (| path | area | ...).
Also fails on an unknown area and a row for a path that does not exist (rows
outside src/ may name directories). Standard library only.
Usage: python scripts/check_ownership.py [repo_root]
"""

from __future__ import annotations

import collections
import os
import re
import sys

# Maintenance areas (test helpers select rows by area; see OWNERSHIP.md rule 2).
AREAS = ("contracts", "runtime", "pipeline", "selector", "cloud", "qt-ui", "harness", "release")
START = "<!-- ownership-table:start -->"
END = "<!-- ownership-table:end -->"
ROW = re.compile(r"^\|\s*`(?P<path>[^`]+)`\s*\|\s*(?P<area>[^|\s]+)\s*\|")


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
            rows.append((match.group("path"), match.group("area")))
    return rows


def check(repo_root):
    doc = os.path.join(repo_root, "docs", "OWNERSHIP.md")
    rows = table_rows(doc)
    files = source_files(repo_root)
    owners = collections.defaultdict(list)
    for path, area in rows:
        owners[path].append(area)
    errors = []
    for path in files:
        if not owners.get(path):
            errors.append(f"unowned: {path}")
        elif len(owners[path]) > 1:
            errors.append(f"double-owned: {path} -> {owners[path]}")
    for path, area in rows:
        if area not in AREAS:
            errors.append(f"unknown area {area!r}: {path}")
        if path.startswith("src/") and path.endswith(".py"):
            if path not in files:
                errors.append(f"row for missing file: {path}")
        elif not os.path.exists(os.path.join(repo_root, path.rstrip("/"))):
            errors.append(f"row for missing path: {path}")
    return files, rows, errors


def main(argv):
    repo_root = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
    files, rows, errors = check(repo_root)
    counts = collections.Counter(area for path, area in rows if path in files)
    print(f"{len(files)} source files, {len(rows)} table rows")
    print("src files per area: " + ", ".join(f"{a}={counts.get(a, 0)}" for a in AREAS))
    for err in errors:
        print(f"ERROR {err}")
    print("OK" if not errors else f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
