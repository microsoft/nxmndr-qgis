#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Static inventory of third-party imports on the plugin-load path.

Follows module-level imports (not ``if TYPE_CHECKING``) from ``src/__init__.py``
through the plugin package, plus the imports inside the bodies of the load-path entry
points ``classFactory``, ``initGui`` and ``show_settings_dialog`` (CONTRACTS.md 1.4:
classFactory, initGui, opening Settings; the plugin imports its UI inside
``classFactory``, so module-level imports alone would stop at two files). Other function
bodies are not followed. Reports every non-stdlib import it reaches, labelled allowed /
unlisted / FORBIDDEN against ``contracts.host``. Then lists imports anywhere under src/ (including function
bodies) of ``contracts.host.HOST_FORBIDDEN``. Exit status 1 if either list has a
forbidden entry.

Standard library only. Usage: python docs/rebuild/check_host_imports.py [repo_root]
This is a static check; the runtime firewall test (import the plugin inside QGIS
and inspect sys.modules) is tst/integration/test_harness_import_firewall.py.
"""

from __future__ import annotations

import ast
import os
import sys


# Functions whose bodies run on the plugin-load path (CONTRACTS.md 1.4).
ENTRY_FUNCTIONS = frozenset({"classFactory", "initGui", "show_settings_dialog"})


def _module_level_imports(tree):
    """Yield Import/ImportFrom nodes executed at module import time or in an entry point."""

    stack = list(tree.body)
    while stack:
        node = stack.pop(0)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in ENTRY_FUNCTIONS:
                stack[:0] = [n for n in ast.walk(node) if isinstance(n, (ast.Import, ast.ImportFrom))]
            continue
        elif isinstance(node, ast.Lambda):
            continue
        elif isinstance(node, ast.If):
            test = ast.unparse(node.test)
            if "TYPE_CHECKING" not in test:
                stack[:0] = node.body
            stack[:0] = node.orelse
        elif isinstance(node, ast.Try):
            stack[:0] = node.body + [h for handler in node.handlers for h in handler.body] + node.orelse + node.finalbody
        elif isinstance(node, (ast.With, ast.ClassDef)):
            stack[:0] = node.body


def _pkg_parts(src, path):
    rel = os.path.relpath(path, src)
    parts = rel[:-3].split(os.sep)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


def _resolve(src, parts):
    """Files executed when importing plugin module ``parts`` (package inits first)."""

    files = []
    for i in range(len(parts) + 1):
        base = os.path.join(src, *parts[:i])
        init = os.path.join(base, "__init__.py")
        if os.path.isfile(init):
            files.append(init)
    mod = os.path.join(src, *parts) + ".py" if parts else None
    if mod and os.path.isfile(mod):
        files.append(mod)
    return files


def inventory(repo_root):
    src = os.path.join(repo_root, "src")
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    seen, queue, hits = set(), [os.path.join(src, "__init__.py")], []
    while queue:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        with open(path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), path)
        here = _pkg_parts(src, path)
        package = here if path.endswith("__init__.py") else here[:-1]
        for node in _module_level_imports(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                target = base + (node.module.split(".") if node.module else [])
                queue.extend(_resolve(src, target))
                for alias in node.names:  # "from . import canvas" imports a submodule
                    queue.extend(f for f in _resolve(src, target + [alias.name]) if f not in _resolve(src, target))
                continue
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name.split(".")[0] not in stdlib:
                    hits.append((os.path.relpath(path, repo_root), node.lineno, name))
    return sorted(seen), hits


def anywhere(repo_root, forbidden, forbidden_loaded):
    """Imports of ``forbidden`` modules at any depth in any src/ file."""

    hits = []
    for root, _dirs, files in os.walk(os.path.join(repo_root, "src")):
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            with open(path, "r", encoding="utf-8") as handle:
                tree = ast.parse(handle.read(), path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                else:
                    continue
                for mod in names:
                    if forbidden_loaded([mod], forbidden):
                        hits.append((os.path.relpath(path, repo_root), node.lineno, mod))
    return sorted(hits)


def main(argv):
    repo_root = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
    sys.path.insert(0, os.path.join(repo_root, "src"))
    from contracts.host import HOST_FORBIDDEN, LOAD_PATH_ALLOWED_THIRD_PARTY, LOAD_PATH_FORBIDDEN, forbidden_loaded

    files, hits = inventory(repo_root)
    blocked = 0
    print(f"load path: {len(files)} plugin files reached from src/__init__.py")
    for rel, line, name in hits:
        if forbidden_loaded([name], LOAD_PATH_FORBIDDEN + HOST_FORBIDDEN):
            label = "FORBIDDEN"
            blocked += 1
        elif name.split(".")[0] in LOAD_PATH_ALLOWED_THIRD_PARTY:
            label = "allowed  "
        else:
            label = "unlisted "
        print(f"{label} {rel}:{line} {name}")
    print(f"{blocked} forbidden import(s) on the load path")
    host_hits = anywhere(repo_root, HOST_FORBIDDEN, forbidden_loaded)
    print("never-in-host imports anywhere under src/ (including function bodies):")
    for rel, line, name in host_hits:
        print(f"FORBIDDEN {rel}:{line} {name}")
    print(f"{len(host_hits)} never-in-host import(s)")
    return 1 if blocked or host_hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
