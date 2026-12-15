# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Release checks for the nxmndr QGIS plugin repository.

    python scripts/release_check.py [--backend <backend checkout>/nxmndr [--ref <commit>] [--rebuild]] [--fetch]
                                    [--zip <plugin zip>] [--qgis-python <QGIS's python>]

Checks, each printed as PASS, FAIL, WARN or SKIP (exit status 1 on any FAIL):

- ``wire-wheel``: requirements-host.txt has exactly one nxmndr-wire line, of the form
  ``nxmndr-wire @ https://github.com/microsoft/nxmndr-qgis/releases/download/nxmndr-wire-<version>/nxmndr_wire-<version>-py3-none-any.whl#sha256=<hex>``
  (scripts/refresh_wire_wheel.py writes it; pip checks the sha256 at install).
- ``tracked-binaries``: no blob in the git index is binary (a NUL byte in the first
  8 KiB), whatever the working tree holds; SKIP outside a git checkout. The nxmndr-wire
  wheel is a release asset, not a file in the repository.
- ``wire-backend``: with ``--backend``, ``nxmndr.__version__`` at ``--ref`` (default HEAD)
  of that checkout is the version the nxmndr-wire line names; with ``--rebuild`` also, a
  fresh build of that commit (scripts/refresh_wire_wheel.py) has the recorded sha256.
- ``wire-asset``: with ``--fetch`` (network), pip downloads the url and the file has the
  recorded sha256. The release must be readable without credentials for users to
  install it.
- ``third-party``: LICENSE-THIRD-PARTY.md lists exactly the pinned packages, each with a
  license link (scripts/third_party_licenses.py).
- ``metadata``: metadata.txt has the fields QGIS and the plugin repository need, and
  the decided version range 3.40 to 4.99.
- ``host-manifests``: requirements.txt, requirements-host.txt and pyproject.toml name no
  ML runtime or worker-only package (those belong to worker/requirements-worker.txt).
- ``qt-imports``: ``grep -rnE "(from|import) PyQt[56]" src`` finds nothing (plugin code
  imports Qt only through qgis.PyQt).
- ``numpy-shims``: no NumPy ABI workaround (sys.modules aliases for numpy/osgeo/pandas,
  numpy._core or numpy.core.multiarray aliases) in src/ or worker/: ML runs in the
  worker, so QGIS's NumPy 1 stack needs none.
- ``qt-audit``: with ``--qgis-python``, tst/unit/qt/_qt_audit.py reports nothing for any
  src/ file (it resolves names against that QGIS's Qt bindings).
- ``ui-placeholders``: no string a src/ widget shows (the arguments of text-bearing widget
  constructors and of Qt's text, tooltip, title, item and tab setters, and the module string
  constants they name) announces missing function: "coming soon", "under development",
  "not implemented", "TODO", "placeholder", "unavailable", "not yet" and the like; message
  boxes are held to the first group only. tst/unit/qt/_qt_case_surface.py applies the same
  patterns to the text of the running plugin.
- ``plugin-zip``: with ``--zip``, the archive holds one plugin package with its
  metadata.txt, the canonical model selector and the worker installer, and no caches.

Standard library only (Python 3.11 or later, for tomllib).
"""

from __future__ import annotations

import argparse
import ast
import configparser
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import refresh_wire_wheel as wire  # noqa: E402
import third_party_licenses  # noqa: E402

# 3.40: the oldest QGIS whose bindings the Qt audit checked; the plugin never ran on it.
# 4.99: QGIS's plugin migration guide says a plugin for both QGIS 3 and 4 must set
# qgisMaximumVersion, with 4.99 as its example.
QGIS_MINIMUM = "3.40"
QGIS_MAXIMUM = "4.99"
# Fields the plugin repository requires (plugins.qgis.org). QGIS itself loads a local
# plugin without email and repository, so those two only warn.
METADATA_REQUIRED = ("name", "qgisMinimumVersion", "description", "about", "version", "author")
METADATA_REPOSITORY = ("email", "repository")
# Distributions that must never be requirements of the QGIS side (canonical names).
HOST_FORBIDDEN_DISTS = (
    "nxmndr", "numpy", "torch", "torchvision", "onnxruntime", "onnxruntime-gpu", "transformers",
    "huggingface-hub", "ultralytics", "opencv-python", "opencv-python-headless",
    "opencv-contrib-python", "pillow", "scikit-image", "rasterio", "aiohttp", "openai",
    "azure-identity",
)
QT_IMPORT = re.compile(r"(from|import) PyQt[56]")
NUMPY_SHIMS = (
    re.compile(r"sys\.modules\s*\[\s*['\"](numpy|osgeo|pandas)"),
    re.compile(r"sys\.modules\.setdefault\(\s*['\"](numpy|osgeo|pandas)"),
    re.compile(r"numpy\._core"),
    re.compile(r"numpy\.core\.(multiarray|_multiarray_umath)"),
)
ZIP_REQUIRED = ("metadata.txt", "__init__.py", "widgets/model_source_selector.py", "worker/install_worker_env.py")
# ui-placeholders. Wording that announces missing function,
# checked in every string a widget shows and in message boxes.
PLACEHOLDER_PHRASES = re.compile(
    r"coming soon|available soon|under development|not (?:yet )?implemented|work in progress"
    r"|\b(?:TODO|FIXME|TBD)\b|\bplaceholder\b",
    re.IGNORECASE,
)
# State words that make a control a placeholder when they label it ("Unavailable: ...",
# "not yet ..."). In a message box that reports what happened after the user acted they
# are ordinary words, so they are checked only in the text widgets show.
PLACEHOLDER_STATES = re.compile(r"\bunavailable\b|\bnot yet\b", re.IGNORECASE)
# Calls whose string arguments a widget shows: text-bearing widget constructors and Qt's
# setters of text, tooltips, titles, items and tabs.
UI_TEXT_CALLS = frozenset({
    "QAction", "QCheckBox", "QDockWidget", "QGroupBox", "QLabel", "QMenu", "QPushButton", "QRadioButton",
    "QToolBar", "QToolButton", "QgsCollapsibleGroupBox",
    "addAction", "addItem", "addItems", "addMenu", "addTab", "insertItem", "insertTab", "setFormat",
    "setHeaderLabels", "setItemData", "setItemText", "setLabelText", "setPlaceholderText",
    "setSpecialValueText", "setStatusTip", "setTabText", "setTabToolTip", "setText", "setTitle",
    "setToolTip", "setWhatsThis", "setWindowTitle", "showMessage",
})
MESSAGE_BOX_CALLS = frozenset({"about", "critical", "information", "question", "warning"})


class Report:
    def __init__(self) -> None:
        self.failed = False

    def __call__(self, status: str, check: str, detail: str) -> None:
        self.failed |= status == "FAIL"
        print(f"{status:<4} {check}: {detail}")


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(line: str) -> str:
    line = line.split("#", 1)[0].strip()
    if not line or line.startswith("-"):
        return ""
    if line.endswith(".whl"):
        return canonical(os.path.basename(line).split("-", 1)[0])
    return canonical(re.split(r"[\s\[<>=!~;@]", line, maxsplit=1)[0])


def check_wire_wheel(root: str, report: Report) -> dict:
    try:
        recorded = wire.read_requirement(os.path.join(root, "requirements-host.txt"))
    except (OSError, ValueError) as exc:
        report("FAIL", "wire-wheel", str(exc))
        return {}
    expected = wire.asset_url(recorded["wheel"], recorded["version"])
    if recorded["url"] != expected:
        report("FAIL", "wire-wheel", f"nxmndr-wire url {recorded['url']} is not the release asset url {expected}")
        return {}
    report("PASS", "wire-wheel", f"{recorded['wheel']} sha256 {recorded['sha256']}, release {recorded['tag']}")
    return recorded


def tracked_binaries(root: str):
    """Index entries under ``root`` whose staged blob has a NUL byte in its first 8 KiB, or None outside a git checkout.

    The blobs come from the index (``git ls-files -s``, ``git cat-file --batch``), not the working
    tree, so a binary that is still staged but deleted or replaced on disk is reported.
    """

    listed = subprocess.run(["git", "-C", root, "ls-files", "-s", "-z"], capture_output=True)
    if listed.returncode != 0:
        return None
    entries = []
    for line in listed.stdout.split(b"\0"):
        if not line:
            continue
        info, rel = line.split(b"\t", 1)
        mode, blob = info.split()[:2]
        if mode in (b"120000", b"160000"):  # symbolic links and submodules have no file content
            continue
        entries.append((blob, rel.decode("utf-8", "surrogateescape")))
    if not entries:
        return []
    batch = subprocess.run(["git", "-C", root, "cat-file", "--batch"], capture_output=True,
                           input=b"".join(blob + b"\n" for blob, _ in entries))
    if batch.returncode != 0:
        return None
    hits, out, pos = [], batch.stdout, 0
    for blob, rel in entries:
        end = out.index(b"\n", pos)
        header = out[pos:end].split()
        if header[1] == b"missing":
            pos = end + 1
            continue
        size = int(header[2])
        if b"\0" in out[end + 1:end + 1 + min(size, 8192)]:
            hits.append(rel)
        pos = end + 1 + size + 1
    return sorted(set(hits))


def check_tracked_binaries(root: str, report: Report) -> None:
    hits = tracked_binaries(root)
    if hits is None:
        report("SKIP", "tracked-binaries", f"{root} is not a git checkout")
    elif hits:
        report("FAIL", "tracked-binaries", f"git tracks binary files: {', '.join(hits)} (release assets go to a "
               "GitHub release, see scripts/refresh_wire_wheel.py)")
    else:
        report("PASS", "tracked-binaries", "git tracks no binary file")


def check_wire_asset(recorded: dict, fetch: bool, python: str, report: Report) -> None:
    if not fetch:
        report("SKIP", "wire-asset", "no --fetch given; the published release asset was not downloaded")
        return
    if not recorded:
        report("FAIL", "wire-asset", "no valid nxmndr-wire line to compare")
        return
    requirement = f"nxmndr-wire @ {recorded['url']}#sha256={recorded['sha256']}"
    with tempfile.TemporaryDirectory(prefix="nxmndr-wire-fetch-") as out:
        result = subprocess.run([python, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                                 "--disable-pip-version-check", "--dest", out, requirement],
                                capture_output=True, text=True)
    if result.returncode != 0:
        detail = " ".join((result.stderr or result.stdout).strip().splitlines()[-3:])
        report("FAIL", "wire-asset", f"pip cannot download {recorded['url']} with the recorded sha256: {detail}")
    else:
        report("PASS", "wire-asset", f"{recorded['url']} downloads with the recorded sha256")


def check_wire_backend(recorded: dict, backend: str, ref: str, rebuild: bool, python: str, report: Report) -> None:
    if not backend:
        report("SKIP", "wire-backend", "no --backend given; the backend version was not compared")
        return
    if not recorded:
        report("FAIL", "wire-backend", "no valid nxmndr-wire line to compare")
        return
    try:
        top = wire.git(backend, "rev-parse", "--show-toplevel")
        prefix = os.path.relpath(os.path.realpath(os.path.abspath(backend)), os.path.realpath(top)).replace(os.sep, "/")
        commit = wire.git(top, "rev-parse", "--verify", f"{ref}^{{commit}}")
        init = wire.git(top, "show", f"{commit}:{prefix}/src/nxmndr/__init__.py")
    except subprocess.CalledProcessError as exc:
        report("FAIL", "wire-backend", f"cannot read nxmndr/__init__.py at {ref} in {backend}: {exc.stderr.strip()}")
        return
    match = re.search(r'^__version__ = "([^"]+)"', init, re.M)
    version = match.group(1) if match else "?"
    if version != recorded["version"]:
        report("FAIL", "wire-backend", f"requirements-host.txt names nxmndr-wire {recorded['version']}, the backend at "
               f"{ref} ({commit}) is version {version}")
        return
    if not rebuild:
        report("PASS", "wire-backend", f"the backend at {ref} ({commit}) is version {version}")
        return
    with tempfile.TemporaryDirectory(prefix="nxmndr-wire-check-") as out:
        fresh = wire.build(backend, commit, python, out)
    if fresh["sha256"] != recorded["sha256"]:
        report("FAIL", "wire-backend", f"a build of {commit} gives sha256 {fresh['sha256']}, not the recorded "
               f"{recorded['sha256']}: the wire sources changed under version {version}; bump the backend version")
    else:
        report("PASS", "wire-backend", f"the backend at {ref} ({commit}) is version {version}; a build reproduces the "
               "recorded sha256")


def check_third_party(root: str, report: Report) -> None:
    problems = third_party_licenses.check(root)
    if problems:
        report("FAIL", "third-party", "; ".join(problems))
    else:
        report("PASS", "third-party", f"{third_party_licenses.FILE} lists every pinned package")


def check_metadata(root: str, report: Report) -> None:
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # keys are case-sensitive (qgisMinimumVersion)
    try:
        with open(os.path.join(root, "metadata.txt"), encoding="utf-8") as fh:
            parser.read_file(fh)
        general = parser["general"]
    except (OSError, configparser.Error, KeyError) as exc:
        report("FAIL", "metadata", f"metadata.txt has no readable [general] section: {exc}")
        return
    problems = [f"{key} is missing or empty" for key in METADATA_REQUIRED if not general.get(key, "").strip()]
    if general.get("qgisMinimumVersion", "").strip() != QGIS_MINIMUM:
        problems.append(f"qgisMinimumVersion is {general.get('qgisMinimumVersion')!r}, decided {QGIS_MINIMUM}")
    if general.get("qgisMaximumVersion", "").strip() != QGIS_MAXIMUM:
        problems.append(f"qgisMaximumVersion is {general.get('qgisMaximumVersion')!r}, decided {QGIS_MAXIMUM}")
    if problems:
        report("FAIL", "metadata", "; ".join(problems))
    else:
        report("PASS", "metadata", f"{general['name']} {general['version']}, QGIS {QGIS_MINIMUM} to {QGIS_MAXIMUM}")
    empty = [key for key in METADATA_REPOSITORY if not general.get(key, "").strip()]
    if empty:
        report("WARN", "metadata", f"{', '.join(empty)} empty: QGIS loads the plugin, but plugins.qgis.org "
               f"rejects an upload without {'it' if len(empty) == 1 else 'them'}")


def check_host_manifests(root: str, report: Report) -> None:
    names = {}
    pending, seen = ["requirements.txt", "requirements-host.txt"], set()
    while pending:  # also follows -r includes
        rel = pending.pop()
        if rel in seen:
            continue
        seen.add(rel)
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            for line in fh:
                include = re.match(r"^\s*-r\s+(\S+)", line)
                if include:
                    pending.append(os.path.normpath(os.path.join(os.path.dirname(rel), include.group(1))))
                elif requirement_name(line):
                    names.setdefault(requirement_name(line), rel)
    with open(os.path.join(root, "pyproject.toml"), "rb") as fh:
        project = tomllib.load(fh).get("project", {})
    lists = [project.get("dependencies", [])] + list(project.get("optional-dependencies", {}).values())
    for item in (entry for group in lists for entry in group):
        names.setdefault(requirement_name(item), "pyproject.toml")
    bad = sorted(f"{n} ({where})" for n, where in names.items() if n in HOST_FORBIDDEN_DISTS)
    if bad:
        report("FAIL", "host-manifests", f"QGIS-side manifests list worker packages: {', '.join(bad)}")
    else:
        report("PASS", "host-manifests", f"QGIS side lists only {', '.join(sorted(n for n in names if n))}")


def _scan(root: str, dirs, patterns, suffixes=None):
    hits = []
    for top in dirs:
        for base, subdirs, files in os.walk(os.path.join(root, top)):
            subdirs[:] = sorted(d for d in subdirs if d not in ("__pycache__", "build") and not d.endswith(".egg-info"))
            for name in sorted(files):
                if suffixes and not name.endswith(suffixes):
                    continue
                path = os.path.join(base, name)
                try:
                    with open(path, encoding="utf-8", errors="replace") as fh:
                        for number, line in enumerate(fh, 1):
                            if any(p.search(line) for p in patterns):
                                hits.append(f"{os.path.relpath(path, root)}:{number}: {line.strip()}")
                except OSError:
                    continue
    return hits


def check_qt_imports(root: str, report: Report) -> None:
    hits = _scan(root, ["src"], [QT_IMPORT])
    if hits:
        report("FAIL", "qt-imports", "direct PyQt imports: " + " | ".join(hits))
    else:
        report("PASS", "qt-imports", 'grep -rnE "(from|import) PyQt[56]" src finds nothing')


def check_numpy_shims(root: str, report: Report) -> None:
    hits = _scan(root, ["src", "worker"], NUMPY_SHIMS, suffixes=(".py",))
    if hits:
        report("FAIL", "numpy-shims", " | ".join(hits))
    else:
        report("PASS", "numpy-shims", "no NumPy ABI workaround in src/ or worker/")


def placeholder_words(text: str, *, shown: bool = True) -> list:
    """The placeholder wording in ``text``: the phrases always, the state words when a widget shows it."""

    found = [m.group(0) for m in PLACEHOLDER_PHRASES.finditer(text)]
    if shown:
        found += [m.group(0) for m in PLACEHOLDER_STATES.finditer(text)]
    return found


def _module_strings(tree) -> dict:
    strings = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError, RecursionError):
                continue
            if isinstance(value, str):
                strings[node.targets[0].id] = value
    return strings


def ui_placeholder_hits(root: str) -> list:
    """``path:line: words: text`` for each placeholder string a src/ widget or message box shows."""

    hits = []
    for base, dirs, files in os.walk(os.path.join(root, "src")):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            path = os.path.join(base, name)
            with open(path, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=path)
            constants = _module_strings(tree)
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                callee = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if callee in UI_TEXT_CALLS:
                    shown = True
                elif (callee in MESSAGE_BOX_CALLS and isinstance(func, ast.Attribute)
                      and isinstance(func.value, ast.Name) and func.value.id == "QMessageBox"):
                    shown = False
                else:
                    continue
                for arg in list(call.args) + [kw.value for kw in call.keywords]:
                    for node in ast.walk(arg):
                        if isinstance(node, ast.Constant) and isinstance(node.value, str):
                            text = node.value
                        elif isinstance(node, ast.Name) and node.id in constants:
                            text = constants[node.id]
                        else:
                            continue
                        words = placeholder_words(text, shown=shown)
                        if words:
                            rel = os.path.relpath(path, root)
                            hits.append(f"{rel}:{node.lineno}: {', '.join(words)}: {text.strip()[:80]!r}")
    return hits


def check_ui_placeholders(root: str, report: Report) -> None:
    hits = ui_placeholder_hits(root)
    if hits:
        report("FAIL", "ui-placeholders", "placeholder text in the UI: " + " | ".join(hits))
    else:
        report("PASS", "ui-placeholders", "no string a src/ widget or message box shows announces missing function")


def check_qt_audit(root: str, qgis_python: str, report: Report) -> None:
    if not qgis_python:
        report("SKIP", "qt-audit", "no --qgis-python given")
        return
    files = sorted(os.path.relpath(os.path.join(b, n), root) for b, _d, fs in os.walk(os.path.join(root, "src"))
                   for n in fs if n.endswith(".py") and "__pycache__" not in b)
    audit = os.path.join(root, "tst", "unit", "qt", "_qt_audit.py")
    cmd = [qgis_python, "-B", audit] + files
    if sys.platform == "darwin":
        cmd = ["arch", "-arm64"] + cmd
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    if result.returncode != 0:
        report("FAIL", "qt-audit", f"exit {result.returncode}: {result.stdout.strip()[-2000:]} {result.stderr.strip()[-500:]}")
    else:
        report("PASS", "qt-audit", f"{len(files)} src files, no Qt5-only construct")


def check_zip(path: str, report: Report) -> None:
    if not path:
        report("SKIP", "plugin-zip", "no --zip given")
        return
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    tops = sorted({n.split("/", 1)[0] for n in names})
    if len(tops) != 1:
        report("FAIL", "plugin-zip", f"expected one top-level plugin directory, found {tops}")
        return
    missing = [rel for rel in ZIP_REQUIRED if f"{tops[0]}/{rel}" not in names]
    junk = [n for n in names if "__pycache__" in n or n.endswith((".pyc", ".pyo")) or "/docs/" in n or n.endswith(".egg-info/")]
    if missing or junk:
        report("FAIL", "plugin-zip", f"missing {missing}; unexpected {junk[:10]}")
    else:
        report("PASS", "plugin-zip", f"{os.path.basename(path)}: package {tops[0]}/ with {len(names)} entries")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=wire.ROOT, help="repository root to check (default: this checkout)")
    parser.add_argument("--backend", default="", help="the nxmndr project directory in the matched backend checkout")
    parser.add_argument("--ref", default="HEAD", help="matched backend commit (default HEAD of --backend)")
    parser.add_argument("--rebuild", action="store_true", help="also rebuild the wheel and compare sha256")
    parser.add_argument("--python", default=sys.executable,
                        help=f"builder for --rebuild (needs setuptools {wire.BUILDER_SETUPTOOLS}) and pip for --fetch")
    parser.add_argument("--fetch", action="store_true", help="also download the recorded release asset and compare "
                        "sha256 (network)")
    parser.add_argument("--qgis-python", default="", help="QGIS's Python, to run the Qt audit")
    parser.add_argument("--zip", default="", help="plugin zip built by scripts/build_plugin_zip.py")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.root)
    report = Report()
    recorded = check_wire_wheel(root, report)
    check_tracked_binaries(root, report)
    check_wire_backend(recorded, args.backend, args.ref, args.rebuild, args.python, report)
    check_wire_asset(recorded, args.fetch, args.python, report)
    check_third_party(root, report)
    check_metadata(root, report)
    check_host_manifests(root, report)
    check_qt_imports(root, report)
    check_numpy_shims(root, report)
    check_ui_placeholders(root, report)
    check_qt_audit(root, args.qgis_python, report)
    check_zip(args.zip, report)
    print("release check: " + ("FAILED" if report.failed else "OK"))
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
