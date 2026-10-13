# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Release checks for the nxmndr QGIS plugin repository.

    python scripts/release_check.py [--backend <backend checkout>/nxmndr [--ref <commit>] [--rebuild]]
                                    [--zip <plugin zip>] [--qgis-python <QGIS's python>]

Checks, each printed as PASS, FAIL, WARN or SKIP (exit status 1 on any FAIL):

- ``wire-wheel``: wheels/ holds exactly one nxmndr-wire wheel; its sha256, name and
  version equal wheels/PROVENANCE.txt; requirements-host.txt names that file.
- ``wire-backend``: with ``--backend``, the recorded backend commit equals ``--ref``
  (default HEAD) of that checkout; with ``--rebuild`` also, a fresh build of that
  commit (scripts/refresh_wire_wheel.py) has the recorded sha256. The version string
  is not compared: it does not change between backend commits.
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
  boxes are held to the first group only (CONTRACTS.md decision 45,
  docs/rebuild/UI_SURFACE.md). tst/unit/qt/_qt_case_surface.py applies the same patterns
  to the text of the running plugin.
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
# ui-placeholders (CONTRACTS.md decision 45). Wording that announces missing function,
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
    wheels = os.path.join(root, "wheels")
    names = sorted(n for n in os.listdir(wheels) if wire.WHEEL_GLOB.match(n)) if os.path.isdir(wheels) else []
    if len(names) != 1:
        report("FAIL", "wire-wheel", f"expected one nxmndr_wire-*.whl in wheels/, found {names}")
        return {}
    path = os.path.join(wheels, names[0])
    try:
        recorded = wire.read_provenance(os.path.join(wheels, "PROVENANCE.txt"))
    except OSError as exc:
        report("FAIL", "wire-wheel", f"cannot read wheels/PROVENANCE.txt: {exc}")
        return {}
    problems = []
    missing = [k for k in wire.PROVENANCE_KEYS if not recorded.get(k)]
    if missing:
        problems.append(f"PROVENANCE.txt lacks {missing}")
    if recorded.get("wheel") != names[0]:
        problems.append(f"PROVENANCE.txt names {recorded.get('wheel')!r}, wheels/ holds {names[0]!r}")
    digest = wire.sha256(path)
    if recorded.get("sha256") != digest:
        problems.append(f"sha256 {digest} differs from the recorded {recorded.get('sha256')}")
    version = wire.wheel_version(path)
    if recorded.get("version") != version or f"-{version}-" not in names[0]:
        problems.append(f"wheel version {version} does not match the file name or PROVENANCE.txt")
    lines = wire.requirement_lines(os.path.join(root, "requirements-host.txt"))
    if lines != [f"wheels/{names[0]}"]:
        problems.append(f"requirements-host.txt wheel lines {lines} do not name wheels/{names[0]}")
    if problems:
        report("FAIL", "wire-wheel", "; ".join(problems))
    else:
        report("PASS", "wire-wheel", f"{names[0]} sha256 {digest}, built from backend {recorded['backend_commit']}")
    return recorded


def check_wire_backend(recorded: dict, backend: str, ref: str, rebuild: bool, python: str, report: Report) -> None:
    if not backend:
        report("SKIP", "wire-backend", "no --backend given; the recorded backend commit was not compared")
        return
    if not recorded:
        report("FAIL", "wire-backend", "no valid provenance to compare")
        return
    try:
        commit = wire.git(backend, "rev-parse", "--verify", f"{ref}^{{commit}}")
    except subprocess.CalledProcessError as exc:
        report("FAIL", "wire-backend", f"cannot resolve {ref} in {backend}: {exc.stderr.strip()}")
        return
    if commit != recorded.get("backend_commit"):
        report("FAIL", "wire-backend", f"wheel was built from {recorded.get('backend_commit')}, backend {ref} is "
               f"{commit}; run scripts/refresh_wire_wheel.py --backend {backend} --ref {ref}")
        return
    if not rebuild:
        report("PASS", "wire-backend", f"recorded commit equals {ref} ({commit})")
        return
    with tempfile.TemporaryDirectory(prefix="nxmndr-wire-check-") as out:
        fresh = wire.build(backend, commit, python, out)
    if fresh["sha256"] != recorded.get("sha256"):
        report("FAIL", "wire-backend", f"a rebuild of {commit} gives sha256 {fresh['sha256']}, not the recorded "
               f"{recorded.get('sha256')} (builder setuptools {fresh['builder_setuptools']}, recorded "
               f"{recorded.get('builder_setuptools')})")
    else:
        report("PASS", "wire-backend", f"recorded commit equals {ref} ({commit}); a rebuild reproduces the sha256")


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
    parser.add_argument("--python", default=sys.executable, help="builder for --rebuild (needs setuptools)")
    parser.add_argument("--qgis-python", default="", help="QGIS's Python, to run the Qt audit")
    parser.add_argument("--zip", default="", help="plugin zip built by scripts/build_plugin_zip.py")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.root)
    report = Report()
    recorded = check_wire_wheel(root, report)
    check_wire_backend(recorded, args.backend, args.ref, args.rebuild, args.python, report)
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
