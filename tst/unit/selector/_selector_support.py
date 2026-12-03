# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared helpers for the selector tests. Standard library only at import.

Registers the plugin's ``src/`` as package ``nxmndr_qgis`` without running
``src/__init__.py`` (it builds the whole UI), and ``nxmndr_qgis.widgets`` without
running ``src/widgets/__init__.py``, so a test loads only the widget modules it
imports. The selector modules then resolve their relative imports exactly as inside
QGIS.

Qt tests need ``qgis.PyQt`` and run under QGIS's Python (offscreen). They also need the
nxmndr-wire wheel in the host-deps directory (``NXMNDR_HOST_DEPS_DIR``), as an installed
plugin has it. ``tst/integration/selector`` sets both up. Set
``NXMNDR_SELECTOR_REQUIRE_QT=1`` to turn those skips into failures.
"""

import importlib.machinery
import importlib.util
import json
import os
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")
PKG = "nxmndr_qgis"


def _register(name, path):
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [path]
        sys.modules[name] = module


_register(PKG, SRC)
_register(f"{PKG}.widgets", os.path.join(SRC, "widgets"))

# The Qt binding, not find_spec("qgis"): a venv can see the qgis package through a Debian image's
# PYTHONPATH without PyQt.
try:
    import qgis.PyQt.QtCore  # noqa: F401

    IN_QGIS_PYTHON = True
except ImportError:
    IN_QGIS_PYTHON = False
if IN_QGIS_PYTHON:
    # Append the host-deps directory as the plugin does at load (src/__init__.py).
    from nxmndr_qgis import host_deps

    host_deps.activate()

# Every selector module.
SELECTOR_MODULES = (
    "nxmndr_qgis.model_selection",
    "nxmndr_qgis.model_registry",
    "nxmndr_qgis.widgets.model_class_selector",
    "nxmndr_qgis.widgets.local_widget",
    "nxmndr_qgis.widgets.search_result",
    "nxmndr_qgis.widgets.previous_models_widget",
    "nxmndr_qgis.widgets.model_source_selector",
    "nxmndr_qgis.widgets.huggingface",
    "nxmndr_qgis.widgets.huggingface.hf_runtime",
    "nxmndr_qgis.widgets.huggingface.search",
    "nxmndr_qgis.widgets.huggingface.huggingface",
    "nxmndr_qgis.widgets.huggingface.huggingface_login_dialog",
    "nxmndr_qgis.widgets.huggingface.huggingface_widget",
    "nxmndr_qgis.widgets.azure",
)


def module_file(module):
    """The ``src/`` file of a ``nxmndr_qgis`` module: ``<path>.py``, or ``<path>/__init__.py`` for a package."""

    path = "src/" + module.split(".", 1)[1].replace(".", "/")
    return f"{path}/__init__.py" if os.path.isdir(os.path.join(REPO_ROOT, path)) else f"{path}.py"


def selector_files():
    """The ``src/`` files of ``SELECTOR_MODULES``."""

    return {module_file(m) for m in SELECTOR_MODULES}


# Selector modules that import no Qt (testable in any Python).
PURE_MODULES = (
    "nxmndr_qgis.model_selection",
    "nxmndr_qgis.model_registry",
    "nxmndr_qgis.widgets.huggingface.search",
)

REQUIRE_QT = os.environ.get("NXMNDR_SELECTOR_REQUIRE_QT") == "1"


def import_search_module(standalone=False):
    """``nxmndr_qgis.widgets.huggingface.search`` (Qt-free) in any Python.

    When the widgets cannot import (see ``QT_SKIP_REASON``), or with ``standalone``, the
    file is loaded on its own under its package name (it has no relative imports),
    because the package ``__init__`` builds widgets.
    """

    name = f"{PKG}.widgets.huggingface.search"
    if name in sys.modules or (HAVE_QT and not standalone):
        return importlib.import_module(name)
    path = os.path.join(SRC, "widgets", "huggingface", "search.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _qt_status():
    if not IN_QGIS_PYTHON:
        return "qgis.PyQt not importable; run with QGIS's Python"
    # Located without importing it: import probes must start from a clean sys.modules.
    package = importlib.util.find_spec("nxmndr")
    found = package is not None and importlib.machinery.PathFinder.find_spec(
        "nxmndr.session_protocol", package.submodule_search_locations
    )
    if not found:
        return (
            "nxmndr.session_protocol not found; install the nxmndr-wire wheel into the "
            "directory NXMNDR_HOST_DEPS_DIR names"
        )
    return ""


QT_SKIP_REASON = _qt_status()
HAVE_QT = not QT_SKIP_REASON


def qt_skip_reason():
    """Reason to skip Qt tests, or "" to run them. Raises under NXMNDR_SELECTOR_REQUIRE_QT=1."""

    if QT_SKIP_REASON and REQUIRE_QT:
        raise RuntimeError(f"NXMNDR_SELECTOR_REQUIRE_QT=1 but {QT_SKIP_REASON}")
    return QT_SKIP_REASON


_APP = []


def qt_app():
    """The QApplication for widget tests (offscreen unless QT_QPA_PLATFORM says otherwise)."""

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qgis.PyQt.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        _APP.append(app)  # keep a reference for the whole run
    return app


def wait_until(predicate, timeout_s=10.0):
    """Process Qt events until ``predicate()`` is true or ``timeout_s`` passes."""

    from qgis.PyQt.QtCore import QCoreApplication

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    QCoreApplication.processEvents()
    return bool(predicate())


class FakeSettings:
    """In-memory stand-in for ``PluginSettings`` (the methods the selector reads).

    ``set_model_registry`` stores ``json.dumps`` output like ``PluginSettings`` does, but
    without its ``except TypeError``: a non-JSON registry payload fails the test instead
    of being dropped silently. ``stored_registry_json`` is the text that would be saved.
    """

    def __init__(self, *, hf_token="", azure_enabled=True, registry_json="", cache_dir="", worker_python=""):
        self.hf_token = hf_token
        self.azure_enabled = azure_enabled
        self.stored_registry_json = registry_json
        self.cache_dir = cache_dir
        self.worker_python = worker_python
        self.registry_writes = 0

    def runtime_settings(self):
        return types.SimpleNamespace(worker_python=self.worker_python)

    def model_registry(self):
        if not self.stored_registry_json:
            return {}
        data = json.loads(self.stored_registry_json)
        return data if isinstance(data, dict) else {}

    def set_model_registry(self, registry):
        self.registry_writes += 1
        self.stored_registry_json = json.dumps(registry) if registry else ""

    def huggingface_token(self):
        return self.hf_token

    def azure_widget_enabled(self):
        return self.azure_enabled

    def local_model_cache_dir(self):
        return self.cache_dir

    def remote_inference_providers(self):
        return []


def fake_worker_env(root, *modules):
    """A directory with the layout of a virtual environment that has ``modules``; its Python's path.

    The layout only (``bin/python``, ``lib/python3.12/site-packages/<module>/__init__.py``): what
    ``runtime.launch.environment_has_module`` reads. Nothing in it can run.
    """

    python = os.path.join(root, "bin", "python")
    os.makedirs(os.path.dirname(python), exist_ok=True)
    with open(python, "w", encoding="utf-8") as fh:
        fh.write("")
    for module in modules:
        package = os.path.join(root, "lib", "python3.12", "site-packages", module)
        os.makedirs(package, exist_ok=True)
        with open(os.path.join(package, "__init__.py"), "w", encoding="utf-8") as fh:
            fh.write("")
    return python


class FakeProviderRegistry:
    """Provider directory with the interface ``ModelRegistry`` uses (all, remote, get)."""

    def __init__(self, remote=()):
        self._providers = [{"id": "local", "label": "Local (this machine)", "is_remote": False}]
        for index, (label, endpoint) in enumerate(remote):
            self._providers.append(
                {"id": f"remote-{index}", "label": label, "is_remote": True, "endpoint": endpoint}
            )

    def all(self):
        return [dict(p) for p in self._providers]

    def remote(self):
        return [dict(p) for p in self._providers if p["is_remote"]]

    def get(self, provider_id):
        for provider in self._providers:
            if provider["id"] == provider_id:
                return dict(provider)
        return None


def json_keys(value, prefix=""):
    """Every mapping key path in a JSON-like value (for credential-key assertions)."""

    keys = []
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            keys.append(path)
            keys.extend(json_keys(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            keys.extend(json_keys(item, f"{prefix}[{index}]"))
    return keys


def import_module(name, standalone=False):
    """``importlib.import_module``; the search module is loaded as ``import_search_module`` does."""

    if name == f"{PKG}.widgets.huggingface.search":
        return import_search_module(standalone)
    return importlib.import_module(name)


# --------------------------------------------------------------------------- Hugging Face stub


class _HubStub(BaseHTTPRequestHandler):
    models = []
    total = None
    delay_s = 0.0
    requests = []

    def do_GET(self):  # noqa: N802
        query = parse_qs(urlparse(self.path).query)
        type(self).requests.append(
            {"path": urlparse(self.path).path, "query": query, "authorization": self.headers.get("Authorization")}
        )
        if self.delay_s:
            time.sleep(self.delay_s)
        body = json.dumps(self.models).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        if self.total is not None:
            self.send_header("x-total-count", str(self.total))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def hub_models(count):
    """Hub API search entries with a .pt and an .onnx weight file each."""

    return [
        {
            "modelId": f"org/model-{i}",
            "pipeline_tag": "image-segmentation",
            "downloads": i,
            "likes": 2 * i,
            "siblings": [{"rfilename": "config.json"}, {"rfilename": "weights.pt"}, {"rfilename": "model.onnx"}],
        }
        for i in range(count)
    ]


class LoopbackHub:
    """Serve the Hub search stub on 127.0.0.1 and point the search module at it."""

    def __init__(self, models, total=None, delay_s=0.0):
        _HubStub.models, _HubStub.total, _HubStub.delay_s, _HubStub.requests = models, total, delay_s, []
        self.search = import_search_module()
        self.server = HTTPServer(("127.0.0.1", 0), _HubStub)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.saved = self.search.HF_MODELS_API_URL

    def __enter__(self):
        self.thread.start()
        self.search.HF_MODELS_API_URL = f"http://127.0.0.1:{self.server.server_address[1]}/api/models"
        return _HubStub

    def __exit__(self, *exc):
        self.search.HF_MODELS_API_URL = self.saved
        self.server.shutdown()
        self.server.server_close()


def closed_loopback_url():
    """A loopback URL on a port nothing listens on."""

    server = HTTPServer(("127.0.0.1", 0), _HubStub)
    port = server.server_address[1]
    server.server_close()
    return f"http://127.0.0.1:{port}/api/models"
