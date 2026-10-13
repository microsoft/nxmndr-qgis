# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared helpers for the chunk 5 cloud tests (standard library only).

- Registers the plugin's src/ as package ``nxmndr_qgis`` without executing
  src/__init__.py (which imports the whole plugin), as tst/unit/runtime does.
- Puts the repository's worker/ directory on sys.path for the worker handler tests.
- ``CloudStub``: a loopback HTTP server that plays OpenAI, Azure OpenAI and the nxmndr
  proxy. It records every request (method, path, query, headers, multipart fields) and
  answers from a per-route table. It never resolves host names (no getfqdn in bind).
- ``png_bytes``: a PNG encoder on zlib, so helpers need neither Pillow nor NumPy.
"""

from __future__ import annotations

import atexit
import base64
import email.parser
import email.policy
import json
import os
import struct
import sys
import threading
import types
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")
WORKER_SRC = os.path.join(REPO_ROOT, "worker")
CONTRACTS_DIR = os.path.join(SRC, "contracts")
PKG = "nxmndr_qgis"
if PKG not in sys.modules:
    _pkg = types.ModuleType(PKG)
    _pkg.__path__ = [SRC]
    sys.modules[PKG] = _pkg
if WORKER_SRC not in sys.path:
    sys.path.insert(0, WORKER_SRC)

# Without an initialized QgsApplication, QGIS writes its default style database into
# the working directory; remove it at exit when this process created it.
_STYLE_DB = os.path.abspath("symbology-style.db")
if not os.path.exists(_STYLE_DB):
    atexit.register(lambda: os.path.exists(_STYLE_DB) and os.remove(_STYLE_DB))

# Fake secrets: distinctive so a leak is easy to find in logs, settings and payloads.
OPENAI_KEY = "sk-test-openai-SENTINEL-0123456789"
AZURE_TOKEN = "entra-test-token-SENTINEL-9876543210"


def png_bytes(width: int, height: int, pixel) -> bytes:
    """An RGB (3-tuple per pixel) or grayscale PNG; ``pixel(x, y)`` gives each value."""

    first = pixel(0, 0)
    rgb = isinstance(first, (tuple, list))
    rows = []
    for y in range(height):
        row = bytearray([0])  # filter type None
        for x in range(width):
            value = pixel(x, y)
            row.extend(value if rgb else (value,))
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2 if rgb else 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def mask_png(width=16, height=16) -> bytes:
    """A known four-class RGB mask (quadrants)."""

    colors = [(34, 139, 34), (255, 0, 0), (0, 100, 200), (255, 215, 0)]
    return png_bytes(width, height, lambda x, y: colors[(y * 2 // height) * 2 + (x * 2 // width)])


class Recorded:
    def __init__(self, method, path, query, headers, body):
        self.method = method
        self.path = path
        self.query = query
        self.headers = headers  # lower-cased names
        self.body = body
        self.fields = {}
        self.files = {}
        ctype = headers.get("content-type", "")
        if ctype.startswith("multipart/form-data"):
            message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                f"Content-Type: {ctype}\r\n\r\n".encode() + body)
            for part in message.iter_parts():
                name = part.get_param("name", header="content-disposition")
                filename = part.get_filename()
                payload = part.get_payload(decode=True)
                if filename is not None:
                    self.files[name] = (filename, part.get_content_type(), payload)
                else:
                    self.fields[name] = payload.decode("utf-8")

    def __repr__(self):
        return f"<{self.method} {self.path} {self.query}>"


class CloudStub:
    """Loopback HTTP stub. ``routes[(method, path)] = (status, json_body)`` or a callable
    ``fn(recorded) -> (status, body, content_type)``; unknown routes answer 404."""

    def __init__(self):
        self.requests = []
        self.routes = {}
        self.release = threading.Event()  # for routes that block until the test releases them
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _serve(self):
                parts = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                headers = {k.lower(): v for k, v in self.headers.items()}
                rec = Recorded(self.command, parts.path, parse_qs(parts.query), headers, body)
                stub.requests.append(rec)
                route = stub.routes.get((self.command, parts.path))
                if route is None:
                    status, payload, ctype = 404, {"error": {"message": f"no route {parts.path}"}}, "application/json"
                elif callable(route):
                    status, payload, ctype = route(rec)
                else:
                    status, payload = route
                    ctype = "application/json"
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = _serve
            do_POST = _serve

            def log_message(self, *args):
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def server_bind(self):  # skip HTTPServer's getfqdn() reverse lookup
                self.socket.bind(self.server_address)
                self.server_address = self.socket.getsockname()
                self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()

    def image_route(self, image: bytes, *, as_url: bool = False):
        """An images/edits answer: base64 in the JSON, or a URL on this stub."""

        if as_url:
            self.routes[("GET", "/files/result.png")] = lambda rec: (200, image, "image/png")
            return 200, {"created": 1, "data": [{"url": f"{self.url}/files/result.png"}]}
        return 200, {"created": 1, "data": [{"b64_json": base64.b64encode(image).decode()}]}




class ManualScheduler:
    """Deterministic scheduler: time moves only when ``run_until`` fires timers."""

    def __init__(self):
        self.now = 0.0
        self._timers = []
        self._seq = 0

    def call_later(self, delay, fn):
        self._seq += 1
        timer = [self.now + max(0.0, delay), self._seq, fn, False]
        self._timers.append(timer)
        return _Cancel(timer)

    def run_until(self, predicate, timeout):
        deadline = self.now + timeout
        while not predicate():
            live = sorted((t for t in self._timers if not t[3]), key=lambda t: (t[0], t[1]))
            if not live or live[0][0] > deadline:
                self.now = max(self.now, deadline)
                return predicate()
            timer = live[0]
            timer[3] = True
            self.now = timer[0]
            timer[2]()
        return True


class _Cancel:
    def __init__(self, timer):
        self._timer = timer

    def cancel(self):
        self._timer[3] = True


class FakeSupervisor:
    """Duck-typed WorkerSupervisor: becomes ready ``ready_after`` s after start()."""

    def __init__(self, scheduler, *, ready_after=0.3, fail=None, answer=None):
        from nxmndr_qgis.runtime import IDLE

        self.scheduler = scheduler
        self.state = IDLE
        self.error = None
        self.ready_after = ready_after
        self.fail = fail  # a runtime.WorkerError to fail with
        self.answer = answer  # fn(job, secrets) -> WorkerEvent or None (leave running)
        self.submitted = []
        self.cancelled = []
        self.starts = 0
        self.timers = []  # Qt timer handles must stay referenced until they fire

    def start(self):
        from nxmndr_qgis.runtime import FAILED, READY, STARTING

        self.starts += 1
        if self.fail is not None:
            self.state, self.error = FAILED, self.fail
            return
        self.state = STARTING
        self.timers.append(self.scheduler.call_later(self.ready_after, lambda: setattr(self, "state", READY)))

    def submit_helper(self, job, *, secrets=None, on_event=None, temp_paths=()):
        rid = f"rid-{len(self.submitted)}"
        self.submitted.append((rid, job, dict(secrets or {}), on_event))
        if self.answer is not None:
            event = self.answer(rid, job, secrets)
            if event is not None:
                self.timers.append(self.scheduler.call_later(0.05, lambda: on_event(event)))
        return rid

    def cancel_helper(self, rid):
        from nxmndr_qgis.contracts import WorkerEvent

        self.cancelled.append(rid)
        for sub_rid, _job, _secrets, on_event in self.submitted:
            if sub_rid == rid:
                event = WorkerEvent("helper_cancelled", request_id=rid, message="cancelled")
                # Bind this request's callback now; a late-bound loop variable would
                # deliver the cancel to the last submitted request instead.
                self.timers.append(self.scheduler.call_later(0.05, lambda cb=on_event, ev=event: cb(ev)))
        return True


HAVE_QGIS = False
try:  # QGIS's own Python; the dev venv has no qgis. The Qt binding, not find_spec("qgis"): a venv
    # can see the qgis package through a Debian image's PYTHONPATH without PyQt (ci-linux-smoke [4]).
    import qgis.PyQt.QtCore  # noqa: F401

    HAVE_QGIS = True
except ImportError:
    pass


def isolate_qsettings(directory: str) -> None:
    """Point every QSettings/QgsSettings of this process at ``directory`` (ini files).

    Call before the first QgsSettings is created. Uses a test organization name, so
    even a stray native-format write cannot touch the user's QGIS settings.
    """

    from qgis.PyQt.QtCore import QCoreApplication, QSettings

    ini = QSettings.Format.IniFormat if hasattr(QSettings, "Format") else QSettings.IniFormat
    for scope in ("UserScope", "SystemScope"):
        owner = getattr(QSettings, "Scope", QSettings)
        QSettings.setPath(ini, getattr(owner, scope), directory)
    QSettings.setDefaultFormat(ini)
    QCoreApplication.setOrganizationName("nxmndr-test")
    QCoreApplication.setApplicationName("chunk5-cloud")


class FakeAuthConfig:
    def __init__(self, method=""):
        self.method = method
        self.name = ""
        self._id = ""
        self._config = {}

    def setName(self, name):
        self.name = name

    def setConfig(self, key, value):
        self._config[key] = value

    def config(self, key):
        return self._config.get(key, "")

    def id(self):
        return self._id


class FakeAuthManager:
    """The QgsAuthManager calls QgisAuthStore makes, with PyQGIS return shapes."""

    def __init__(self, disabled=False, refuse_store=False):
        self.disabled = disabled
        self.refuse_store = refuse_store
        self.configs = {}

    def isDisabled(self):
        return self.disabled

    def configIds(self):
        return list(self.configs)

    def storeAuthenticationConfig(self, config, overwrite=False):
        if self.refuse_store:
            return False, config
        config._id = f"cfg{len(self.configs) + 1:04d}"
        self.configs[config._id] = config
        return True, config

    def loadAuthenticationConfig(self, authcfg, config, full=False):
        stored = self.configs.get(authcfg)
        if stored is None:
            return False, config
        copy = FakeAuthConfig(stored.method)
        copy._id, copy.name, copy._config = stored._id, stored.name, dict(stored._config if full else {})
        return True, copy

    def updateAuthenticationConfig(self, config):
        self.configs[config.id()] = config
        return True

    def removeAuthenticationConfig(self, authcfg):
        return self.configs.pop(authcfg, None) is not None


def fake_auth_vault():
    """A production-shaped vault: qgis_auth on a fake QgsAuthManager, memory fallback."""

    from nxmndr_qgis.cloud import CredentialVault, MemoryStore, QgisAuthStore

    return CredentialVault({"qgis_auth": QgisAuthStore(FakeAuthManager(), FakeAuthConfig), "memory": MemoryStore()},
                           "qgis_auth")


def bare_subpackage(name: str) -> None:
    """Register ``nxmndr_qgis.<name>`` without running its ``__init__.py``.

    The package initializers of other owners import their whole trees, which pull
    modules pristine QGIS lacks (``widgets/__init__.py`` reaches ``nxmndr`` through the
    Hugging Face tab; ``core/__init__.py`` reaches it through ``core/protocol.py``).
    Registering the package bare lets a test import one chunk 5 module on its own; the
    modules it imports are still imported for real.
    """

    full = f"{PKG}.{name}"
    if full not in sys.modules:
        module = types.ModuleType(full)
        module.__path__ = [os.path.join(SRC, *name.split("."))]
        sys.modules[full] = module


def ensure_proj_data() -> None:
    """Point PROJ at the QGIS bundle's database when running QGIS's standalone Python.

    Inside QGIS.app the application sets this up; the standalone interpreter does not,
    and CRS lookups then fail ("Cannot find proj.db"). Set before the first CRS use.
    """

    candidate = os.path.normpath(os.path.join(os.path.dirname(sys.executable), "..", "Resources", "qgis", "proj"))
    if os.path.isfile(os.path.join(candidate, "proj.db")):
        os.environ.setdefault("PROJ_DATA", candidate)
        os.environ.setdefault("PROJ_LIB", candidate)


__all__ = [
    "AZURE_TOKEN",
    "CONTRACTS_DIR",
    "CloudStub",
    "FakeAuthConfig",
    "FakeAuthManager",
    "FakeSupervisor",
    "HAVE_QGIS",
    "ManualScheduler",
    "OPENAI_KEY",
    "PKG",
    "REPO_ROOT",
    "SRC",
    "WORKER_SRC",
    "bare_subpackage",
    "ensure_proj_data",
    "fake_auth_vault",
    "isolate_qsettings",
    "mask_png",
    "png_bytes",
]
