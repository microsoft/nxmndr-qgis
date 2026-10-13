# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Test hygiene shared by the pytest process, the QGIS driver and worker subprocesses.

Standard library only: this module is imported inside QGIS (PYQGIS_STARTUP driver), in
the worker Python and in the pytest process.

Environment scrub rules come from a source scan (2026-09-27) of what the backend and
plugin read:

- every ``NXMNDR_*`` variable, not only credentials: the server reads at least
  ``NXMNDR_STREAM_MAX_INFLIGHT`` (whose default of 16 is the value the plan's bug-3 test
  depends on), ``NXMNDR_STREAM_MAX_CHUNK_BYTES``, ``NXMNDR_STREAM_MAX_TILE_BYTES``,
  ``NXMNDR_SESSION_TTL_SECONDS``, ``NXMNDR_SAM3_*``, ``NXMNDR_CUDNN``,
  ``NXMNDR_SKIP_OPENAI_VALIDATION``, ``NXMNDR_REMOTE_HOST/PORT``;
- ``INFERENCE_*`` (backend ``config.py``: cache sizes, timeouts, ports, RPC settings);
- cloud and model-hub credentials and endpoints (``OPENAI_*``, ``AZURE_*``, ``HF_*``,
  ``HUGGINGFACE_*``, ``VISION_*``, bare ``ENDPOINT_URL``/``DEPLOYMENT_NAME``/``API_VERSION``,
  and the proxy's ``<PREFIX>_DEPLOYMENT_NAME``/``<PREFIX>_ENDPOINT_URL`` discovery);
- torch RPC rendezvous (``MASTER_ADDR``, ``MASTER_PORT``) and HTTP/gRPC proxy variables,
  which would route loopback traffic elsewhere;
- anything named like a credential (``*_API_KEY``, ``*_TOKEN``, ``*_SECRET``, ``*_PASSWORD``).

Kept: ``NXMNDR_TEST_*``, the test suite's own configuration (for example
``NXMNDR_TEST_WORKER_PYTHON``, which the real-service runtime tests need; scrubbing it
made them skip under pytest). The backend's test opt-ins ``NXMNDR_TEST_USE_REMOTE_SERVER``
and ``NXMNDR_TEST_HF_HUB`` share the prefix; required CI leaves them unset.

Nothing here prints environment values. Callers may report counts or names only.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import threading

# Test-suite configuration, never scrubbed (checked before the scrub rules).
KEEP_PREFIXES = ("NXMNDR_TEST_",)
SCRUB_PREFIXES = (
    "NXMNDR_",
    "INFERENCE_",
    "OPENAI_",
    "AZURE_",
    "HF_",
    "HUGGINGFACE_",
    "HUGGING_FACE_",
    "VISION_",
)
SCRUB_SUFFIXES = (
    "_DEPLOYMENT_NAME",
    "_ENDPOINT_URL",
    "_API_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
)
SCRUB_EXACT = frozenset(
    {
        "ENDPOINT_URL",
        "DEPLOYMENT_NAME",
        "API_VERSION",
        "MASTER_ADDR",
        "MASTER_PORT",
    }
)
# Proxy variables are case-insensitive in practice; compare lowercased.
SCRUB_PROXY_LOWER = frozenset({"http_proxy", "https_proxy", "all_proxy", "no_proxy", "grpc_proxy"})
# Extra names removed only from subprocess environments: they would leak the parent's
# interpreter configuration into QGIS or the worker.
SUBPROCESS_SCRUB_EXACT = frozenset({"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYQGIS_STARTUP"})

# Set after scrubbing so no test can download model weights.
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}

# QGIS settings that keep the authentication system away from the login keychain (plan
# revision 7). Written into every fresh profile before its first launch, and into the
# QSettings file the driver redirects to, because QgsAuthManager reads them through
# QgsSettings: after the redirect it would otherwise see the defaults (helper on).
#
# The first three lines are the plan's. Measured on QGIS 3.44.9 (2026-09-27, isolated profile,
# PYQGIS_STARTUP probe): with only those, QgsAuthManager.passwordHelperEnabled() is still True,
# because passwordHelperEnabled() reads 'use_password_helper' in QgsSettings Section Auth,
# whose INI section is [auth]; with the [auth] line below it is False. The [authentication]
# 'generate-random-password-for-keychain=false' line is the one the startup write checks
# (settings tree 'authentication'), and it works: fresh profiles start without hanging.
# QGIS 4.x reads the helper switch as [authentication] 'use-password-helper' (qgsauthmanager.cpp:
# 87-88 @final-4_2_3; plan revision 8): verified at runtime on 4.2.3 and 3.44.15 (Linux,
# ci-linux-smoke done [8], interface [1]).
KEYCHAIN_LINES = (
    "[authentication]",
    "generate-random-password-for-keychain=false",
    "use_password_helper=false",
    "use-password-helper=false",
    "",
    "[auth]",
    "use_password_helper=false",
)
# (section, line) pairs that must be present; checked by the runner and the profile tests.
KEYCHAIN_REQUIRED = (
    ("authentication", "generate-random-password-for-keychain=false"),
    ("auth", "use_password_helper=false"),
)
# QGIS's own startup network use, switched off in every harness profile. Measured on QGIS
# 3.44.9 (2026-09-28, fresh profile, PYQGIS_STARTUP probe that pumps the event loop): the
# welcome page fetches https://feed.qgis.org/ during startup, before PYQGIS_STARTUP runs, so
# the driver's Qt guard cannot see it (the fetched entries appeared under
# app/news-feed/items/httpsfeedqgisorg/). 'core/httpsfeedqgisorg/disabled' (the untyped key
# built from QgsNewsFeedParser.keyForFeed) stops it; app/news-feed/items/<feed>/disabled and
# core/NewsFeed/<feed>/disabled do not. The version check (qgis/checkVersion, default true in
# a fresh profile) is off too.
# Two more, for QGIS's own startup once a deferred driver start lets it finish (rebuild-wave5-code-review.md
# W6; qgis-headless runs 36433346678 to 36438228993): QGIS 4.2.3 fetches https://feed.qgis.org/ unless its
# settings-tree entry app/news-feed/items/<feed>/disabled is true (the 3.44 key above is not read there), and
# both Linux images download Open Sans from https://github.com/google/fonts unless fonts/downloadMissingFonts
# (QgsSettingsTree, default true) is false. They belong in the profile itself: QGIS 4.2.3 did not read them
# from the driver's redirected settings, and the font download is queued before PYQGIS_STARTUP runs.
OFFLINE_PROFILE_LINES = (
    "",
    "[core]",
    "httpsfeedqgisorg\\disabled=true",
    "",
    "[app]",
    "news-feed\\items\\httpsfeedqgisorg\\disabled=true",
    "",
    "[fonts]",
    "downloadMissingFonts=false",
    "",
    "[qgis]",
    "checkVersion=false",
    "allowVersionCheck=false",
)
PROFILE_LINES = KEYCHAIN_LINES + OFFLINE_PROFILE_LINES
OFFLINE_REQUIRED = (
    ("core", "httpsfeedqgisorg\\disabled=true"),
    ("app", "news-feed\\items\\httpsfeedqgisorg\\disabled=true"),
    ("fonts", "downloadMissingFonts=false"),
    ("qgis", "checkVersion=false"),
)


def ini_lines_by_section(text: str) -> set:
    """``{(section, stripped line)}`` for an INI file's text (section '' before the first header)."""

    section, found = "", set()
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
        elif line:
            found.add((section, line))
    return found


def should_scrub(name: str) -> bool:
    """True if ``name`` is an environment variable the harness removes (the offline flags are kept)."""

    if name in OFFLINE_ENV or name.startswith(KEEP_PREFIXES):
        return False
    if name in SCRUB_EXACT or name.lower() in SCRUB_PROXY_LOWER:
        return True
    if name.startswith(SCRUB_PREFIXES):
        return True
    return name.endswith(SCRUB_SUFFIXES)


def scrub_mapping(env) -> list:
    """Remove scrubbed names from a mutable mapping in place; return the removed names."""

    removed = sorted(name for name in list(env) if should_scrub(name))
    for name in removed:
        del env[name]
    return removed


def scrub_environ() -> int:
    """Scrub ``os.environ`` in place, then set the offline flags. Returns how many names were removed."""

    removed = scrub_mapping(os.environ)
    os.environ.update(OFFLINE_ENV)
    return len(removed)


def subprocess_env(extra=None) -> dict:
    """A copy of ``os.environ`` for a child process: scrubbed, offline, no interpreter leakage."""

    env = dict(os.environ)
    scrub_mapping(env)
    for name in SUBPROCESS_SCRUB_EXACT:
        env.pop(name, None)
    env.update(OFFLINE_ENV)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


# --------------------------------------------------------------------------- network guard

_LOOPBACK_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})


def is_loopback_host(host) -> bool:
    """True for loopback literals and the localhost names. Other names are not resolved."""

    if host is None:
        return False
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    host = str(host).strip().strip("[]").lower()
    if host in _LOOPBACK_NAMES:
        return True
    host = host.split("%", 1)[0]  # IPv6 zone id
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_numeric_host(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    try:
        ipaddress.ip_address(str(host).strip("[]").split("%", 1)[0])
        return True
    except ValueError:
        return False


class OutboundNetworkBlocked(ConnectionRefusedError):
    """Raised for a blocked non-loopback connection or name lookup."""


class NetworkGuard:
    """Blocks and records Python-level outbound network use that is not loopback.

    Covers ``socket.socket.connect``, ``connect_ex``, ``sendto``, ``socket.getaddrinfo``,
    ``socket.gethostbyname`` and ``socket.gethostbyaddr``. Unix sockets are allowed. A reverse
    lookup of a loopback address is answered locally without a lookup: inside QGIS
    ``socket.getfqdn("127.0.0.1")`` (called by ``http.server.HTTPServer``) was observed to
    take about 35 s (2026-09-27). It cannot see traffic made by
    native code that does not go through Python's socket module (gRPC core, Qt); the QGIS
    driver guards Qt separately and fixtures pass only loopback endpoints to gRPC.
    Violations are recorded even when the caller swallows the exception, so a test can
    fail on them afterwards.
    """

    def __init__(self):
        self.violations = []
        self._lock = threading.Lock()
        self._saved = None

    @property
    def installed(self) -> bool:
        return self._saved is not None

    def _record(self, kind, host, port):
        entry = {"kind": kind, "host": str(host), "port": port}
        with self._lock:
            self.violations.append(entry)
        return entry

    def _check_address(self, kind, family, address):
        if family not in (socket.AF_INET, socket.AF_INET6):
            return
        if not isinstance(address, tuple) or not address:
            return
        host, port = address[0], (address[1] if len(address) > 1 else None)
        if not is_loopback_host(host):
            self._record(kind, host, port)
            raise OutboundNetworkBlocked(f"harness blocked outbound {kind} to {host}:{port} (loopback only)")

    def install(self):
        if self.installed:
            return self
        guard = self
        sock_cls = socket.socket
        saved = {
            "connect": sock_cls.connect,
            "connect_ex": sock_cls.connect_ex,
            "sendto": sock_cls.sendto,
            "getaddrinfo": socket.getaddrinfo,
            "gethostbyname": socket.gethostbyname,
            "gethostbyaddr": socket.gethostbyaddr,
            # Methods inherited from _socket.socket are not in the subclass __dict__;
            # uninstall deletes them again instead of pinning the C descriptors.
            "own": {name for name in ("connect", "connect_ex", "sendto") if name in sock_cls.__dict__},
        }

        def connect(self, address):
            guard._check_address("connect", self.family, address)
            return saved["connect"](self, address)

        def connect_ex(self, address):
            guard._check_address("connect", self.family, address)
            return saved["connect_ex"](self, address)

        def sendto(self, data, *args):
            address = args[-1] if args else None
            guard._check_address("sendto", self.family, address)
            return saved["sendto"](self, data, *args)

        def getaddrinfo(host, *args, **kwargs):
            if host is not None and not is_loopback_host(host) and not _is_numeric_host(host):
                guard._record("resolve", host, args[0] if args else kwargs.get("port"))
                raise OutboundNetworkBlocked(f"harness blocked name lookup of {host!r} (loopback only)")
            return saved["getaddrinfo"](host, *args, **kwargs)

        def gethostbyname(host):
            if not is_loopback_host(host) and not _is_numeric_host(host):
                guard._record("resolve", host, None)
                raise OutboundNetworkBlocked(f"harness blocked name lookup of {host!r} (loopback only)")
            return saved["gethostbyname"](host)

        def gethostbyaddr(host):
            if is_loopback_host(host):
                address = "127.0.0.1" if not _is_numeric_host(host) else str(host).strip("[]")
                return ("localhost", [], [address])
            guard._record("reverse", host, None)
            raise OutboundNetworkBlocked(f"harness blocked reverse lookup of {host!r} (loopback only)")

        sock_cls.connect = connect
        sock_cls.connect_ex = connect_ex
        sock_cls.sendto = sendto
        socket.getaddrinfo = getaddrinfo
        socket.gethostbyname = gethostbyname
        socket.gethostbyaddr = gethostbyaddr
        self._saved = saved
        return self

    def uninstall(self):
        if not self.installed:
            return
        saved, self._saved = self._saved, None
        for name in ("connect", "connect_ex", "sendto"):
            if name in saved["own"]:
                setattr(socket.socket, name, saved[name])
            else:
                delattr(socket.socket, name)
        socket.getaddrinfo = saved["getaddrinfo"]
        socket.gethostbyname = saved["gethostbyname"]
        socket.gethostbyaddr = saved["gethostbyaddr"]

    def snapshot(self) -> int:
        with self._lock:
            return len(self.violations)

    def since(self, mark: int) -> list:
        with self._lock:
            return list(self.violations[mark:])


__all__ = [
    "KEEP_PREFIXES",
    "KEYCHAIN_LINES",
    "KEYCHAIN_REQUIRED",
    "OFFLINE_PROFILE_LINES",
    "OFFLINE_REQUIRED",
    "PROFILE_LINES",
    "ini_lines_by_section",
    "NetworkGuard",
    "OFFLINE_ENV",
    "OutboundNetworkBlocked",
    "SCRUB_EXACT",
    "SCRUB_PREFIXES",
    "SCRUB_SUFFIXES",
    "is_loopback_host",
    "scrub_environ",
    "scrub_mapping",
    "should_scrub",
    "subprocess_env",
]
