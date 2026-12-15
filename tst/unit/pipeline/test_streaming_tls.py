# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The endpoint's scheme selects the transport; the plugin passes it through.

``GrpcTileSession`` hands the configured endpoint, unchanged, to both wire clients
(control and stream); the wire client (``nxmndr.client.parse_endpoint``) turns
``https://`` into TLS and ``http://``, ``grpc://`` or a bare ``host:port`` (the
local worker's, or a remote provider saved without a scheme) into plaintext. The
plugin has no TLS logic of its own; it refuses an https endpoint only when the
installed wire client predates that rule.

A remote provider an earlier build saved as ``https://host:port`` is migrated once to
``host:port`` and reaches the wire clients in that form; that case needs
QGIS's Python for the settings.

The fake-wire cases run anywhere. The real cases build the nxmndr-wire wheel from
the matched backend commit's export (``NXMNDR_TEST_BACKEND_SRC``, which pytest's
``--backend-root`` sets; the build needs setuptools) with the backend's own
``wire/build_wire_dist.py``, the way the harness builds it for its QGIS runs, and
run one subprocess of this interpreter with that wheel first on ``sys.path`` (so
the wire client under test is the one the plugin installs), grpc, and a throwaway
CA from ``cryptography``, trusted there through ``GRPC_DEFAULT_SSL_ROOTS_FILE_PATH``
(standing in for a system trust store). A loopback TLS echo server records each
RPC's transport security type. They skip where grpc or cryptography is not
importable (QGIS's standalone Python) or no backend export is given.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import _pipeline_support as sup

from nxmndr_qgis.inference.orchestrator import TileRequest, TransportError
from nxmndr_qgis.inference.streaming import GrpcTileSession
from test_pipeline_streaming import fake_wire, job

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND_SRC = os.environ.get("NXMNDR_TEST_BACKEND_SRC", "")
WIRE_BUILDER = os.path.join(BACKEND_SRC, "wire", "build_wire_dist.py") if BACKEND_SRC else ""
HAVE_REAL = all(importlib.util.find_spec(m) is not None for m in ("grpc", "cryptography", "numpy"))
try:  # QGIS's own Python; the dev venv has no qgis (the Qt binding, as tst/unit/cloud checks it)
    import qgis.PyQt.QtCore  # noqa: F401

    HAVE_QGIS = True
except ImportError:
    HAVE_QGIS = False


def _new_wire():
    wire, log, client_cls = fake_wire()
    wire[0].parse_endpoint = lambda endpoint: endpoint  # a wire client with the scheme rule
    return wire, log, client_cls


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class EndpointPassThroughTest(unittest.TestCase):
    def _run(self, endpoint, wire):
        import numpy as np

        session = GrpcTileSession(endpoint, timeout_s=5.0, wire=wire)
        req, manifest = job()
        session.open(manifest, req)
        tile = TileRequest("t0", np.zeros((2, 2, 3), np.uint8), {})
        list(session.stream(iter([tile]), on_tile_start=lambda _t: None, cancel_fn=lambda: False))
        session.close()

    def test_https_endpoint_reaches_both_wire_clients_unchanged(self):
        wire, _, client_cls = _new_wire()
        self._run("https://inference.example:8443", wire)
        self.assertEqual([c.endpoint for c in client_cls.instances], ["https://inference.example:8443"] * 2)

    def test_loopback_endpoint_reaches_both_wire_clients_unchanged(self):
        wire, _, client_cls = _new_wire()
        self._run("127.0.0.1:50051", wire)
        self.assertEqual([c.endpoint for c in client_cls.instances], ["127.0.0.1:50051"] * 2)

    def test_a_bare_remote_host_port_reaches_both_wire_clients_unchanged(self):
        # A remote provider saved as host:port: no scheme is added on the way.
        wire, _, client_cls = _new_wire()
        self._run("gpu.example.org:50051", wire)
        self.assertEqual([c.endpoint for c in client_cls.instances], ["gpu.example.org:50051"] * 2)

    def test_a_wire_client_without_the_scheme_rule_is_refused_for_https(self):
        wire, _, client_cls = fake_wire()  # no parse_endpoint: it would dial https in plaintext
        with self.assertRaises(TransportError) as ctx:
            GrpcTileSession("https://inference.example:8443", timeout_s=5.0, wire=wire)
        self.assertEqual(ctx.exception.code, "transport_failed")
        self.assertIn("predates TLS endpoints", str(ctx.exception))
        self.assertEqual(client_cls.instances, [])
        GrpcTileSession("127.0.0.1:50051", timeout_s=5.0, wire=wire)  # plaintext stays usable


@unittest.skipUnless(HAVE_QGIS and sup.HAVE_NUMPY, "needs QGIS's Python (qgis.core settings) and numpy")
class MigratedEndpointTest(unittest.TestCase):
    """Settings, provider registry, job endpoint, session, wire clients, with an earlier build's entry.

    QSettings are redirected to a temporary directory, as tst/unit/cloud does. The wire
    clients are the fake ones: QGIS's standalone Python has no grpc. That a bare
    ``host:port`` gets a plaintext channel from the shipped wire client is
    ``RealWireClientTransportTest.test_a_bare_remote_host_port_gets_a_plaintext_channel_to_that_target``.
    """

    @classmethod
    def setUpClass(cls):
        from qgis.PyQt.QtCore import QCoreApplication, QSettings

        cls.tmp = tempfile.mkdtemp(prefix="nxmndr-tls-settings-")
        ini = QSettings.Format.IniFormat if hasattr(QSettings, "Format") else QSettings.IniFormat
        for scope in ("UserScope", "SystemScope"):
            QSettings.setPath(ini, getattr(getattr(QSettings, "Scope", QSettings), scope), cls.tmp)
        QSettings.setDefaultFormat(ini)
        QCoreApplication.setOrganizationName("nxmndr-test")
        QCoreApplication.setApplicationName("pipeline-tls")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_a_migrated_https_entry_reaches_both_wire_clients_as_host_port(self):
        import numpy as np
        from qgis.core import QgsSettings

        from nxmndr_qgis import plugin_settings, provider_registry
        from nxmndr_qgis.widgets.inference_worker import resolve_endpoint

        raw = QgsSettings()
        raw.remove("plugins/nxmndr")  # no schema marker: an earlier build's profile
        raw.setValue(f"plugins/nxmndr/{plugin_settings.INFERENCE_KEY_REMOTE_PROVIDERS}",
                     json.dumps([{"name": "GPU box", "url": "https://gpu.example.org:50051"}]))
        raw.sync()
        registry = provider_registry.initialize_provider_registry(plugin_settings.PluginSettings())
        endpoint = resolve_endpoint(registry.provider_config("remote-0", timeout_s=5.0))
        self.assertEqual(endpoint, "gpu.example.org:50051")

        wire, _, client_cls = _new_wire()
        session = GrpcTileSession(endpoint, timeout_s=5.0, wire=wire)
        req, manifest = job()
        session.open(manifest, req)
        tile = TileRequest("t0", np.zeros((2, 2, 3), np.uint8), {})
        list(session.stream(iter([tile]), on_tile_start=lambda _t: None, cancel_fn=lambda: False))
        session.close()
        self.assertEqual([c.endpoint for c in client_cls.instances], ["gpu.example.org:50051"] * 2)


PROBE = r'''
import json, os, sys
from concurrent import futures

wheel, pipeline_dir, pki_dir = sys.argv[1:4]
sys.path.insert(0, wheel)
sys.path.insert(0, pipeline_dir)
import grpc
import numpy as np
import _pipeline_support as sup
from nxmndr import client as wire_client, tensor_bundle
from nxmndr.inference import inference_pb2 as pb2, inference_pb2_grpc as pb2_grpc
from nxmndr_qgis.inference.orchestrator import TileRequest, TransportError
from nxmndr_qgis.inference.streaming import GrpcTileSession

out = {"client_file": wire_client.__file__}


def read(name):
    with open(os.path.join(pki_dir, name), "rb") as fh:
        return fh.read()


class Echo(pb2_grpc.InferenceServiceServicer):
    def __init__(self):
        self.seen = []

    def _note(self, name, context):
        kind = context.auth_context().get("transport_security_type", [b"none"])[0].decode()
        self.seen.append([name, kind])

    def Capabilities(self, request, context):
        self._note("Capabilities", context)
        return pb2.CapabilitiesResponse(capabilities=[
            pb2.CapabilityInfo(key="stream_context_version", value="1"),
            pb2.CapabilityInfo(key="stream_default_chunk_bytes", value="65536")])

    def OpenSession(self, request, context):
        self._note("OpenSession", context)
        return pb2.OpenSessionResponse(session_id=request.session_id, status="ok", max_inflight=2,
                                       max_tile_bytes=1 << 20)

    def StreamPredict(self, request_iterator, context):
        self._note("StreamPredict", context)
        tiles = {}
        for req in request_iterator:
            tile_id = req.context["tile_id"]
            buf = tiles.setdefault(tile_id, [bytearray(), list(req.shape), req.dtype])
            buf[0].extend(req.chunk)
            if req.end_of_sequence:
                data, shape, dtype = tiles.pop(tile_id)
                yield pb2.StreamPredictResponse(output=bytes(data), shape=shape, dtype=dtype, end_of_sequence=True,
                                                metadata={"tile_id": tile_id,
                                                          "session_id": req.context.get("session_id", "")})

    def CloseSession(self, request, context):
        self._note("CloseSession", context)
        return pb2.CloseSessionResponse(status="closed")


def serve(cert=None):
    servicer = Echo()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb2_grpc.add_InferenceServiceServicer_to_server(servicer, server)
    if cert is None:
        port = server.add_insecure_port("127.0.0.1:0")
    else:
        creds = grpc.ssl_server_credentials([(read(cert + ".key"), read(cert + ".pem"))])
        port = server.add_secure_port("127.0.0.1:0", creds)
    server.start()
    return server, servicer, port


def job_run(endpoint):
    desc = sup.descriptor(32, 32, bands=(1, 2, 3), dtype="uint8")
    req = sup.request(desc, sup.tiling(16))
    manifest = sup.build_manifest(req, session_id="sess-tls")
    session = None
    try:
        session = GrpcTileSession(endpoint, timeout_s=5.0, wire=(wire_client, tensor_bundle))
        session.open(manifest, req)
        tiles = [TileRequest(f"t{i}", np.full((2, 2, 3), i, np.uint8), {}) for i in range(2)]
        got = list(session.stream(iter(tiles), on_tile_start=lambda _t: None, cancel_fn=lambda: False))
        return {"ok": True, "tiles": [[r.tile_id, list(r.output)] for r in got], "close": session.close()}
    except TransportError as exc:
        if session is not None:
            session.close()
        return {"ok": False, "code": exc.code, "error": str(exc)}


tls_server, tls_seen, tls_port = serve("loopback")
other_server, other_seen, other_port = serve("other")
plain_server, plain_seen, plain_port = serve()
out["tls"] = job_run(f"https://127.0.0.1:{tls_port}")
out["tls_seen"] = tls_seen.seen
out["mismatch"] = job_run(f"https://127.0.0.1:{other_port}")
out["mismatch_seen"] = other_seen.seen
out["plaintext"] = job_run(f"127.0.0.1:{plain_port}")
out["plaintext_seen"] = plain_seen.seen

made = []
real_insecure = grpc.insecure_channel
grpc.secure_channel = lambda target, creds, options=None: made.append(["secure", target]) or real_insecure("127.0.0.1:1")
grpc.insecure_channel = lambda target, options=None: made.append(["insecure", target]) or real_insecure("127.0.0.1:1")
out["intercept"] = job_run("https://example.invalid:443")
out["intercept_made"] = list(made)
made.clear()
out["intercept_bare"] = job_run("example.invalid:50051")
out["intercept_bare_made"] = made
for server in (tls_server, other_server, plain_server):
    server.stop(0).wait()
print("@@" + json.dumps(out))
'''


def _write_pki(directory):
    import datetime
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.datetime.now(datetime.timezone.utc)

    def name(cn):
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    def builder(subject, issuer, key):
        return (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer).public_key(key)
                .serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(minutes=5))
                .not_valid_after(now + datetime.timedelta(hours=1)))

    def write(filename, data):
        with open(os.path.join(directory, filename), "wb") as fh:
            fh.write(data)

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = (builder(name("nxmndr plugin test CA"), name("nxmndr plugin test CA"), ca_key.public_key())
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), critical=True)
          .sign(ca_key, hashes.SHA256()))
    write("ca.pem", ca.public_bytes(serialization.Encoding.PEM))
    for stem, san in (("loopback", x509.IPAddress(ipaddress.ip_address("127.0.0.1"))),
                      ("other", x509.DNSName("other.invalid"))):
        key = ec.generate_private_key(ec.SECP256R1())
        cert = (builder(name(stem), name("nxmndr plugin test CA"), key.public_key())
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.SubjectAlternativeName([san]), critical=False)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(ca_key, hashes.SHA256()))
        write(stem + ".pem", cert.public_bytes(serialization.Encoding.PEM))
        write(stem + ".key", key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))


@unittest.skipUnless(HAVE_REAL, "needs grpc, cryptography and numpy in this interpreter (not QGIS's standalone Python)")
@unittest.skipUnless(WIRE_BUILDER and os.path.isfile(WIRE_BUILDER),
                     "no NXMNDR_TEST_BACKEND_SRC with wire/build_wire_dist.py (pytest --backend-root sets it)")
class RealWireClientTransportTest(unittest.TestCase):
    """The shipped wire client under the plugin's session: one subprocess, several checks."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="nxmndr-tls-")
        wheel_dir = os.path.join(cls.tmp, "wire")
        built = subprocess.run([sys.executable, "-B", WIRE_BUILDER, "--out", wheel_dir], capture_output=True,
                               text=True, timeout=300, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if built.returncode != 0:
            raise AssertionError(f"build_wire_dist.py failed ({built.returncode}):\n{built.stderr[-4000:]}")
        cls.wheel = built.stdout.strip().splitlines()[-1]
        _write_pki(cls.tmp)
        env = dict(os.environ, GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=os.path.join(cls.tmp, "ca.pem"),
                   PYTHONDONTWRITEBYTECODE="1")
        for var in ("http_proxy", "https_proxy", "grpc_proxy", "HTTP_PROXY", "HTTPS_PROXY", "GRPC_PROXY"):
            env.pop(var, None)
        proc = subprocess.run([sys.executable, "-B", "-c", PROBE, cls.wheel, HERE, cls.tmp],
                              capture_output=True, text=True, timeout=180, env=env, cwd=HERE)
        lines = [line for line in proc.stdout.splitlines() if line.startswith("@@")]
        if proc.returncode != 0 or not lines:
            raise AssertionError(f"probe failed ({proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
        cls.out = json.loads(lines[-1][2:])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_the_wire_client_is_the_shipped_wheel(self):
        self.assertTrue(self.out["client_file"].startswith(self.wheel), self.out["client_file"])

    def test_an_https_job_runs_every_rpc_over_tls(self):
        tls = self.out["tls"]
        self.assertTrue(tls["ok"], tls)
        self.assertEqual(tls["tiles"], [["t0", [0] * 12], ["t1", [1] * 12]])
        self.assertEqual(tls["close"], "closed")
        self.assertEqual(self.out["tls_seen"], [["Capabilities", "ssl"], ["OpenSession", "ssl"],
                                                ["StreamPredict", "ssl"], ["CloseSession", "ssl"]])

    def test_a_certificate_for_another_name_fails_and_nothing_reaches_the_server(self):
        mismatch = self.out["mismatch"]
        self.assertFalse(mismatch["ok"], mismatch)
        self.assertEqual(mismatch["code"], "transport_failed")
        self.assertIn("hostname verification", mismatch["error"].lower())
        self.assertEqual(self.out["mismatch_seen"], [])

    def test_the_loopback_plaintext_endpoint_still_works(self):
        plain = self.out["plaintext"]
        self.assertTrue(plain["ok"], plain)
        self.assertEqual([name for name, _ in self.out["plaintext_seen"]],
                         ["Capabilities", "OpenSession", "StreamPredict", "CloseSession"])
        self.assertTrue(all(kind != "ssl" for _, kind in self.out["plaintext_seen"]), self.out["plaintext_seen"])

    def test_intercepted_factories_show_a_secure_channel_to_the_https_host(self):
        self.assertFalse(self.out["intercept"]["ok"])  # the stand-in channel goes nowhere
        made = self.out["intercept_made"]  # one channel per wire client, reused across retries (older: one per attempt)
        self.assertTrue(made, made)
        self.assertEqual({tuple(m) for m in made}, {("secure", "example.invalid:443")})

    def test_a_bare_remote_host_port_gets_a_plaintext_channel_to_that_target(self):
        self.assertFalse(self.out["intercept_bare"]["ok"])  # the stand-in channel goes nowhere
        made = self.out["intercept_bare_made"]
        self.assertTrue(made, made)
        self.assertEqual({tuple(m) for m in made}, {("insecure", "example.invalid:50051")})


if __name__ == "__main__":
    unittest.main()
