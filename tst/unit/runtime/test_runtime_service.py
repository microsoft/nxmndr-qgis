# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The worker's gRPC service on the backend's create_server/stop_server (backend follow-up request [0]).

In-process, standard library plus unittest.mock: ``nxmndr.server.server`` and the
generated stubs are stand-ins, so this checks what the worker calls and in which order,
not the backend (the real server starts in test_runtime_real_service.py and in chunk 3's
QGIS.app probe, whose local worker runs the matched backend).
"""

import sys
import types
import unittest
from unittest import mock

from _runtime_support import CONTRACTS_DIR, WORKER_SRC

if WORKER_SRC not in sys.path:
    sys.path.insert(0, WORKER_SRC)

from nxmndr_worker.control import SHUTDOWN_GRACE_S  # noqa: E402
from nxmndr_worker.main import main  # noqa: E402
from nxmndr_worker.service import NxmndrService, ServiceStartError  # noqa: E402


def _backend(create_server, stop_server):
    """Stand-in ``nxmndr`` package with ``server.server`` and ``inference`` stubs, and a stand-in ``grpc``.

    ``grpc`` is stubbed like ``nxmndr``: this test checks the worker's calls, and a test interpreter
    without grpcio (a plain pytest venv, QGIS's own Python) must run it (ci-linux-smoke interface [5]).
    """

    pb2 = types.ModuleType("nxmndr.inference.inference_pb2")
    pb2.HealthRequest = mock.Mock(name="HealthRequest")
    pb2.CapabilitiesRequest = mock.Mock(name="CapabilitiesRequest")
    grpc_stubs = types.ModuleType("nxmndr.inference.inference_pb2_grpc")
    stub = mock.Mock()
    stub.Health.return_value = mock.Mock(ready=True, message="")
    stub.Capabilities.return_value = mock.Mock(capabilities=[mock.Mock(key="stream_context_version", value="1")])
    grpc_stubs.InferenceServiceStub = mock.Mock(return_value=stub)
    inference = types.ModuleType("nxmndr.inference")
    inference.inference_pb2, inference.inference_pb2_grpc = pb2, grpc_stubs
    srv = types.ModuleType("nxmndr.server.server")
    srv.create_server, srv.stop_server = create_server, stop_server
    server_pkg = types.ModuleType("nxmndr.server")
    server_pkg.server = srv
    root = types.ModuleType("nxmndr")
    root.inference, root.server = inference, server_pkg
    grpc = types.ModuleType("grpc")
    grpc.insecure_channel = mock.Mock(name="grpc.insecure_channel", return_value=mock.Mock())
    return {"nxmndr": root, "nxmndr.inference": inference, "nxmndr.inference.inference_pb2": pb2,
            "nxmndr.inference.inference_pb2_grpc": grpc_stubs, "nxmndr.server": server_pkg,
            "nxmndr.server.server": srv, "grpc": grpc}


class CreateServerTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.server, self.servicer = mock.Mock(name="grpc.Server"), mock.Mock(name="InferenceService")
        self.servicer.rpc_manager.shutdown.side_effect = lambda: self.calls.append("rpc_manager.shutdown")

        def create_server(host, port, *, model_cache_dir=None, max_cores=4):
            self.calls.append(("create_server", host, port, model_cache_dir, max_cores))
            return self.server, 50123, self.servicer

        def stop_server(server, service, *, grace=5.0):
            self.calls.append(("stop_server", server, service, grace))

        self.create_server, self.stop_server = create_server, stop_server

    def backend(self, **overrides):
        modules = _backend(overrides.get("create_server", self.create_server), self.stop_server)
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_start_binds_through_create_server_and_stop_uses_stop_server(self):
        self.backend()
        service = NxmndrService(model_cache_dir="/cache", max_cores=2)
        self.assertEqual(service.start(), "127.0.0.1:50123")
        self.assertEqual(service.capabilities(), {"stream_context_version": "1"})
        service.stop(1.5)
        self.assertEqual(self.calls, [
            ("create_server", "127.0.0.1", 0, "/cache", 2),
            ("stop_server", self.server, self.servicer, 1.5),
            "rpc_manager.shutdown",  # an older stop_server left the Torch RPC worker running
        ])
        self.server.stop.assert_not_called()

    def test_empty_cache_dir_means_the_backend_default(self):
        self.backend()
        NxmndrService().start()
        self.assertEqual(self.calls[0], ("create_server", "127.0.0.1", 0, None, 4))

    def test_a_bind_failure_is_a_service_start_error(self):
        def refuse(host, port, **kwargs):
            raise RuntimeError("Failed to bind to address 127.0.0.1:0")

        self.backend(create_server=refuse)
        with self.assertRaises(ServiceStartError) as caught:
            NxmndrService().start()
        self.assertIn("Could not bind a loopback port", str(caught.exception))

    def test_the_first_capabilities_has_no_deadline_of_its_own(self):
        """A cold first start took longer than 30 s in the first Capabilities and failed with
        DEADLINE_EXCEEDED; the host's startup bound is the only limit on it."""

        self.backend()
        stub = sys.modules["nxmndr.inference.inference_pb2_grpc"].InferenceServiceStub.return_value
        NxmndrService().start()
        self.assertIsNone(stub.Capabilities.call_args.kwargs["timeout"])
        self.assertIsNotNone(stub.Health.call_args.kwargs["timeout"])


class WarmUpTest(unittest.TestCase):
    """``--warm-up``, the installer's last step: the service starts once and stops, and the worker
    exits without taking over stdio (there is no host on the other end)."""

    def warm_up(self, service):
        with mock.patch("logging.basicConfig"), \
                mock.patch("nxmndr_worker.main.ProtocolChannel.take_over", side_effect=AssertionError("stdio")):
            return main(["--warm-up", "--contracts-dir", CONTRACTS_DIR], service=service)

    def test_the_service_starts_once_and_stops(self):
        service = mock.Mock()
        service.start.return_value = "127.0.0.1:50123"
        self.assertEqual(self.warm_up(service), 0)
        service.start.assert_called_once_with()
        service.stop.assert_called_once_with(SHUTDOWN_GRACE_S)

    def test_a_service_that_does_not_start_fails_the_warm_up(self):
        service = mock.Mock()
        service.start.side_effect = ServiceStartError("Could not bind a loopback port")
        self.assertEqual(self.warm_up(service), 3)
        service.stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
