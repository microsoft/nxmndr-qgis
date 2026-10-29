# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The real nxmndr gRPC InferenceService, bound to a loopback ephemeral port.

The backend builds the server: ``nxmndr.server.create_server(host, 0, ...)`` binds
``127.0.0.1:0`` without blocking and ``stop_server`` stops gRPC with a grace period,
drains the model cache (lease API) and then stops the Torch RPC worker. The worker
checks the server over loopback (Health, then Capabilities) before announcing it. A
backend without ``create_server`` (an nxmndr older than the matched backend) is
refused: rebuild the worker environment from the matched backend.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

log = logging.getLogger("nxmndr_worker.service")

# serve() and InferenceService default to 4 worker slots.
DEFAULT_MAX_CORES = 4
# Health answers at once on a started server; the bound only stops a wait on one that does not.
SELF_CHECK_TIMEOUT_S = 30.0


class ServiceStartError(RuntimeError):
    """The gRPC service could not start; the message says what to do."""


class NxmndrService:
    def __init__(self, *, host: str = "127.0.0.1", model_cache_dir: str = "", max_cores: int = 0) -> None:
        self._host = host
        self._model_cache_dir = model_cache_dir
        self._max_cores = max_cores or DEFAULT_MAX_CORES
        self._server = None
        self._servicer = None
        self._stop_server = None
        self._caps: Dict[str, str] = {}

    def start(self) -> str:
        try:
            import grpc
            from nxmndr.inference import inference_pb2, inference_pb2_grpc
            from nxmndr.server import server as srv
        except Exception as exc:
            raise ServiceStartError(
                f"The worker environment cannot import nxmndr's gRPC server ({type(exc).__name__}: {exc}). "
                "Repair it with worker/install_worker_env.py."
            ) from exc

        create_server = getattr(srv, "create_server", None)
        self._stop_server = getattr(srv, "stop_server", None)
        if create_server is None or self._stop_server is None:
            raise ServiceStartError(
                "The worker environment's nxmndr has no create_server/stop_server: it is older than "
                "the matched backend. Rebuild the worker environment from the matched backend with "
                "worker/install_worker_env.py.")
        try:
            self._server, port, self._servicer = create_server(
                self._host, 0, model_cache_dir=self._model_cache_dir or None, max_cores=self._max_cores)
        except RuntimeError as exc:  # grpcio: the address cannot be bound
            raise ServiceStartError(
                f"Could not bind a loopback port on {self._host} for the gRPC service: {exc}") from exc
        endpoint = f"{self._host}:{port}"

        channel = grpc.insecure_channel(endpoint)
        try:
            stub = inference_pb2_grpc.InferenceServiceStub(channel)
            health = stub.Health(inference_pb2.HealthRequest(), timeout=SELF_CHECK_TIMEOUT_S)
            if not health.ready:
                raise ServiceStartError(f"The gRPC service reports not ready: {health.message}")
            # No deadline here. The first Capabilities lists the backend's model catalog and the
            # input sizes of its classes (and, in a new home directory, matplotlib builds its font
            # cache), and later calls read those caches. On a first start that the installer's warm-up
            # did not precede it took 22 s on an Apple M4 Max and about 70 s with the CPU and disk
            # throttled, where the 30 s deadline it had failed the start with DEADLINE_EXCEEDED. The
            # host bounds the whole startup (runtime Timeouts.startup_s) and stops a worker that is
            # not ready by then.
            caps = stub.Capabilities(inference_pb2.CapabilitiesRequest(), timeout=None)
            self._caps = {item.key: item.value for item in caps.capabilities}
        finally:
            channel.close()
        log.info("nxmndr gRPC service listening on %s", endpoint)
        return endpoint

    def capabilities(self) -> Dict[str, str]:
        return dict(self._caps)

    def stop(self, grace: float) -> None:
        server, self._server = self._server, None
        servicer, self._servicer = self._servicer, None
        if server is not None and servicer is not None:
            self._stop_server(server, servicer, grace=grace)  # gRPC stop, then the model cache drains
        if servicer is None:
            return
        # An older stop_server left the Torch RPC worker running; after one that stops it, a no-op.
        rpc: Optional[object] = getattr(servicer, "rpc_manager", None)
        if rpc is not None and callable(getattr(rpc, "shutdown", None)):
            rpc.shutdown()


__all__ = ["NxmndrService", "ServiceStartError"]
