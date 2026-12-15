# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Isolated worker runtime: launch, supervise and diagnose the nxmndr worker process.

Standard library plus the plugin's contracts only, so it is safe on the plugin-load
path. The Qt binding (QProcess transport, QTimer scheduler, signals) lives in
``runtime.qt`` and is imported only by Qt code. The worker package itself lives
outside the plugin, in the repository's ``worker/`` directory.

Typical use inside QGIS::

    from .runtime import RuntimeSettings, WorkerSupervisor, build_launch_spec
    from .runtime.qt import QProcessTransport, QtScheduler

    settings = RuntimeSettings.load(QgsSettings().value)
    scheduler = QtScheduler()
    supervisor = WorkerSupervisor(
        lambda: build_launch_spec(settings, work_dir=...)[0],
        QProcessTransport, scheduler, listener=...)
    supervisor.start()          # ready -> supervisor.endpoint is the gRPC address
    ...
    supervisor.stop()           # on plugin unload: bounded shutdown
"""

from .diagnostics import compare_environments, host_environment, worker_environment
from .environment import WorkerEnvironment, build_worker_env, qgis_private_prefixes
from .errors import ERROR_KINDS, WorkerError, WorkerLaunchError, WorkerNotReady
from .launch import (
    build_launch_spec,
    check_interpreter,
    default_contracts_dir,
    environment_has_module,
    probe_worker,
)
from .settings import RuntimeSettings, Timeouts
from .supervisor import (
    EXPECTED_WORKER_VERSION,
    FAILED,
    IDLE,
    READY,
    STARTING,
    STATES,
    STOPPING,
    SupervisorListener,
    WorkerSupervisor,
)
from .transport import EventLoop, LaunchSpec, SubprocessTransport

__all__ = [
    "ERROR_KINDS",
    "EXPECTED_WORKER_VERSION",
    "EventLoop",
    "FAILED",
    "IDLE",
    "LaunchSpec",
    "READY",
    "RuntimeSettings",
    "STARTING",
    "STATES",
    "STOPPING",
    "SubprocessTransport",
    "SupervisorListener",
    "Timeouts",
    "WorkerEnvironment",
    "WorkerError",
    "WorkerLaunchError",
    "WorkerNotReady",
    "WorkerSupervisor",
    "build_launch_spec",
    "build_worker_env",
    "check_interpreter",
    "compare_environments",
    "default_contracts_dir",
    "environment_has_module",
    "host_environment",
    "probe_worker",
    "qgis_private_prefixes",
    "worker_environment",
]
