# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Runtime settings: which Python runs the worker and how it is started (standard library only).

This is the interface the Settings dialog's Runtime section (chunk 5) binds to.
Values are plain data; ``load``/``save`` take the settings accessors so this
module never imports qgis. Keys live under the plugin's existing prefix
``plugins/nxmndr``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict

SETTINGS_PREFIX = "plugins/nxmndr"
SETTINGS_KEYS = {
    "worker_python": "runtime/worker_python",
    "worker_source_dir": "runtime/worker_source_dir",
    "model_cache_dir": "runtime/model_cache_dir",
    "max_cores": "runtime/max_cores",
}


@dataclass(frozen=True)
class RuntimeSettings:
    """Launch settings for the local worker.

    ``worker_python``: the worker environment's interpreter. Required and explicit:
    under QGIS ``sys.executable`` is the QGIS binary or QGIS's own Python, and the
    worker must never run in QGIS's environment.
    ``worker_source_dir``: developer option; run the worker from a source checkout
    (the repository's ``worker/`` directory) instead of the installed package.
    ``model_cache_dir``, ``max_cores``: passed to the nxmndr service; empty / 0 keeps
    the service defaults.
    """

    worker_python: str = ""
    worker_source_dir: str = ""
    model_cache_dir: str = ""
    max_cores: int = 0

    @classmethod
    def load(cls, get: Callable[[str, Any], Any], prefix: str = SETTINGS_PREFIX) -> "RuntimeSettings":
        """Read from a ``get(key, default)`` accessor such as ``QgsSettings().value``."""

        def text(name: str) -> str:
            value = get(f"{prefix}/{SETTINGS_KEYS[name]}", "")
            return "" if value is None else str(value).strip()

        try:
            cores = max(0, int(text("max_cores") or 0))
        except ValueError:
            cores = 0
        return cls(
            worker_python=text("worker_python"),
            worker_source_dir=text("worker_source_dir"),
            model_cache_dir=text("model_cache_dir"),
            max_cores=cores,
        )

    def save(self, set_value: Callable[[str, Any], Any], prefix: str = SETTINGS_PREFIX) -> None:
        """Write through a ``set_value(key, value)`` accessor such as ``QgsSettings().setValue``."""

        for name, value in asdict(self).items():
            set_value(f"{prefix}/{SETTINGS_KEYS[name]}", value)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Timeouts:
    """Bounds for the worker lifecycle, in seconds.

    startup_s: ready line after launch. The real worker imports torch and nxmndr and
      waits for the server's first Capabilities, which has no deadline of its own
      (about 3.5 s on the development Mac with a warm disk; the first start after an
      install took 37 s on an Apple M4 Max and 101 s with the CPU and disk throttled);
      120 s leaves room for a cold first launch and slow disks without hanging forever.
    shutdown_s: shutdown_ack and exit after the shutdown command (covers a gRPC grace
      period and helper cancellation inside the worker).
    kill_s: after a terminate signal, before the forced kill.
    cancel_s: a cancelled helper must reach its terminal event within this; otherwise
      the worker is restarted to stop it.
    """

    startup_s: float = 120.0
    shutdown_s: float = 10.0
    kill_s: float = 5.0
    cancel_s: float = 10.0


__all__ = ["RuntimeSettings", "SETTINGS_KEYS", "SETTINGS_PREFIX", "Timeouts"]
