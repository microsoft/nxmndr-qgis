# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""JSON contract fixtures shared by the plugin's tests and the backend's.

Each file holds ``{"valid": [...], "invalid": [{"reason": ..., "payload": ...}]}``
except where noted in its ``"about"`` field. Valid payloads are canonical: they
equal ``Contract.from_dict(p).to_dict()``. The backend copies the fixtures it tests
verbatim and pins each copy's SHA-256 (backend
``nxmndr/tst/fixtures/contracts/PROVENANCE.md``).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

FIXTURE_NAMES = (
    "model_selection_v1",
    "provider_config_v1",
    "job_request_v1",
    "job_event_v1",
    "worker_messages_v1",
    "tile_manifest_v1",
    "stream_context_v1",
)

_DIR = os.path.dirname(os.path.abspath(__file__))


def fixture_path(name: str) -> str:
    if name not in FIXTURE_NAMES:
        raise KeyError(f"unknown fixture {name!r}; known: {FIXTURE_NAMES}")
    return os.path.join(_DIR, name + ".json")


def load_fixture(name: str) -> Dict[str, Any]:
    with open(fixture_path(name), "r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = ["FIXTURE_NAMES", "fixture_path", "load_fixture"]
