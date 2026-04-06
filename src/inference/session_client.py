# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Legacy HTTP client for session-based inference.

The server-side HTTP session routes have been removed; this client remains for
now as a legacy shim until a dedicated session RPC path replaces it fully.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Iterable, List, Optional

import base64

import requests

from .session import (
    ClientSessionInfo,
    ClientSessionStart,
    TileEnvelope,
    TileProgress,
    TileStatus,
)


class SessionClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 60.0,
        session: Optional[requests.Session] = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
        max_payload_bytes: int = 32 * 1024 * 1024,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = session or requests.Session()
        self._max_retries = max(1, int(max_retries))
        self._backoff_seconds = max(0.0, float(backoff_seconds))
        self._max_payload_bytes = max_payload_bytes

    # ---- Helpers ------------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    # ---- Helpers ------------------------------------------------------------
    def _headers(self) -> Dict[str, str]:
        return {"Content-Type": "application/json"}

    def _post_json(self, path: str, payload: Any) -> Dict[str, Any] | List[Any]:
        body = json.dumps(payload)
        if (
            self._max_payload_bytes
            and len(body.encode("utf-8")) > self._max_payload_bytes
        ):
            raise RuntimeError("payload_too_large")
        last_err: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                resp = self._session.post(
                    self._url(path),
                    data=body,
                    headers=self._headers(),
                    timeout=self.timeout,
                )
                if resp.status_code >= 400:
                    try:
                        detail = resp.json()
                    except Exception:
                        detail = resp.text
                    raise RuntimeError(f"http_{resp.status_code}:{detail}")
                try:
                    return resp.json()
                except Exception as exc:  # pragma: no cover - defensive
                    raise RuntimeError(f"invalid_json:{exc}")
            except Exception as exc:
                last_err = exc
                if attempt >= self._max_retries:
                    break
                time.sleep(self._backoff_seconds * attempt)
        raise RuntimeError(f"session_client_failed:{last_err}")

    # ---- API ----------------------------------------------------------------
    def start(self, req: ClientSessionStart) -> ClientSessionInfo:
        payload = {
            "model_id": req.model_id,
            "model_params": req.model_params,
            "tile_count": req.tile_count,
            "max_cores": req.max_cores,
        }
        data = self._post_json("/session/start", payload)
        return ClientSessionInfo(
            session_id=data["session_id"],
            allocated_devices=list(data.get("allocated_devices") or []),
            server_pool_size=int(data.get("server_pool_size") or 0),
            suggested_client_pool=int(data.get("suggested_client_pool") or 1),
            metadata_preamble=data.get("metadata_preamble") or {},
        )

    def predict_tiles(
        self, session_id: str, tiles: Iterable[TileEnvelope]
    ) -> List[TileProgress]:
        payload = []
        for t in tiles:
            dtype = getattr(t, "dtype", "float32") or "float32"
            payload.append(
                {
                    "tile_id": t.tile_id,
                    "bbox": list(t.bbox),
                    "shape": list(t.shape),
                    "dtype": dtype,
                    "crs": t.crs,
                    "payload_uri": t.payload_uri,
                    "payload_b64": base64.b64encode(t.payload_bytes).decode("ascii")
                    if t.payload_bytes
                    else None,
                    "options": {},
                    "schema_version": getattr(t, "schema_version", "v1"),
                }
            )
        data = self._post_json(f"/session/{session_id}/predict", payload)
        results: List[TileProgress] = []
        for item in data:
            results.append(
                TileProgress(
                    tile_id=str(item.get("tile_id") or ""),
                    status=self._coerce_status(item.get("status")),
                    error=item.get("error"),
                    device_id=item.get("device_id"),
                    mask_bytes=base64.b64decode(item.get("mask_b64"))
                    if item.get("mask_b64")
                    else None,
                    mask_shape=tuple(item.get("mask_shape"))
                    if item.get("mask_shape")
                    else None,
                    mask_dtype=item.get("mask_dtype"),
                )
            )
        return results

    def end(self, session_id: str, *, keep_warm: bool = True) -> Dict[str, Any]:
        return self._post_json(f"/session/{session_id}/end", {"keep_warm": keep_warm})

    @staticmethod
    def _coerce_status(value: Any) -> TileStatus:
        val = str(value or "").lower()
        if val not in {"pending", "in_flight", "ok", "error"}:
            return "error"
        return val  # type: ignore[return-value]


__all__ = ["SessionClient"]
