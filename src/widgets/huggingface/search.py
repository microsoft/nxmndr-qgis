# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Hugging Face Hub model search for the selector, over HTTP only.

The previous adapter re-exported ``nxmndr.huggingface.search``, whose module imports
``huggingface_hub`` and ``nxmndr.models`` (torch) and so can never load in QGIS
(CONTRACTS.md 1.4). Searching needs nothing but an HTTP GET, and ``requests`` ships
with QGIS, so the search stays in the host (plan: decide the process boundary by
actual dependencies).

Provenance: ``search_huggingface_models``, ``HuggingFaceSearchResponse``,
``parse_hf_search_results`` and the weight-file choice are ported from backend
``nxmndr/src/nxmndr/huggingface/search.py`` (branch ``rebuild/wave1``, 7f9ab1a) with
the same request, paging and ranking rules; the extension order is backend
``nxmndr/constants.py`` ``EXTENSION_PREFERENCE_ORDER``. Dropped: ``HfApi`` and
``HuggingFaceModelSpec`` (``to_spec`` becomes ``primary_weight_file``, a file name).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import requests

logger = logging.getLogger("nxmndr.HuggingFaceSearch")

# Read at call time so tests can point it at a loopback server.
HF_MODELS_API_URL = "https://huggingface.co/api/models"
DEFAULT_TIMEOUT_SECONDS = 10

_PREFERRED_WEIGHT_FILENAMES = (
    "model.safetensors",
    "diffusion_pytorch_model.safetensors",
    "pytorch_model.safetensors",
)
_EXTENSION_PREFERENCE_ORDER = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx")


@dataclass
class HuggingFaceSearchResponse:
    """Container for Hugging Face search responses with metadata."""

    models: List[Dict[str, Any]] = field(default_factory=list)
    total: int = 0
    headers: Dict[str, str] = field(default_factory=dict)
    has_more: bool = False
    error: Optional[str] = None


def search_huggingface_models(
    query: str,
    limit: int = 10,
    offset: int = 0,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    auth_token: Optional[str] = None,
    full: bool = True,
) -> HuggingFaceSearchResponse:
    """Search Hugging Face Hub models by query string (one GET, one extra item for paging)."""

    params: Dict[str, Any] = {"search": query, "limit": limit + 1, "offset": offset}
    if full:
        params["full"] = "true"
    headers = {"Accept": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    try:
        resp = requests.get(HF_MODELS_API_URL, params=params, timeout=timeout, headers=headers)
        resp.raise_for_status()
        models = resp.json()
    except requests.Timeout:
        logger.error("Hugging Face search timed out (timeout=%ss)", timeout)
        return HuggingFaceSearchResponse(error="HuggingFace search timed out.")
    except requests.RequestException as exc:
        logger.error("Hugging Face search failed: %s", exc)
        return HuggingFaceSearchResponse(error=str(exc))
    except ValueError:
        logger.error("Failed to decode the Hugging Face search response")
        return HuggingFaceSearchResponse(error="Failed to decode HuggingFace response JSON.")

    if not isinstance(models, list):
        return HuggingFaceSearchResponse(
            headers=dict(resp.headers),
            error="Unexpected response type from HuggingFace API.",
        )
    has_more = len(models) > limit
    models = models[:limit]
    total_count = 0
    if "x-total-count" in resp.headers:
        try:
            total_count = int(resp.headers["x-total-count"])
        except (TypeError, ValueError):
            total_count = 0
        if total_count:
            has_more = offset + limit < total_count
    return HuggingFaceSearchResponse(
        models=models, total=total_count, headers=dict(resp.headers), has_more=has_more
    )


def _extension_rank(filename: str) -> int:
    ext = os.path.splitext(filename)[1].lower()
    try:
        return _EXTENSION_PREFERENCE_ORDER.index(ext)
    except ValueError:
        return 1000


def select_primary_weight_file(siblings: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Best weight file among a repository's ``siblings``: a preferred name, else the best extension."""

    filenames = [
        s.get("rfilename") for s in siblings or () if isinstance(s, dict) and s.get("rfilename")
    ]
    for preferred in _PREFERRED_WEIGHT_FILENAMES:
        if preferred in filenames:
            return preferred
    best: Optional[str] = None
    best_rank = 1000
    for name in filenames:
        rank = _extension_rank(name)
        if rank < best_rank:
            best_rank, best = rank, name
    return best


@dataclass
class HFModelSearchResult:
    """One Hugging Face search hit."""

    repo_id: str
    pipeline_tag: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    downloads: Optional[int] = None
    siblings: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Optional["HFModelSearchResult"]:
        if not isinstance(d, dict):
            return None
        repo_id = d.get("modelId") or d.get("id")
        if not repo_id:
            return None
        return cls(
            repo_id=repo_id,
            pipeline_tag=d.get("pipeline_tag"),
            tags=d.get("tags") or [],
            downloads=d.get("downloads"),
            siblings=d.get("siblings") or [],
            raw=d,
        )

    def primary_weight_file(self, require_weights: bool = True) -> Optional[str]:
        """Weight file to load; ``pytorch_model.bin`` when none is listed and not required."""

        filename = select_primary_weight_file(self.siblings)
        if not filename and not require_weights:
            filename = "pytorch_model.bin"
        return filename


def parse_hf_search_results(results: Iterable[Dict[str, Any]]) -> List[HFModelSearchResult]:
    """Parse raw search result dictionaries, skipping entries without a repository ID."""

    parsed: List[HFModelSearchResult] = []
    for item in results:
        obj = HFModelSearchResult.from_dict(item)
        if obj:
            parsed.append(obj)
    return parsed


__all__ = [
    "HF_MODELS_API_URL",
    "HFModelSearchResult",
    "HuggingFaceSearchResponse",
    "parse_hf_search_results",
    "search_huggingface_models",
    "select_primary_weight_file",
]
