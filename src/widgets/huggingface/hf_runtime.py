# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared Hugging Face runtime helpers for widgets/workers.

The artifact spec builder that lived here (``build_hf_spec``, which imported
``nxmndr.models`` into QGIS) is replaced by the pure-data
``model_selection.hf_artifact_spec`` (plan chunk 4).
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def extract_hf_token(settings, inference_settings: Dict[str, Any]) -> Optional[str]:
    """Resolve a Hugging Face token from settings or inference settings."""
    token = None
    token_getter = getattr(settings, "huggingface_token", None)
    if callable(token_getter):
        try:
            token = token_getter()
        except Exception:
            token = None
    if not token:
        token = inference_settings.get("huggingface_token")
    token = str(token).strip() if token else ""
    return token or None


def apply_hf_token(metadata: Dict[str, Any], token: Optional[str], logger=None) -> None:
    """Insert HF token into metadata for remote calls, with optional logging."""
    if not token:
        return
    metadata["token"] = token
    if logger:
        try:
            logger.info(
                "[HuggingFace] Including token in metadata (length: %d)", len(token)
            )
        except Exception:
            pass


def normalize_hf_source(model_info: Dict[str, Any]) -> str:
    """Pick repo_id over generic source for HF models."""
    repo_id = model_info.get("repo_id")
    source_val = repo_id or model_info.get("source")
    return str(source_val or "").strip()

