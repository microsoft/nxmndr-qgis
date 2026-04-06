# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared Hugging Face runtime helpers for widgets/workers."""

from __future__ import annotations

from typing import Any, Dict, Optional

from nxmndr.models import HuggingFaceModelSpec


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


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def build_hf_spec(
    info: Dict[str, object],
    settings=None,
    *,
    default_filename: str = "pytorch_model.bin",
) -> Optional[HuggingFaceModelSpec]:
    """Construct HuggingFaceModelSpec from model info/settings."""
    repo_id = str(info.get("repo_id") or info.get("name") or "").strip()
    if not repo_id:
        return None

    filename = str(info.get("weight_filename") or "").strip() or default_filename
    revision = (
        str(info.get("revision") or info.get("hf_revision") or "").strip() or None
    )
    token = (
        str(info.get("huggingface_token") or info.get("hf_token") or "").strip() or None
    )
    if not token and settings is not None:
        token_getter = getattr(settings, "huggingface_token", None)
        if callable(token_getter):
            try:
                token = token_getter() or None
            except Exception:
                token = None

    cache_dir_candidate = (
        info.get("cache_dir")
        or info.get("local_cache_dir")
        or info.get("model_cache_dir")
    )
    cache_dir = str(cache_dir_candidate).strip() if cache_dir_candidate else None

    local_pref_raw = info.get("hf_local_files_only")
    if local_pref_raw is None:
        local_pref_raw = info.get("local_files_only")
    local_files_only = _coerce_bool(local_pref_raw)

    return HuggingFaceModelSpec(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )
