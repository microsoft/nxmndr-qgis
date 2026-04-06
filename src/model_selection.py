# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helpers for normalizing selected model metadata and preparing inference payloads."""

from __future__ import annotations

import os
from dataclasses import asdict, is_dataclass
from typing import Dict, Optional

from urllib.parse import urlparse

import torchvision.models as tv_models

from nxmndr.models import ModelSpec, OnnxModelSpec, PytorchModelSpec

from .plugin_settings import PluginSettings
from .provider_registry import build_provider_options
from .widgets.huggingface import build_hf_spec

_SUPPORTED_LOCAL_EXTS = {".pt", ".pth", ".bin", ".onnx", ".safetensors"}


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _infer_source(info: Dict[str, object]) -> Optional[str]:
    source = info.get("source")
    if isinstance(source, str) and source:
        return source
    if "repo_id" in info or "hf_repo" in info:
        return "hf"
    if "endpoint" in info and info.get("source") is None:
        return "remote"
    return None


def _build_local_spec(info: Dict[str, object]) -> Optional[ModelSpec]:
    path = str(info.get("path") or "").strip()
    if not path:
        return None
    _, ext = os.path.splitext(path)
    ext = ext.lower()
    if ext not in _SUPPORTED_LOCAL_EXTS:
        return None
    name = os.path.splitext(os.path.basename(path))[0]
    if ext == ".onnx":
        return OnnxModelSpec(model_path=path, name=name)
    # Assume PyTorch-like artifact for other supported extensions
    model_class_name = info.get("model_class")
    if not model_class_name or model_class_name == "other":
        return None
    if tv_models is None:
        return None
    ctor = getattr(tv_models, str(model_class_name), None)
    if ctor is None:
        return None
    return PytorchModelSpec(model_class=ctor, model_path=path, name=name)


def _build_url_spec(info: Dict[str, object]) -> Optional[ModelSpec]:
    url = str(info.get("url") or "").strip()
    if not url:
        return None
    parsed = urlparse(url)
    _, ext = os.path.splitext(parsed.path)
    if ext.lower() == ".onnx":
        return OnnxModelSpec(model_path=url, name=os.path.basename(parsed.path))
    return None


def prepare_model_info(
    model_info: Dict[str, object], settings: Optional[PluginSettings] = None
) -> Dict[str, object]:
    """Return a copy of model_info enriched with model spec/provider details."""

    info: Dict[str, object] = dict(model_info)
    if settings is not None:
        try:
            local_cache_dir = settings.local_model_cache_dir()
        except Exception:
            local_cache_dir = ""
        if local_cache_dir and not info.get("local_cache_dir"):
            info["local_cache_dir"] = local_cache_dir

    source = _infer_source(info)
    if source:
        info["source"] = source

    spec = info.get("model_spec")
    if is_dataclass(spec):
        pass
    elif source == "hf":
        spec = build_hf_spec(info, settings=settings)
    elif source == "local":
        spec = _build_local_spec(info)
    elif source == "url":
        spec = _build_url_spec(info)
    else:
        spec = None

    existing_path = str(info.get("path") or "").strip()
    if existing_path:
        expanded_path = os.path.expandvars(os.path.expanduser(existing_path))
        if expanded_path and os.path.exists(expanded_path):
            info["path"] = expanded_path
            local_spec = _build_local_spec({**info, "path": expanded_path})
            if local_spec is not None:
                spec = local_spec
                info.setdefault("original_source", source)
                info["source"] = "local"

    providers, default_provider = build_provider_options(info)
    info["provider_options"] = providers
    info["default_provider"] = default_provider

    if spec is not None:
        try:
            spec_dict = asdict(spec)
            if isinstance(spec_dict, dict):
                spec_dict.pop("token", None)
            info["model_spec_dict"] = spec_dict
        except TypeError:
            # Not all specs are dataclasses (PytorchModelSpec contains callables)
            info.pop("model_spec_dict", None)

    return info


__all__ = ["prepare_model_info"]
