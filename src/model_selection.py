# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Normalize model-source selections into ``contracts.ModelSelection`` v1.

``normalize_selection`` is the one normalization function. The selector tabs, the
saved-models registry and the inference view's usage recorder all go through it. It
maps the legacy payload shapes (``source`` ``hf``/``local``/``url``/``azure_foundry``,
remote-registry entries) onto the frozen vocabulary; the worker resolves constructors
and ML specs from the resulting pure data.

Load-path rule (tst/unit/selector/test_selector_imports.py checks it): this module
imports only the standard library and ``contracts`` at module scope. It never imports
torchvision, ultralytics or ``nxmndr.models``. ``provider_registry`` (Qt) is imported
lazily by ``prepare_model_info``.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlparse

from .contracts import ContractError, ModelSelection
from .contracts.common import SECRET_KEY_MARKERS

# Key under which the selector's ``model_selected(dict)`` payload carries
# ``ModelSelection.to_dict()``. The other keys of that payload are the allowlisted
# legacy fields (``PAYLOAD_FIELDS``) that existing consumers still read.
SELECTION_KEY = "model_selection"

# Canonical ``model_class`` of Ultralytics YOLO checkpoints. Resolvers match on this
# literal (inference/orchestrator.py, the worker).
ULTRALYTICS_YOLO = "ultralytics_yolo"
# ``model_class`` of "Other (torch.load)": the checkpoint is a whole pickled model.
OTHER_MODEL_CLASS = "other"

# Instance model classes the Local tab offers: those with a passing end-to-end test (the
# case study's DelineateAnything run). An ONNX file needs no class.
LOCAL_MODEL_CLASSES = (ULTRALYTICS_YOLO,)
# The package each of them needs in the worker environment. The worker manifest does not
# have ultralytics (license AGPL-3.0; worker/install_worker_env.py --with-yolo adds it), so
# the Local tab offers a class only when its package is there.
LOCAL_MODEL_CLASS_MODULES = {ULTRALYTICS_YOLO: "ultralytics"}
# Capability key under which a server lists the model classes it loads as instance models
# (comma-separated; empty when the adapter's package is missing). Backend
# ``InferenceService.Capabilities``.
INSTANCE_MODEL_CLASSES_CAPABILITY = "instance_model_classes"

# The PyTorch model catalog (backend ``nxmndr.models.catalog``).
# A PyTorch ``model_class`` of the form ``torchvision:<name>`` or ``torchgeo:<name>`` is
# built by that family's ``get_model(name)`` in the server's PyTorch worker. A server lists
# the names it serves under this capability key (comma-separated, ordered by family, then
# name; every one has a service-level test in the backend).
PYTORCH_MODEL_CLASSES_CAPABILITY = "pytorch_model_classes"
# The served catalog names whose model takes one square chip size only, as
# ``<name>=<pixels>``, comma-separated, in the order of ``pytorch_model_classes``; a chip of
# another size fails its tile (backend ``catalog.list_input_sizes``). The
# inference view sets and locks its chip size from it.
PYTORCH_MODEL_INPUT_SIZES_CAPABILITY = "pytorch_model_input_sizes"
CATALOG_FAMILIES = ("torchvision", "torchgeo")
CATALOG_SEPARATOR = ":"
# ``ModelSpec.metadata`` keys that set a catalog model's constructor arguments; the server
# infers an absent one from the weights file.
CONSTRUCTOR_ARGUMENTS = ("num_classes", "in_channels")
# The served catalog names with the arguments each takes and, for a fixed-size model, its
# ``input_size``, frozen from the worker environment of the locks by
# ``worker/freeze_model_catalog.py``: the Local tab's list and the inference view's chip sizes
# until a local worker is ready.
CATALOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_catalog.json")

LOCAL_MODEL_EXTENSIONS = (".pt", ".pth", ".bin", ".onnx", ".safetensors")

# Weight file the legacy Hugging Face loader downloads when the selection names none.
DEFAULT_HF_WEIGHT_FILENAME = "pytorch_model.bin"

# Legacy ``source`` values emitted by the tabs and stored in old registry entries.
_SOURCE_ALIASES = {
    "local": "local",
    "hf": "huggingface",
    "huggingface": "huggingface",
    "url": "url",
    "azure_foundry": "azure_foundry",
}

# Legacy format labels and wire ``ModelFormat`` names (lowercased).
_FORMAT_ALIASES = {
    "pytorch": "pytorch",
    "onnx": "onnx",
    "huggingface": "huggingface",
    "hf": "huggingface",
    "torchhub": "torchhub",
}

# Task labels seen in payloads: the inference view's task values and aliases
# (widgets/inference_worker.py TASK_ALIASES), wire ``TaskType`` names (lowercased)
# and the Hugging Face pipeline tags that map onto a contract task. Any other label
# normalizes to "" (unspecified); the inference view still reads the raw label.
_TASK_ALIASES = {
    "classification": "classification",
    "image-classification": "classification",
    "segmentation": "segmentation",
    "image-segmentation": "segmentation",
    "mask-generation": "segmentation",
    "object_detection": "object_detection",
    "object-detection": "object_detection",
    "embedding": "embedding",
    "embedding_generation": "embedding",
    "embedding_visualization": "embedding",
    "features": "embedding",
    "feature": "embedding",
    "feature-extraction": "embedding",
    "image-feature-extraction": "embedding",
    "custom": "custom",
}

# Tasks the inference view does not offer. The contract and the pipeline keep them, but the
# view offered them for every model: for an Ultralytics YOLO model the server refuses an
# embedding task and answers an object detection task with instance masks. The view runs a
# selection stored with one of them as segmentation, and its cards say so.
HIDDEN_TASKS = ("object_detection", "embedding")

# More spellings of a task that a card can show (lowercased): the short alias "detection"
# (widgets/inference_job.py _TASK_TO_CONTRACT), the task combo's former texts and the Hugging
# Face pipeline tag for zero-shot detection. They are kept out of _TASK_ALIASES because only
# the cards read them: normalize_selection gives a selection with these labels the task it
# gave before. They map to a task, not straight to "segmentation", so that HIDDEN_TASKS alone
# decides what a card shows. The Hub tags keypoint-detection and voice-activity-detection
# name neither hidden task and keep their spelling.
_CARD_TASK_ALIASES = {
    "detection": "object_detection",
    "object detection": "object_detection",
    "zero-shot-object-detection": "object_detection",
    "embedding generation": "embedding",
}

# ``source_metadata`` allowlist per source kind (string values only). Hugging Face
# keeps the weight file and cache options (the revision has its own field). Azure AI
# Foundry keeps the deployment identity and never the access token.
_SOURCE_METADATA_KEYS = {
    "local": CONSTRUCTOR_ARGUMENTS,
    "huggingface": ("weight_filename", "local_files_only", "cache_dir"),
    "url": (),
    "azure_foundry": (
        "deployment_name",
        "model_name",
        "model_version",
        "endpoint_name",
        "workspace",
        "resource_group",
    ),
}
# Remote-registry identity, kept for any kind.
_COMMON_METADATA_KEYS = ("registry_entry_id", "artifact_sha256")

# Legacy fields of the ``model_selected(dict)`` payload and of saved registry
# entries. Allowlisted: anything else (callables, spec objects, provider options,
# preview images, tokens and other credentials) is dropped.
PAYLOAD_FIELDS = (
    # model identity, as the tabs emit it
    "source",
    "path",
    "repo_id",
    "hf_repo",
    "model_id",
    "name",
    "url",
    "endpoint",
    "format",
    "model_class",
    "num_classes",
    "in_channels",
    "revision",
    "hf_revision",
    "weight_filename",
    "local_files_only",
    "hf_local_files_only",
    "cache_dir",
    # task and model-card display
    "task",
    "task_type",
    "pipeline",
    "downloads",
    "likes",
    "description",
    "hf_has_inference",
    # Azure AI Foundry deployment identity (no credential)
    "model_name",
    "model_version",
    "deployment_name",
    "endpoint_name",
    "workspace",
    "resource_group",
    # saved and remote registry entries
    "preferred_provider_id",
    "registry_entry_id",
    "artifact_sha256",
    "metadata",
    # run preferences the inference view stores before it records usage; the tiling
    # values are plain integers and band indices, never credentials
    "return_embeddings",
    "tiling",
    "chip_size",
    "stride",
    "band_mapping",
)

_DROP = object()


def is_secret_key(key: object) -> bool:
    """True when a mapping key looks like a credential (``contracts`` markers)."""

    lowered = str(key).lower()
    return any(marker in lowered for marker in SECRET_KEY_MARKERS)


def _json_data(value: Any) -> Any:
    """Plain JSON copy of ``value``, or ``_DROP`` when it is not data.

    Credential-like keys are dropped at every nesting level. Objects are never turned
    into ``str(value)`` (the old registry coercion did): a dataclass repr can carry a
    token.
    """

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _DROP
    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key or is_secret_key(key):
                continue
            coerced = _json_data(item)
            if coerced is not _DROP:
                out[key] = coerced
        return out
    if isinstance(value, (list, tuple)):
        items = [_json_data(item) for item in value]
        return [item for item in items if item is not _DROP]
    return _DROP


def sanitize_payload(model_info: Mapping[str, Any]) -> Dict[str, Any]:
    """Allowlisted, JSON-only, credential-free copy of a payload's legacy fields."""

    out: Dict[str, Any] = {}
    if not isinstance(model_info, Mapping):
        return out
    for key in PAYLOAD_FIELDS:
        if key not in model_info:
            continue
        value = _json_data(model_info[key])
        if value is not _DROP and value is not None:
            out[key] = value
    return out


def _text(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, (str, int, float)):
        return str(value).strip()
    return ""


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _first_text(info: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        text = _text(info.get(key))
        if text:
            return text
    return ""


def _is_url(value: str) -> bool:
    return urlparse(value).scheme in ("http", "https")


def _format_from_locator(kind: str, locator: str) -> str:
    if kind == "huggingface":
        return "huggingface"
    path = urlparse(locator).path if kind == "url" else locator
    ext = os.path.splitext(path)[1].lower()
    if ext == ".onnx":
        return "onnx"
    if kind == "local" and ext in LOCAL_MODEL_EXTENSIONS:
        # Every non-ONNX checkpoint is a PyTorch-like artifact, as the legacy local
        # spec builder assumed.
        return "pytorch"
    return ""


def _resolve_kind(info: Mapping[str, Any], fmt: str) -> Tuple[str, str]:
    """(source_kind, locator) of a payload; ContractError when it names no model."""

    source = _text(info.get("source"))
    kind = _SOURCE_ALIASES.get(source.lower()) if source else None
    # Remote-registry entries carry the model's source string (repo ID, path or URL)
    # in ``source`` rather than a source label.
    source_locator = source if source and kind is None else ""
    if kind is None:
        if _first_text(info, "repo_id", "hf_repo"):
            kind = "huggingface"
        elif fmt == "huggingface" and (source_locator or _text(info.get("model_id"))):
            kind = "huggingface"
        elif _text(info.get("path")):
            kind = "local"
        elif _text(info.get("url")):
            kind = "url"
        elif source_locator:
            kind = "url" if _is_url(source_locator) else "local"
        else:
            raise ContractError(f"model selection names no model (keys {sorted(info)})")
    if kind == "local":
        locator = _text(info.get("path")) or source_locator
    elif kind == "huggingface":
        locator = (
            _first_text(info, "repo_id", "hf_repo")
            or source_locator
            or _first_text(info, "model_id", "name")
        )
    elif kind == "url":
        locator = _text(info.get("url")) or source_locator
    else:  # azure_foundry
        locator = _text(info.get("endpoint"))
    if not locator:
        raise ContractError(f"model selection of kind {kind!r} has no locator")
    return kind, locator


def _source_metadata(kind: str, info: Mapping[str, Any], locator: str) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    for key in _SOURCE_METADATA_KEYS[kind] + _COMMON_METADATA_KEYS:
        if key == "local_files_only":
            if _truthy(info.get("local_files_only", info.get("hf_local_files_only"))):
                meta[key] = "true"
            continue
        text = _text(info.get(key))
        if text:
            meta[key] = text
    model_id = _text(info.get("model_id"))
    if model_id and model_id != locator:
        meta["model_id"] = model_id
    return meta


def normalize_selection(
    model_info: Mapping[str, Any],
    *,
    preferred_provider_id: Optional[str] = None,
) -> ModelSelection:
    """Return the canonical ``ModelSelection`` of a selector payload.

    Idempotent: a payload that already carries ``SELECTION_KEY`` returns that
    selection. ``preferred_provider_id`` (when given) overrides the payload's
    ``preferred_provider_id``, which overrides the embedded selection's. Raises
    ``contracts.ContractError`` (a ``ValueError``) when the payload names no usable
    model.
    """

    if not isinstance(model_info, Mapping):
        raise ContractError(
            f"model selection: expected a mapping, got {type(model_info).__name__}"
        )
    preferred = preferred_provider_id
    if preferred is None:
        preferred = _text(model_info.get("preferred_provider_id")) or None

    embedded = model_info.get(SELECTION_KEY)
    if isinstance(embedded, Mapping):
        selection = ModelSelection.from_dict(embedded)
        if preferred is not None and preferred != selection.preferred_provider_id:
            selection = dataclasses.replace(selection, preferred_provider_id=preferred)
        return selection

    fmt = _FORMAT_ALIASES.get(_text(model_info.get("format")).lower(), "")
    kind, locator = _resolve_kind(model_info, fmt)
    if not fmt:
        fmt = _format_from_locator(kind, locator)
    task = ""
    for key in ("task", "task_type", "pipeline", "pipeline_tag"):
        task = _TASK_ALIASES.get(_text(model_info.get(key)).lower(), "")
        if task:
            break
    revision = ""
    if kind == "huggingface":
        revision = _first_text(model_info, "revision", "hf_revision")
    return ModelSelection(
        source_kind=kind,
        locator=locator,
        format=fmt,
        task=task,
        model_class=_text(model_info.get("model_class")),
        revision=revision,
        source_metadata=_source_metadata(kind, model_info, locator),
        preferred_provider_id=preferred or "",
    )


def selection_payload(
    model_info: Mapping[str, Any], selection: ModelSelection
) -> Dict[str, Any]:
    """The ``model_selected(dict)`` payload: allowlisted legacy fields plus the contract.

    Existing consumers (workflow manager, inference view) read the legacy fields; new
    consumers read ``ModelSelection.from_dict(payload[SELECTION_KEY])``. The result is
    plain JSON with no callables and no credentials.
    """

    out = sanitize_payload(model_info)
    if selection.preferred_provider_id:
        out["preferred_provider_id"] = selection.preferred_provider_id
    out[SELECTION_KEY] = selection.to_dict()
    return out


def shown_task_label(label: Any) -> str:
    """A stored task label as a model card shows it.

    A label that names a hidden task, in any spelling ``normalize_selection`` reads or in
    one of ``_CARD_TASK_ALIASES``, shows the task the inference view runs instead; any other
    label is returned unchanged.
    """

    text = _text(label)
    key = text.lower()
    if (_TASK_ALIASES.get(key) or _CARD_TASK_ALIASES.get(key)) in HIDDEN_TASKS:
        return "segmentation"
    return text


@dataclasses.dataclass(frozen=True)
class HfArtifactSpec:
    """Hugging Face artifact reference.

    Pure data. As ``model_info["model_spec"]`` it makes
    ``provider_registry.build_provider_options`` offer the remote providers. It carries no
    token: credentials are resolved just before use, never stored in a selection.
    """

    repo_id: str
    filename: str = DEFAULT_HF_WEIGHT_FILENAME
    revision: Optional[str] = None
    cache_dir: Optional[str] = None
    local_files_only: bool = False


def hf_artifact_spec(
    selection: ModelSelection, *, cache_dir: Optional[str] = None
) -> HfArtifactSpec:
    """Artifact spec of a Hugging Face selection; ``cache_dir`` is the settings fallback."""

    if selection.source_kind != "huggingface":
        raise ContractError(f"not a Hugging Face selection: {selection.source_kind!r}")
    meta = selection.source_metadata
    return HfArtifactSpec(
        repo_id=selection.locator,
        filename=meta.get("weight_filename") or DEFAULT_HF_WEIGHT_FILENAME,
        revision=selection.revision or None,
        cache_dir=meta.get("cache_dir") or cache_dir or None,
        local_files_only=meta.get("local_files_only") == "true",
    )


def is_catalog_name(model_class: Any) -> bool:
    """True for ``<family>:<name>`` with a catalog family (the backend's ``catalog.is_catalog_name``)."""

    if not isinstance(model_class, str):
        return False
    family, sep, name = model_class.partition(CATALOG_SEPARATOR)
    return bool(sep) and family in CATALOG_FAMILIES and bool(name)


def class_label(model_class: str) -> str:
    """The Local tab's label of a model class: ``Ultralytics YOLO``, ``torchvision / resnet50``."""

    if model_class == ULTRALYTICS_YOLO:
        return "Ultralytics YOLO"
    if is_catalog_name(model_class):
        family, _, name = model_class.partition(CATALOG_SEPARATOR)
        return f"{family} / {name}"
    return model_class


@functools.lru_cache(maxsize=None)
def _catalog_file() -> Tuple[Tuple[str, ...], Dict[str, Tuple[str, ...]], Dict[str, int]]:
    with open(CATALOG_FILE, encoding="utf-8") as fh:
        classes = json.load(fh)["classes"]
    names = tuple(entry["name"] for entry in classes)
    arguments = {
        entry["name"]: tuple(key for key in entry["arguments"] if key in CONSTRUCTOR_ARGUMENTS)
        for entry in classes
    }
    sizes = {entry["name"]: int(entry["input_size"]) for entry in classes if entry.get("input_size")}
    return names, arguments, sizes


def catalog_model_classes() -> Tuple[str, ...]:
    """The catalog names of ``CATALOG_FILE``: what the locked worker environment serves."""

    return _catalog_file()[0]


def catalog_class_arguments(model_class: Optional[str]) -> Tuple[str, ...]:
    """The constructor arguments (``CONSTRUCTOR_ARGUMENTS``) that ``model_class`` takes, or ()."""

    return _catalog_file()[1].get(model_class or "", ())


def _listed(capabilities: Mapping[str, Any], key: str) -> Tuple[str, ...]:
    return tuple(name.strip() for name in str(capabilities.get(key) or "").split(",") if name.strip())


def parse_input_sizes(value: Any) -> Dict[str, int]:
    """``{name: pixels}`` of a ``pytorch_model_input_sizes`` value (``<name>=<pixels>``, comma-separated).

    An item that is not a catalog name with a positive decimal size is left out: the class
    then keeps a free chip size and the server's own error names the size it needs.
    """

    sizes: Dict[str, int] = {}
    for item in str(value or "").split(","):
        name, sep, pixels = item.strip().partition("=")
        if sep and is_catalog_name(name.strip()) and pixels.strip().isdigit() and int(pixels) > 0:
            sizes[name.strip()] = int(pixels)
    return sizes


def required_input_size(model_class: Optional[str], capabilities: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """The square chip size (pixels) that catalog class ``model_class`` requires, or None.

    ``capabilities`` is the ready local worker's Capabilities, or None when no worker is
    ready. When they carry ``pytorch_model_input_sizes`` that entry decides; otherwise (no
    ready worker, or a server from before the entry) the sizes of ``CATALOG_FILE``.
    """

    if not is_catalog_name(model_class):
        return None
    if capabilities is not None and PYTORCH_MODEL_INPUT_SIZES_CAPABILITY in capabilities:
        return parse_input_sizes(capabilities[PYTORCH_MODEL_INPUT_SIZES_CAPABILITY]).get(model_class)
    return _catalog_file()[2].get(model_class)


def offered_model_classes(capabilities: Optional[Mapping[str, Any]] = None,
                          installed: Iterable[str] = ()) -> Tuple[str, ...]:
    """Model classes the Local tab offers, in order: the instance classes, then the catalog.

    ``capabilities`` is the ready local worker's Capabilities, or None when no worker is
    ready. Without them: the classes of ``LOCAL_MODEL_CLASSES`` in ``installed`` (those whose
    package the configured worker environment has, ``LOCAL_MODEL_CLASS_MODULES``), then
    ``catalog_model_classes()``. With them, ``installed`` is not used:
    the classes of ``LOCAL_MODEL_CLASSES`` the worker lists under
    ``instance_model_classes``, then every catalog name it lists under
    ``pytorch_model_classes``, in the worker's order.
    """

    if capabilities is None:
        present = set(installed)
        return tuple(name for name in LOCAL_MODEL_CLASSES if name in present) + catalog_model_classes()
    instance = set(_listed(capabilities, INSTANCE_MODEL_CLASSES_CAPABILITY))
    catalog = tuple(
        name for name in _listed(capabilities, PYTORCH_MODEL_CLASSES_CAPABILITY) if is_catalog_name(name)
    )
    return tuple(name for name in LOCAL_MODEL_CLASSES if name in instance) + catalog


def unserved_reason(selection: ModelSelection, catalog_classes: Optional[Iterable[str]] = None) -> str:
    """Why the pipeline cannot run ``selection``, or "" when it can.

    Served: a Hugging Face model, an ONNX file without a model class, and a PyTorch
    checkpoint with the Ultralytics YOLO class or a served catalog class
    (``catalog_classes``, default ``catalog_model_classes()``; the Local tab passes the
    classes it offers). Anything else reaches a path the server refuses or that has no
    end-to-end test.
    """

    fmt, model_class = selection.format, selection.model_class
    if fmt == "huggingface":
        return ""
    if fmt == "onnx":
        if not model_class:
            return ""
        if model_class == ULTRALYTICS_YOLO:
            return "Ultralytics YOLO runs from its .pt checkpoint. Select the .pt file, or the ONNX file without a model class."
        return (f"An ONNX model runs without a model class ({class_label(model_class)!r} is set). "
                "Select it without a model class.")
    if fmt == "pytorch":
        served = catalog_model_classes() if catalog_classes is None else tuple(catalog_classes)
        if model_class == ULTRALYTICS_YOLO or model_class in served:
            return ""
        if not model_class:
            return ("A PyTorch checkpoint needs its model class: select the architecture its weights "
                    "belong to (type part of its name to filter the list), or export the model to ONNX.")
        return (f"{model_class!r} is not a model class the inference server builds. Select one from "
                "the list, or export the model to ONNX.")
    if not fmt:
        return "The model has no format the inference server can load (ONNX, PyTorch or Hugging Face)."
    return f"Models of format {fmt!r} cannot run on the inference server."


def _is_loadable_local_artifact(path: str, model_class: Any) -> bool:
    """Whether a local path is a model file the local provider can load.

    The legacy local spec builder's rule without its host-side imports: an ONNX file,
    or a PyTorch-like checkpoint with a model class other than "other". Whether that
    class exists is now the worker's question.
    """

    ext = os.path.splitext(path)[1].lower()
    if ext not in LOCAL_MODEL_EXTENSIONS:
        return False
    if ext == ".onnx":
        return True
    model_class = _text(model_class)
    return bool(model_class) and model_class != OTHER_MODEL_CLASS


def prepare_model_info(
    model_info: Mapping[str, Any], settings: Optional[Any] = None
) -> Dict[str, Any]:
    """Return ``model_info`` enriched for the inference view.

    Adds the local cache directory from settings, expands an existing local path and
    points an existing local model file at the local provider, attaches the canonical
    selection under ``SELECTION_KEY`` and adds provider options. For a Hugging Face
    selection it sets ``model_spec`` to an ``HfArtifactSpec``, the key
    ``provider_registry.build_provider_options`` reads.
    """

    from .provider_registry import build_provider_options

    info: Dict[str, Any] = dict(model_info)
    info.pop("model_spec_dict", None)
    selection = normalize_selection(info)

    if settings is not None:
        try:
            local_cache_dir = settings.local_model_cache_dir()
        except Exception:
            local_cache_dir = ""
        if local_cache_dir and not info.get("local_cache_dir"):
            info["local_cache_dir"] = local_cache_dir

    if not _text(info.get("source")):
        info["source"] = selection.source_kind

    existing_path = _text(info.get("path"))
    if existing_path:
        expanded_path = os.path.expandvars(os.path.expanduser(existing_path))
        if expanded_path and os.path.exists(expanded_path):
            info["path"] = expanded_path
            if _is_loadable_local_artifact(expanded_path, info.get("model_class")):
                info.setdefault("original_source", info.get("source"))
                info["source"] = "local"
                if selection.source_kind != "local" or selection.locator != expanded_path:
                    selection = dataclasses.replace(
                        selection,
                        source_kind="local",
                        locator=expanded_path,
                        format=_format_from_locator("local", expanded_path),
                        revision="",
                        source_metadata={
                            key: value
                            for key, value in selection.source_metadata.items()
                            if key in _COMMON_METADATA_KEYS + CONSTRUCTOR_ARGUMENTS or key == "model_id"
                        },
                    )

    if selection.source_kind == "huggingface" and not dataclasses.is_dataclass(
        info.get("model_spec")
    ):
        fallback_cache = _first_text(info, "local_cache_dir", "model_cache_dir") or None
        info["model_spec"] = hf_artifact_spec(selection, cache_dir=fallback_cache)

    info[SELECTION_KEY] = selection.to_dict()
    providers, default_provider = build_provider_options(info)
    info["provider_options"] = providers
    info["default_provider"] = default_provider
    return info


__all__ = [
    "CATALOG_FAMILIES",
    "CATALOG_FILE",
    "CONSTRUCTOR_ARGUMENTS",
    "DEFAULT_HF_WEIGHT_FILENAME",
    "HIDDEN_TASKS",
    "HfArtifactSpec",
    "INSTANCE_MODEL_CLASSES_CAPABILITY",
    "LOCAL_MODEL_CLASSES",
    "LOCAL_MODEL_CLASS_MODULES",
    "LOCAL_MODEL_EXTENSIONS",
    "OTHER_MODEL_CLASS",
    "PAYLOAD_FIELDS",
    "PYTORCH_MODEL_CLASSES_CAPABILITY",
    "PYTORCH_MODEL_INPUT_SIZES_CAPABILITY",
    "SELECTION_KEY",
    "ULTRALYTICS_YOLO",
    "catalog_class_arguments",
    "catalog_model_classes",
    "class_label",
    "hf_artifact_spec",
    "is_catalog_name",
    "is_secret_key",
    "normalize_selection",
    "offered_model_classes",
    "parse_input_sizes",
    "prepare_model_info",
    "required_input_size",
    "sanitize_payload",
    "selection_payload",
    "shown_task_label",
    "unserved_reason",
]
