# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class TilingConfig:
    chip_size: Optional[tuple[int, int]] = None
    stride: Optional[tuple[int, int]] = None
    band_mapping: Optional[Dict[str, int]] = None


@dataclass
class CaptureConfig:
    mode: str = "center_1024"
    layer_source: Optional[str] = None
    layer_id: Optional[str] = None
    layer_name: Optional[str] = None
    output_dir: Optional[str] = None
    run_timestamp: Optional[str] = None
    extent: Optional[str] = None


@dataclass
class InferenceRequest:
    task_type: str
    provider_id: str = "local"
    model_info: Dict[str, Any] = field(default_factory=dict)
    inference_settings: Dict[str, Any] = field(default_factory=dict)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    tiling: TilingConfig = field(default_factory=TilingConfig)
    return_embeddings: bool = False
    debug_mode: bool = False


@dataclass
class InferenceResult:
    payload: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProgressEvent:
    value: int
    message: Optional[str] = None
