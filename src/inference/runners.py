# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from typing import Callable, Dict, Type

from PyQt5.QtCore import QObject

from .contracts import InferenceRequest
from ..widgets.inference_worker import InferenceWorker


class BaseInferenceRunner(QObject):
    """Thin wrapper that instantiates a worker with task-specific defaults."""

    def __init__(self, request: InferenceRequest, iface, logger=None):
        super().__init__()
        self.request = request
        self.iface = iface
        self.logger = logger

    def build_worker(self) -> InferenceWorker:
        # Default implementation uses the generic worker with provided settings
        settings = dict(self.request.inference_settings)
        settings.setdefault("task_type", self.request.task_type)
        settings.setdefault("pipeline", self.request.task_type)
        settings.setdefault("return_embeddings", self.request.return_embeddings)
        settings.setdefault("layer_id", self.request.capture.layer_id)
        settings.setdefault("layer_name", self.request.capture.layer_name)
        if self.request.capture.layer_source:
            settings.setdefault("layer_source", self.request.capture.layer_source)
        if self.request.capture.run_timestamp:
            settings.setdefault("run_timestamp", self.request.capture.run_timestamp)
        if self.request.capture.output_dir:
            settings.setdefault("capture_output_dir", self.request.capture.output_dir)
        model_info = dict(self.request.model_info)
        # Keep model_info aligned with task
        model_info.setdefault("task_type", self.request.task_type)
        model_info.setdefault("pipeline", self.request.task_type)
        return InferenceWorker(
            model_info, settings, self.iface, self.request.debug_mode
        )


class SegmentationRunner(BaseInferenceRunner):
    pass


class DetectionRunner(BaseInferenceRunner):
    pass


class EmbeddingRunner(BaseInferenceRunner):
    def build_worker(self) -> InferenceWorker:
        # Ensure embeddings are requested when supported
        settings = dict(self.request.inference_settings)
        settings.setdefault("task_type", self.request.task_type)
        settings.setdefault("pipeline", self.request.task_type)
        settings["return_embeddings"] = True
        settings.setdefault("layer_id", self.request.capture.layer_id)
        settings.setdefault("layer_name", self.request.capture.layer_name)
        if self.request.capture.layer_source:
            settings.setdefault("layer_source", self.request.capture.layer_source)
        if self.request.capture.run_timestamp:
            settings.setdefault("run_timestamp", self.request.capture.run_timestamp)
        if self.request.capture.output_dir:
            settings.setdefault("capture_output_dir", self.request.capture.output_dir)

        model_info = dict(self.request.model_info)
        model_info.setdefault("task_type", self.request.task_type)
        model_info.setdefault("pipeline", self.request.task_type)
        model_info["return_embeddings"] = True

        return InferenceWorker(
            model_info, settings, self.iface, self.request.debug_mode
        )


RunnerFactory = Callable[[InferenceRequest], BaseInferenceRunner]


RUNNER_MAP: Dict[str, Type[BaseInferenceRunner]] = {
    "segmentation": SegmentationRunner,
    "instance-segmentation": SegmentationRunner,
    "semantic-segmentation": SegmentationRunner,
    "object_detection": DetectionRunner,
    "object-detection": DetectionRunner,
    "detection": DetectionRunner,
    "embedding": EmbeddingRunner,
}


def create_runner(request: InferenceRequest, iface, logger=None) -> BaseInferenceRunner:
    runner_cls = RUNNER_MAP.get(request.task_type, BaseInferenceRunner)
    return runner_cls(request, iface, logger=logger)
