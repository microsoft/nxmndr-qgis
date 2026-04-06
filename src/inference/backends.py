# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Inference backends implementing a simple 3-step flow.

1. Read the underlying raster file directly with rasterio using the layer's
   provider/source URI (no resampling; authoritative transform/CRS preserved).
2. Cut the raster into fixed-size chips taken from model_info['input_size'].
3. Run the model on each chip, assemble the per-pixel class map, and write a
   new raster layer (GeoTIFF) applying the original transform + CRS.

"""

from __future__ import annotations

import copy
import random
import threading
from typing import Tuple
from dataclasses import is_dataclass

import numpy as np
import onnxruntime
import torch
import torchvision
from nxmndr import client as nx_client
from torchvision import transforms

from ..core.logging import get_logger


from .orchestrator import run_tiled_inference
from .io import write_prediction_raster

logger = get_logger(__name__)

# ImageNet normalization constants (used for torchvision model preprocessing)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Default stride and output window size when not specified by the model
DEFAULT_STRIDE_WINDOW_SIZE = 32
DEFAULT_REMOTE_TIMEOUT_SECONDS = 120.0
DEFAULT_LOCAL_NUM_WORKERS = 12
DEFAULT_REMOTE_NUM_WORKERS = 8


def _resolve_stride_and_window(chip_h, chip_w, model_info):
    """Compute stride and window dimensions from model_info or defaults."""
    stride = model_info.get("stride")
    output_window = model_info.get("output_window_size")

    if stride is None:
        if chip_h >= DEFAULT_STRIDE_WINDOW_SIZE and chip_w >= DEFAULT_STRIDE_WINDOW_SIZE:
            stride_h = stride_w = DEFAULT_STRIDE_WINDOW_SIZE
        else:
            stride_h, stride_w = chip_h, chip_w
    elif isinstance(stride, int):
        stride_h = stride_w = stride
    else:
        stride_h, stride_w = stride[:2]

    if output_window is None:
        if chip_h >= DEFAULT_STRIDE_WINDOW_SIZE and chip_w >= DEFAULT_STRIDE_WINDOW_SIZE:
            window_h = window_w = DEFAULT_STRIDE_WINDOW_SIZE
        else:
            window_h, window_w = chip_h, chip_w
    elif isinstance(output_window, int):
        window_h = window_w = output_window
    else:
        window_h, window_w = output_window[:2]

    window_h = min(window_h, chip_h)
    window_w = min(window_w, chip_w)
    return stride_h, stride_w, window_h, window_w


class InferenceBackend:
    def __init__(self, source, model_id, iface, model_info=None, layer=None):
        self.source = source
        self.model_id = model_id
        self.iface = iface
        self.layer = layer
        self.model_info = model_info or {}
        self.model = None
        self.last_prediction_path = None  # Track last prediction raster absolute path

    # ---- Helpers ----
    def _resolve_layer(self):
        if self.layer is not None:
            return self.layer
        if self.iface is not None:
            return self.iface.activeLayer()
        return None

    def _infer_chip_size(self) -> Tuple[int, int]:
        sz = self.model_info.get("input_size", (224, 224))
        if isinstance(sz, int):
            return sz, sz
        if isinstance(sz, (list, tuple)):
            if len(sz) == 1:
                return sz[0], sz[0]
            if len(sz) >= 2:
                return int(sz[-2]), int(sz[-1])
        return 224, 224

    def load_model(self):  # overridden
        raise NotImplementedError

    def run_inference(self, task_type, **kwargs):  # overridden
        raise NotImplementedError


class RemoteEndpointInferenceBackend(InferenceBackend):
    def __init__(self, source, model_id, iface, model_info=None, endpoint=None):
        super().__init__(source, model_id, iface, model_info=model_info)
        self.endpoint = endpoint or ""

    def load_model(self):
        logger.info(
            "Remote endpoint inference for %s uses provider-managed models; no local load required.",
            self.model_id,
        )

    def run_inference(
        self,
        task_type,
        progress_callback=None,
        cancel_fn=None,
        tile_status_callback=None,
        **kwargs,
    ):
        layer = self._resolve_layer()
        if layer is None:
            raise RuntimeError("No active layer for remote inference input.")

        chip_h, chip_w = self._infer_chip_size()
        stride_h, stride_w, window_h, window_w = _resolve_stride_and_window(
            chip_h, chip_w, self.model_info
        )

        try:
            timeout = float(self.model_info.get("remote_timeout", DEFAULT_REMOTE_TIMEOUT_SECONDS))
        except Exception:
            timeout = DEFAULT_REMOTE_TIMEOUT_SECONDS

        grpc_client = nx_client.InferenceGrpcClient(self.endpoint, timeout=timeout)
        try:
            server_model_id = grpc_client.load_model(
                model_id=str(self.model_id), spec=self.model_info or {}
            )
        except nx_client.InferenceGrpcError as err:
            raise RuntimeError(f"Failed to load model on remote server: {err}") from err

        def predict_tile(
            chip_idx: int, chip_np: np.ndarray, valid_mask: np.ndarray, seed: int
        ) -> np.ndarray:
            result = grpc_client.predict(
                model_id=str(server_model_id), tensor=chip_np, options={}
            )
            dtype = np.dtype(result.dtype) if result.dtype else chip_np.dtype
            output = np.frombuffer(result.output, dtype=dtype)
            target_shape = tuple(result.shape) if result.shape else chip_np.shape
            try:
                output = output.reshape(target_shape)
            except Exception:
                output = output.reshape(chip_np.shape)
            if output.ndim == 3 and output.shape[0] == 1:
                output = output[0]
            if output.ndim == 3 and output.shape[-1] == 1:
                output = output[:, :, 0]
            if output.ndim == 1:
                # classification scalar -> fill tile
                cls_id = int(output[0]) if output.size else 0
                output = np.full(
                    (chip_np.shape[0], chip_np.shape[1]), cls_id, dtype=np.uint16
                )
            return output.astype(np.uint16, copy=False)

        num_workers = max(1, int(self.model_info.get("num_workers", DEFAULT_REMOTE_NUM_WORKERS)))
        class_map, transform, crs, src_nodata = run_tiled_inference(
            layer,
            chip_h,
            chip_w,
            stride_h,
            stride_w,
            window_h,
            window_w,
            predict_tile,
            num_workers=num_workers,
            progress_callback=progress_callback,
            cancel_fn=cancel_fn,
            status_callback=tile_status_callback,
        )

        if cancel_fn and cancel_fn():
            logger.info("Skipping layer creation due to cancellation.")
            return class_map

        input_layer_name = layer.name() if layer and hasattr(layer, "name") else "input"
        rl, out_path = write_prediction_raster(
            class_map,
            transform,
            crs,
            model_id=self.model_id,
            input_layer_name=input_layer_name,
            nodata=src_nodata,
            logger=logger,
        )
        self.last_prediction_path = out_path
        logger.info("Remote inference complete; raster layer added.")
        return class_map


class RemoteSessionInferenceBackend(RemoteEndpointInferenceBackend):
    """Session flow now reuses the gRPC endpoint backend."""

    def __init__(self, source, model_id, iface, model_info=None, endpoint=None):
        super().__init__(
            source, model_id, iface, model_info=model_info, endpoint=endpoint
        )


class LocalInferenceBackend(InferenceBackend):
    def load_model(self):
        # Resolve HuggingFace specs to a local artifact if provided
        model_spec = self.model_info.get("model_spec") if self.model_info else None
        if (
            model_spec
            and is_dataclass(model_spec)
            and getattr(model_spec, "repo_id", None)
        ):
            filename = (
                getattr(model_spec, "filename", None)
                or getattr(model_spec, "weight_filename", None)
                or "pytorch_model.bin"
            )
            revision = getattr(model_spec, "revision", None)
            token = getattr(model_spec, "token", None)
            cache_dir = getattr(model_spec, "cache_dir", None)
            local_files_only = bool(getattr(model_spec, "local_files_only", False))

            try:
                from huggingface_hub import hf_hub_download

                resolved_path = hf_hub_download(
                    repo_id=model_spec.repo_id,
                    filename=filename,
                    revision=revision,
                    token=token,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                )
                self.model_info["path"] = resolved_path
                self.model_id = resolved_path
                logger.info(
                    "Resolved HuggingFace model %s to local path %s",
                    model_spec.repo_id,
                    resolved_path,
                )
            except Exception as exc:  # pragma: no cover - defensive
                raise RuntimeError(
                    f"Failed to download HuggingFace model {model_spec.repo_id}: {exc}"
                ) from exc

        path = str(self.model_id)
        model_class = self.model_info.get("model_class") if self.model_info else None
        if path.endswith((".pt", ".pth")):
            if model_class and hasattr(torchvision.models, model_class):
                ctor = getattr(torchvision.models, model_class)
                try:
                    self.model = ctor(weights=None)  # instantiate empty weights
                except TypeError:
                    self.model = ctor()
                state = torch.load(path, map_location="cpu", weights_only=True)
                try:
                    self.model.load_state_dict(state, strict=False)
                except Exception:
                    # maybe the file is already a model object
                    self.model = state
            else:
                logger.warning(
                    "Loading full model object from %s with weights_only=False. "
                    "Only load model files from sources you trust.",
                    path,
                )
                self.model = torch.load(path, map_location="cpu", weights_only=False)
            if hasattr(self.model, "eval"):
                self.model.eval()
            logger.info(f"Loaded Torch model from {path}")
        elif path.endswith(".onnx"):
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if onnxruntime.get_device() == "GPU"
                else ["CPUExecutionProvider"]
            )
            self.model = onnxruntime.InferenceSession(path, providers=providers)
            logger.info(f"Loaded ONNX model from {path}")
        else:
            raise RuntimeError("Unsupported model file format.")
        # Always enable deterministic setup (previously conditional on model_info['deterministic'])
        self._enable_determinism()
        # Keep path for replica construction
        self._model_path = path
        # Placeholder for replicas
        self._model_replicas = None

    def _prepare_model_replicas(self, num_workers: int):
        """Create a separate model instance for each worker (Torch or ONNX)."""
        if num_workers <= 1:
            self._model_replicas = [self.model]
            return
        if self._model_replicas and len(self._model_replicas) == num_workers:
            return
        replicas = []
        try:
            if isinstance(self.model, onnxruntime.InferenceSession):
                # Create fresh sessions (thread-safe anyway, but to satisfy requirement)
                providers = self.model.get_providers()
                for _ in range(num_workers):
                    replicas.append(
                        onnxruntime.InferenceSession(
                            self._model_path, providers=providers
                        )
                    )
            else:
                # Torch model duplication
                base = self.model
                for _ in range(num_workers):
                    try:
                        replica = copy.deepcopy(base)
                    except Exception:
                        # Fallback: new instance + state_dict
                        cls = base.__class__
                        try:
                            replica = cls()  # type: ignore
                            if hasattr(base, "state_dict") and hasattr(
                                replica, "load_state_dict"
                            ):
                                replica.load_state_dict(base.state_dict(), strict=False)
                        except Exception:
                            replica = base  # worst case share (should not happen often)
                    if hasattr(replica, "eval"):
                        replica.eval()
                    replicas.append(replica)
            self._model_replicas = replicas
            logger.info(f"Created {len(replicas)} model replicas for parallel workers.")
        except Exception as e:
            logger.warning(
                f"Failed to create model replicas ({e}); falling back to single shared model."
            )
            self._model_replicas = [self.model]

    def _enable_determinism(self):
        seed = int(self.model_info.get("seed", 42))
        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)
            random.seed(seed)
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                pass
            try:
                torch.backends.cudnn.deterministic = True  # type: ignore
                torch.backends.cudnn.benchmark = False  # type: ignore
            except Exception:
                pass
            logger.info("Deterministic mode enabled.")
        except Exception as e:
            logger.warning(f"Failed to enable deterministic mode: {e}")

    # --- Core new flow ---
    def _predict_tile(
        self,
        model_instance,
        batch_np: np.ndarray,
        valid_mask: np.ndarray,
        seed: int,
        normalize,
        to_tensor,
    ) -> np.ndarray:
        if isinstance(model_instance, onnxruntime.InferenceSession):
            chip = batch_np
            if chip.shape[2] > 3:
                chip = chip[:, :, :3]
            chip_f = chip.astype(np.float32)
            if valid_mask is not None and valid_mask.any():
                try:
                    m = chip_f[valid_mask].max()
                except Exception:
                    m = chip_f.max()
            else:
                m = chip_f.max()
            if m and m > 0:
                chip_f /= m
            chip_t = to_tensor(chip_f)
            chip_t = normalize(chip_t)
            chip_t = chip_t.unsqueeze(0).cpu().numpy()
            input_name = model_instance.get_inputs()[0].name
            out = model_instance.run(None, {input_name: chip_t})[0]
            if out.ndim == 4:
                return np.argmax(out[0], axis=0).astype(np.uint16)
            if out.ndim == 3:
                return out[0].astype(np.uint16)
            if out.ndim == 2 and out.shape[0] == 1:
                return out.astype(np.uint16)
            cls_id = int(np.argmax(out))
            return np.full(
                (batch_np.shape[0], batch_np.shape[1]), cls_id, dtype=np.uint16
            )

        # Torch path with deterministic setup per thread
        _thread_local = getattr(self, "_thread_local_seed", None)
        if _thread_local is None:
            _thread_local = threading.local()
            setattr(self, "_thread_local_seed", _thread_local)
        if not getattr(_thread_local, "seeded", False):
            try:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                try:
                    torch.use_deterministic_algorithms(True)
                except Exception:
                    pass
                try:
                    torch.backends.cudnn.deterministic = True  # type: ignore
                    torch.backends.cudnn.benchmark = False  # type: ignore
                except Exception:
                    pass
            except Exception:
                pass
            _thread_local.seeded = True
        chip = batch_np
        if chip.shape[2] > 3:
            chip = chip[:, :, :3]
        chip_f = chip.astype(np.float32)
        if valid_mask is not None and valid_mask.any():
            try:
                m = chip_f[valid_mask].max()
            except Exception:
                m = chip_f.max()
        else:
            m = chip_f.max()
        if m and m > 0:
            chip_f /= m
        chip_t = normalize(to_tensor(chip_f)).unsqueeze(0)
        with torch.inference_mode():
            out = model_instance(chip_t)
        if isinstance(out, (list, tuple)):
            out = out[0]
        out_np = out.cpu().numpy() if torch.is_tensor(out) else np.asarray(out)
        if out_np.ndim == 4 and out_np.shape[0] == 1:
            return np.argmax(out_np[0], axis=0).astype(np.uint16)
        if out_np.ndim == 3 and out_np.shape[0] == 1:
            return out_np[0].astype(np.uint16)
        if out_np.ndim == 2 and out_np.shape[0] == 1:
            cls_id = int(np.argmax(out_np[0]))
            return np.full(
                (batch_np.shape[0], batch_np.shape[1]), cls_id, dtype=np.uint16
            )
        if out_np.ndim == 2 and out_np.shape == (batch_np.shape[0], batch_np.shape[1]):
            return out_np.astype(np.uint16)
        cls_id = int(np.argmax(out_np))
        return np.full((batch_np.shape[0], batch_np.shape[1]), cls_id, dtype=np.uint16)

    def run_inference(
        self,
        task_type,
        progress_callback=None,
        cancel_fn=None,
        tile_status_callback=None,
        **_,
    ):  # task_type kept for API compatibility
        layer = self._resolve_layer()
        if layer is None:
            raise RuntimeError("No active raster layer to run inference on.")
        if self.model is None:
            self.load_model()
        else:
            self._enable_determinism()

        chip_h, chip_w = self._infer_chip_size()
        stride_h, stride_w, window_h, window_w = _resolve_stride_and_window(
            chip_h, chip_w, self.model_info
        )
        if stride_h < window_h or stride_w < window_w:
            logger.warning(
                "Overlapping windows detected (stride < window). Current implementation overwrites with latest prediction."
            )

        normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        to_tensor = transforms.ToTensor()
        setattr(self, "_thread_local_seed", threading.local())
        num_workers = max(1, int(self.model_info.get("num_workers", DEFAULT_LOCAL_NUM_WORKERS)))
        self._prepare_model_replicas(num_workers)

        replica_lock = threading.Lock()
        replica_idx = 0

        def _next_replica():
            nonlocal replica_idx
            with replica_lock:
                inst = self._model_replicas[replica_idx % len(self._model_replicas)]
                replica_idx += 1
                return inst

        def predict_tile(
            chip_idx: int, chip_np: np.ndarray, valid_mask: np.ndarray, seed: int
        ) -> np.ndarray:
            model_instance = _next_replica()
            return self._predict_tile(
                model_instance,
                chip_np,
                valid_mask,
                seed,
                normalize,
                to_tensor,
            )

        class_map, transform, crs, src_nodata = run_tiled_inference(
            layer,
            chip_h,
            chip_w,
            stride_h,
            stride_w,
            window_h,
            window_w,
            predict_tile,
            num_workers=num_workers,
            progress_callback=progress_callback,
            cancel_fn=cancel_fn,
            status_callback=tile_status_callback,
        )

        if cancel_fn and cancel_fn():
            logger.info("Skipping layer creation due to cancellation.")
            return class_map

        input_layer_name = layer.name() if layer and hasattr(layer, "name") else "input"
        rl, out_path = write_prediction_raster(
            class_map,
            transform,
            crs,
            model_id=self.model_id,
            input_layer_name=input_layer_name,
            nodata=src_nodata,
            logger=logger,
        )
        self.last_prediction_path = out_path
        logger.info("Inference complete; raster layer added.")
        return class_map


def get_inference_backend(source_info, model_id, iface, model_info=None, provider=None):
    src_type = None
    chosen_provider = provider
    if isinstance(source_info, dict):
        src_type = source_info.get("source") or source_info.get("type")
        if chosen_provider is None:
            chosen_provider = source_info.get("provider")
    if chosen_provider is None and isinstance(model_info, dict):
        chosen_provider = model_info.get("provider")

    if isinstance(chosen_provider, str) and chosen_provider.startswith("remote-"):
        endpoint = None
        if isinstance(model_info, dict):
            endpoint = model_info.get("provider_endpoint") or model_info.get("endpoint")
        if not endpoint and isinstance(model_info, dict):
            provider_options = model_info.get("provider_options")
            if isinstance(provider_options, list):
                for option in provider_options:
                    if isinstance(option, dict) and option.get("id") == chosen_provider:
                        endpoint = option.get("endpoint")
                        if endpoint:
                            break
        if not endpoint and isinstance(source_info, dict):
            endpoint = source_info.get("provider_endpoint") or source_info.get(
                "endpoint"
            )
        if not endpoint:
            raise RuntimeError(
                "Remote provider selected, but no endpoint was supplied."
            )

        # Choose session-based backend when requested
        if chosen_provider == "remote-session" or (
            isinstance(model_info, dict) and bool(model_info.get("use_session"))
        ):
            return RemoteSessionInferenceBackend(
                src_type or "remote",
                model_id,
                iface,
                model_info=model_info or source_info,
                endpoint=endpoint,
            )

        return RemoteEndpointInferenceBackend(
            src_type or "remote",
            model_id,
            iface,
            model_info=model_info or source_info,
            endpoint=endpoint,
        )

    return LocalInferenceBackend(
        src_type or "local", model_id, iface, model_info=model_info or source_info
    )


__all__ = [
    "InferenceBackend",
    "RemoteEndpointInferenceBackend",
    "LocalInferenceBackend",
    "get_inference_backend",
]
