# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Quick Labels cloud path (owner: chunk 5).

Prompt building, connection checks, the image edit call and the model list.
``QuickLabelsWidget`` inherits ``QuickLabelsCloudMixin``.

The HTTP requests run in the worker (``cloud_image_edit`` and cloud ``model_catalog``
helpers, ``worker/nxmndr_worker/handlers/cloud_image_edit.py``), not in QGIS: this
module builds the ProviderConfig and JobRequest, resolves the one credential the
request needs just before sending it, and exchanges files (the capture PNG in, the
returned PNG out) by path. It imports no Pillow, OpenCV or HTTP client.
"""

import base64
import io
import os
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from qgis.PyQt.QtWidgets import QMessageBox

from ..cloud import (
    CLOUD_AZURE,
    CloudConfigError,
    CloudHelperRunner,
    CredentialError,
    DEFAULT_EDIT_SIZE,
    cloud_image_edit_job,
    cloud_model_catalog_job,
    resolve_provider_secrets,
)
from ..qgis_logging import get_qgis_logger
from ..runtime import READY, STARTING, Timeouts
from ..runtime.qt import QtScheduler
from .quick_labels_raster import DEFAULT_COLOR_MAP, DEFAULT_COLOR_MAP_TUPLES

logger = get_qgis_logger(__name__)

# Base prompt template for segmentation

BASE_PROMPT_TEMPLATE = """Using your in-built image generation capabilities, create a high-resolution, precise, pixel-by-pixel multi-class segmentation map for this satellite imagery tile. The output must:    
- Have sharp, clean boundaries with no anti-aliasing or blurring between regions    
- Ensure each pixel is a solid color (no gradients or mixed colors)    
- Ensure every pixel is assigned to one of the above classes using the exact RGB values specified below    
- Accurately segment all distinct objects and regions    
- Have no text, labels, or annotations overlaid on the image - only the colored segmentation regions    
- Look like a computer vision style segmentation mask with clear class boundaries    
- EXTREMELY CRITICAL: Use only the RGB values listed here, no other colors allowed!    

REQUIREMENTS:
- Sharp, clean boundaries with no anti-aliasing or blurring
- Each pixel must be a solid color (no gradients or mixed colors)
- Accurately segment all distinct objects and regions
- No text, labels, or annotations - only colored segmentation regions
- Computer vision style mask with clear class boundaries
- Robust to satellite imagery artifacts (clouds, shadows, stitching)

{output_format}

Output a high-quality segmentation mask that maintains spatial consistency and realistic boundaries."""

API_SIZES = {(1024, 1024), (1024, 1536), (1536, 1024)}
# API_SIZES = {(512, 512), (768, 512), (512, 768)}

# Researcher dial: after the worker's startup bound and two request timeouts (the edit
# and a possible image download), this margin covers decoding, the optional ECC step
# (0.09 s measured for 1024x1024 on the development Mac) and file writes before the
# host gives up waiting.
RESULT_MARGIN_S = 30.0
# Helper errors that carry an HTTP status; the widget shows them as API errors.
HTTP_ERROR_CODES = ("auth_failed", "not_found", "http_error")


class CloudRequestError(RuntimeError):
    """The cloud request failed in the worker; ``error_code`` is the helper's."""

    def __init__(self, message: str, error_code: str = "") -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class CloudEditResult:
    """Files the worker wrote for one image edit (paths on this machine)."""

    raw_path: str
    size: Tuple[int, int]
    aligned_path: str = ""
    matrix: Tuple[Tuple[float, ...], ...] = ()
    correlation: float = 0.0
    alignment_status: str = ""
    alignment_reason: str = ""


def create_quick_labels_prompt(classes_info, symbols=None):
    """Create consolidated prompt, color map, and palette usage flag."""

    color_map = [
        {
            "id": 0,
            "label": "Background",
            "key": "background",
            "rgb": [0, 0, 0],
        }
    ]

    use_default_colormap = not classes_info

    if use_default_colormap:
        color_instructions = "\n".join(
            [
                f"- {class_name}: {color}"
                for class_name, color in DEFAULT_COLOR_MAP.items()
            ]
        )

        for idx, (class_name, (r, g, b)) in enumerate(
            DEFAULT_COLOR_MAP_TUPLES.items(), start=1
        ):
            color_map.append(
                {
                    "id": idx,
                    "label": class_name.replace("_", " ").title(),
                    "key": class_name,
                    "rgb": [r, g, b],
                }
            )

        output_format = f"""Use EXACTLY these RGB colors for each land cover class:
{color_instructions}

CRITICAL: Use only these exact RGB values - no other colors allowed!"""

    else:
        class_descriptions = []
        for i, class_info in enumerate(classes_info, start=1):
            class_name = class_info.get("label", f"Class {i}")

            symbol_info = None
            if symbols and class_info.get("value") in symbols:
                symbol_info = symbols.get(class_info.get("value"))

            rgb_color = None
            if symbol_info and symbol_info.get("color"):
                color_details = symbol_info["color"]
                rgb_color = [
                    color_details.get("red", 0),
                    color_details.get("green", 0),
                    color_details.get("blue", 0),
                ]

            if rgb_color is None:
                gray_value = min(255, i * 50)
                rgb_color = [gray_value, gray_value, gray_value]
                class_descriptions.append(
                    f"- {class_name}: grayscale value {gray_value}"
                )
            else:
                class_descriptions.append(
                    f"- {class_name}: RGB({rgb_color[0]},{rgb_color[1]},{rgb_color[2]})"
                )

            color_map.append(
                {
                    "id": i,
                    "label": class_name,
                    "key": str(class_info.get("value", class_name)),
                    "rgb": rgb_color,
                }
            )

        class_list = "\n".join(class_descriptions)
        output_format = f"""Extend these existing classes to unlabeled areas:
{class_list}

Study existing labeled patterns and apply the same classes to similar regions.
Use the listed colors/values with background/unlabeled as 0 (black)."""

    prompt = BASE_PROMPT_TEMPLATE.format(output_format=output_format)
    apply_palette_to_output = use_default_colormap
    return prompt, color_map, apply_palette_to_output


class QuickLabelsCloudMixin:
    """Cloud request methods of ``QuickLabelsWidget``.

    The widget provides ``settings`` (PluginSettings), ``azure_token_provider`` and
    ``worker_supervisor`` (the plugin's WorkerSupervisor, a callable returning it, or
    None).
    """

    def _current_azure_token(self) -> Optional[str]:
        if not callable(self.azure_token_provider):
            return None

        try:
            token = self.azure_token_provider()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.error(f"Failed to retrieve Azure token: {exc}")
            return None

        if not token:
            return None

        normalized = str(token).strip()
        return normalized or None

    def _cloud_runner(self) -> CloudHelperRunner:
        runner = getattr(self, "_cloud_helper_runner", None)
        if runner is None:
            runner = CloudHelperRunner(getattr(self, "worker_supervisor", None), QtScheduler(self))
            self._cloud_helper_runner = runner
        return runner

    def _ensure_connection_ready(self, context: str) -> bool:
        cloud = self.settings.cloud_settings()
        missing = cloud.missing()
        if cloud.is_direct and cloud.cloud_provider == CLOUD_AZURE and not self._current_azure_token():
            login = "Azure AI Foundry login (Settings > Authentication)"
            if login not in missing:
                missing.append(login)
        if missing:
            QMessageBox.warning(
                self,
                "Cloud configuration required",
                "Quick Labels needs the following details before "
                f"{context}: {', '.join(missing)}.\n\n"
                "Use Settings to update the configuration or sign in, then retry.",
            )
            return False

        unavailable = self._cloud_runner().availability()
        if unavailable:
            QMessageBox.warning(self, "Local worker required", unavailable)
            return False

        return True

    def call_image_edits_endpoint(
        self,
        prompt,
        input_path,
        model_name=None,
        *,
        output_dir,
        output_stem,
        align=False,
        crs="",
        extent=None,
        size=DEFAULT_EDIT_SIZE,
    ):
        """Run one image edit of the capture at ``input_path`` in the worker.

        Returns a :class:`CloudEditResult`, or None when the configuration is not ready
        (the user was told) or the run was cancelled. Raises :class:`CloudRequestError`
        when the request failed. QGIS keeps processing events while it waits, and
        ``self.is_cancelled`` cancels the request.
        """

        if not self._ensure_connection_ready("Quick Labels generation"):
            return None
        cloud = self.settings.cloud_settings()
        try:
            provider = cloud.provider_config(model=(model_name or "").strip())
            secrets = resolve_provider_secrets(
                provider, vault=self.settings.credential_vault, azure_token=self._current_azure_token
            )
        except (CloudConfigError, CredentialError) as exc:
            QMessageBox.warning(self, "Cloud configuration required", str(exc))
            return None

        geotransform = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
        if extent is not None:
            width, height = (int(v) for v in size.split("x"))
            geotransform = (
                extent.xMinimum(), extent.width() / width, 0.0,
                extent.yMaximum(), 0.0, -extent.height() / height,
            )
        job = cloud_image_edit_job(
            provider,
            input_png=str(input_path),
            crs=crs,
            geotransform=geotransform,
            width=int(size.split("x")[0]),
            height=int(size.split("x")[1]),
            output_dir=str(output_dir),
            prompt=prompt,
            output_stem=output_stem,
            align=bool(align),
            size=size,
        )
        logger.info(
            "Calling %s (%s, %s) through the worker: %s",
            provider.model,
            provider.cloud_provider,
            provider.connection_mode,
            provider.endpoint,
        )
        logger.info(f"Prompt: {prompt[:200]}...")

        timeout_s = Timeouts().startup_s + 2 * provider.timeout_s + RESULT_MARGIN_S
        event = self._cloud_runner().run_blocking(
            job,
            secrets=secrets,
            on_event=self._on_cloud_progress,
            should_cancel=lambda: bool(getattr(self, "is_cancelled", False)),
            timeout_s=timeout_s,
        )
        if event.event == "helper_cancelled":
            logger.info("Image edit cancelled")
            return None
        if event.event != "helper_result":
            logger.error(f"Image edit failed ({event.error_code}): {event.message}")
            raise CloudRequestError(event.message, event.error_code)

        result = event.result
        alignment = result.get("alignment") or {}
        logger.info(
            "Successfully received response from deployment '%s'", provider.model
        )
        return CloudEditResult(
            raw_path=result["outputs"][0],
            size=tuple(result.get("size") or ()),
            aligned_path=alignment.get("path", "") if alignment.get("status") == "aligned" else "",
            matrix=tuple(tuple(row) for row in alignment.get("matrix") or ()),
            correlation=float(alignment.get("correlation") or 0.0),
            alignment_status=alignment.get("status", ""),
            alignment_reason=alignment.get("reason", ""),
        )

    def _on_cloud_progress(self, event):
        if event.event != "helper_progress" or not hasattr(self, "progress_bar"):
            return
        self.progress_bar.setValue(60 + int(15 * (event.progress or 0.0)))
        if event.message:
            self.progress_bar.setFormat(event.message)

    def pil_image_to_base64(self, image):
        """Convert PIL image to base64 string."""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def request_vision_models(self, on_done: Callable[[list, dict], None]) -> bool:
        """List models or deployments asynchronously; ``on_done(names, result)``.

        Runs only when a worker is configured, and does not wait for it: the combo
        box keeps the configured and manually entered models meanwhile. Returns False
        when no listing was started. Listing is a convenience; a listed model is not
        promised to support image edits (``result["image_edit_verified"]``).
        """

        supervisor = self._cloud_runner().supervisor()
        if supervisor is None:
            return False
        if supervisor.state not in (READY, STARTING) and not self.settings.runtime_settings().worker_python:
            return False  # no worker configured: do not start (and fail) one for a list
        cloud = self.settings.cloud_settings()
        if cloud.missing():
            return False
        try:
            provider = cloud.provider_config()
            secrets = resolve_provider_secrets(
                provider, vault=self.settings.credential_vault, azure_token=self._current_azure_token
            )
        except (CloudConfigError, CredentialError) as exc:
            logger.info(f"Model list not requested: {exc}")
            return False

        def finished(event):
            if event.event == "helper_progress":
                return
            if event.event == "helper_result":
                names = [str(n) for n in event.result.get("models") or [] if str(n).strip()]
                logger.info(f"Listed {len(names)} model(s) for {provider.cloud_provider} ({provider.connection_mode})")
                on_done(names, event.result)
            else:
                logger.info(f"Model list unavailable: {event.message}")
                on_done([], {})

        self._cloud_runner().submit(cloud_model_catalog_job(provider), secrets=secrets, on_event=finished)
        return True

    def _build_generation_prompt(
        self,
        *,
        classes,
        symbols,
    ):
        # Send image to the configured cloud deployment for image editing
        logger.info(
            "Sending center-cropped 1024x1024 image to the cloud images/edits endpoint..."
        )

        # Use custom prompt if provided, otherwise create default prompt
        custom_prompt = (
            self.custom_prompt_input.toPlainText().strip()
        )
        color_map = None
        apply_palette_to_output = False
        if custom_prompt:
            prompt = custom_prompt
            logger.info("Using custom user-provided prompt")
        else:
            # Create prompt based on existing classes or use default
            (
                prompt,
                color_map,
                apply_palette_to_output,
            ) = create_quick_labels_prompt(classes, symbols)
            logger.info("Using default generated prompt")
        color_map_to_apply = (
            color_map if apply_palette_to_output else None
        )
        if color_map and not apply_palette_to_output:
            logger.info(
                "Using labels layer symbology for prompt guidance only; output palette will not be enforced."
            )
        logger.info(
            "Prompt preview (first 200 chars): %s...",
            prompt[:200],
        )
        return (
            prompt,
            color_map,
            apply_palette_to_output,
            color_map_to_apply,
        )

    def _save_raw_api_output(
        self,
        *,
        raw_path,
    ):
        """The worker wrote the raw API output; the layer holds the result, so remove it."""

        try:
            os.remove(raw_path)
        except OSError as raw_error:
            logger.warning(
                f"Failed to remove intermediate API output: {raw_error}"
            )
