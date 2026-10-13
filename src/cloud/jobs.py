# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helper JobRequests for the cloud worker handlers (standard library and contracts only).

``cloud_image_edit``: the rendered capture (a PNG written in QGIS) goes to the worker by
path; the worker writes the returned image into ``output_dir``. ``model_catalog`` with a
cloud provider lists models or deployments and doubles as the connection check.
Option names are the worker handler's (``worker/nxmndr_worker/handlers/cloud_image_edit.py``).
"""

from __future__ import annotations

import uuid
from typing import Sequence

from ..contracts import InputDescriptor, JobRequest, ProviderConfig

DEFAULT_EDIT_SIZE = "1024x1024"  # the size the baseline images/edits call requested


def _job_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def cloud_image_edit_job(
    provider: ProviderConfig,
    *,
    input_png: str,
    crs: str,
    geotransform: Sequence[float],
    width: int,
    height: int,
    output_dir: str,
    prompt: str,
    output_stem: str,
    align: bool = False,
    size: str = DEFAULT_EDIT_SIZE,
    job_id: str = "",
) -> JobRequest:
    """One image edit of ``input_png`` (rendered RGB, ``width`` x ``height`` on the given grid)."""

    return JobRequest(
        job_id=job_id or _job_id("quick-labels"),
        operation="cloud_image_edit",
        output_dir=str(output_dir),
        provider=provider,
        input=InputDescriptor(
            mode="rendered",
            source_uri=str(input_png),
            provider_key="gdal",
            crs=crs,
            geotransform=tuple(float(v) for v in geotransform),
            width=int(width),
            height=int(height),
            bands=(1, 2, 3),
            dtype="uint8",
        ),
        options={
            "prompt": prompt,
            "size": size,
            "align": "true" if align else "false",
            "output_stem": output_stem,
        },
    )


def cloud_model_catalog_job(provider: ProviderConfig, *, job_id: str = "") -> JobRequest:
    """List the models (OpenAI) or deployments (proxy) the provider offers."""

    return JobRequest(job_id=job_id or _job_id("cloud-catalog"), operation="model_catalog", provider=provider)


__all__ = ["DEFAULT_EDIT_SIZE", "cloud_image_edit_job", "cloud_model_catalog_job"]
