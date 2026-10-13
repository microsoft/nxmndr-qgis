# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Quick Labels cloud helpers (plan chunk 5): image edit and cloud model listing.

Registered keys:

- ``cloud_image_edit``: ``job.input.source_uri`` is the rendered capture (PNG) written in
  QGIS; options ``prompt`` (required), ``size`` (default ``1024x1024``), ``align``
  (``true``/``false``) and ``output_stem``. The returned image is written to
  ``job.output_dir`` as ``<output_stem>_api_raw.png``; with ``align`` the result is also
  registered to the capture with OpenCV ECC (the algorithm the plugin ran in QGIS before,
  moved here because QGIS does not ship OpenCV) and written as
  ``<output_stem>_api_aligned.png``.
- ``model_catalog`` for a cloud provider: lists models or deployments; the plugin uses
  it as its asynchronous connection check.

Request shapes, chosen by the provider identity and the connection mode of the job's
``ProviderConfig`` (identity never comes from the host name):

- direct + ``openai``: ``openai.OpenAI(base_url=endpoint, api_key=<secret>,
  organization, project)``, the client the backend's OpenAI provider builds
  (``nxmndr.gpt.provider.OpenAIChatGptVisionProvider``); ``POST <endpoint>/images/edits``
  with ``model`` in the form, ``Authorization: Bearer <API key>``.
- direct + ``azure_openai``: ``openai.AzureOpenAI(azure_endpoint=endpoint, api_version,
  azure_ad_token=<Azure sign-in token>)``; ``POST <endpoint>/openai/deployments/<model>/
  images/edits?api-version=<api_version>``, ``Authorization: Bearer <token>``.
- proxy (either identity): the client-facing routes of the backend proxy, imported from
  ``nxmndr.server.proxy_routes`` (``ROUTE_IMAGE_EDITS``, ``ROUTE_MODELS``; the module the
  proxy registers its routes from): ``POST <endpoint>/openai/deployments/<model>/images/edits``
  and ``GET <endpoint>/models?type=vision``, no client credential. The proxy then applies
  its own Azure or OpenAI-platform routing.

The URL and auth handling for the direct providers is the ``openai`` SDK's, pinned by
the backend's ``[server]`` extra; this module adds none of its own. Secrets arrive in
``ctx.secrets`` keyed by the provider's ``credential_ref`` and are never logged or
returned. ``openai``, ``requests``, Pillow, NumPy, OpenCV and ``nxmndr.server.proxy_routes``
are imported only inside the handlers, so handler discovery stays fast and never fails on a
missing optional package.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import threading
from typing import Callable, Optional

from . import HelperCancelled

log = logging.getLogger("nxmndr_worker.handlers.cloud")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_SIZE = "1024x1024"
# Researcher dial: how often a running request checks for cancellation (the request
# itself runs on its own thread, so cancel answers within this delay).
CANCEL_POLL_S = 0.1
# ECC settings of the plugin's former QGIS-side alignment (quick_labels_raster.align_images_ecc).
ECC_ITERATIONS = 100
ECC_EPSILON = 1e-6


class CloudHelperError(RuntimeError):
    """A cloud request failed; ``error_code`` goes to the host with the message."""

    def __init__(self, message: str, error_code: str, status: int = 0) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status = status


def register(registry) -> None:
    registry.register("cloud_image_edit", image_edit)
    registry.register("model_catalog:cloud", model_catalog)


# ---------------------------------------------------------------- handlers

def image_edit(ctx) -> dict:
    job = ctx.job
    provider = job.provider
    options = job.options
    prompt = (options.get("prompt") or "").strip()
    if not prompt:
        raise CloudHelperError("the image edit request has no prompt", "invalid_request")
    size = options.get("size") or DEFAULT_SIZE
    align = _option_bool(options.get("align", "false"))
    stem = options.get("output_stem") or job.job_id
    source = job.input.source_uri
    try:
        with open(source, "rb") as fh:
            image_bytes = fh.read()
    except OSError as exc:
        raise CloudHelperError(f"cannot read the captured image {source}: {exc}", "invalid_request") from exc
    secret = _secret_for(ctx)

    ctx.check_cancelled()
    ctx.progress(0.1, f"calling {provider.model}")
    log.info("image edit: %s via %s to %s, model %s", provider.cloud_provider, provider.connection_mode,
             provider.endpoint, provider.model)
    if provider.connection_mode == "proxy":
        payload = _run_cancellable(ctx, lambda session: _proxy_image_edit(session, provider, prompt, image_bytes, size),
                                   _requests_session)
    else:
        payload = _run_cancellable(ctx, lambda client: _sdk_image_edit(client, provider, prompt, image_bytes, size),
                                   lambda: _sdk_client(provider, secret))
    ctx.check_cancelled()
    ctx.progress(0.7, "decoding the returned image")
    data = _image_bytes_from_payload(ctx, payload, provider.timeout_s)

    os.makedirs(job.output_dir, exist_ok=True)
    raw_path = os.path.join(job.output_dir, f"{stem}_api_raw.png")
    width, height = _write_png(data, raw_path)
    result = {
        "outputs": [raw_path],
        "size": [width, height],
        "cloud_provider": provider.cloud_provider,
        "connection_mode": provider.connection_mode,
        "model": provider.model,
    }
    if align:
        ctx.progress(0.85, "aligning the result to the capture")
        result["alignment"] = align_to_reference(source, raw_path,
                                                 os.path.join(job.output_dir, f"{stem}_api_aligned.png"))
    ctx.progress(1.0, "done")
    return result


def model_catalog(ctx) -> dict:
    provider = ctx.job.provider
    if provider is None or provider.compute_kind != "cloud":
        raise CloudHelperError("this worker's model_catalog lists cloud providers only", "unsupported_operation")
    secret = _secret_for(ctx)
    ctx.check_cancelled()
    if provider.connection_mode == "proxy":
        names = _run_cancellable(ctx, lambda session: _proxy_models(session, provider), _requests_session)
        return {"models": names, "listing": "available", "image_edit_verified": True}
    if provider.cloud_provider == "openai":
        names = _run_cancellable(ctx, lambda client: sorted(m.id for m in client.models.list()),
                                 lambda: _sdk_client(provider, secret))
        # /models lists everything the key can use; image-edit support is not implied.
        return {"models": names, "listing": "available", "image_edit_verified": False}
    # Direct Azure: deployment names are not listed by the endpoint. The models route is
    # still a cheap authenticated request, so it serves as the connection check.
    try:
        _run_cancellable(ctx, lambda client: list(client.models.list()), lambda: _sdk_client(provider, secret))
        connection = "ok"
    except CloudHelperError as exc:
        if exc.error_code != "not_found":
            raise
        connection = "reachable"
    return {"models": [], "listing": "unavailable", "connection": connection, "image_edit_verified": False,
            "reason": "Azure OpenAI does not list deployment names here; enter the deployment name."}


# ---------------------------------------------------------------- requests

def _secret_for(ctx) -> Optional[str]:
    provider = ctx.job.provider
    if provider.connection_mode == "proxy":
        return None  # the proxy authenticates upstream; the plugin sends no credential
    secret = ctx.secrets.get(provider.credential_ref) if provider.credential_ref else None
    if not secret:
        raise CloudHelperError("no credential was sent for this provider", "missing_credential")
    return secret


def _sdk_client(provider, secret: str):
    import openai

    common = {"timeout": provider.timeout_s, "max_retries": 0}  # the plugin never retried an edit
    if provider.cloud_provider == "openai":
        return openai.OpenAI(api_key=secret, base_url=provider.endpoint,
                             organization=provider.organization or None,
                             project=provider.project or None, **common)
    return openai.AzureOpenAI(azure_endpoint=provider.endpoint, api_version=provider.api_version,
                              azure_ad_token=secret, **common)


def _sdk_image_edit(client, provider, prompt: str, image_bytes: bytes, size: str) -> dict:
    response = client.images.edit(model=provider.model, image=("input.png", image_bytes, "image/png"),
                                  prompt=prompt, n=1, size=size)
    return response.model_dump()


def _requests_session():
    import requests

    return requests.Session()


def _proxy_image_edit(session, provider, prompt: str, image_bytes: bytes, size: str) -> dict:
    from nxmndr.server import proxy_routes

    url = proxy_routes.proxy_url(provider.endpoint, proxy_routes.ROUTE_IMAGE_EDITS, deployment=provider.model)
    response = session.post(url, files={"image": ("input.png", image_bytes, "image/png")},
                            data={"prompt": prompt, "n": "1", "size": size}, timeout=provider.timeout_s)
    return _proxy_json(response)


def _proxy_models(session, provider) -> list:
    from nxmndr.server import proxy_routes

    response = session.get(proxy_routes.proxy_url(provider.endpoint, proxy_routes.ROUTE_MODELS),
                           params={proxy_routes.MODELS_TYPE_PARAM: proxy_routes.ENDPOINT_TYPE_VISION},
                           timeout=provider.timeout_s)
    body = _proxy_json(response)
    names = []
    for entry in body.get("data") or []:
        name = entry.get("deployment_name") if isinstance(entry, dict) else None
        if name and name not in names:
            names.append(name)
    return names


def _proxy_json(response) -> dict:
    if response.status_code >= 400:
        raise _status_error(response.status_code, _error_detail(response))
    try:
        body = response.json()
    except ValueError as exc:
        raise CloudHelperError("the proxy returned a response that is not JSON", "bad_response") from exc
    if not isinstance(body, dict):
        raise CloudHelperError("the proxy returned an unexpected JSON value", "bad_response")
    return body


def _error_detail(response) -> str:
    try:
        body = response.json()
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            return str(error.get("message") or error.get("code") or "")[:500]
    except ValueError:
        pass
    return (response.text or "")[:500]


def _status_error(status: int, detail: str) -> CloudHelperError:
    if status in (401, 403):
        # Upstream authentication messages can quote part of the key; do not forward them.
        return CloudHelperError(f"authentication failed (HTTP {status})", "auth_failed", status)
    if status == 404:
        return CloudHelperError(f"API endpoint not found (HTTP 404): {detail}", "not_found", status)
    return CloudHelperError(f"API error (HTTP {status}): {detail}", "http_error", status)


def _translate(exc: BaseException) -> BaseException:
    """Map openai/requests exceptions to CloudHelperError; others pass through."""

    try:
        import openai
    except ImportError:  # pragma: no cover - the proxy path works without openai
        openai = None
    if openai is not None:
        if isinstance(exc, openai.APIStatusError):
            detail = ""
            body = getattr(exc, "body", None)
            if isinstance(body, dict):
                error = body.get("error") if isinstance(body.get("error"), dict) else body
                detail = str(error.get("message") or error.get("code") or "")[:500]
            return _status_error(exc.status_code, detail or type(exc).__name__)
        if isinstance(exc, openai.APITimeoutError):
            return CloudHelperError("the request timed out", "timeout")
        if isinstance(exc, openai.APIConnectionError):
            return CloudHelperError(f"cannot reach the endpoint: {type(exc).__name__}", "network_error")
    try:
        import requests
    except ImportError:  # pragma: no cover
        requests = None
    if requests is not None:
        if isinstance(exc, requests.Timeout):
            return CloudHelperError("the request timed out", "timeout")
        if isinstance(exc, requests.RequestException):
            return CloudHelperError(f"cannot reach the endpoint: {type(exc).__name__}", "network_error")
    return exc


def _run_cancellable(ctx, call: Callable, make_client: Callable):
    """Run ``call(client)`` on its own thread; answer a host cancel within CANCEL_POLL_S."""

    client = make_client()
    box = {}

    def target():
        try:
            box["value"] = call(client)
        except BaseException as exc:  # handed back to the helper thread
            box["error"] = exc

    thread = threading.Thread(target=target, name=f"cloud-{ctx.request_id[:8]}", daemon=True)
    thread.start()
    try:
        while thread.is_alive():
            thread.join(CANCEL_POLL_S)
            if thread.is_alive() and ctx.cancel_event.is_set():
                raise HelperCancelled("cancelled by the host while the request was running")
    finally:
        _close_quietly(client)  # after a cancel this drops the connection; the thread then ends
    if "error" in box:
        translated = _translate(box["error"])
        if isinstance(translated, CloudHelperError):
            # An upstream error text can quote the credential; the host gets it masked.
            masked = _mask(str(translated), ctx.secrets)
            raise CloudHelperError(masked, translated.error_code, translated.status) from None
        raise translated
    return box["value"]


def _mask(text: str, secrets) -> str:
    for value in (secrets or {}).values():
        if value and len(value) >= 4:
            text = text.replace(value, "***")
    return text


def _close_quietly(client) -> None:
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # closing an in-use pool from another thread may complain
            pass


# ---------------------------------------------------------------- images

def _image_bytes_from_payload(ctx, payload: dict, timeout_s: float) -> bytes:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not data:
        raise CloudHelperError("the response contains no image data", "bad_response")
    first = data[0] or {}
    if first.get("b64_json"):
        try:
            return base64.b64decode(first["b64_json"], validate=True)
        except ValueError as exc:
            raise CloudHelperError("the returned image is not valid base64", "bad_response") from exc
    if first.get("url"):
        url = first["url"]
        log.info("downloading the result image from %s", url)

        def download(session):
            response = session.get(url, timeout=timeout_s)
            if response.status_code != 200:
                raise CloudHelperError(f"image download failed (HTTP {response.status_code})", "http_error",
                                       response.status_code)
            return response.content

        return _run_cancellable(ctx, download, _requests_session)
    raise CloudHelperError("the response has neither b64_json nor url image data", "bad_response")


def _write_png(data: bytes, path: str):
    """Write the returned image as PNG (as received when it already is one); return its size."""

    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise CloudHelperError("the returned image cannot be decoded", "bad_response") from exc
    tmp = path + ".part"
    if data.startswith(PNG_SIGNATURE):
        with open(tmp, "wb") as fh:
            fh.write(data)
    else:
        image.save(tmp, "PNG")
    os.replace(tmp, path)
    return image.size


def ecc_align(reference_rgb, target):
    """ECC affine registration of ``target`` onto ``reference_rgb`` (uint8 arrays).

    The algorithm and settings of the plugin's former ``align_images_ecc``: grayscale
    both, resize the target's grayscale to the reference's shape if they differ,
    MOTION_AFFINE from the identity, (EPS | COUNT, 100, 1e-6), then warp the full-size
    target with INTER_LINEAR + WARP_INVERSE_MAP. Returns ``(aligned, warp, cc)``, or
    ``(target, None, 0.0)`` when ECC does not converge, as before.
    """

    import cv2
    import numpy as np

    ref_cv = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY)
    target_cv = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    if ref_cv.shape != target_cv.shape:
        target_cv = cv2.resize(target_cv, (ref_cv.shape[1], ref_cv.shape[0]))
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_ITERATIONS, ECC_EPSILON)
    try:
        cc, warp_matrix = cv2.findTransformECC(ref_cv, target_cv, warp_matrix, cv2.MOTION_AFFINE, criteria)
    except cv2.error as exc:
        log.warning("ECC alignment failed: %s", exc)
        return target, None, 0.0
    aligned = cv2.warpAffine(target, warp_matrix, (target.shape[1], target.shape[0]),
                             flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return aligned, warp_matrix, float(cc)


def align_to_reference(reference_path: str, target_path: str, out_path: str) -> dict:
    """Register the returned image to the capture; write it to ``out_path`` on success."""

    try:
        import cv2  # noqa: F401  (availability check; ecc_align imports it again)
    except ImportError:
        return {"requested": True, "status": "unavailable",
                "reason": "OpenCV (cv2) is not installed in the worker environment"}
    import numpy as np
    from PIL import Image

    reference = np.array(Image.open(reference_path).convert("RGB"))
    target_image = Image.open(target_path)
    # Align RGBA and grayscale results as RGB. (The QGIS-side version failed for both:
    # its grayscale conversion needs three channels and it rebuilt RGBA as mode "L".)
    if target_image.mode != "RGB":
        target_image = target_image.convert("RGB")
    aligned, warp, cc = ecc_align(reference, np.array(target_image))
    if warp is None:
        return {"requested": True, "status": "failed", "reason": "ECC alignment did not converge"}
    Image.fromarray(aligned).save(out_path, "PNG")
    return {"requested": True, "status": "aligned", "path": out_path, "matrix": warp.tolist(),
            "correlation": cc}


def _option_bool(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


__all__ = ["CloudHelperError", "align_to_reference", "ecc_align", "image_edit", "model_catalog", "register"]
