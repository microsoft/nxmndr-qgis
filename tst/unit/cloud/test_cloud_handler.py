# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The worker's cloud handlers against a loopback HTTP stub (plan chunk 5 Done list).

Runs in the worker's environment (the dev venv: openai, requests, Pillow, NumPy,
OpenCV); skipped where those are missing (QGIS's Python). The upstream cloud boundary
is the stub; the request code under test is the production handler.

Checked: direct OpenAI, direct Azure and proxy request shapes (URL, query, auth
headers, multipart body), base64 and URL image answers, error mapping without secret
echo, the cloud model catalog, prompt cancellation, ECC alignment and its parity with
the former QGIS-side function, and that DEBUG logs never contain a secret.
"""

import importlib.util
import io
import logging
import os
import tempfile
import threading
import time
import unittest

import _cloud_support as support
from _cloud_support import AZURE_TOKEN, OPENAI_KEY, CloudStub, mask_png, png_bytes

NEEDED = ("openai", "requests", "PIL", "numpy", "cv2")
HAVE_WORKER_STACK = all(importlib.util.find_spec(m) is not None for m in NEEDED)


def _has_proxy_routes():
    """This interpreter's nxmndr ships ``server/proxy_routes.py`` (checked without importing it).

    The proxy path imports the routes from ``nxmndr.server.proxy_routes`` (wave3-adapters.md
    [3]). A worker environment built from the matched backend always has it; the dev venv's
    editable nxmndr can be the pre-rebuild checkout (HARNESS.md section 4). The matched-worker
    tests (test_cloud_worker_process.py, tst/integration/cloud) cover proxy mode either way.
    """

    spec = importlib.util.find_spec("nxmndr")
    return bool(spec and spec.origin) and os.path.exists(
        os.path.join(os.path.dirname(spec.origin), "server", "proxy_routes.py"))


needs_proxy_routes = unittest.skipUnless(
    HAVE_WORKER_STACK and _has_proxy_routes(),
    "this interpreter's nxmndr predates nxmndr.server.proxy_routes (not the matched backend)")

if HAVE_WORKER_STACK:
    import numpy as np
    from PIL import Image

    from nxmndr_worker.handlers import HandlerRegistry, HelperCancelled, HelperContext
    from nxmndr_worker.handlers import cloud_image_edit as handler

from nxmndr_qgis.contracts import JobRequest, ProviderConfig
from nxmndr_qgis.cloud import cloud_image_edit_job, cloud_model_catalog_job

OPENAI_REF = "memory:openai-key"
AZURE_REF = "memory:azure-signin"


def provider(stub_url, *, identity, mode, model="gpt-image-1", **extra):
    if mode == "proxy":
        endpoint = stub_url
        ref = ""
    elif identity == "openai":
        endpoint, ref = f"{stub_url}/v1", OPENAI_REF
    else:
        endpoint, ref = stub_url, AZURE_REF
    fields = dict(provider_id="quick-labels", compute_kind="cloud", timeout_s=10.0, endpoint=endpoint,
                  cloud_provider=identity, connection_mode=mode, model=model, credential_ref=ref)
    if identity == "azure_openai":
        fields["api_version"] = extra.pop("api_version", "2025-04-01-preview")
    fields.update(extra)
    return ProviderConfig(**fields)


def secrets_for(prov):
    if not prov.credential_ref:
        return {}
    return {prov.credential_ref: OPENAI_KEY if prov.cloud_provider == "openai" else AZURE_TOKEN}


@unittest.skipUnless(HAVE_WORKER_STACK, f"needs the worker stack {NEEDED}")
class CloudHandlerTest(unittest.TestCase):
    def setUp(self):
        self.stub = CloudStub()
        self.addCleanup(self.stub.close)
        self.tmp = tempfile.mkdtemp(prefix="cloud-handler-")
        self.capture = os.path.join(self.tmp, "capture_cropped_1024.png")
        self.capture_bytes = png_bytes(16, 16, lambda x, y: (x * 16, y * 16, 128))
        with open(self.capture, "wb") as fh:
            fh.write(self.capture_bytes)
        self.mask = mask_png()
        self.progress = []

    def ctx(self, job, secrets):
        return HelperContext("req-0123456789", job, secrets, lambda rid, f, m: self.progress.append((f, m)))

    def edit_job(self, prov, *, align=False, prompt="Segment fields."):
        return cloud_image_edit_job(
            prov, input_png=self.capture, crs="EPSG:3857", geotransform=(0.0, 1.0, 0.0, 16.0, 0.0, -1.0),
            width=16, height=16, output_dir=os.path.join(self.tmp, "out"), prompt=prompt,
            output_stem="layer", align=align,
        )

    def run_edit(self, prov, *, align=False):
        job = self.edit_job(prov, align=align)
        return handler.image_edit(self.ctx(job, secrets_for(prov)))

    def assert_image_equal(self, path, png):
        got = np.array(Image.open(path).convert("RGB"))
        want = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
        self.assertEqual(got.shape, want.shape)
        self.assertTrue(np.array_equal(got, want))

    # ------------------------------------------------------------ request shapes

    def test_registers_image_edit_and_cloud_catalog(self):
        registry = HandlerRegistry()
        handler.register(registry)
        self.assertIs(registry.get("cloud_image_edit"), handler.image_edit)
        # Keyed apart from a future ML model catalog (wave2-chunk-5 [3]).
        self.assertIs(registry.get("model_catalog:cloud"), handler.model_catalog)
        self.assertIsNone(registry.get("model_catalog"))

    def test_cloud_catalog_jobs_route_to_the_cloud_key(self):
        from nxmndr_worker.handlers import helper_key

        cloud = provider("http://127.0.0.1:9/v1", identity="openai", mode="direct")
        local = ProviderConfig(provider_id="local", compute_kind="local", timeout_s=5.0)
        self.assertEqual(helper_key(JobRequest(job_id="c", operation="model_catalog", provider=cloud)),
                         "model_catalog:cloud")
        self.assertEqual(helper_key(JobRequest(job_id="l", operation="model_catalog", provider=local)), "model_catalog")
        self.assertEqual(helper_key(JobRequest(job_id="n", operation="model_catalog")), "model_catalog")

    def test_direct_openai_request_shape_and_b64_answer(self):
        self.stub.routes[("POST", "/v1/images/edits")] = self.stub.image_route(self.mask)
        prov = provider(self.stub.url, identity="openai", mode="direct", organization="org-1", project="proj-1")
        result = self.run_edit(prov)

        (req,) = self.stub.requests
        self.assertEqual((req.method, req.path, req.query), ("POST", "/v1/images/edits", {}))
        self.assertEqual(req.headers.get("authorization"), f"Bearer {OPENAI_KEY}")
        self.assertEqual(req.headers.get("openai-organization"), "org-1")
        self.assertEqual(req.headers.get("openai-project"), "proj-1")
        self.assertNotIn("api-key", req.headers)
        self.assertEqual(req.fields["model"], "gpt-image-1")
        self.assertEqual(req.fields["prompt"], "Segment fields.")
        self.assertEqual(req.fields["n"], "1")
        self.assertEqual(req.fields["size"], "1024x1024")
        filename, ctype, content = req.files["image"]
        self.assertEqual((filename, ctype, content), ("input.png", "image/png", self.capture_bytes))

        raw = os.path.join(self.tmp, "out", "layer_api_raw.png")
        self.assertEqual(result["outputs"], [raw])
        self.assertEqual(result["size"], [16, 16])
        with open(raw, "rb") as fh:
            self.assertEqual(fh.read(), self.mask)  # a PNG answer is written as received
        self.assertNotIn("alignment", result)
        self.assertEqual(self.progress[-1][0], 1.0)

    def test_direct_azure_request_shape_and_url_answer(self):
        self.stub.routes[("POST", "/openai/deployments/my-deployment/images/edits")] = self.stub.image_route(
            self.mask, as_url=True)
        prov = provider(self.stub.url, identity="azure_openai", mode="direct", model="my-deployment")
        result = self.run_edit(prov)

        edit, download = self.stub.requests
        self.assertEqual((edit.method, edit.path), ("POST", "/openai/deployments/my-deployment/images/edits"))
        self.assertEqual(edit.query, {"api-version": ["2025-04-01-preview"]})
        self.assertEqual(edit.headers.get("authorization"), f"Bearer {AZURE_TOKEN}")
        self.assertNotIn("api-key", edit.headers)
        self.assertEqual(edit.fields["prompt"], "Segment fields.")
        self.assertEqual(edit.files["image"][2], self.capture_bytes)
        self.assertEqual((download.method, download.path), ("GET", "/files/result.png"))
        self.assertNotIn("authorization", download.headers)
        self.assert_image_equal(result["outputs"][0], self.mask)

    @needs_proxy_routes
    def test_proxy_request_shape_is_the_same_for_both_identities(self):
        route = ("POST", "/openai/deployments/gpt-image-1/images/edits")
        self.stub.routes[route] = self.stub.image_route(self.mask)
        for identity in ("azure_openai", "openai"):
            with self.subTest(identity=identity):
                self.stub.requests.clear()
                result = self.run_edit(provider(self.stub.url, identity=identity, mode="proxy"))
                (req,) = self.stub.requests
                self.assertEqual((req.method, req.path, req.query), ("POST", route[1], {}))
                for header in ("authorization", "api-key", "openai-organization", "openai-project"):
                    self.assertNotIn(header, req.headers)
                self.assertEqual(req.fields, {"prompt": "Segment fields.", "n": "1", "size": "1024x1024"})
                self.assertEqual(req.files["image"][2], self.capture_bytes)
                self.assert_image_equal(result["outputs"][0], self.mask)

    @needs_proxy_routes
    def test_proxy_ignores_any_secret_sent_along(self):
        self.stub.routes[("POST", "/openai/deployments/gpt-image-1/images/edits")] = self.stub.image_route(self.mask)
        prov = provider(self.stub.url, identity="openai", mode="proxy")
        handler.image_edit(self.ctx(self.edit_job(prov), {"memory:stray": OPENAI_KEY}))
        (req,) = self.stub.requests
        self.assertNotIn(OPENAI_KEY, repr(req.headers) + req.body.decode("latin-1"))

    def test_non_png_answer_is_converted_to_png(self):
        buffer = io.BytesIO()
        Image.open(io.BytesIO(self.mask)).save(buffer, "JPEG", quality=100)
        self.stub.routes[("POST", "/v1/images/edits")] = self.stub.image_route(buffer.getvalue())
        result = self.run_edit(provider(self.stub.url, identity="openai", mode="direct"))
        with open(result["outputs"][0], "rb") as fh:
            self.assertTrue(fh.read().startswith(b"\x89PNG"))

    # ------------------------------------------------------------ failures

    def assert_fails(self, prov, code, *, secrets=None, job=None):
        job = job or self.edit_job(prov)
        with self.assertRaises(handler.CloudHelperError) as caught:
            handler.image_edit(self.ctx(job, secrets_for(prov) if secrets is None else secrets))
        self.assertEqual(caught.exception.error_code, code, str(caught.exception))
        return caught.exception

    def test_http_errors_map_to_codes_and_never_echo_the_key(self):
        path = "/v1/images/edits"
        echo = {"error": {"message": f"Incorrect API key provided: {OPENAI_KEY}", "code": "invalid_api_key"}}
        prov = provider(self.stub.url, identity="openai", mode="direct")
        for status, code in ((401, "auth_failed"), (403, "auth_failed"), (404, "not_found"), (500, "http_error")):
            with self.subTest(status=status):
                self.stub.routes[("POST", path)] = (status, echo)
                exc = self.assert_fails(prov, code)
                self.assertEqual(exc.status, status)
                self.assertNotIn(OPENAI_KEY, str(exc))
                self.assertNotIn("SENTINEL", str(exc))

    @needs_proxy_routes
    def test_proxy_http_errors_map_to_codes(self):
        prov = provider(self.stub.url, identity="azure_openai", mode="proxy")
        route = ("POST", "/openai/deployments/gpt-image-1/images/edits")
        for status, code in ((404, "not_found"), (503, "http_error"), (401, "auth_failed")):
            with self.subTest(status=status):
                self.stub.routes[route] = (status, {"error": {"message": "no vision endpoints"}})
                self.assert_fails(prov, code)

    def test_missing_credential_unreachable_endpoint_and_bad_answers(self):
        prov = provider(self.stub.url, identity="openai", mode="direct")
        self.assert_fails(prov, "missing_credential", secrets={})
        dead = provider("http://127.0.0.1:9", identity="openai", mode="direct")
        self.assert_fails(dead, "network_error")
        self.stub.routes[("POST", "/v1/images/edits")] = (200, {"data": []})
        self.assert_fails(prov, "bad_response")
        self.stub.routes[("POST", "/v1/images/edits")] = (200, {"data": [{"b64_json": "bm90IGFuIGltYWdl"}]})
        self.assert_fails(prov, "bad_response")
        no_prompt = self.edit_job(prov, prompt="   ")
        self.assert_fails(prov, "invalid_request", job=no_prompt)

    def test_cancel_while_the_request_is_running(self):
        def slow(rec):
            self.stub.release.wait(20)
            status, payload = self.stub.image_route(self.mask)
            return status, payload, "application/json"

        self.stub.routes[("POST", "/v1/images/edits")] = slow
        prov = provider(self.stub.url, identity="openai", mode="direct")
        ctx = self.ctx(self.edit_job(prov), secrets_for(prov))
        timer = threading.Timer(0.3, ctx.cancel_event.set)
        timer.start()
        started = time.monotonic()
        with self.assertRaises(HelperCancelled):
            handler.image_edit(ctx)
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out", "layer_api_raw.png")))

    # ------------------------------------------------------------ catalog / connection check

    def catalog(self, prov):
        job = cloud_model_catalog_job(prov)
        return handler.model_catalog(self.ctx(job, secrets_for(prov)))

    @needs_proxy_routes
    def test_catalog_proxy_lists_vision_deployments(self):
        self.stub.routes[("GET", "/models")] = (200, {"data": [
            {"deployment_name": "gpt-image-1", "type": "vision"}, {"deployment_name": "gpt-image-1-mini"}]})
        result = self.catalog(provider(self.stub.url, identity="azure_openai", mode="proxy"))
        self.assertEqual(result["models"], ["gpt-image-1", "gpt-image-1-mini"])
        self.assertTrue(result["image_edit_verified"])
        (req,) = self.stub.requests
        self.assertEqual((req.path, req.query), ("/models", {"type": ["vision"]}))
        self.assertNotIn("authorization", req.headers)

    def test_catalog_openai_lists_models_without_claiming_edit_support(self):
        self.stub.routes[("GET", "/v1/models")] = (200, {"object": "list", "data": [
            {"id": "gpt-image-1", "object": "model", "created": 0, "owned_by": "openai"},
            {"id": "dall-e-2", "object": "model", "created": 0, "owned_by": "openai"}]})
        result = self.catalog(provider(self.stub.url, identity="openai", mode="direct"))
        self.assertEqual(result["models"], ["dall-e-2", "gpt-image-1"])
        self.assertFalse(result["image_edit_verified"])
        self.assertEqual(self.stub.requests[0].headers.get("authorization"), f"Bearer {OPENAI_KEY}")

    def test_catalog_azure_direct_checks_the_connection_and_reports_no_listing(self):
        self.stub.routes[("GET", "/openai/models")] = (200, {"object": "list", "data": []})
        prov = provider(self.stub.url, identity="azure_openai", mode="direct")
        result = self.catalog(prov)
        self.assertEqual((result["models"], result["listing"], result["connection"]), ([], "unavailable", "ok"))
        (req,) = self.stub.requests
        self.assertEqual(req.query, {"api-version": ["2025-04-01-preview"]})
        self.assertEqual(req.headers.get("authorization"), f"Bearer {AZURE_TOKEN}")
        del self.stub.routes[("GET", "/openai/models")]
        self.assertEqual(self.catalog(prov)["connection"], "reachable")  # 404: host answered
        self.stub.routes[("GET", "/openai/models")] = (401, {"error": {"message": "bad token"}})
        with self.assertRaises(handler.CloudHelperError) as caught:
            self.catalog(prov)
        self.assertEqual(caught.exception.error_code, "auth_failed")

    def test_catalog_refuses_non_cloud_providers(self):
        local = ProviderConfig(provider_id="local", compute_kind="local", timeout_s=5.0)
        job = JobRequest(job_id="j", operation="model_catalog", provider=local)
        with self.assertRaises(handler.CloudHelperError) as caught:
            handler.model_catalog(self.ctx(job, {}))
        self.assertEqual(caught.exception.error_code, "unsupported_operation")

    # ------------------------------------------------------------ secrets never logged

    def test_debug_logs_hold_no_secret(self):
        records = []

        class Keep(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        keep = Keep(level=logging.DEBUG)
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(keep)
        root.setLevel(logging.DEBUG)
        try:
            self.stub.routes[("POST", "/v1/images/edits")] = self.stub.image_route(self.mask)
            self.stub.routes[("POST", "/openai/deployments/gpt-image-1/images/edits")] = self.stub.image_route(self.mask)
            self.run_edit(provider(self.stub.url, identity="openai", mode="direct"))
            self.run_edit(provider(self.stub.url, identity="azure_openai", mode="direct"))
            self.stub.routes[("POST", "/v1/images/edits")] = (401, {"error": {"message": OPENAI_KEY}})
            with self.assertRaises(handler.CloudHelperError):
                self.run_edit(provider(self.stub.url, identity="openai", mode="direct"))
        finally:
            root.removeHandler(keep)
            root.setLevel(old_level)
        self.assertTrue(records, "DEBUG logging produced no records; the check would be vacuous")
        leaked = [r for r in records if "SENTINEL" in r]
        self.assertEqual(leaked, [])

    # ------------------------------------------------------------ alignment

    def textured(self, size=120, seed=3):
        """A smooth random RGB field (cubic upsampling of random values)."""

        import cv2

        rng = np.random.RandomState(seed)
        base = rng.randint(0, 255, (size // 8, size // 8, 3)).astype(np.float32)
        return np.clip(cv2.resize(base, (size, size), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)

    def test_alignment_recovers_a_known_shift(self):
        field = self.textured()
        reference = field[10:106, 10:106]
        shifted = field[7:103, 12:108]  # the same scene moved 3 px down and 2 px left
        ref_path = os.path.join(self.tmp, "ref.png")
        target_path = os.path.join(self.tmp, "target.png")
        Image.fromarray(reference).save(ref_path)
        Image.fromarray(shifted).save(target_path)
        out = os.path.join(self.tmp, "aligned.png")
        result = handler.align_to_reference(ref_path, target_path, out)
        self.assertEqual(result["status"], "aligned", result)
        matrix = np.array(result["matrix"])
        self.assertAlmostEqual(matrix[0, 2], -2.0, delta=0.05)
        self.assertAlmostEqual(matrix[1, 2], 3.0, delta=0.05)
        aligned = np.array(Image.open(out))
        inner = (slice(8, -8), slice(8, -8))
        self.assertLess(np.abs(aligned[inner].astype(int) - reference[inner].astype(int)).mean(), 2.0)
        self.assertGreater(result["correlation"], 0.99)

    def test_alignment_through_the_handler_writes_the_aligned_image(self):
        field = self.textured(seed=7)
        Image.fromarray(field[10:106, 10:106]).save(self.capture)
        buffer = io.BytesIO()
        Image.fromarray(field[9:105, 11:107]).save(buffer, "PNG")  # moved 1 px down and 1 px left
        self.stub.routes[("POST", "/v1/images/edits")] = self.stub.image_route(buffer.getvalue())
        result = self.run_edit(provider(self.stub.url, identity="openai", mode="direct"), align=True)
        alignment = result["alignment"]
        self.assertEqual(alignment["status"], "aligned", alignment)
        self.assertEqual(alignment["path"], os.path.join(self.tmp, "out", "layer_api_aligned.png"))
        self.assertAlmostEqual(alignment["matrix"][0][2], -1.0, delta=0.05)
        self.assertAlmostEqual(alignment["matrix"][1][2], 1.0, delta=0.05)
        self.assertEqual(Image.open(alignment["path"]).size, (96, 96))

    def test_alignment_matches_the_former_qgis_side_function(self):
        field = self.textured(seed=5)
        reference, target = field[10:106, 10:106], field[8:104, 9:105]
        old_aligned, old_warp, old_cc = _baseline_align_images_ecc(Image.fromarray(reference), Image.fromarray(target))
        new_aligned, new_warp, new_cc = handler.ecc_align(reference, target)
        self.assertIsNotNone(old_warp)
        self.assertTrue(np.array_equal(np.array(old_aligned), new_aligned))
        self.assertTrue(np.array_equal(old_warp, new_warp))
        self.assertEqual(old_cc, new_cc)


def _baseline_align_images_ecc(reference_image, target_image):
    """``align_images_ecc`` from src/widgets/quick_labels_raster.py at 28ff72e (baseline
    8ef099e quick_labels_widget.py), logging removed, for the parity check above."""

    import cv2

    try:
        ref_cv = cv2.cvtColor(np.array(reference_image), cv2.COLOR_RGB2GRAY)
        target_cv = cv2.cvtColor(np.array(target_image), cv2.COLOR_RGB2GRAY)
        if ref_cv.shape != target_cv.shape:
            target_cv = cv2.resize(target_cv, (ref_cv.shape[1], ref_cv.shape[0]))
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
        try:
            cc, warp_matrix = cv2.findTransformECC(ref_cv, target_cv, warp_matrix, cv2.MOTION_AFFINE, criteria)
            target_array = np.array(target_image)
            aligned_array = cv2.warpAffine(target_array, warp_matrix, (target_array.shape[1], target_array.shape[0]),
                                           flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            return Image.fromarray(aligned_array), warp_matrix, cc
        except cv2.error:
            return target_image, None, 0.0
    except Exception:
        return target_image, None, 0.0


if __name__ == "__main__":
    unittest.main()
