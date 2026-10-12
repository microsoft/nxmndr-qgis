# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Quick Labels end to end inside headless QGIS.app (plan chunk 5 Done list).

A fake image answer from a loopback OpenAI or Azure OpenAI stub must become a QGIS
raster layer placed on the capture extent: the center crop of the canvas extent, in the
canvas CRS, with the answer's pixels (unaligned) or with the answer registered back onto
the capture (aligned, by the worker's ECC step).

Runs chunk 5's orchestration, chunk 3's real capture and GeoTIFF writer, the production
worker supervisor over QProcess, a real worker process and chunk 5's cloud handler. The
QGIS process is chunk 7's runner and driver with ``_cloud_qgis_scenarios.py`` added through
the driver's ``scenario_modules`` hook.

Prerequisites, all local (the test never downloads anything):
- QGIS.app (chunk 7's ``qgis_bin`` fixture; a fresh isolated profile per run);
- the matched worker environment (chunk 7 final): it is the worker Python (openai,
  requests, Pillow and OpenCV from the worker lock).
The QGIS process gets no Pillow and no rasterio: Quick Labels' host code reads and writes
images with QImage and GDAL (0d3fc57), and the tests assert that neither loads. ``cv2``
inside QGIS is an assertion stub: chunk 5 must not call OpenCV on the host.
"""

import ast
import os
import subprocess

import pytest

from _harness_plugin import missing_prerequisite

pytestmark = pytest.mark.qgis

HERE = os.path.dirname(os.path.abspath(__file__))
TST = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(TST)
CLOUD_TESTS = os.path.join(TST, "unit", "cloud")
CANVAS = 1100  # the canvas is larger than the 1024 crop, so the crop extent is a real inset
CV2_STUB = '''"""Assertion stub: Quick Labels must not use OpenCV inside QGIS (chunk 5)."""
USED = []


def __getattr__(name):
    USED.append(name)
    raise AssertionError(f"cv2.{name} used inside QGIS")
'''


def _worker_has_quick_labels_packages(python):
    """Whether the matched worker imports the packages its Quick Labels helper uses."""

    try:
        proc = subprocess.run([python, "-E", "-s", "-B", "-c", "import openai, requests, cv2, PIL"],
                              capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


@pytest.fixture
def host_lib(request, tmp_path, matched_worker):
    """A directory the QGIS process appends to sys.path: only the cv2 assertion stub."""

    if not _worker_has_quick_labels_packages(matched_worker.python):
        missing_prerequisite(request.config, f"{matched_worker.python} lacks openai/requests/Pillow/OpenCV for the worker")
    lib = tmp_path / "host_lib"
    lib.mkdir()
    (lib / "cv2.py").write_text(CV2_STUB)
    return str(lib)


@pytest.fixture
def cloud_qgis_run(qgis_run):
    """chunk 7's ``qgis_run`` with this module's scenario added through the driver's hook."""

    def run(scenarios, **kwargs):
        return qgis_run(scenarios, scenario_modules=[os.path.join(HERE, "_cloud_qgis_scenarios.py")], **kwargs)

    return run


def params(host_lib, worker_python, **overrides):
    base = {
        "name": "quick_labels",
        "host_lib": host_lib,
        "cloud_tests": CLOUD_TESTS,
        "worker_python": worker_python,
        "worker_src": os.path.join(REPO, "worker"),
        "boot": os.path.join(CLOUD_TESTS, "_cloud_worker_boot.py"),
        "contracts_dir": os.path.join(REPO, "src", "contracts"),
        "canvas_size": CANVAS,
        "identity": "openai",
        "align": False,
        "shift": [3, -2],
        "answer_as_url": False,
    }
    base.update(overrides)
    return base


def expected_crop_extent(facts):
    """Center-crop extent from the canvas extent and the captured image size."""

    xmin, ymin, xmax, ymax = facts["canvas_extent"]
    width, height = facts["grab_size"]
    px, py = (xmax - xmin) / width, (ymax - ymin) / height
    ox, oy = (width - 1024) // 2 * px, (height - 1024) // 2 * py
    return [xmin + ox, ymin + oy, xmax - ox, ymax - oy]


def check_common(data, *, aligned):
    assert data["forbidden_after"] == [], data["forbidden_after"]
    assert (data["pil_loaded"], data["rasterio_loaded"]) == (False, False)
    facts = data["facts"]
    assert facts["grab_size"] == [CANVAS, CANVAS] == facts["output_size"], facts
    assert data["dialogs"] == [], data["dialogs"]
    assert data["worker_stopped"] is True
    assert data["cv2_used"] is False
    assert data["worker_log_has_secret"] is False
    assert data["button_text"] == "Generate Quick Labels"
    (layer,) = data["layers"]
    assert layer["crs"] == "EPSG:3857"
    assert layer["extent"] == pytest.approx(expected_crop_extent(facts), abs=1e-6)
    gt = layer["raster"]["geotransform"]
    assert (layer["raster"]["width"], layer["raster"]["height"]) == (1024, 1024)
    xmin, ymin, xmax, ymax = expected_crop_extent(facts)
    assert gt == pytest.approx([xmin, (xmax - xmin) / 1024, 0.0, ymax, 0.0, -(ymax - ymin) / 1024], abs=1e-6)
    assert layer["properties"]["quick_labels_aligned"] == ("true" if aligned else "false")
    return layer


def test_openai_answer_becomes_a_layer_on_the_capture_extent(cloud_qgis_run, host_lib, matched_worker):
    run = cloud_qgis_run([params(host_lib, matched_worker.python)], name="ql-openai")
    data = run.scenario("quick_labels")
    layer = check_common(data, aligned=False)
    assert layer["pixels_equal_expected"] is True
    (edit,) = [r for r in data["requests"] if r["method"] == "POST"]
    assert edit["path"] == "/v1/images/edits"
    assert edit["authorization"] == "Bearer sk-test-openai-SENTINEL-0123456789"
    assert edit["fields"]["model"] == "gpt-image-1"
    assert run.returncode == 0, run.describe()


def test_azure_answer_is_aligned_back_onto_the_capture(cloud_qgis_run, host_lib, matched_worker):
    run = cloud_qgis_run([params(host_lib, matched_worker.python, identity="azure_openai", align=True,
                                 answer_as_url=True)],
                         name="ql-azure-aligned")
    data = run.scenario("quick_labels")
    layer = check_common(data, aligned=True)
    edit = [r for r in data["requests"] if r["method"] == "POST"][0]
    assert edit["path"] == "/openai/deployments/labels-deployment/images/edits"
    assert edit["query"] == {"api-version": ["2025-04-01-preview"]}
    assert edit["authorization"] == "Bearer entra-test-token-SENTINEL-9876543210"
    matrix = ast.literal_eval(layer["properties"]["quick_labels_alignment_matrix"])
    dy, dx = 3, -2
    assert matrix[0][2] == pytest.approx(dx, abs=0.1) and matrix[1][2] == pytest.approx(dy, abs=0.1), matrix
    # Researcher dial: 0.95 class agreement in the interior. The written layer is the
    # palette-mapped aligned image; a translation recovered to within 0.1 px leaves only
    # pixels near palette decision boundaries free to flip. The unaligned answer is the
    # control: the same mapping of the shifted image agrees far less.
    assert layer["aligned_agreement"] >= 0.95, layer
    assert layer["unaligned_agreement"] < layer["aligned_agreement"] - 0.1, layer
    assert run.returncode == 0, run.describe()


# "Classes from": a categorized vector layer's categories (value, label, fill color).
CLASSES = [["field", "Field", [34, 139, 34]], ["road", "Road", [128, 128, 128]]]
# The stub's answer (tst/unit/cloud/_cloud_support.mask_png): four quadrants of these colors.
ANSWER_COLORS = [(0, 100, 200), (34, 139, 34), (255, 0, 0), (255, 215, 0)]


def check_run(data):
    """What every Quick Labels run must hold, whatever layers it made (check_common's first half)."""

    assert data["forbidden_after"] == [], data["forbidden_after"]
    assert (data["pil_loaded"], data["rasterio_loaded"]) == (False, False)
    assert data["dialogs"] == [], data["dialogs"]
    assert data["worker_stopped"] is True and data["cv2_used"] is False
    assert data["worker_log_has_secret"] is False
    assert data["button_text"] == "Generate Quick Labels"
    (edit,) = [r for r in data["requests"] if r["method"] == "POST"]
    return edit


def test_classes_from_a_categorized_layer_and_vectorize(cloud_qgis_run, host_lib, matched_worker):
    """docs/rebuild/UI_SURFACE.md, Quick Labels: Classes from and Vectorize, end to end."""

    run = cloud_qgis_run([params(host_lib, matched_worker.python, classes=CLASSES, vectorize=True)], name="ql-classes")
    data = run.scenario("quick_labels")
    edit = check_run(data)
    prompt = edit["fields"]["prompt"]
    assert "Extend these existing classes" in prompt, prompt
    assert "- Field: RGB(34,139,34)" in prompt and "- Road: RGB(128,128,128)" in prompt, prompt
    (raster,) = [lyr for lyr in data["layers"] if lyr["kind"] == "raster"]
    (vector,) = [lyr for lyr in data["layers"] if lyr["kind"] == "vector"]
    crop = expected_crop_extent(data["facts"])
    assert raster["extent"] == pytest.approx(crop, abs=1e-6) and raster["pixels_equal_answer"] is True
    assert raster["properties"]["quick_labels_prompt"] == prompt
    # one polygon per answer color (the quadrants), georeferenced on the capture
    assert vector["crs"] == "EPSG:3857" and vector["features"] == 4, vector
    assert vector["fields"] == ["fid", "packed_value", "band_1", "band_2", "band_3"]  # a GeoPackage layer
    assert vector["band_values"] == [list(c) for c in ANSWER_COLORS], vector["band_values"]
    assert vector["extent"] == pytest.approx(crop, abs=1e-6)
    assert run.returncode == 0, run.describe()


def test_custom_prompt_is_sent_as_the_prompt(cloud_qgis_run, host_lib, matched_worker):
    """docs/rebuild/UI_SURFACE.md, Quick Labels: the Custom options prompt replaces the generated one."""

    custom = "Label every agricultural field boundary in solid green; everything else black."
    run = cloud_qgis_run([params(host_lib, matched_worker.python, custom_prompt=custom)], name="ql-custom-prompt")
    data = run.scenario("quick_labels")
    edit = check_run(data)
    assert edit["fields"]["prompt"] == custom
    (raster,) = data["layers"]
    assert raster["properties"]["quick_labels_prompt"] == custom and raster["pixels_equal_answer"] is True
    assert raster["extent"] == pytest.approx(expected_crop_extent(data["facts"]), abs=1e-6)
    assert run.returncode == 0, run.describe()


def _backend_route(name):
    """A route constant of the matched backend's proxy (nxmndr/server/proxy_routes.py), read without importing it."""

    backend = os.environ.get("NXMNDR_TEST_BACKEND_SRC", "")
    path = os.path.join(backend, "src", "nxmndr", "server", "proxy_routes.py")
    with open(path) as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


# The rest of the route matrix (plan chunk 7: OpenAI/Azure x base64/image-URL answers, direct and
# proxy routes). test_openai_... and test_azure_... above cover direct OpenAI/base64 and direct
# Azure/URL (aligned).
ROUTES = [
    ("openai", "direct", True),
    ("azure_openai", "direct", False),
    ("openai", "proxy", False),
    ("azure_openai", "proxy", True),
]


@pytest.mark.parametrize("identity,mode,as_url", ROUTES, ids=[f"{i}-{m}-{'url' if u else 'b64'}" for i, m, u in ROUTES])
def test_quick_labels_route_matrix(cloud_qgis_run, host_lib, matched_worker, identity, mode, as_url):
    route = _backend_route("ROUTE_IMAGE_EDITS")  # "/openai/deployments/{deployment}/images/edits"
    run = cloud_qgis_run([params(host_lib, matched_worker.python, identity=identity, mode=mode, answer_as_url=as_url,
                                 proxy_route=route)], name=f"ql-{identity}-{mode}")
    data = run.scenario("quick_labels")
    layer = check_common(data, aligned=False)
    assert layer["pixels_equal_expected"] is True
    (edit,) = [r for r in data["requests"] if r["method"] == "POST"]
    assert edit["files"]["image"][:2] == ["input.png", "image/png"] and edit["files"]["image"][2] > 0
    assert edit["fields"]["prompt"].strip() and edit["fields"]["n"] == "1" and edit["fields"]["size"] == "1024x1024"
    if mode == "proxy":
        # the nxmndr proxy contract: the model or deployment is in the route, no client credential
        model = "gpt-image-1" if identity == "openai" else "labels-deployment"
        assert edit["path"] == route.format(deployment=model)
        assert edit["authorization"] == "" and "model" not in edit["fields"]
        assert edit["query"] == {}
    elif identity == "openai":
        assert edit["path"] == "/v1/images/edits" and edit["fields"]["model"] == "gpt-image-1"
        assert edit["authorization"] == "Bearer sk-test-openai-SENTINEL-0123456789"
    else:
        assert edit["path"] == "/openai/deployments/labels-deployment/images/edits"
        assert edit["query"] == {"api-version": ["2025-04-01-preview"]}
        assert edit["authorization"] == "Bearer entra-test-token-SENTINEL-9876543210"
    gets = [r["path"] for r in data["requests"] if r["method"] == "GET"]
    if as_url:
        assert "/files/result.png" in gets  # the image-URL answer was fetched from the stub
    assert run.returncode == 0, run.describe()
