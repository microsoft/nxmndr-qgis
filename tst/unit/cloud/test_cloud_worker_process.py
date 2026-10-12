# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Cloud helpers through the real worker process (plan chunk 5; chunk 2 wave-1 request [3]).

The production worker control loop runs in a subprocess started by the production
supervisor (stdlib transport and event loop), with a stub in place of the nxmndr gRPC
service. The cloud handler is found by the worker's own handler discovery; the secret
travels only in ``WorkerCommand.secrets``; the upstream is a loopback HTTP stub.

Needs a worker Python with openai, requests and Pillow that starts under ``-E -s``
(the dev venv); skipped otherwise.
"""

import os
import subprocess
import tempfile
import unittest

import _cloud_support as support
from _cloud_support import CONTRACTS_DIR, OPENAI_KEY, WORKER_SRC, CloudStub, mask_png, png_bytes

from nxmndr_qgis.cloud import CloudHelperRunner, CloudSettings, cloud_image_edit_job, cloud_model_catalog_job
from nxmndr_qgis.cloud import memory_vault, resolve_provider_secrets
from nxmndr_qgis.runtime import EventLoop, LaunchSpec, SubprocessTransport, SupervisorListener, WorkerSupervisor
from nxmndr_qgis.runtime import build_worker_env

BOOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cloud_worker_boot.py")


def _worker_python():
    # The matched worker environment only (chunk 7 final): the pytest harness sets
    # NXMNDR_TEST_WORKER_PYTHON to it, or removes the variable when there is none.
    for candidate in (os.environ.get("NXMNDR_TEST_WORKER_PYTHON", ""),):
        if not candidate or not os.path.isfile(candidate):
            continue
        try:
            ok = subprocess.run([candidate, "-E", "-s", "-c", "import openai, requests, PIL"],
                                capture_output=True, timeout=60).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if ok:
            return candidate
    return ""


WORKER_PYTHON = _worker_python()


class Lines(SupervisorListener):
    def __init__(self):
        self.lines = []

    def worker_log(self, line):
        self.lines.append(line)


@unittest.skipUnless(WORKER_PYTHON, "needs NXMNDR_TEST_WORKER_PYTHON (the matched worker environment) with openai, requests and Pillow")
class CloudWorkerProcessTest(unittest.TestCase):
    def setUp(self):
        self.stub = CloudStub()
        self.addCleanup(self.stub.close)
        self.tmp = tempfile.mkdtemp(prefix="cloud-worker-")
        self.capture = os.path.join(self.tmp, "capture.png")
        with open(self.capture, "wb") as fh:
            fh.write(png_bytes(16, 16, lambda x, y: (x * 16, y * 16, 64)))
        self.loop = EventLoop()
        self.log = Lines()
        env = build_worker_env(dict(os.environ), private_prefixes=()).env
        spec = LaunchSpec(program=WORKER_PYTHON,
                          args=("-E", "-s", "-B", "-u", BOOT, "--worker-src", WORKER_SRC, "--", "--contracts-dir",
                                CONTRACTS_DIR),
                          env=env, cwd=self.tmp)
        self.sup = WorkerSupervisor(lambda: spec, lambda: SubprocessTransport(self.loop), self.loop,
                                    listener=self.log, host_sys_prefix=None)
        self.addCleanup(self.sup.stop)
        self.runner = CloudHelperRunner(self.sup, self.loop)
        self.vault = memory_vault()
        self.key_ref = self.vault.put(OPENAI_KEY, label="openai")

    def settings(self, **overrides):
        base = dict(cloud_provider="openai", connection_mode="direct", openai_base_url=f"{self.stub.url}/v1",
                    openai_model="gpt-image-1", openai_key_ref=self.key_ref, timeout_s=20.0)
        base.update(overrides)
        return CloudSettings(**base)

    def run_job(self, job, provider):
        secrets = resolve_provider_secrets(provider, vault=self.vault)
        events = []
        terminal = self.runner.run_blocking(job, secrets=secrets, on_event=events.append, timeout_s=90.0)
        return terminal, events

    def test_image_edit_and_catalog_through_the_worker(self):
        self.stub.routes[("POST", "/v1/images/edits")] = self.stub.image_route(mask_png())
        self.stub.routes[("GET", "/v1/models")] = (200, {"object": "list", "data": [
            {"id": "gpt-image-1", "object": "model", "created": 0, "owned_by": "openai"}]})
        provider = self.settings().provider_config()
        out = os.path.join(self.tmp, "out")
        job = cloud_image_edit_job(provider, input_png=self.capture, crs="EPSG:3857",
                                   geotransform=(0, 1, 0, 16, 0, -1), width=16, height=16, output_dir=out,
                                   prompt="Segment fields.", output_stem="layer")
        terminal, events = self.run_job(job, provider)
        self.assertEqual(terminal.event, "helper_result", terminal.message)
        self.assertEqual(terminal.result["outputs"], [os.path.join(out, "layer_api_raw.png")])
        self.assertTrue(any(e.event == "helper_progress" for e in events))
        (edit,) = [r for r in self.stub.requests if r.path == "/v1/images/edits"]
        self.assertEqual(edit.headers.get("authorization"), f"Bearer {OPENAI_KEY}")
        self.assertIn("cloud_image_edit", self.sup.ready_info.capabilities["worker.helper_operations"])

        terminal, _ = self.run_job(cloud_model_catalog_job(provider), provider)
        self.assertEqual(terminal.result["models"], ["gpt-image-1"])

    def test_errors_reach_the_host_masked_and_logs_hold_no_secret(self):
        self.stub.routes[("POST", "/v1/images/edits")] = (
            500, {"error": {"message": f"upstream saw {OPENAI_KEY}"}})
        provider = self.settings().provider_config()
        job = cloud_image_edit_job(provider, input_png=self.capture, crs="EPSG:3857",
                                   geotransform=(0, 1, 0, 16, 0, -1), width=16, height=16,
                                   output_dir=os.path.join(self.tmp, "out"), prompt="p", output_stem="layer")
        terminal, _ = self.run_job(job, provider)
        self.assertEqual((terminal.event, terminal.error_code), ("helper_error", "http_error"))
        self.assertIn("HTTP 500", terminal.message)
        self.assertNotIn(OPENAI_KEY, terminal.message)
        self.assertTrue(self.log.lines, "no worker log lines were captured")
        self.assertEqual([line for line in self.log.lines if "SENTINEL" in line], [])

    def test_proxy_needs_no_secret(self):
        self.stub.routes[("POST", "/openai/deployments/gpt-image-1/images/edits")] = self.stub.image_route(mask_png())
        provider = self.settings(connection_mode="proxy", proxy_url=self.stub.url, cloud_provider="azure_openai",
                                 azure_deployment="gpt-image-1").provider_config()
        job = cloud_image_edit_job(provider, input_png=self.capture, crs="EPSG:3857",
                                   geotransform=(0, 1, 0, 16, 0, -1), width=16, height=16,
                                   output_dir=os.path.join(self.tmp, "out"), prompt="p", output_stem="layer")
        terminal, _ = self.run_job(job, provider)
        self.assertEqual(terminal.event, "helper_result", terminal.message)
        (req,) = self.stub.requests
        self.assertNotIn("authorization", req.headers)


if __name__ == "__main__":
    unittest.main()
