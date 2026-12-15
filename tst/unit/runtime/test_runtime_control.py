# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Worker control loop in-process: fake channel, stub service, fake helpers (no subprocess)."""

import json
import queue
import sys
import threading
import unittest

from _runtime_support import BOOT, CONTRACTS_DIR, WORKER_SRC

if WORKER_SRC not in sys.path:
    sys.path.insert(0, WORKER_SRC)

from nxmndr_worker import checks  # noqa: E402
from nxmndr_worker.control import ControlLoop  # noqa: E402
from nxmndr_worker.handlers import HandlerRegistry  # noqa: E402
from nxmndr_worker.main import load_contracts, raw_fatal_line  # noqa: E402

contracts = load_contracts(CONTRACTS_DIR)  # the worker's view: top-level "contracts"

INPUT = {"mode": "rendered", "source_uri": "/tmp/in.tif", "provider_key": "gdal", "crs": "EPSG:3857",
         "geotransform": [0.0, 1.0, 0.0, 0.0, 0.0, -1.0], "width": 8, "height": 8, "bands": [1, 2, 3],
         "dtype": "uint8"}


def _boot_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_runtime_worker_boot", BOOT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BOOT_MODULE = _boot_module()


class FakeChannel:
    def __init__(self):
        self.commands = queue.Queue()
        self.out = queue.Queue()
        self.closed = False

    def lines(self):
        while True:
            line = self.commands.get()
            if line is None:
                return
            yield line

    def send_line(self, line):
        if self.closed:
            return False
        self.out.put(contracts.decode_line(line))
        return True

    def close(self):
        self.closed = True

    def send(self, command):
        self.commands.put(contracts.encode_line(command))

    def next_event(self, timeout=5.0):
        return self.out.get(timeout=timeout)


class FailingService(BOOT_MODULE.StubService):
    def start(self):
        raise RuntimeError("could not bind")


def helper(request_id, name, **options):
    job = contracts.JobRequest(job_id="j", operation="processing_helper", output_dir="/tmp/o",
                               input=contracts.InputDescriptor.from_dict(INPUT), options={"helper": name, **options})
    return contracts.WorkerCommand("start_helper", request_id, job=job)


class ControlLoopTest(unittest.TestCase):
    def start_loop(self, service=None):
        self.channel = FakeChannel()
        self.service = service or BOOT_MODULE.StubService()
        registry = HandlerRegistry()
        BOOT_MODULE.register(registry)
        self.loop = ControlLoop(contracts, self.channel, self.service, registry, diagnostics=checks.report())
        self.result = {}
        self.thread = threading.Thread(target=lambda: self.result.setdefault("code", self.loop.run()), daemon=True)
        self.thread.start()
        return self.channel.next_event()

    def finish(self):
        self.channel.commands.put(None)
        self.thread.join(10)
        self.assertFalse(self.thread.is_alive())

    def test_ready_is_first_and_carries_diagnostics(self):
        ready = self.start_loop()
        self.assertEqual(ready.event, "ready")
        caps = ready.ready.capabilities
        self.assertEqual(caps["stub"], "true")
        self.assertEqual(json.loads(caps["worker.sys_path"]), [p for p in sys.path if p])
        self.assertIn("processing_helper:test.block", caps["worker.helper_operations"].split(","))
        self.assertTrue(ready.ready.grpc_endpoint.startswith("127.0.0.1:"))
        self.finish()
        self.assertEqual(self.result["code"], 0)

    def test_service_failure_is_fatal(self):
        event = self.start_loop(FailingService())
        self.assertEqual(event.event, "fatal")
        self.assertIn("could not bind", event.message)
        self.thread.join(5)
        self.assertEqual(self.result["code"], 3)

    def test_echo_helper_progress_then_result(self):
        self.start_loop()
        self.channel.send(helper("r1", "test.echo", x="1"))
        progress, result = self.channel.next_event(), self.channel.next_event()
        self.assertEqual((progress.event, progress.request_id, progress.progress), ("helper_progress", "r1", 0.5))
        self.assertEqual((result.event, result.result), ("helper_result", {"echo": {"helper": "test.echo", "x": "1"}}))
        self.finish()

    def test_unknown_operation(self):
        self.start_loop()
        self.channel.send(helper("r1", "does.not.exist"))
        event = self.channel.next_event()
        self.assertEqual((event.event, event.error_code), ("helper_error", "unsupported_operation"))
        self.finish()

    def test_cancel_blocked_helper_ack_before_terminal(self):
        self.start_loop()
        self.channel.send(helper("r1", "test.block"))
        self.assertEqual(self.channel.next_event().event, "helper_progress")
        self.channel.send(contracts.WorkerCommand("cancel", "c1", target_request_id="r1"))
        ack, terminal = self.channel.next_event(), self.channel.next_event()
        self.assertEqual((ack.event, ack.request_id), ("cancel_ack", "r1"))
        self.assertEqual((terminal.event, terminal.request_id), ("helper_cancelled", "r1"))
        self.channel.send(contracts.WorkerCommand("cancel", "c2", target_request_id="r1"))  # finished: no ack
        self.channel.send(helper("r2", "test.echo"))
        self.assertEqual(self.channel.next_event().request_id, "r2")
        self.finish()

    def test_shutdown_acks_cancels_helpers_and_stops_service(self):
        self.start_loop()
        self.channel.send(helper("r1", "test.block"))
        self.channel.next_event()
        self.channel.send(contracts.WorkerCommand("shutdown", "s1"))
        ack, terminal = self.channel.next_event(), self.channel.next_event()
        self.assertEqual((ack.event, ack.request_id), ("shutdown_ack", "s1"))
        self.assertEqual((terminal.event, terminal.request_id), ("helper_cancelled", "r1"))
        self.thread.join(10)
        self.assertEqual(self.result["code"], 0)
        self.assertTrue(self.channel.closed)
        self.assertTrue(self.service._sock._closed)

    def test_host_eof_shuts_down_without_ack(self):
        self.start_loop()
        self.finish()
        self.assertTrue(self.channel.out.empty())

    def test_secret_values_are_masked(self):
        self.start_loop()
        provider = contracts.ProviderConfig(provider_id="p", compute_kind="cloud", timeout_s=5.0,
                                            endpoint="https://api.openai.com/v1", cloud_provider="openai",
                                            connection_mode="direct", model="m", credential_ref="memory:k")
        job = contracts.JobRequest(job_id="j", operation="cloud_image_edit", output_dir="/tmp/o", provider=provider,
                                   input=contracts.InputDescriptor.from_dict(INPUT))
        with self.assertLogs("nxmndr_worker", level="DEBUG") as logs:
            self.channel.send(contracts.WorkerCommand("start_helper", "r1", job=job,
                                                      secrets={"memory:k": "sk-XYZ-123"}))
            event = self.channel.next_event()
        self.assertNotIn("sk-XYZ-123", "\n".join(logs.output))
        self.assertIn("RuntimeError", "\n".join(logs.output))
        self.assertEqual(event.event, "helper_error")
        self.assertNotIn("sk-XYZ-123", event.message)
        self.assertIn("***", event.message)
        self.finish()

    def test_invalid_lines_are_ignored(self):
        self.start_loop()
        self.channel.commands.put("not json")
        self.channel.commands.put(contracts.encode_line(contracts.WorkerEvent("fatal", message="x")))
        self.channel.send(helper("r1", "test.echo"))
        self.assertEqual(self.channel.next_event().request_id, "r1")
        self.finish()

    def test_non_json_result_becomes_error(self):
        registry = HandlerRegistry()
        registry.register("processing_helper:bad", lambda ctx: {"value": object()})
        self.channel = FakeChannel()
        self.loop = ControlLoop(contracts, self.channel, BOOT_MODULE.StubService(), registry)
        thread = threading.Thread(target=self.loop.run, daemon=True)
        thread.start()
        self.channel.next_event()
        self.channel.send(helper("r1", "bad"))
        event = self.channel.next_event()
        self.assertEqual((event.event, event.error_code), ("helper_error", "invalid_result"))
        self.channel.commands.put(None)
        thread.join(10)

    def test_raw_fatal_line_is_a_valid_event(self):
        event = contracts.decode_line(raw_fatal_line("contracts missing"))
        self.assertEqual((event.event, event.message), ("fatal", "contracts missing"))

    def test_version_spec_checks(self):
        self.assertTrue(checks.satisfies("1.78.0", ">=1.76.0"))
        self.assertFalse(checks.satisfies("1.63.0", ">=1.76.0"))
        self.assertTrue(checks.satisfies("6.33.6", ">=6.31.1,<7"))
        self.assertFalse(checks.satisfies("7.0.0", ">=6.31.1,<7"))
        self.assertFalse(checks.satisfies("5.26.1", ">=6.31.1,<7"))


if __name__ == "__main__":
    unittest.main()
