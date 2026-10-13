# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Cloud configuration, credential references and the helper runner (Qt-free).

Runs under any Python (the dev venv and QGIS's own), standard library only.
"""

import dataclasses
import json
import unittest

import _cloud_support  # noqa: F401  (registers nxmndr_qgis)
from _cloud_support import AZURE_TOKEN, OPENAI_KEY, FakeAuthConfig, FakeAuthManager, FakeSupervisor, ManualScheduler

from nxmndr_qgis.cloud import (
    CloudSettings,
    CLOUD_AZURE,
    CLOUD_OPENAI,
    MODE_DIRECT,
    MODE_PROXY,
    CloudConfigError,
    CloudHelperRunner,
    CredentialVault,
    MemoryStore,
    MissingCredential,
    QgisAuthStore,
    WORKER_UNAVAILABLE,
    cloud_image_edit_job,
    cloud_model_catalog_job,
    memory_vault,
    resolve_provider_secrets,
)
from nxmndr_qgis.cloud.credentials import CredentialError
from nxmndr_qgis.contracts import ProviderConfig, WorkerCommand, WorkerEvent
from nxmndr_qgis.runtime import WorkerError


def settings(**overrides):
    base = dict(
        proxy_url="https://proxy.example.org",
        azure_endpoint="https://res.openai.azure.com",
        azure_api_version="2025-04-01-preview",
        azure_deployment="gpt-image-1",
        azure_auth_ref="memory:azure-signin",
        openai_base_url="https://api.openai.com/v1",
        openai_model="gpt-image-1",
        openai_organization="org-1",
        openai_project="proj-1",
        openai_key_ref="memory:openai-key",
    )
    base.update(overrides)
    return CloudSettings(**base)


class ProviderConfigTest(unittest.TestCase):
    def test_identity_and_transport_are_independent(self):
        cases = {
            (CLOUD_OPENAI, MODE_DIRECT): ("https://api.openai.com/v1", "memory:openai-key", "", "org-1", "proj-1"),
            (CLOUD_AZURE, MODE_DIRECT): ("https://res.openai.azure.com", "memory:azure-signin",
                                         "2025-04-01-preview", "", ""),
            (CLOUD_OPENAI, MODE_PROXY): ("https://proxy.example.org", "", "", "", ""),
            (CLOUD_AZURE, MODE_PROXY): ("https://proxy.example.org", "", "2025-04-01-preview", "", ""),
        }
        for (identity, mode), (endpoint, ref, api_version, org, project) in cases.items():
            with self.subTest(identity=identity, mode=mode):
                cfg = settings(cloud_provider=identity, connection_mode=mode).provider_config()
                self.assertIsInstance(cfg, ProviderConfig)
                self.assertEqual((cfg.cloud_provider, cfg.connection_mode), (identity, mode))
                self.assertEqual((cfg.endpoint, cfg.credential_ref, cfg.api_version, cfg.organization, cfg.project),
                                 (endpoint, ref, api_version, org, project))
                self.assertEqual(cfg.model, "gpt-image-1")
                self.assertEqual(cfg.timeout_s, 90.0)
                self.assertEqual(ProviderConfig.from_dict(cfg.to_dict()), cfg)

    def test_model_override_and_per_identity_defaults(self):
        s = settings(azure_deployment="my-deployment", openai_model="gpt-image-1-mini")
        self.assertEqual(s.provider_config().model, "my-deployment")
        self.assertEqual(settings(cloud_provider=CLOUD_OPENAI, openai_model="gpt-image-1-mini")
                         .provider_config().model, "gpt-image-1-mini")
        self.assertEqual(s.provider_config(model="typed-by-hand").model, "typed-by-hand")

    def test_missing_settings_are_named(self):
        self.assertEqual(settings(proxy_url="").missing(), ["proxy URL"])
        self.assertEqual(settings(connection_mode=MODE_DIRECT, azure_endpoint="", azure_auth_ref="").missing(),
                         ["endpoint URL", "Azure AI Foundry login (Settings > Authentication)"])
        self.assertEqual(settings(cloud_provider=CLOUD_OPENAI, connection_mode=MODE_DIRECT,
                                  openai_key_ref="").missing(), ["OpenAI API key"])
        self.assertEqual(settings(cloud_provider=CLOUD_OPENAI, connection_mode=MODE_DIRECT).missing(), [])

    def test_unusable_settings_raise_actionable_errors(self):
        with self.assertRaises(CloudConfigError):
            settings(proxy_url="").provider_config()
        with self.assertRaises(CloudConfigError):
            settings(azure_deployment="").provider_config()
        with self.assertRaises(CloudConfigError) as caught:
            settings(proxy_url="https://user:pw@proxy.example.org").provider_config()
        self.assertIn("credentials", str(caught.exception))

    def test_jobs_are_valid_helper_requests(self):
        cfg = settings().provider_config()
        job = cloud_image_edit_job(cfg, input_png="/tmp/c.png", crs="EPSG:3857",
                                   geotransform=(0, 1, 0, 0, 0, -1), width=1024, height=1024,
                                   output_dir="/tmp/out", prompt="p", output_stem="layer", align=True)
        self.assertEqual(job.operation, "cloud_image_edit")
        self.assertEqual(job.options, {"prompt": "p", "size": "1024x1024", "align": "true", "output_stem": "layer"})
        self.assertEqual(job.input.mode, "rendered")
        catalog = cloud_model_catalog_job(cfg)
        self.assertEqual((catalog.operation, catalog.input), ("model_catalog", None))


class CredentialTest(unittest.TestCase):
    def test_memory_vault_roundtrip_and_no_secret_in_repr(self):
        vault = memory_vault()
        ref = vault.put(OPENAI_KEY, label="openai")
        self.assertTrue(ref.startswith("memory:"))
        self.assertEqual(vault.get(ref), OPENAI_KEY)
        self.assertNotIn(OPENAI_KEY, repr(vault) + repr(vault._stores))
        self.assertEqual(vault.put("replaced", label="openai", ref=ref), ref)
        self.assertEqual(vault.get(ref), "replaced")
        self.assertTrue(vault.delete(ref))
        self.assertIsNone(vault.get(ref))
        with self.assertRaises(CredentialError):
            vault.put("", label="openai")

    def test_qgis_auth_store_with_a_fake_manager(self):
        am = FakeAuthManager()
        vault = CredentialVault({"qgis_auth": QgisAuthStore(am, FakeAuthConfig), "memory": MemoryStore()}, "qgis_auth")
        ref = vault.put(OPENAI_KEY, label="OpenAI API key")
        self.assertTrue(vault.last_put_persistent)
        self.assertEqual(ref, "qgis_auth:cfg0001")
        self.assertEqual(am.configs["cfg0001"].method, "Basic")
        self.assertEqual(am.configs["cfg0001"].name, "nxmndr: OpenAI API key")
        self.assertEqual(vault.get(ref), OPENAI_KEY)
        self.assertEqual(vault.put("new-key", label="OpenAI API key", ref=ref), ref)  # updated in place
        self.assertEqual(vault.get(ref), "new-key")
        self.assertTrue(vault.delete(ref))
        self.assertIsNone(vault.get(ref))

    def test_unusable_auth_database_falls_back_to_session_memory(self):
        am = FakeAuthManager(disabled=True)
        vault = CredentialVault({"qgis_auth": QgisAuthStore(am, FakeAuthConfig), "memory": MemoryStore()}, "qgis_auth")
        ref = vault.put(OPENAI_KEY, label="openai")
        self.assertTrue(ref.startswith("memory:"))
        self.assertFalse(vault.last_put_persistent)
        self.assertIn("disabled", vault.last_put_error)
        self.assertEqual(vault.get(ref), OPENAI_KEY)
        refused = FakeAuthManager(refuse_store=True)
        vault2 = CredentialVault({"qgis_auth": QgisAuthStore(refused, FakeAuthConfig), "memory": MemoryStore()},
                                 "qgis_auth")
        self.assertTrue(vault2.put(OPENAI_KEY, label="openai").startswith("memory:"))
        with self.assertRaises(CredentialError):
            vault.get("os_keyring:anything")  # the scheme exists in the contract, not in this QGIS

    def test_secrets_resolve_for_exactly_one_provider(self):
        vault = memory_vault()
        key_ref = vault.put(OPENAI_KEY, label="openai")
        both = settings(openai_key_ref=key_ref, azure_auth_ref="memory:azure-signin", connection_mode=MODE_DIRECT)
        token = lambda: AZURE_TOKEN  # noqa: E731

        openai_cfg = dataclasses.replace(both, cloud_provider=CLOUD_OPENAI).provider_config()
        azure_cfg = dataclasses.replace(both, cloud_provider=CLOUD_AZURE).provider_config()
        self.assertEqual(resolve_provider_secrets(openai_cfg, vault=vault, azure_token=token), {key_ref: OPENAI_KEY})
        self.assertEqual(resolve_provider_secrets(azure_cfg, vault=vault, azure_token=token),
                         {"memory:azure-signin": AZURE_TOKEN})
        for cfg in (openai_cfg, azure_cfg):
            proxied = ProviderConfig.from_dict({**cfg.to_dict(), "connection_mode": "proxy", "credential_ref": "",
                                                "organization": "", "project": ""})
            self.assertEqual(resolve_provider_secrets(proxied, vault=vault, azure_token=token), {})

        # The contract refuses to carry the other provider's secret.
        job = cloud_model_catalog_job(openai_cfg)
        WorkerCommand("start_helper", "r1", job=job, secrets={key_ref: OPENAI_KEY})
        with self.assertRaises(ValueError):
            WorkerCommand("start_helper", "r2", job=job, secrets={"memory:azure-signin": AZURE_TOKEN})
        command = WorkerCommand("start_helper", "r3", job=job, secrets={key_ref: OPENAI_KEY})
        self.assertNotIn(OPENAI_KEY, repr(command) + json.dumps(command.redacted_dict()))
        self.assertNotIn(OPENAI_KEY, json.dumps(openai_cfg.to_dict()) + json.dumps(job.to_dict()))

    def test_missing_credentials_are_actionable(self):
        vault = memory_vault()
        openai_cfg = settings(cloud_provider=CLOUD_OPENAI, connection_mode=MODE_DIRECT,
                              openai_key_ref="memory:gone").provider_config()
        with self.assertRaises(MissingCredential):
            resolve_provider_secrets(openai_cfg, vault=vault)
        azure_cfg = settings(connection_mode=MODE_DIRECT).provider_config()
        with self.assertRaises(MissingCredential) as caught:
            resolve_provider_secrets(azure_cfg, vault=vault, azure_token=lambda: None)
        self.assertIn("Settings > Authentication", str(caught.exception))


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.scheduler = ManualScheduler()
        self.job = cloud_model_catalog_job(settings().provider_config())

    def test_no_worker_gives_an_actionable_terminal_event(self):
        runner = CloudHelperRunner(None, self.scheduler)
        events = []
        run = runner.submit(self.job, on_event=events.append)
        self.assertTrue(run.done)
        self.assertEqual(run.terminal.error_code, WORKER_UNAVAILABLE)
        self.assertIn("Settings > Runtime > Worker Python", run.terminal.message)
        self.assertEqual(events, [run.terminal])
        self.assertIn("Worker Python", runner.availability())

    def test_idle_worker_is_started_and_the_job_sent_when_ready(self):
        answer = lambda rid, job, secrets: WorkerEvent("helper_result", request_id=rid, result={"models": ["m"]})  # noqa
        sup = FakeSupervisor(self.scheduler, answer=answer)
        runner = CloudHelperRunner(lambda: sup, self.scheduler)
        events = []
        run = runner.submit(self.job, secrets={"memory:x": "v"}, on_event=events.append)
        self.assertEqual((sup.starts, sup.submitted), (1, []))
        self.assertTrue(self.scheduler.run_until(lambda: run.done, 5.0))
        (rid, job, secrets, _cb), = sup.submitted
        self.assertEqual((rid, job, secrets), (run.request_id, self.job, {"memory:x": "v"}))
        self.assertEqual(run.terminal.result, {"models": ["m"]})
        self.assertGreaterEqual(self.scheduler.now, 0.3)

    def test_worker_that_fails_to_start(self):
        sup = FakeSupervisor(self.scheduler, fail=WorkerError("missing_interpreter", "No worker Python is configured."))
        run = CloudHelperRunner(sup, self.scheduler).submit(self.job)
        self.assertTrue(self.scheduler.run_until(lambda: run.done, 5.0))
        self.assertEqual(run.terminal.error_code, WORKER_UNAVAILABLE)
        self.assertIn("No worker Python is configured.", run.terminal.message)

    def test_cancel_before_and_after_sending(self):
        sup = FakeSupervisor(self.scheduler)
        runner = CloudHelperRunner(sup, self.scheduler)
        early = runner.submit(self.job)
        runner.cancel(early)
        self.assertEqual(early.terminal.event, "helper_cancelled")
        self.scheduler.run_until(lambda: False, 1.0)
        self.assertEqual(sup.submitted, [])  # never sent

        result = runner.run_blocking(self.job, should_cancel=lambda: bool(sup.submitted))
        self.assertEqual(result.event, "helper_cancelled")
        self.assertEqual(sup.cancelled, [sup.submitted[0][0]])

    def test_blocking_run_times_out(self):
        sup = FakeSupervisor(self.scheduler)
        result = CloudHelperRunner(sup, self.scheduler).run_blocking(self.job, timeout_s=2.0)
        self.assertEqual((result.event, result.error_code), ("helper_error", "timeout"))
        self.assertEqual(len(sup.cancelled), 1)


if __name__ == "__main__":
    unittest.main()
