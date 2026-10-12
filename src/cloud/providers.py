# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Cloud provider configuration for Quick Labels (standard library and contracts only).

Provider identity (``openai`` or ``azure_openai``) and connection mode (``direct`` or
``proxy``) are independent settings. :class:`CloudSettings` holds one snapshot of the
persisted values; :meth:`CloudSettings.provider_config` turns it into the frozen
``ProviderConfig`` v1 that crosses to the worker. No secret value is held here: the
OpenAI API key and the Azure sign-in are named by ``credential_ref`` only.

Request shapes that follow from a ProviderConfig (implemented by the worker handler
``worker/nxmndr_worker/handlers/cloud_image_edit.py``):

- direct + openai: OpenAI API paths under ``endpoint`` (a base URL that includes
  ``/v1``), ``model`` in the request body, API key as bearer token.
- direct + azure_openai: ``/openai/deployments/<model>/...`` under ``endpoint`` with
  ``api-version``, Azure sign-in token as bearer token.
- proxy (either identity): the nxmndr proxy contract; the proxy authenticates upstream,
  so the plugin sends no credential.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ..contracts import ProviderConfig

CLOUD_OPENAI = "openai"
CLOUD_AZURE = "azure_openai"
CLOUD_PROVIDER_LABELS = {CLOUD_AZURE: "Azure OpenAI", CLOUD_OPENAI: "OpenAI"}
MODE_DIRECT = "direct"
MODE_PROXY = "proxy"

DEFAULT_CLOUD_PROVIDER = CLOUD_AZURE  # the only identity before OpenAI was added
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-image-1"
# Researcher dial: 90 s is the timeout the baseline images/edits call used
# (quick_labels_cloud.call_image_edits_endpoint at 8ef099e). ProviderConfig.timeout_s has
# no default (CONTRACTS decision 19), so the settings layer supplies this one.
DEFAULT_TIMEOUT_S = 90.0

QUICK_LABELS_PROVIDER_ID = "quick-labels"


class CloudConfigError(ValueError):
    """The saved cloud settings cannot form a usable ProviderConfig."""


@dataclass(frozen=True)
class CloudSettings:
    """One snapshot of the Quick Labels cloud settings (no secret values)."""

    cloud_provider: str = DEFAULT_CLOUD_PROVIDER
    connection_mode: str = MODE_PROXY
    proxy_url: str = ""
    azure_endpoint: str = ""
    azure_api_version: str = ""
    azure_deployment: str = ""
    azure_auth_ref: str = ""
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL
    openai_model: str = DEFAULT_OPENAI_MODEL
    openai_organization: str = ""
    openai_project: str = ""
    openai_key_ref: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S

    @property
    def is_direct(self) -> bool:
        return self.connection_mode == MODE_DIRECT

    def default_model(self) -> str:
        """The configured model (OpenAI) or deployment (Azure) for this identity."""

        return self.openai_model if self.cloud_provider == CLOUD_OPENAI else self.azure_deployment

    def credential_ref(self) -> str:
        """The credential this configuration sends, or "" (proxy mode sends none)."""

        if not self.is_direct:
            return ""
        return self.openai_key_ref if self.cloud_provider == CLOUD_OPENAI else self.azure_auth_ref

    def endpoint(self) -> str:
        if not self.is_direct:
            return self.proxy_url
        return self.openai_base_url if self.cloud_provider == CLOUD_OPENAI else self.azure_endpoint

    def missing(self) -> List[str]:
        """Human-readable names of settings a request still needs (empty when complete)."""

        out: List[str] = []
        if not self.is_direct:
            if not self.proxy_url:
                out.append("proxy URL")
            return out
        if self.cloud_provider == CLOUD_OPENAI:
            if not self.openai_base_url:
                out.append("OpenAI base URL")
            if not self.openai_key_ref:
                out.append("OpenAI API key")
        else:
            if not self.azure_endpoint:
                out.append("endpoint URL")
            if not self.azure_api_version:
                out.append("API version")
            if not self.azure_auth_ref:
                out.append("Azure AI Foundry login (Settings > Authentication)")
        return out

    def provider_config(self, *, model: str = "", provider_id: str = QUICK_LABELS_PROVIDER_ID) -> ProviderConfig:
        """The ProviderConfig v1 for this snapshot; ``model`` overrides the default model.

        Raises :class:`CloudConfigError` with a message a user can act on.
        """

        chosen = (model or self.default_model()).strip()
        if not chosen:
            raise CloudConfigError("No model or deployment is selected.")
        endpoint = self.endpoint()
        if not endpoint:
            raise CloudConfigError("The " + ("proxy URL" if not self.is_direct else "endpoint URL") + " is not set.")
        if "@" in endpoint:
            raise CloudConfigError("The endpoint URL must not contain credentials ('@').")
        openai = self.cloud_provider == CLOUD_OPENAI
        direct = self.is_direct
        try:
            return ProviderConfig(
                provider_id=provider_id,
                compute_kind="cloud",
                timeout_s=self.timeout_s,
                endpoint=endpoint,
                cloud_provider=self.cloud_provider,
                connection_mode=self.connection_mode,
                model=chosen,
                api_version="" if openai else self.azure_api_version,
                # Organization and project are OpenAI request headers; through the
                # proxy the proxy's own upstream configuration applies.
                organization=self.openai_organization if (openai and direct) else "",
                project=self.openai_project if (openai and direct) else "",
                credential_ref=self.credential_ref(),
            )
        except ValueError as exc:  # contracts.ContractError
            raise CloudConfigError(str(exc)) from exc


__all__ = [
    "CLOUD_AZURE",
    "CLOUD_OPENAI",
    "CLOUD_PROVIDER_LABELS",
    "CloudConfigError",
    "CloudSettings",
    "DEFAULT_CLOUD_PROVIDER",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_TIMEOUT_S",
    "MODE_DIRECT",
    "MODE_PROXY",
    "QUICK_LABELS_PROVIDER_ID",
]
