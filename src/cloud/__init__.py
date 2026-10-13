# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Cloud provider configuration, credentials by reference and worker helper jobs.

Standard library and the plugin's contracts only (``runner`` also uses the runtime
package, which is standard library too), so it is safe on the plugin-load path. The
HTTP requests themselves run in the worker handler
``worker/nxmndr_worker/handlers/cloud_image_edit.py``.
"""

from .credentials import (
    CredentialError,
    CredentialVault,
    MemoryStore,
    MissingCredential,
    QgisAuthStore,
    default_vault,
    memory_vault,
    resolve_provider_secrets,
)
from .jobs import DEFAULT_EDIT_SIZE, cloud_image_edit_job, cloud_model_catalog_job
from .providers import (
    CLOUD_AZURE,
    CLOUD_OPENAI,
    CLOUD_PROVIDER_LABELS,
    DEFAULT_CLOUD_PROVIDER,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_TIMEOUT_S,
    MODE_DIRECT,
    MODE_PROXY,
    QUICK_LABELS_PROVIDER_ID,
    CloudConfigError,
    CloudSettings,
)
from .runner import CloudHelperRunner, HelperRun, NOT_CONFIGURED_MESSAGE, WORKER_UNAVAILABLE

__all__ = [
    "CLOUD_AZURE",
    "CLOUD_OPENAI",
    "CLOUD_PROVIDER_LABELS",
    "CloudConfigError",
    "CloudHelperRunner",
    "CloudSettings",
    "CredentialError",
    "CredentialVault",
    "DEFAULT_CLOUD_PROVIDER",
    "DEFAULT_EDIT_SIZE",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_TIMEOUT_S",
    "HelperRun",
    "MODE_DIRECT",
    "MODE_PROXY",
    "MemoryStore",
    "MissingCredential",
    "NOT_CONFIGURED_MESSAGE",
    "QUICK_LABELS_PROVIDER_ID",
    "QgisAuthStore",
    "WORKER_UNAVAILABLE",
    "cloud_image_edit_job",
    "cloud_model_catalog_job",
    "default_vault",
    "memory_vault",
    "resolve_provider_secrets",
]
