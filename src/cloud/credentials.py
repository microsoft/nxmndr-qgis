# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Credential storage by reference (standard library; qgis.core only inside QgisAuthStore).

Settings, ProviderConfig and every other contract hold a ``credential_ref``
(``<scheme>:<id>``, CONTRACTS section 4), never the secret. A secret is resolved just
before use and handed to the worker only in ``WorkerCommand.secrets`` (CONTRACTS
section 5).

Schemes implemented here:

- ``qgis_auth``: the QGIS authentication database (``QgsAuthManager``), encrypted with
  the user's master password. The production default.
- ``memory``: process memory only. Tests inject it; it is also the session-only
  fallback when the QGIS authentication database cannot store a secret.

``os_keyring`` is a valid scheme in the contract, but QGIS does not ship the
``keyring`` package, so :class:`CredentialVault` reports it as unavailable.
"""

from __future__ import annotations

import uuid
from typing import Callable, Dict, Mapping, Optional

from ..contracts import ProviderConfig
from ..contracts.selection import validate_credential_ref

SCHEME_QGIS_AUTH = "qgis_auth"
SCHEME_MEMORY = "memory"
# Auth method used for a stored secret: "Basic" ships with every QGIS build; the
# secret is its password field, the user name is a fixed label.
QGIS_AUTH_METHOD = "Basic"
QGIS_AUTH_USERNAME = "nxmndr"


class CredentialError(RuntimeError):
    """A secret could not be stored, read or removed."""


class MissingCredential(CredentialError):
    """The configuration names a credential that is not available."""


def split_ref(ref: str):
    validate_credential_ref(ref, "credential_ref")
    scheme, _, ident = ref.partition(":")
    return scheme, ident


class MemoryStore:
    """Secrets in process memory, keyed by reference."""

    scheme = SCHEME_MEMORY

    def __init__(self) -> None:
        self._values: Dict[str, str] = {}

    def __repr__(self) -> str:  # never show values
        return f"MemoryStore({len(self._values)} secret(s))"

    def get(self, ref: str) -> Optional[str]:
        return self._values.get(ref)

    def put(self, secret: str, *, label: str, ref: str = "") -> str:
        if not ref:
            ref = f"{self.scheme}:{label or 'secret'}-{uuid.uuid4().hex[:8]}"
        self._values[ref] = secret
        return ref

    def delete(self, ref: str) -> bool:
        return self._values.pop(ref, None) is not None


class QgisAuthStore:
    """Secrets in the QGIS authentication database, one auth config per secret.

    ``auth_manager`` is injectable for tests; by default it is
    ``QgsApplication.authManager()``, looked up on first use. Storing or reading can make
    QGIS ask for the master password (QGIS's own prompt). Main thread only.
    """

    scheme = SCHEME_QGIS_AUTH

    def __init__(self, auth_manager=None, config_factory: Optional[Callable[..., object]] = None) -> None:
        self._manager = auth_manager
        self._config_factory = config_factory

    def _am(self):
        if self._manager is None:
            from qgis.core import QgsApplication

            self._manager = QgsApplication.authManager()
        if self._manager is None or self._manager.isDisabled():
            raise CredentialError("the QGIS authentication system is disabled")
        return self._manager

    def _new_config(self, *args):
        if self._config_factory is not None:
            return self._config_factory(*args)
        from qgis.core import QgsAuthMethodConfig

        return QgsAuthMethodConfig(*args)

    def get(self, ref: str) -> Optional[str]:
        _, authcfg = split_ref(ref)
        am = self._am()
        if authcfg not in am.configIds():
            return None
        ok, config = am.loadAuthenticationConfig(authcfg, self._new_config(), True)
        if not ok:
            raise CredentialError("the QGIS authentication database did not return the stored secret "
                                  "(is the master password set?)")
        value = config.config("password")
        return value or None

    def put(self, secret: str, *, label: str, ref: str = "") -> str:
        am = self._am()
        if ref:
            _, authcfg = split_ref(ref)
            if authcfg in am.configIds():
                ok, config = am.loadAuthenticationConfig(authcfg, self._new_config(), True)
                if ok:
                    config.setConfig("password", secret)
                    if not am.updateAuthenticationConfig(config):
                        raise CredentialError("the QGIS authentication database refused the update")
                    return ref
        config = self._new_config(QGIS_AUTH_METHOD)
        config.setName(f"nxmndr: {label}")
        config.setConfig("username", QGIS_AUTH_USERNAME)
        config.setConfig("password", secret)
        ok, stored = am.storeAuthenticationConfig(config)
        if not ok or not stored.id():
            raise CredentialError("the QGIS authentication database refused to store the secret "
                                  "(is the master password set?)")
        return f"{self.scheme}:{stored.id()}"

    def delete(self, ref: str) -> bool:
        _, authcfg = split_ref(ref)
        am = self._am()
        if authcfg not in am.configIds():
            return False
        return bool(am.removeAuthenticationConfig(authcfg))


class CredentialVault:
    """Routes references to the store for their scheme; stores new secrets in the default.

    ``put`` falls back to the memory store (session only) when the default store fails,
    and reports that through ``last_put_persistent``.
    """

    def __init__(self, stores: Mapping[str, object], default_scheme: str) -> None:
        if default_scheme not in stores:
            raise ValueError(f"no store for the default scheme {default_scheme!r}")
        self._stores = dict(stores)
        self._default = default_scheme
        self.last_put_persistent = True
        self.last_put_error = ""

    def __repr__(self) -> str:
        return f"CredentialVault(schemes={sorted(self._stores)}, default={self._default!r})"

    def _store_for(self, ref: str):
        scheme, _ = split_ref(ref)
        store = self._stores.get(scheme)
        if store is None:
            raise CredentialError(f"credential scheme {scheme!r} is not available in this QGIS")
        return store

    def get(self, ref: str) -> Optional[str]:
        if not ref:
            return None
        store = self._store_for(ref)
        try:
            return store.get(ref)
        except CredentialError:
            raise
        except Exception as exc:  # a QGIS API failure; its message never holds the secret
            raise CredentialError(f"{type(exc).__name__}: {exc}") from exc

    def put(self, secret: str, *, label: str, ref: str = "") -> str:
        """Store ``secret`` in the default store and return its reference.

        ``ref`` is updated in place when it belongs to the default store; otherwise a new
        entry is created and the caller removes the old reference.
        """

        if not secret:
            raise CredentialError("refusing to store an empty secret")
        in_place = ref if ref and split_ref(ref)[0] == self._default else ""
        try:
            new_ref = self._stores[self._default].put(secret, label=label, ref=in_place)
            self.last_put_persistent, self.last_put_error = self._default != SCHEME_MEMORY, ""
            return new_ref
        except Exception as exc:  # CredentialError or a QGIS API failure
            memory = self._stores.get(SCHEME_MEMORY)
            if memory is None or self._default == SCHEME_MEMORY:
                raise CredentialError(str(exc)) from exc
            self.last_put_persistent = False
            self.last_put_error = str(exc) if isinstance(exc, CredentialError) else f"{type(exc).__name__}: {exc}"
            return memory.put(secret, label=label)

    def delete(self, ref: str) -> bool:
        if not ref:
            return False
        try:
            return bool(self._store_for(ref).delete(ref))
        except Exception:  # an unavailable store or a QGIS API failure: nothing removed
            return False


def default_vault() -> CredentialVault:
    """Production vault: QGIS authentication database, with a session-only memory fallback."""

    return CredentialVault({SCHEME_QGIS_AUTH: QgisAuthStore(), SCHEME_MEMORY: MemoryStore()}, SCHEME_QGIS_AUTH)


def memory_vault() -> CredentialVault:
    """Vault for tests: memory only."""

    return CredentialVault({SCHEME_MEMORY: MemoryStore()}, SCHEME_MEMORY)


def resolve_provider_secrets(
    provider: ProviderConfig,
    *,
    vault: CredentialVault,
    azure_token: Optional[Callable[[], Optional[str]]] = None,
) -> Dict[str, str]:
    """``{credential_ref: secret}`` for exactly this provider, resolved now.

    Proxy mode and non-cloud providers send no credential. Direct OpenAI reads its API
    key from the vault. Direct Azure sends the current Azure sign-in access token from
    ``azure_token`` (the plugin's token provider refreshes it); ``credential_ref`` names
    where the sign-in record is stored. Raises :class:`MissingCredential` with an
    actionable message.
    """

    ref = provider.credential_ref
    if provider.compute_kind != "cloud" or provider.connection_mode != "direct":
        return {}
    if provider.cloud_provider == "openai":
        if not ref:
            raise MissingCredential("No OpenAI API key is configured (Settings > Authentication > "
                                    "Log in to OpenAI).")
        secret = vault.get(ref)
        if not secret:
            raise MissingCredential("The stored OpenAI API key is not available; log in to OpenAI "
                                    "again in Settings > Authentication.")
        return {ref: secret}
    token = azure_token() if callable(azure_token) else None
    token = (token or "").strip()
    if not ref or not token:
        raise MissingCredential("Direct Azure mode needs an Azure AI Foundry login "
                                "(Settings > Authentication).")
    return {ref: token}


__all__ = [
    "CredentialError",
    "CredentialVault",
    "MemoryStore",
    "MissingCredential",
    "QgisAuthStore",
    "SCHEME_MEMORY",
    "SCHEME_QGIS_AUTH",
    "default_vault",
    "memory_vault",
    "resolve_provider_secrets",
    "split_ref",
]
