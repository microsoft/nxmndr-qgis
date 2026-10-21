# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Validation helpers shared by the contract DTOs.

Standard library only. Every top-level contract serializes to a JSON object
that starts with ``{"contract": <name>, "version": <int>}``. Readers reject a
different name, a different version and any unknown field.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

CONTRACTS_VERSION = 1

# Substrings that mark a mapping key as a credential. Used as a second line of
# defence on free-form string maps; the first line is that no contract has a
# field for a secret value (see WorkerCommand.secrets for the one exception).
SECRET_KEY_MARKERS = (
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "credential",
    "authorization",
    "bearer",
    "private_key",
)


class ContractError(ValueError):
    """A payload does not satisfy a versioned contract."""


def header(name: str, version: int) -> Dict[str, Any]:
    return {"contract": name, "version": version}


def check_header(data: Any, name: str, version: int) -> None:
    if not isinstance(data, Mapping):
        raise ContractError(f"{name}: expected a JSON object, got {type(data).__name__}")
    if data.get("contract") != name:
        raise ContractError(f"{name}: wrong contract name {data.get('contract')!r}")
    if data.get("version") != version:
        raise ContractError(
            f"{name}: unsupported version {data.get('version')!r} (this reader supports {version})"
        )


def check_fields(
    data: Mapping[str, Any],
    where: str,
    *,
    required: Iterable[str] = (),
    optional: Iterable[str] = (),
    headered: bool = True,
) -> None:
    allowed = set(required) | set(optional)
    if headered:
        allowed |= {"contract", "version"}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ContractError(f"{where}: unknown field(s) {unknown}")
    missing = sorted(k for k in required if k not in data)
    if missing:
        raise ContractError(f"{where}: missing field(s) {missing}")


def as_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{where}: expected a JSON object, got {type(value).__name__}")
    return value


def req_str(
    value: Any,
    where: str,
    *,
    non_empty: bool = False,
    choices: Optional[Sequence[str]] = None,
) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{where}: expected a string, got {type(value).__name__}")
    if non_empty and not value:
        raise ContractError(f"{where}: must not be empty")
    if choices is not None and value not in choices:
        raise ContractError(f"{where}: {value!r} is not one of {list(choices)}")
    return value


def req_int(value: Any, where: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{where}: expected an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ContractError(f"{where}: must be >= {minimum}, got {value}")
    return value


def req_float(
    value: Any,
    where: str,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    exclusive_minimum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{where}: expected a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ContractError(f"{where}: must be finite, got {out!r}")
    if minimum is not None:
        if exclusive_minimum and out <= minimum:
            raise ContractError(f"{where}: must be > {minimum}, got {out}")
        if not exclusive_minimum and out < minimum:
            raise ContractError(f"{where}: must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise ContractError(f"{where}: must be <= {maximum}, got {out}")
    return out


def req_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{where}: expected a boolean, got {type(value).__name__}")
    return value


def str_map(value: Any, where: str, *, forbid_secret_keys: bool = True) -> Dict[str, str]:
    mapping = as_mapping(value, where)
    out: Dict[str, str] = {}
    for key, item in mapping.items():
        if not isinstance(key, str) or not key:
            raise ContractError(f"{where}: keys must be non-empty strings, got {key!r}")
        if not isinstance(item, str):
            raise ContractError(f"{where}[{key!r}]: values must be strings, got {type(item).__name__}")
        out[key] = item
    if forbid_secret_keys:
        reject_secret_keys(out, where)
    return out


def reject_secret_keys(mapping: Mapping[str, Any], where: str) -> None:
    for key in mapping:
        lowered = str(key).lower()
        for marker in SECRET_KEY_MARKERS:
            if marker in lowered:
                raise ContractError(
                    f"{where}: key {key!r} looks like a credential; pass a credential_ref instead"
                )


def json_value(value: Any, where: str) -> Any:
    """Check that ``value`` is plain JSON data and return a deep copy of it."""

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(f"{where}: non-finite float {value!r} is not JSON")
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(item, f"{where}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"{where}: object keys must be strings, got {key!r}")
            out[key] = json_value(item, f"{where}.{key}")
        return out
    raise ContractError(f"{where}: {type(value).__name__} is not JSON data")


def encode_float(value: Optional[float]) -> Any:
    """Encode a float for JSON; non-finite values become "nan", "inf" or "-inf"."""

    if value is None:
        return None
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return float(value)


def decode_float(value: Any, where: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        table = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
        if value not in table:
            raise ContractError(f"{where}: {value!r} is not a number or one of nan/inf/-inf")
        return table[value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{where}: expected a number, got {type(value).__name__}")
    return float(value)


def float_tuple(value: Any, where: str, *, length: int) -> Tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ContractError(f"{where}: expected {length} numbers")
    return tuple(req_float(item, f"{where}[{idx}]") for idx, item in enumerate(value))


__all__ = [
    "CONTRACTS_VERSION",
    "ContractError",
    "SECRET_KEY_MARKERS",
    "as_mapping",
    "check_fields",
    "check_header",
    "decode_float",
    "encode_float",
    "float_tuple",
    "header",
    "json_value",
    "reject_secret_keys",
    "req_bool",
    "req_float",
    "req_int",
    "req_str",
    "str_map",
]
