from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from typing import Any

_SIGNATURE_FIELD = "_event_signature"
_MIN_SECRET_BYTES = 32


def _secret_bytes(secret: str | None) -> bytes:
    if not isinstance(secret, str):
        raise ValueError("Ingestion event signing secret is required")
    value = secret.encode("utf-8")
    if len(value) < _MIN_SECRET_BYTES:
        raise ValueError("Ingestion event signing secret must be at least 32 bytes")
    return value


def _canonical_event_bytes(payload: Mapping[str, Any]) -> bytes:
    unsigned = {key: value for key, value in payload.items() if key != _SIGNATURE_FIELD}
    try:
        serialized = json.dumps(
            unsigned,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Ingestion event must contain JSON-serializable values") from exc
    return serialized.encode("utf-8")


def sign_ingestion_event(payload: Mapping[str, Any], *, secret: str) -> dict[str, Any]:
    """Return an event signed by the trusted API producer.

    The API must derive `tenant_id` from its authenticated principal *before*
    signing. Do not expose this secret to clients or untrusted producers.
    """
    key = _secret_bytes(secret)
    signed = dict(payload)
    signed.pop(_SIGNATURE_FIELD, None)
    digest = hmac.new(key, _canonical_event_bytes(signed), hashlib.sha256)
    signed[_SIGNATURE_FIELD] = digest.hexdigest()
    return signed


def verify_ingestion_event(
    payload: Mapping[str, Any],
    *,
    secret: str | None,
) -> dict[str, Any]:
    """Verify the trusted producer signature before accepting tenant metadata."""
    signature = payload.get(_SIGNATURE_FIELD)
    if not isinstance(signature, str) or not signature:
        raise ValueError("Unsigned ingestion event rejected")
    key = _secret_bytes(secret)

    expected = hmac.new(
        key, _canonical_event_bytes(payload), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(str(signature), expected):
        raise ValueError("Invalid ingestion event signature")
    return {key: value for key, value in payload.items() if key != _SIGNATURE_FIELD}
