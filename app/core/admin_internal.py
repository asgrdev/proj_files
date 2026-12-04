from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException

logger = logging.getLogger(__name__)


class AdminEventDeliveryError(RuntimeError):
    """A required Admin lifecycle event could not be durably accepted."""


class AdminEventRejectedError(ValueError):
    """Admin permanently rejected an authenticated lifecycle event (4xx)."""


_ALLOWED_EVENT_FIELDS = frozenset({
    "user_id",
    "doc_id",
    "ingestion_id",
    "attempt_id", 
    "object_name",
    "filename",
    "content_type",
    "extension",
    "document_type",
    "category",
    "customer_id",
    "access_scope",
    "allowed_user_ids",
    "allowed_roles",
    "chunk_count",
    "publication_status",
    "error_code",
})


def _configuration() -> tuple[str, bytes, float]:
    base_url = os.getenv("ADMIN_API_INTERNAL_URL", "").strip().rstrip("/")
    secret = os.getenv("ADMIN_EVENT_SECRET", "").encode("utf-8")
    if not base_url:
        raise RuntimeError("ADMIN_API_INTERNAL_URL is required for Admin registry operations")
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise RuntimeError("ADMIN_API_INTERNAL_URL must be an absolute internal HTTP(S) base URL")
    if len(secret) < 32:
        raise RuntimeError("ADMIN_EVENT_SECRET must contain at least 32 bytes")
    try:
        timeout_seconds = float(os.getenv("ADMIN_EVENT_TIMEOUT_SECONDS", "3.0"))
    except ValueError as exc:
        raise RuntimeError("ADMIN_EVENT_TIMEOUT_SECONDS must be numeric") from exc
    if not 0.1 <= timeout_seconds <= 30:
        raise RuntimeError("ADMIN_EVENT_TIMEOUT_SECONDS must be between 0.1 and 30")
    return base_url, secret, timeout_seconds


def _canonical_json(payload: dict[str, Any]) -> bytes:
    try:
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Internal Admin payload must be JSON serializable") from exc


async def _signed_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    base_url, secret, timeout_seconds = _configuration()
    raw_body = _canonical_json(payload)
    timeout = httpx.Timeout(timeout_seconds, connect=min(1.0, timeout_seconds))
    last_error: Exception | None = None

    # A short bounded retry handles a lost response after the Admin transaction
    # committed. Command endpoints and event_id handling are idempotent.
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=False, trust_env=False
    ) as client:
        for attempt in range(3):
            timestamp = str(int(time.time()))
            signature = hmac.new(
                secret,
                timestamp.encode("ascii") + b"." + raw_body,
                hashlib.sha256,
            ).hexdigest()
            try:
                response = await client.post(
                    f"{base_url}{path}",
                    content=raw_body,
                    headers={
                        "Content-Type": "application/json",
                        "X-Admin-Event-Timestamp": timestamp,
                        "X-Admin-Event-Signature": signature,
                    },
                )
                if 400 <= response.status_code < 500:
                    try:
                        detail = response.json().get("detail", "Admin API rejected the request")
                    except (ValueError, AttributeError):
                        detail = "Admin API rejected the request"
                    raise HTTPException(status_code=response.status_code, detail=detail)
                if response.status_code >= 500:
                    last_error = RuntimeError(f"Admin API returned HTTP {response.status_code}")
                    if attempt < 2:
                        await asyncio.sleep(0.15 * (attempt + 1))
                        continue
                    break
                if not 200 <= response.status_code < 300:
                    raise RuntimeError(
                        f"Admin API returned unexpected HTTP {response.status_code}"
                    )
                try:
                    result = response.json()
                except ValueError as exc:
                    raise RuntimeError("Admin API returned an invalid JSON response") from exc
                if not isinstance(result, dict):
                    raise RuntimeError("Admin API returned an invalid response object")
                return result
            except HTTPException:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < 2:
                    await asyncio.sleep(0.15 * (attempt + 1))

    raise HTTPException(
        status_code=503,
        detail="Admin API is temporarily unavailable",
    ) from last_error


async def authorize_upload_access(
    *, tenant_id: str, user_id: str, customer_id: str | None,
) -> None:
    result = await _signed_post(
        "/internal/v1/document-upload/authorize",
        {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "customer_id": customer_id,
        },
    )
    if result.get("authorized") is not True:
        raise HTTPException(status_code=503, detail="Admin did not confirm upload authorization")


async def get_document_for_version(
    *, tenant_id: str, document_id: str, user_id: str,
) -> dict[str, Any]:
    result = await _signed_post(
        "/internal/v1/document-versions/access",
        {
            "tenant_id": tenant_id,
            "document_id": document_id,
            "user_id": user_id,
        },
    )
    if (
        result.get("tenant_id") != tenant_id
        or result.get("document_id") != document_id
        or result.get("owner_user_id") != user_id
    ):
        raise HTTPException(status_code=502, detail="Admin returned mismatched document authorization data")
    return result


async def reserve_document_version(
    *, tenant_id: str, document_id: str, user_id: str,
    version_id: str, object_name: str, filename: str,
) -> dict[str, Any]:
    result = await _signed_post(
        "/internal/v1/document-versions/reserve",
        {
            "tenant_id": tenant_id,
            "document_id": document_id,
            "user_id": user_id,
            "version_id": version_id,
            "object_name": object_name,
            "filename": filename,
        },
    )
    if result.get("reserved") is not True or result.get("version_id") != version_id:
        raise HTTPException(status_code=502, detail="Admin did not confirm the requested version reservation")
    return result


async def publish_admin_event(
    event_type: str,
    tenant_id: str | None,
    *,
    required: bool = False,
    **values: Any,
) -> bool:
    payload: dict[str, Any] = {
        "event_id": str(uuid.uuid4()),
        "event_type": event_type,
        "tenant_id": tenant_id,
        "occurred_at": datetime.now(UTC).isoformat(),
    }
    payload.update({
        key: value for key, value in values.items()
        if key in _ALLOWED_EVENT_FIELDS and value is not None
    })
    try:
        await _signed_post("/internal/v1/events", payload)
        return True
    except HTTPException as exc:
        if required and 400 <= exc.status_code < 500:
            raise AdminEventRejectedError(
                f"Admin rejected required event {event_type} (HTTP {exc.status_code})"
            ) from exc
        if required:
            raise AdminEventDeliveryError(
                f"Required Admin event {event_type} could not be accepted ({type(exc).__name__})"
            ) from exc
        logger.warning(
            "Admin event delivery failed for %s (%s)", event_type, type(exc).__name__ , exc_info=True
        )
        return False
    except Exception as exc:
        if required:
            raise AdminEventDeliveryError(
                f"Required Admin event {event_type} could not be accepted ({type(exc).__name__  })"
            ) from exc
        logger.warning(
            "Admin event delivery failed for %s (%s)", event_type, type(exc).__name__ , exc_info=True
        )
        return False
