"""Best-effort synchronous publisher used by the Celery worker and API."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def publish_admin_event(event_type: str, tenant_id: str, **values: Any) -> bool:
    base_url = os.getenv("ADMIN_API_INTERNAL_URL", "").strip()
    if not base_url:
        return False
    secret = os.getenv("ADMIN_EVENT_SECRET", "")
    if len(secret.encode("utf-8")) < 32:
        logger.error("Admin event publishing is enabled but ADMIN_EVENT_SECRET is invalid")
        return False

    payload = {
        "event_id": str(uuid.uuid4()),
        "event_type": event_type,
        "tenant_id": tenant_id,
        "occurred_at": datetime.now(UTC).isoformat(),
        **{key: value for key, value in values.items() if value is not None},
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    timestamp = str(int(time.time()))
    signature = hmac.new(secret.encode("utf-8"), timestamp.encode("ascii") + b"." + raw, hashlib.sha256).hexdigest()
    try:
        timeout = httpx.Timeout(float(os.getenv("ADMIN_EVENT_TIMEOUT_SECONDS", "0.8")), connect=0.4)
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                f"{base_url.rstrip('/')}/internal/v1/events",
                content=raw,
                headers={
                    "Content-Type": "application/json",
                    "X-Admin-Event-Timestamp": timestamp,
                    "X-Admin-Event-Signature": signature,
                },
            )
            response.raise_for_status()
        return True
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Could not publish admin event %s (%s)", event_type, type(exc).__name__ , exc_info=True)
        return False
