from __future__ import annotations

import hashlib
import hmac
import os
import time
from pathlib import PurePosixPath
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.core.ingestion_security import sign_ingestion_event
from app.tasks.celery_app import INGESTION_TASK, celery_app

# Keep this equal to the existing durable RabbitMQ queue used by ingestion uploads.
INGESTION_QUEUE = "ingestion.tasks"

router = APIRouter(tags=["internal-ingestion-retry"])
_MAX_BODY_BYTES = 16_384


class RetryDispatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt_id: UUID
    tenant_id: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$",
        min_length=1,
        max_length=64,
    )
    doc_id: str = Field(min_length=1, max_length=64)
    ingestion_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(pattern=r"^[0-9]{1,10}$", min_length=1, max_length=10)
    object_name: str = Field(min_length=1, max_length=512)
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(default="application/octet-stream", max_length=160)
    extension: str | None = Field(default=None, max_length=24)
    document_type: str = Field(default="unknown", max_length=80)
    category: str | None = Field(default=None, max_length=120)
    customer_id: str | None = Field(default=None, max_length=128)
    confidentiality: Literal["internal"] = "internal"
    access_scope: Literal["restricted", "public", "tenant"] = "restricted"
    allowed_user_ids: list[str] = Field(default_factory=list, max_length=100)
    allowed_roles: list[str] = Field(default_factory=list, max_length=100)
    is_current: bool = False

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, value: str) -> str:
        if not 0 < int(value) <= 2_147_483_647:
            raise ValueError("user_id must be a positive Profile user ID")
        return value

    @field_validator("allowed_user_ids")
    @classmethod
    def validate_allowed_users(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for value in values:
            item = value.strip()
            if (
                not item.isascii()
                or not item.isdecimal()
                or not 0 < int(item) <= 2_147_483_647
            ):
                raise ValueError("allowed_user_ids must contain numeric Profile user IDs")
            if item not in normalized:
                normalized.append(item)
        return normalized

    @field_validator("allowed_roles")
    @classmethod
    def validate_allowed_roles(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for value in values:
            item = value.strip()
            if not item or len(item) > 64 or not item.isascii():
                raise ValueError("allowed_roles must contain valid ASCII role IDs")
            if item not in normalized:
                normalized.append(item)
        return normalized


async def _read_and_verify(request: Request) -> bytes:
    content_length = request.headers.get("content-length", "")
    if content_length:
        if not content_length.isascii() or not content_length.isdecimal():
            raise HTTPException(status_code=400, detail="Invalid Content-Length")
        if int(content_length) > _MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Retry command is too large")

    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > _MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Retry command is too large")
    raw = bytes(body)

    secret = os.getenv("ADMIN_EVENT_SECRET", "").strip()
    if len(secret.encode("utf-8")) < 32:
        raise HTTPException(status_code=503, detail="Internal retry authentication is not configured")

    timestamp = request.headers.get("X-Admin-Event-Timestamp", "")
    signature = request.headers.get("X-Admin-Event-Signature", "")
    if (
        not timestamp.isascii()
        or not timestamp.isdecimal()
        or len(timestamp) > 12
        or not signature
    ):
        raise HTTPException(status_code=401, detail="Invalid internal authentication")
    try:
        max_skew = int(os.getenv("ADMIN_EVENT_MAX_SKEW_SECONDS", "300"))
    except ValueError:
        raise HTTPException(status_code=503, detail="Invalid internal event time configuration") from None
    if max_skew < 1:
        raise HTTPException(status_code=503, detail="Invalid internal event time configuration")
    if abs(int(time.time()) - int(timestamp)) > max_skew:
        raise HTTPException(status_code=401, detail="Expired internal command")

    expected = hmac.new(
        secret.encode("utf-8"),
        timestamp.encode("ascii") + b"." + raw,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(signature, expected):
        raise HTTPException(status_code=401, detail="Invalid internal authentication")
    return raw


@router.post("/internal/v1/documents/retry", status_code=202)
async def dispatch_document_retry(request: Request):
    """Accept only an Admin-signed retry command and enqueue the same version."""
    raw = await _read_and_verify(request)
    try:
        command = RetryDispatchRequest.model_validate_json(raw)
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid internal retry command") from None

    shared_tenant_id = os.getenv("QDRANT_SHARED_TENANT_ID", "shared").strip()
    if not shared_tenant_id or command.tenant_id == shared_tenant_id:
        raise HTTPException(status_code=403, detail="The shared partition cannot be retried through tenant ingestion")

    expected_prefix = f"uploads/{command.tenant_id}/{command.doc_id}/"
    object_path = PurePosixPath(command.object_name)
    if (
        not command.object_name.startswith(expected_prefix)
        or command.object_name.startswith("/")
        or "\\" in command.object_name
        or ".." in object_path.parts
        or object_path.name in {"", ".", ".."}
    ):
        raise HTTPException(status_code=422, detail="Invalid tenant document object reference")

    ingestion_secret = os.getenv("QDRANT_INGESTION_EVENT_SECRET", "").strip()
    if len(ingestion_secret.encode("utf-8")) < 32:
        raise HTTPException(status_code=503, detail="Ingestion event signing is not configured")

    # The version ID is unchanged so the immutable MinIO source and the
    # extraction/checkpoint/Qdrant point identities are reused. Only task ID
    # changes for this explicit retry attempt.
    event = command.model_dump(mode="json")
    signed_event = sign_ingestion_event(event, secret=ingestion_secret)
    try:
        task = await run_in_threadpool(
            celery_app.send_task,
            INGESTION_TASK,
            args=[signed_event],
            queue=INGESTION_QUEUE,
            task_id=str(command.attempt_id),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Could not enqueue document retry") from exc

    return {
        "accepted": True,
        "task_id": str(task.id),
        "document_id": command.doc_id,
        "version_id": command.ingestion_id,
    }
