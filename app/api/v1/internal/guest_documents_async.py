from __future__ import annotations

import hmac
import logging
import os
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.guest_container import get_guest_document_service
from app.infrastructure.storage.minio import MinioStorage
from app.services.guest_doc_service import SUPPORTED_EXTENSIONS
from app.tasks.celery_app import GUEST_DOCUMENT_TASK, INGESTION_QUEUE, celery_app
from rag_common.guest_attachments import (
    GuestAttachmentLimitError,
    GuestAttachmentSizeLimitError,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["internal-guest-documents"])


def _verify_internal_token(token: str) -> None:
    expected = os.getenv("GUEST_DOC_INTERNAL_TOKEN", "").strip()

    if len(expected.encode("utf-8")) < 32:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "internal_auth_misconfigured",
                "message": "Internal document processing is unavailable.",
            },
        )

    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(
            status_code=401,
            detail={
                "code": "internal_auth_failed",
                "message": "Internal authentication failed.",
            },
        )


@router.post("/internal/guest-documents", status_code=202)
async def upload_guest_document(
    file: UploadFile = File(...),
    session_hash: str = Form(...),
    x_internal_token: str = Header(default="", alias="X-Internal-Token"),
) -> JSONResponse:
    """Validate, reserve, persist and enqueue a guest file; never parse it here."""
    storage: MinioStorage | None = None
    service = None
    attachment: dict[str, Any] | None = None
    object_name: str | None = None

    try:
        _verify_internal_token(x_internal_token)

        # This is a server-generated HMAC digest, never a raw session/cookie ID.
        if not re.fullmatch(r"[0-9a-f]{32}", session_hash):
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "invalid_guest_session",
                    "message": "The guest session is invalid.",
                },
            )

        try:
            service = get_guest_document_service()
        except Exception as exc:
            logger.warning(
                "Guest document service initialization failed (%s)",
                type(exc).__name__,
                exc_info=True,
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "guest_document_service_unavailable",
                    "message": "Guest document processing is unavailable.",
                },
            ) from None

        # Normalize Windows and POSIX path separators before storing the name.
        raw_filename = (file.filename or "document").replace("\\", "/")
        filename = Path(raw_filename).name[:180] or "document"

        if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail={
                    "code": "unsupported_file_type",
                    "message": "This document type is not supported.",
                },
            )

        content = await file.read(service.settings.max_upload_bytes + 1)
        if not content:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "empty_file",
                    "message": "The uploaded file is empty.",
                },
            )

        if len(content) > service.settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "file_too_large",
                    "message": "The file exceeds the guest upload size limit.",
                },
            )

        # Create the MinIO client before reserving Redis state, so a missing
        # storage configuration cannot leave an orphan queued attachment.
        storage = MinioStorage.from_env()

        # Reserve a stable attachment ID before writing to MinIO or publishing.
        attachment = await service.attachments.reserve(
            session_hash=session_hash,
            filename=filename,
        )
        attachment_id = attachment["attachment_id"]
        object_name = f"guest-uploads/{attachment_id}"

        # MinIO's SDK is synchronous; keep its network I/O off the ASGI loop.
        await run_in_threadpool(
            storage.put_bytes,
            object_name,
            content,
            file.content_type or "application/octet-stream",
        )

        # Only identifiers/metadata go through RabbitMQ. File bytes stay in MinIO.
        await run_in_threadpool(
            celery_app.send_task,
            GUEST_DOCUMENT_TASK,
            args=[attachment_id, object_name, session_hash],
            queue=INGESTION_QUEUE,
            task_id=attachment_id,
        )

        return JSONResponse(
            status_code=202,
            content={"file": attachment},
        )

    except GuestAttachmentLimitError:
        raise HTTPException(
            status_code=429,
            detail={
                "code": "attachment_limit_reached",
                "message": "This guest session already has the maximum number of uploaded files.",
            },
        ) from None

    except GuestAttachmentSizeLimitError:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "attachment_storage_limit",
                "message": "The uploaded files exceed the temporary storage limit for this guest session.",
            },
        ) from None

    except HTTPException:
        raise

    except Exception as exc:
        # If upload or publish fails, fail the reservation and best-effort delete
        # the deterministic temporary object (even if the PUT response was lost).
        if attachment is not None and service is not None:
            try:
                await service.attachments.mark_failed(
                    session_hash=session_hash,
                    attachment_id=attachment["attachment_id"],
                    error_code="enqueue_failed",
                )
            except Exception:
                logger.warning(
                    "Could not mark guest attachment as failed",
                    exc_info=True,
                )

        if storage is not None and object_name is not None:
            try:
                await run_in_threadpool(storage.delete, object_name)
            except Exception:
                logger.warning(
                    "Could not delete guest temporary object",
                    exc_info=True,
                )

        logger.warning(
            "Guest document upload/enqueue failed (%s)",
            type(exc).__name__,
            exc_info=True,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "code": "guest_document_enqueue_failed",
                "message": "The document could not be queued for processing.",
            },
        ) from None

    finally:
        if storage is not None:
            try:
                await run_in_threadpool(storage.close)
            except Exception:
                logger.warning(
                    "Guest upload MinIO client cleanup failed",
                    exc_info=True,
                )

        await file.close()
