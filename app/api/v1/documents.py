from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.core.admin_internal import (
    authorize_upload_access,
    get_document_for_version,
    publish_admin_event,
    reserve_document_version,
)
from app.core.ingestion_security import sign_ingestion_event
from app.core.security import get_current_principal
from app.infrastructure.storage.minio import MinioStorage
from app.tasks.celery_app import INGESTION_QUEUE, INGESTION_TASK, celery_app
from rag_common.security_principal import RequestPrincipal

logger = logging.getLogger(__name__)
router = APIRouter(tags=["documents"])



def _tenant_identity(principal: RequestPrincipal) -> tuple[str, str]:
    tenant_id = str(principal.tenant_id or "").strip()
    user_id = str(principal.user_id or "").strip()
    if principal.context_type != "tenant":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="A tenant-scoped access token is required",
        )
    if (
        not tenant_id
        or not user_id
        or not user_id.isascii()
        or not user_id.isdecimal()
        or not 0 < int(user_id) <= 2_147_483_647
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated principal has no valid tenant/user identity",
        )
    if tenant_id == os.getenv("QDRANT_SHARED_TENANT_ID", "shared").strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Shared namespace is not a user tenant")
    return tenant_id, user_id


def _upload_limits() -> int:
    try:
        max_bytes = int(os.getenv("RAG_UPLOAD_MAX_BYTES", str(50 * 1024 * 1024)))
    except ValueError:
        raise HTTPException(status_code=500, detail="Upload size limit is misconfigured") from None
    if max_bytes <= 0:
        raise HTTPException(status_code=500, detail="Upload size limit is misconfigured")
    return max_bytes


async def _read_upload(file: UploadFile) -> bytes:
    max_bytes = _upload_limits()
    content = await file.read(max_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file is too large")
    return content


def _file_metadata(file: UploadFile) -> tuple[str, str, str]:
    filename = (file.filename or "document").strip() or "document"
    if len(filename) > 255:
        raise HTTPException(status_code=422, detail="Filename must not exceed 255 characters")
    extension = Path(filename).suffix.lstrip(".").lower()
    content_type = file.content_type or "application/octet-stream"
    if len(content_type) > 160:
        content_type = "application/octet-stream"
    return filename, extension, content_type


async def enqueue_document_ingestion(payload: dict[str, Any], *, task_id: str):
    """Keep the broker contract name/queue based, not bound to a Task object."""
    return await run_in_threadpool(
        celery_app.send_task,
        INGESTION_TASK,
        args=[payload],
        queue=INGESTION_QUEUE,
        task_id=task_id,
    )


async def _mark_document_version_failed(
    *, tenant_id: str, document_id: str, user_id: str,
    version_id: str, error_code: str = "enqueue_failed",
    event_data: dict[str, Any] | None = None,
) -> None:
    """Best-effort status update through the Admin event contract.

    Do not delete the reservation: Admin needs the failed version row for audit
    and the UI needs a terminal status instead of a permanently queued revision.
    """
    try:
        await publish_admin_event(
            "document.failed",
            tenant_id,
            required=False,
            user_id=user_id,
            doc_id=document_id,
            ingestion_id=version_id,
            error_code=error_code,
            **(event_data or {}),
        )
    except Exception as exc:  # defensive; optional publisher normally absorbs errors
        logger.warning("Could not mark document version failed (%s)", type(exc).__name__ , exc_info=True)


async def _cleanup_object(storage: MinioStorage, object_name: str) -> None:
    try:
        await run_in_threadpool(storage.delete, object_name)
    except Exception as exc:
        logger.warning("Could not clean up uploaded object (%s)", type(exc).__name__ , exc_info=True)


async def _document_for_version(*, tenant_id: str, document_id: str, user_id: str) -> dict[str, Any]:
    """Get current document metadata and re-check live owner/ACL in Admin."""
    return await get_document_for_version(
        tenant_id=tenant_id,
        document_id=document_id,
        user_id=user_id,
    )


async def _reserve_document_version(
    *, tenant_id: str, document_id: str, user_id: str,
    version_id: str, object_name: str, filename: str,
) -> None:
    """Reserve atomically in Admin while locking the root document row."""
    await reserve_document_version(
        tenant_id=tenant_id,
        document_id=document_id,
        user_id=user_id,
        version_id=version_id,
        object_name=object_name,
        filename=filename,
    )


@router.post("/rag/ingest", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    document_type: str | None = Form(default=None, max_length=80),
    category: str | None = Form(default=None, max_length=120),
    customer_id: str | None = Form(default=None, max_length=128),
    principal: RequestPrincipal = Depends(get_current_principal),
):
    tenant_id, user_id = _tenant_identity(principal)
    if customer_id is not None:
        customer_id = customer_id.strip()
        if not customer_id:
            raise HTTPException(status_code=422, detail="customer_id cannot be empty")
        if customer_id not in principal.authorized_customer_ids:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User is not authorized to upload documents for this customer",
            )

    # JWT claims provide fast request scoping; Admin performs the authoritative
    # live membership/customer-grant check before a write is accepted.
    await authorize_upload_access(
        tenant_id=tenant_id,
        user_id=user_id,
        customer_id=customer_id,
    )
    content = await _read_upload(file)
    filename, extension, content_type = _file_metadata(file)

    document_id = str(uuid.uuid4())
    ingestion_id = str(uuid.uuid4())
    object_name = f"uploads/{tenant_id}/{document_id}/{ingestion_id}.{extension or 'bin'}"
    storage: MinioStorage = request.app.state.minio_storage
    stored = False
    queued_event_attempted = False

    event = {
        "doc_id": document_id,
        "tenant_id": tenant_id,
        "ingestion_id": ingestion_id,
        "user_id": user_id,
        "owner_user_id": user_id,
        "object_name": object_name,
        "filename": filename,
        "extension": extension,
        "content_type": content_type,
        "document_type": document_type or "unknown",
        "category": category,
        "customer_id": customer_id,
        "access_scope": "restricted",
        "allowed_user_ids": [user_id],
        "allowed_roles": [],
        "confidentiality": "internal",
        "is_current": True,
    }

    try:
        await run_in_threadpool(storage.put_bytes, object_name, content, content_type)
        stored = True
        signed_event = sign_ingestion_event(
            event,
            secret=os.getenv("QDRANT_INGESTION_EVENT_SECRET", ""),
        )

        # Register the document before publishing to RabbitMQ. Otherwise a fast
        # worker can emit document.processing before document.queued and Admin
        # would create an incomplete registry row without the upload metadata.
        queued_event_attempted = True
        await publish_admin_event(
            "document.queued",
            tenant_id,
            required=True,
            user_id=user_id,
            doc_id=document_id,
            ingestion_id=ingestion_id,
            object_name=object_name,
            filename=filename,
            content_type=content_type,
            extension=extension,
            document_type=event["document_type"],
            category=category,
            customer_id=customer_id,
            access_scope="restricted",
            allowed_user_ids=[user_id],
            allowed_roles=[],
        )

        task = await enqueue_document_ingestion(signed_event, task_id=ingestion_id)
    except HTTPException:
        if queued_event_attempted:
            await _mark_document_version_failed(
                tenant_id=tenant_id,
                document_id=document_id,
                user_id=user_id,
                version_id=ingestion_id,
                event_data={
                    "object_name": object_name,
                    "filename": filename,
                    "content_type": content_type,
                    "extension": extension,
                    "document_type": event["document_type"],
                    "category": category,
                    "customer_id": customer_id,
                    "access_scope": "restricted",
                    "allowed_user_ids": [user_id],
                    "allowed_roles": [],
                },
            )
        if stored:
            await _cleanup_object(storage, object_name)
        raise
    except Exception as exc:
        if queued_event_attempted:
            await _mark_document_version_failed(
                tenant_id=tenant_id,
                document_id=document_id,
                user_id=user_id,
                version_id=ingestion_id,
                event_data={
                    "object_name": object_name,
                    "filename": filename,
                    "content_type": content_type,
                    "extension": extension,
                    "document_type": event["document_type"],
                    "category": category,
                    "customer_id": customer_id,
                    "access_scope": "restricted",
                    "allowed_user_ids": [user_id],
                    "allowed_roles": [],
                },
            )
        if stored:
            await _cleanup_object(storage, object_name)
        raise HTTPException(status_code=503, detail="Could not enqueue document ingestion") from exc

    return {
        "status": "queued",
        "document_id": document_id,
        "ingestion_id": task.id,
        "object_name": object_name,
    }


@router.post(
    "/rag/documents/{document_id}/versions",
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document_version(
    document_id: str,
    request: Request,
    file: UploadFile = File(...),
    principal: RequestPrincipal = Depends(get_current_principal),
):
    """Upload a replacement revision while retaining older revisions as archived."""
    tenant_id, user_id = _tenant_identity(principal)
    if not document_id or len(document_id) > 64:
        raise HTTPException(status_code=422, detail="Invalid document ID")

    metadata = await _document_for_version(
        tenant_id=tenant_id,
        document_id=document_id,
        user_id=user_id,
    )
    customer_id = metadata["customer_id"]
    if customer_id is not None and customer_id not in principal.authorized_customer_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User is no longer authorized for this document customer",
        )
    await authorize_upload_access(
        tenant_id=tenant_id,
        user_id=user_id,
        customer_id=customer_id,
    )

    content = await _read_upload(file)
    filename, extension, content_type = _file_metadata(file)
    ingestion_id = str(uuid.uuid4())
    object_name = f"uploads/{tenant_id}/{document_id}/{ingestion_id}.{extension or 'bin'}"
    storage: MinioStorage = request.app.state.minio_storage

    event = {
        "doc_id": document_id,
        "tenant_id": tenant_id,
        "ingestion_id": ingestion_id,
        "document_version": ingestion_id,
        "user_id": user_id,
        "owner_user_id": user_id,
        "object_name": object_name,
        "filename": filename,
        "extension": extension,
        "content_type": content_type,
        "document_type": metadata["document_type"] or "unknown",
        "category": metadata["category"],
        "customer_id": customer_id,
        "access_scope": metadata["access_scope"],
        "allowed_user_ids": metadata["allowed_user_ids"],
        "allowed_roles": metadata["allowed_roles"],
        "confidentiality": "internal",
        "is_current": False,
        "document_version_update": True,
    }

    # Reserve before storing/enqueueing. Admin uses the same root-document row
    # lock for archive/delete, so no destructive operation can miss this version.
    try:
        await _reserve_document_version(
            tenant_id=tenant_id,
            document_id=document_id,
            user_id=user_id,
            version_id=ingestion_id,
            object_name=object_name,
            filename=filename,
        )
    except HTTPException as exc:
        # A timed-out/5xx Admin response can be ambiguous: the reservation may
        # have committed even though the API did not receive its acknowledgement.
        # Attempt an idempotent terminal event only for server-side failures; do
        # not manufacture a failed version for a definite authorization/validation
        # rejection.
        if exc.status_code >= 500:
            await _mark_document_version_failed(
                tenant_id=tenant_id,
                document_id=document_id,
                user_id=user_id,
                version_id=ingestion_id,
                event_data={
                    "object_name": object_name,
                    "filename": filename,
                    "content_type": content_type,
                    "extension": extension,
                    "document_type": metadata["document_type"] or "unknown",
                    "category": metadata["category"],
                    "customer_id": customer_id,
                    "access_scope": metadata["access_scope"],
                    "allowed_user_ids": metadata["allowed_user_ids"],
                    "allowed_roles": metadata["allowed_roles"],
                },
            )
        raise
    except Exception as exc:
        await _mark_document_version_failed(
            tenant_id=tenant_id,
            document_id=document_id,
            user_id=user_id,
            version_id=ingestion_id,
            event_data={
                "object_name": object_name,
                "filename": filename,
                "content_type": content_type,
                "extension": extension,
                "document_type": metadata["document_type"] or "unknown",
                "category": metadata["category"],
                "customer_id": customer_id,
                "access_scope": metadata["access_scope"],
                "allowed_user_ids": metadata["allowed_user_ids"],
                "allowed_roles": metadata["allowed_roles"],
            },
        )
        raise HTTPException(
            status_code=503, detail="Could not reserve the document version"
        ) from exc

    stored = False
    try:
        await run_in_threadpool(storage.put_bytes, object_name, content, content_type)
        stored = True
        signed_event = sign_ingestion_event(
            event,
            secret=os.getenv("QDRANT_INGESTION_EVENT_SECRET", ""),
        )

        await publish_admin_event(
            "document.queued",
            tenant_id,
            required=True,
            user_id=user_id,
            doc_id=document_id,
            ingestion_id=ingestion_id,
            object_name=object_name,
            filename=filename,
            content_type=content_type,
            extension=extension,
            document_type=event["document_type"],
            category=event["category"],
            customer_id=customer_id,
            access_scope=event["access_scope"],
            allowed_user_ids=event["allowed_user_ids"],
            allowed_roles=event["allowed_roles"],
        )

        task = await enqueue_document_ingestion(signed_event, task_id=ingestion_id)
    except HTTPException:
        await _mark_document_version_failed(
            tenant_id=tenant_id,
            document_id=document_id,
            user_id=user_id,
            version_id=ingestion_id,
            event_data={
                "object_name": object_name,
                "filename": filename,
                "content_type": content_type,
                "extension": extension,
                "document_type": event["document_type"],
                "category": event["category"],
                "customer_id": customer_id,
                "access_scope": event["access_scope"],
                "allowed_user_ids": event["allowed_user_ids"],
                "allowed_roles": event["allowed_roles"],
            },
        )
        if stored:
            await _cleanup_object(storage, object_name)
        raise
    except Exception as exc:
        await _mark_document_version_failed(
            tenant_id=tenant_id,
            document_id=document_id,
            user_id=user_id,
            version_id=ingestion_id,
            event_data={
                "object_name": object_name,
                "filename": filename,
                "content_type": content_type,
                "extension": extension,
                "document_type": event["document_type"],
                "category": event["category"],
                "customer_id": customer_id,
                "access_scope": event["access_scope"],
                "allowed_user_ids": event["allowed_user_ids"],
                "allowed_roles": event["allowed_roles"],
            },
        )
        if stored:
            await _cleanup_object(storage, object_name)
        raise HTTPException(status_code=503, detail="Could not enqueue document version") from exc

    return {
        "status": "queued",
        "document_id": document_id,
        "version_id": ingestion_id,
        "ingestion_id": task.id,
        "object_name": object_name,
    }
