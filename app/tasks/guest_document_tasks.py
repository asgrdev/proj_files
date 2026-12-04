from __future__ import annotations

import asyncio
import logging
import re
from typing import Any
from uuid import UUID

from celery import Task

from app.guest_container import (
    close_guest_document_service,
    get_guest_document_service,
)
from app.infrastructure.storage.minio import MinioStorage
from app.services.guest_doc_service import GuestDocumentError
from app.tasks.celery_app import GUEST_DOCUMENT_TASK, celery_app
from rag_common.guest_attachments import GuestAttachmentNotFoundError

logger = logging.getLogger(__name__)


async def _process_guest_document(
    *,
    storage: MinioStorage,
    attachment_id: str,
    object_name: str,
    session_hash: str,
    final_attempt: bool,
) -> dict[str, Any]:
    service = None
    try:
        service = get_guest_document_service()

        # [ASYNC-GUEST] Move the existing reservation to processing.
        state = await service.attachments.mark_processing(
            session_hash=session_hash,
            attachment_id=attachment_id,
        )

        if state == "missing":
            return {"status": "discarded"}
        if state == "ready":
            return {"status": "ready"}
        if state == "failed":
            return {"status": "failed"}

        filename = await service.attachments.get_reserved_filename(
            session_hash=session_hash,
            attachment_id=attachment_id,
        )

        # MinIO SDK is synchronous; keep its network I/O off the asyncio loop.
        content = await asyncio.to_thread(storage.get_bytes, object_name)

        # [ASYNC-GUEST] Docling executes in this Celery child process.
        # Do not create another AnyIO process pool inside the worker.
        await service.process_reserved_upload(
            content=content,
            filename=filename,
            session_hash=session_hash,
            attachment_id=attachment_id,
        )

        return {"status": "ready"}

    except GuestAttachmentNotFoundError:
        # The guest may delete/expire the attachment while it waits in RabbitMQ.
        return {"status": "discarded"}

    except GuestDocumentError as exc:
        # Service initialization itself can raise GuestDocumentError. In that
        # case no attachment store exists; preserve the original error for Celery.
        if service is None:
            raise

        if exc.status_code < 500:
            await service.attachments.mark_failed(
                session_hash=session_hash,
                attachment_id=attachment_id,
                error_code=exc.code,
            )
            logger.info("Guest document processing rejected (%s)", exc.code)
            return {"status": "failed", "error_code": exc.code}

        if final_attempt:
            await service.attachments.mark_failed(
                session_hash=session_hash,
                attachment_id=attachment_id,
                error_code=exc.code,
            )
        raise

    except Exception as exc:
        if final_attempt and service is not None:
            await service.attachments.mark_failed(
                session_hash=session_hash,
                attachment_id=attachment_id,
                error_code=type(exc).__name__,
            )
        raise

    finally:
        # [ASYNC-GUEST] Async clients are closed before asyncio.run() exits.
        if service is not None:
            try:
                await close_guest_document_service()
            except Exception:
                logger.warning(
                    "Guest document worker client cleanup failed",
                    exc_info=True,
                )


def _delete_object_best_effort(
    storage: MinioStorage,
    object_name: str,
) -> None:
    try:
        storage.delete(object_name)
    except Exception:
        logger.warning(
            "Guest temporary object cleanup failed",
            exc_info=True,
        )


@celery_app.task(
    bind=True,
    name=GUEST_DOCUMENT_TASK,
    max_retries=3,
    acks_late=True,
)
def process_guest_document_task(
    self: Task,
    attachment_id: str,
    object_name: str,
    session_hash: str,
) -> dict[str, Any]:
    """Process a reserved guest attachment asynchronously.

    Only identifiers are sent through RabbitMQ. File bytes remain in MinIO.
    session_hash is the server-generated HMAC digest, never a raw cookie/session ID.
    """
    try:
        normalized_id = str(UUID(attachment_id))
    except (TypeError, ValueError):
        raise ValueError("Invalid guest attachment ID") from None

    if normalized_id != attachment_id:
        raise ValueError("Guest attachment ID is not canonical")

    if not re.fullmatch(r"[0-9a-f]{32}", session_hash):
        raise ValueError("Invalid guest session hash")

    # [ASYNC-GUEST] Restrict the task to its own deterministic object key.
    if object_name != f"guest-uploads/{attachment_id}":
        raise ValueError("Invalid guest object path")

    storage: MinioStorage | None = None
    try:
        # [ASYNC-GUEST] Initialize MinIO inside retry scope.
        storage = MinioStorage.from_env()
        final_attempt = self.request.retries >= self.max_retries

        result = asyncio.run(
            _process_guest_document(
                storage=storage,
                attachment_id=attachment_id,
                object_name=object_name,
                session_hash=session_hash,
                final_attempt=final_attempt,
            )
        )

        if result.get("status") in {"ready", "failed", "discarded"}:
            _delete_object_best_effort(storage, object_name)

        return result

    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(
                exc=exc,
                countdown=min(30, 2 ** (self.request.retries + 1)),
            )

        if storage is not None:
            _delete_object_best_effort(storage, object_name)

        raise

    finally:
        if storage is not None:
            try:
                storage.close()
            except Exception:
                logger.warning("Guest MinIO client cleanup failed", exc_info=True)
