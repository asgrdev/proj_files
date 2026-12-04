from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from celery.signals import worker_process_shutdown

from app.container import close_ingestion_service, get_ingestion_service
from app.core.admin_internal import AdminEventRejectedError, publish_admin_event
from app.core.ingestion_security import verify_ingestion_event
from app.tasks.celery_app import INGESTION_TASK, celery_app

logger = logging.getLogger(__name__)


class InvalidIngestionMessage(ValueError):
    """A permanently invalid signed ingestion event; do not retry it."""


class InvalidIngestionResult(ValueError):
    """The ingestion service returned an invalid or unsupported result."""


class IngestionConfigurationError(RuntimeError):
    """A permanent worker configuration error; retrying cannot fix it."""


_DONT_AUTORETRY_FOR = (
    InvalidIngestionMessage,
    InvalidIngestionResult,
    IngestionConfigurationError,
    AdminEventRejectedError,
    TypeError,
    ValueError,
    AssertionError,
)


def _required_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise InvalidIngestionMessage(f"Ingestion event has invalid {key}")
    normalized = str(value).strip()
    if not normalized:
        raise InvalidIngestionMessage(f"Ingestion event has empty {key}")
    return normalized


def _validate_worker_configuration() -> str:
    secret = os.getenv("QDRANT_INGESTION_EVENT_SECRET", "").strip()
    if len(secret.encode("utf-8")) < 32:
        raise IngestionConfigurationError(
            "QDRANT_INGESTION_EVENT_SECRET must contain at least 32 bytes"
        )

    admin_url = os.getenv("ADMIN_API_INTERNAL_URL", "").strip().rstrip("/")
    admin_secret = os.getenv("ADMIN_EVENT_SECRET", "").encode("utf-8")
    if not admin_url:
        raise IngestionConfigurationError("ADMIN_API_INTERNAL_URL is required")

    parsed_admin_url = urlsplit(admin_url)
    if (
        parsed_admin_url.scheme not in {"http", "https"}
        or not parsed_admin_url.hostname
        or parsed_admin_url.username is not None
        or parsed_admin_url.password is not None
        or parsed_admin_url.query
        or parsed_admin_url.fragment
    ):
        raise IngestionConfigurationError(
            "ADMIN_API_INTERNAL_URL must be an absolute HTTP(S) URL "
            "without credentials, query or fragment"
        )

    if len(admin_secret) < 32:
        raise IngestionConfigurationError(
            "ADMIN_EVENT_SECRET must contain at least 32 bytes"
        )

    try:
        timeout = float(os.getenv("ADMIN_EVENT_TIMEOUT_SECONDS", "3.0"))
    except ValueError:
        raise IngestionConfigurationError(
            "ADMIN_EVENT_TIMEOUT_SECONDS must be numeric"
        ) from None
    if not 0.1 <= timeout <= 30:
        raise IngestionConfigurationError(
            "ADMIN_EVENT_TIMEOUT_SECONDS must be between 0.1 and 30"
        )

    return secret


def _publish_event(
    event_type: str,
    tenant_id: str,
    *,
    required: bool = True,
    **values: Any,
) -> bool:
    """Publish an Admin lifecycle event from this synchronous Celery task."""
    try:
        return asyncio.run(
            publish_admin_event(
                event_type,
                tenant_id,
                required=required,
                **values,
            )
        )
    except Exception:
        if required:
            raise
        logger.warning(
            "Could not publish optional Admin event %s",
            event_type,
            exc_info=True,
        )
        return False


def _validated_chunk_count(
    result: Mapping[str, Any],
    *,
    status: str,
) -> int:
    raw_count = result.get("chunks", 0)
    if isinstance(raw_count, bool):
        raise InvalidIngestionResult(
            f"Invalid chunk count for ingestion status: {status}"
        )
    try:
        chunk_count = int(raw_count)
    except (TypeError, ValueError, OverflowError):
        raise InvalidIngestionResult(
            f"Invalid chunk count for ingestion status: {status}"
        ) from None
    if not 0 < chunk_count <= 1_000_000:
        raise InvalidIngestionResult(
            f"Chunk count is outside the allowed range for status: {status}"
        )
    if isinstance(raw_count, float) and not raw_count.is_integer():
        raise InvalidIngestionResult(
            f"Non-integral chunk count for ingestion status: {status}"
        )
    return chunk_count


@celery_app.task(
    bind=True,
    name=INGESTION_TASK,
    autoretry_for=(Exception,),
    dont_autoretry_for=_DONT_AUTORETRY_FOR,
    retry_backoff=True,
    retry_kwargs={"max_retries": 3},
    acks_late=True,
)
def process_document_task(self, message_data: dict[str, Any]) -> dict[str, Any]:
    """Verify and process one tenant event without bypassing Admin publication."""
    secret = _validate_worker_configuration()
    if not isinstance(message_data, Mapping):
        raise InvalidIngestionMessage("Ingestion event must be an object")

    try:
        trusted = verify_ingestion_event(message_data, secret=secret)
    except Exception as exc:
        logger.warning(
            "Rejected invalid ingestion event (%s)",
            type(exc).__name__,
            exc_info=True,
        )
        raise InvalidIngestionMessage("Invalid ingestion event") from None

    if not isinstance(trusted, Mapping):
        raise InvalidIngestionMessage(
            "Verified ingestion event must be an object"
        )

    tenant_id = _required_string(trusted, "tenant_id")
    document_id = _required_string(trusted, "doc_id")
    user_id = _required_string(trusted, "user_id")
    ingestion_id = _required_string(trusted, "ingestion_id")
    object_name = _required_string(trusted, "object_name")

    expected_object_prefix = f"uploads/{tenant_id}/{document_id}/"
    object_path = PurePosixPath(object_name)
    if (
        not object_name.startswith(expected_object_prefix)
        or object_name.startswith("/")
        or "\\" in object_name
        or ".." in object_path.parts
        or object_path.name in {"", ".", ".."}
    ):
        raise InvalidIngestionMessage(
            "Ingestion event object_name is outside its tenant document path"
        )

    if (
        not user_id.isascii()
        or not user_id.isdecimal()
        or not 0 < int(user_id) <= 2_147_483_647
    ):
        raise InvalidIngestionMessage(
            "Ingestion event user_id must be a positive 32-bit numeric ID"
        )

    shared_tenant_id = os.getenv("QDRANT_SHARED_TENANT_ID", "shared").strip()
    if not shared_tenant_id or tenant_id == shared_tenant_id:
        raise InvalidIngestionMessage(
            "The tenant ingestion worker cannot write to the shared partition"
        )

    # Celery keeps the same task ID across its automatic retry attempts. A
    # manual retry dispatches a fresh task ID while retaining this version ID.
    attempt_id = str(
        trusted.get("attempt_id")
        or getattr(self.request, "id", None)
        or ingestion_id
    ).strip()
    if not attempt_id or len(attempt_id) > 36:
        raise InvalidIngestionMessage("Ingestion event has an invalid attempt_id")
    request_task_id = getattr(self.request, "id", None)
    if request_task_id and trusted.get("attempt_id") and str(trusted["attempt_id"]) != str(request_task_id):
        raise InvalidIngestionMessage("Ingestion attempt_id does not match the Celery task ID")

    base_event = {
        "user_id": user_id,
        "doc_id": document_id,
        "ingestion_id": ingestion_id,
        "attempt_id": attempt_id,
    }

    # Registration is created by the API before RabbitMQ publish. Require
    # acknowledgement before doing expensive extraction/indexing work.
    _publish_event(
        "document.processing",
        tenant_id,
        required=True,
        **base_event,
    )

    try:
        result = get_ingestion_service().process_verified_message(dict(trusted))
        if not isinstance(result, dict):
            raise InvalidIngestionResult(
                "Ingestion service returned an invalid result"
            )
    except Exception as exc:
        retries_used = int(getattr(self.request, "retries", 0) or 0)
        max_retries = int(getattr(self, "max_retries", 3) or 0)
        is_permanent = isinstance(exc, _DONT_AUTORETRY_FOR)
        retry_is_exhausted = retries_used >= max_retries

        logger.exception(
            "Document ingestion failed: tenant_id=%s document_id=%s "
            "attempt=%d max_retries=%d permanent=%s",
            tenant_id,
            document_id,
            retries_used,
            max_retries,
            is_permanent,
        )

        # Do not publish `document.failed` for a retryable exception while
        # Celery still has automatic attempts available. Keeping Admin in
        # `processing` prevents the UI from treating an in-flight retry as a
        # terminal failure and prevents an operator from enqueueing a duplicate.
        if is_permanent or retry_is_exhausted:
            _publish_event(
                "document.failed",
                tenant_id,
                required=True,
                **base_event,
                error_code=type(exc).__name__,
            )
        else:
            logger.warning(
                "Document remains processing while Celery retries: "
                "tenant_id=%s document_id=%s attempt=%d/%d",
                tenant_id,
                document_id,
                retries_used + 1,
                max_retries,
            )
        raise

    # Validate the result contract before publishing any terminal lifecycle event.
    # Invalid results are permanent failures and must not leave the Admin row in
    # `processing` merely because they occur after the service call returned.
    processing_status = result.get("status")
    try:
        if processing_status == "indexed":
            chunk_count = _validated_chunk_count(result, status="indexed")
        elif processing_status == "staged_pending_publication":
            if result.get("publication_status") != "pending_admin_approval":
                raise InvalidIngestionResult(
                    "Staged document must have pending_admin_approval publication status"
                )
            chunk_count = _validated_chunk_count(
                result,
                status="staged_pending_publication",
            )
        elif processing_status == "skipped_empty_extraction":
            chunk_count = 0
        else:
            raise InvalidIngestionResult(
                f"Unsupported ingestion processing status: {processing_status!r}"
            )
    except InvalidIngestionResult as exc:
        _publish_event(
            "document.failed",
            tenant_id,
            required=True,
            **base_event,
            error_code="invalid_ingestion_result",
        )
        raise

    if processing_status == "indexed":
        _publish_event(
            "document.indexed",
            tenant_id,
            required=True,
            **base_event,
            chunk_count=chunk_count,
        )
        logger.info(
            "Document indexed: tenant_id=%s document_id=%s chunks=%d",
            tenant_id,
            document_id,
            chunk_count,
        )

    elif processing_status == "staged_pending_publication":
        # This updates the registry only. Qdrant points remain staged until
        # an Admin activation request passes the expected-point-count check.
        _publish_event(
            "document.staged",
            tenant_id,
            required=True,
            **base_event,
            chunk_count=chunk_count,
            publication_status="pending_admin_approval",
        )
        logger.info(
            "Document staged and awaiting Admin approval: tenant_id=%s "
            "document_id=%s chunks=%d",
            tenant_id,
            document_id,
            chunk_count,
        )

    else:  # skipped_empty_extraction
        _publish_event(
            "document.failed",
            tenant_id,
            required=True,
            **base_event,
            error_code="empty_extraction",
        )
        logger.warning(
            "Document skipped due to empty extraction: tenant_id=%s document_id=%s",
            tenant_id,
            document_id,
        )

    return result


@worker_process_shutdown.connect
def _close_worker_resources(sender: Any = None, **_kwargs: Any) -> None:
    close_ingestion_service()
