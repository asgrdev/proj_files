##from __future__ import annotations
##
##import hmac
##import logging
##import os
##import re
##
##from pathlib import Path
##
##from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
##from fastapi.responses import JSONResponse
##
##from app.guest_container import get_guest_document_service
##from app.services.guest_doc_service import GuestDocumentError
##
##from rag_common.guest_attachments import (
##    GuestAttachmentLimitError,
##    GuestAttachmentSizeLimitError,
##)
##
##
##logger = logging.getLogger(__name__)
##
##router = APIRouter(tags=["internal-guest-documents"])
##
##
##def _verify_internal_token(token: str) -> None:
##    expected = os.getenv("GUEST_DOC_INTERNAL_TOKEN", "").strip()
##
##    if len(expected.encode("utf-8")) < 32:
##        raise HTTPException(
##            status_code=503,
##            detail={
##                "code": "internal_auth_misconfigured",
##                "message": "Internal document processing is unavailable.",
##            },
##        )
##
##    if not token or not hmac.compare_digest(token, expected):
##        raise HTTPException(
##            status_code=401,
##            detail={
##                "code": "internal_auth_failed",
##                "message": "Internal authentication failed.",
##            },
##        )
##
##
##@router.post(
##    "/internal/guest-documents",
##    status_code=201,
##)
##async def upload_guest_document(
##    file: UploadFile = File(...),
##    session_hash: str = Form(...),
##    x_internal_token: str = Header(
##        default="",
##        alias="X-Internal-Token",
##    ),
##):
##    _verify_internal_token(x_internal_token)
##
##    # PublicChatService creates this as a 32-character HMAC hex digest.
##    # Never accept a raw cookie, user ID or arbitrary session identifier here.
##    if not re.fullmatch(r"[0-9a-f]{32}", session_hash):
##        raise HTTPException(
##            status_code=400,
##            detail={
##                "code": "invalid_guest_session",
##                "message": "The guest session is invalid.",
##            },
##        )
##
##    try:
##        service = get_guest_document_service()
##    except Exception as exc:
##        logger.warning(
##            "Guest document service initialization failed (%s)",
##            type(exc).__name__ , exc_info=True 
##        )
##        raise HTTPException(
##            status_code=503,
##            detail={
##                "code": "guest_document_service_unavailable",
##                "message": "Guest document processing is unavailable.",
##            },
##        ) from None
##
##    filename = Path(file.filename or "document").name
##    filename = filename[:180]
##
##    try:
##        content = await file.read(service.settings.max_upload_bytes + 1)
##
##        if not content:
##            raise HTTPException(
##                status_code=400,
##                detail={
##                    "code": "empty_file",
##                    "message": "The uploaded file is empty.",
##                },
##            )
##
##        if len(content) > service.settings.max_upload_bytes:
##            raise HTTPException(
##                status_code=413,
##                detail={
##                    "code": "file_too_large",
##                    "message": "The file exceeds the guest upload size limit.",
##                },
##            )
##
##        attachment = await service.process_upload(
##            content=content,
##            filename=filename,
##            session_hash=session_hash,
##        )
##
##        return JSONResponse(
##            status_code=201,
##            content={"file": attachment},
##        )
##
##    except GuestDocumentError as exc:
##        raise HTTPException(
##            status_code=exc.status_code,
##            detail={
##                "code": exc.code,
##                "message": str(exc),
##            },
##        ) from None
##
##    except GuestAttachmentLimitError:
##        raise HTTPException(
##            status_code=429,
##            detail={
##                "code": "attachment_limit_reached",
##                "message": "This guest session already has the maximum number of uploaded files.",
##            },
##        ) from None
##
##    except GuestAttachmentSizeLimitError:
##        raise HTTPException(
##            status_code=413,
##            detail={
##                "code": "attachment_storage_limit",
##                "message": "The uploaded files exceed the temporary storage limit for this guest session.",
##            },
##        ) from None
##
##    except HTTPException:
##        raise
##
##    except Exception as exc:
##        logger.warning(
##            "Guest document upload failed (%s)",
##            type(exc).__name__ , exc_info=True 
##        )
##        raise HTTPException(
##            status_code=503,
##            detail={
##                "code": "guest_document_processing_failed",
##                "message": "The document could not be processed right now.",
##            },
##        ) from None
##
##    finally:
##        await file.close()