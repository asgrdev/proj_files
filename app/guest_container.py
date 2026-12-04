from __future__ import annotations

from logging import Logger
import logging
import os
from functools import lru_cache

 
from redis import asyncio as redis

from rag_common.clients import ModelServiceClient

from app.services.guest_doc_service import (
    GuestDocumentService,
    GuestDocumentSettings,
)

logger: Logger = logging.getLogger(__name__)
@lru_cache(maxsize=1)
           
def get_guest_document_service() -> GuestDocumentService:
    redis_url = os.getenv("GUEST_ATTACHMENT_REDIS_URL",  os.getenv("REDIS_URL", "")).strip()
    logger.warning(f"Connecting to Redis at {redis_url}")
    if not redis_url:
        raise RuntimeError(
            "GUEST_ATTACHMENT_REDIS_URL must be configured"
        )

    redis_client = redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=float(
            os.getenv("REDIS_SOCKET_CONNECT_TIMEOUT", "2")
        ),
        socket_timeout=float(
            os.getenv("REDIS_SOCKET_TIMEOUT", "5")
        ),
        health_check_interval=30,
    )
    logger.info(f"Successfully connected to Redis at {redis_url}")
    return GuestDocumentService(
        redis=redis_client,
        model_client=ModelServiceClient.from_env(),
        settings=GuestDocumentSettings.from_env(),
    )


async def close_guest_document_service() -> None:
    if get_guest_document_service.cache_info().currsize:
        service = get_guest_document_service()
        await service.aclose()
        get_guest_document_service.cache_clear()