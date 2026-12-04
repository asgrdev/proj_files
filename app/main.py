from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool

from rag_common.cache.redis_tools import close_redis

from app.api.v1.router import router
from app.infrastructure.storage.minio import MinioStorage

from app.api.v1.internal.guest_documents_async import router as guest_documents_router
from app.api.v1.retry_internal import router as internal_retry_router  # NEW: signed internal retry command
from app.guest_container import close_guest_document_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage = MinioStorage.from_env()
    await run_in_threadpool(storage.ensure_bucket)
    app.state.minio_storage = storage
    app.state.ready = True
    try:
        yield
    finally:
        app.state.ready = False
        storage.close()
        await close_guest_document_service()
        await close_redis()


app = FastAPI(
    title="RAG Ingestion Service",
    openapi_url="/rag/ingest/openapi.json",
    docs_url="/rag/ingest/docs",
    redoc_url="/rag/ingest/redoc",
    root_path_in_servers=False,
    lifespan=lifespan,
)
app.include_router(router)
app.include_router(guest_documents_router)
app.include_router(internal_retry_router)  # NEW: internal-only signed retry route


@app.get("/health/live", tags=["health"])
async def liveness():
    return {"status": "ok"}


@app.get("/health/ready", tags=["health"])
async def readiness(request: Request):
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="not ready")
    return {"status": "ready"}
