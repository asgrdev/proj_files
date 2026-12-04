from functools import lru_cache

from rag_common.cache import CacheManager
from rag_common.clients import ModelServiceClient
from rag_common.qdrant import QdrantConfig

from app.infrastructure.storage.minio import MinioStorage
from app.infrastructure.vectorstore.qdrant.writer import QdrantIngestionStore
from app.services.chunking import get_chunker
from app.services.document_processor import DoclingDocumentProcessor
from app.services.ingestion_service import IngestionService


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    storage = MinioStorage.from_env()
    qdrant = QdrantIngestionStore()
    qdrant.ensure_collection()
    return IngestionService(
        storage=storage,
        document_processor=DoclingDocumentProcessor(),
        chunker=get_chunker(),
        model_client=ModelServiceClient.from_env(),
        cache=CacheManager.from_env(),
        qdrant=qdrant,
    )


def close_ingestion_service() -> None:
    if get_ingestion_service.cache_info().currsize:
        get_ingestion_service().close()
        get_ingestion_service.cache_clear()
