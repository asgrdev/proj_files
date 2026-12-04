from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from rag_common.cache import CacheManager
from rag_common.clients import ModelServiceClient
from rag_common.qdrant.text_utils import json_safe

from app.core.ingestion_security import verify_ingestion_event
from app.infrastructure.storage.minio import MinioStorage
from app.infrastructure.vectorstore.qdrant.writer import QdrantIngestionStore
from app.services.chunking import chunk_source
from app.services.structured_extraction import extract_structured_document
from app.services.native_format_router import (
    NATIVE_DOCLING_SUFFIXES,
    extract_native_document,
)

from rag_common.observability.log_methods import log_methods

logger = logging.getLogger(__name__)

_SAFE_OBJECT_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_EXTRACTION_CHECKPOINT_SCHEMA_VERSION = 1
_EXTRACTION_CHECKPOINT_MAX_BYTES = 64 * 1024 * 1024


def _validate_object_key_segment(name: str, value: str) -> None:
    if not _SAFE_OBJECT_SEGMENT.fullmatch(value) or ".." in value:
        raise ValueError(f"Invalid {name} for ingestion object key")


def _extraction_object_key(tenant_id: str, document_id: str, version_id: str) -> str:
    for name, value in (
        ("tenant_id", tenant_id),
        ("document_id", document_id),
        ("version_id", version_id),
    ):
        _validate_object_key_segment(name, value)
    return f"uploads/{tenant_id}/{document_id}/extractions/{version_id}.json"


def _processing_checkpoint_object_key(
    tenant_id: str,
    document_id: str,
    version_id: str,
) -> str:
    for name, value in (
        ("tenant_id", tenant_id),
        ("document_id", document_id),
        ("version_id", version_id),
    ):
        _validate_object_key_segment(name, value)
    return f"uploads/{tenant_id}/{document_id}/checkpoints/{version_id}.json"


def _is_missing_storage_object(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code is None:
        response = getattr(exc, "response", None)
        if isinstance(response, Mapping):
            error = response.get("Error")
            if isinstance(error, Mapping):
                code = error.get("Code")
    return code in {"NoSuchKey", "NoSuchObject", "NotFound", "404"} or isinstance(
        exc, FileNotFoundError
    )


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        json_safe(dict(value)),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _component_identity(component: Any, *, configured_version: str | None) -> str:
    component_type = type(component)
    module = getattr(component, "__module__", None) or component_type.__module__
    name = getattr(component, "__qualname__", None) or component_type.__qualname__
    discovered_version = (
        getattr(component, "parser_version", None)
        or getattr(component, "chunker_version", None)
        or getattr(component, "version", None)
    )
    version = configured_version or discovered_version or "unversioned"
    return f"{module}.{name}@{version}"


def write_structured_extraction_sidecar(
    storage: MinioStorage,
    *,
    tenant_id: str,
    document_id: str,
    version_id: str,
    extraction: Mapping[str, Any],
) -> str:
    key = _extraction_object_key(tenant_id, document_id, version_id)
    document = json_safe(dict(extraction))
    limit = 9 * 1024 * 1024

    def encode() -> bytes:
        return json.dumps(
            document,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

    # A Celery redelivery can happen after the Admin service has activated
    # the version. Never overwrite an extraction already reviewed by an
    # administrator when the original immutable upload is the same.
    try:
        existing_payload = storage.get_bytes(key)
    except Exception as exc:
        if not _is_missing_storage_object(exc):
            raise
    else:
        try:
            existing = json.loads(existing_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError(
                "Existing structured extraction sidecar is invalid; refusing to overwrite it"
            ) from None
        if not isinstance(existing, dict) or existing.get("schema_version") != 1:
            raise ValueError(
                "Existing structured extraction sidecar has an unsupported schema"
            )
        existing_hash = (existing.get("metadata") or {}).get("source_hash")
        new_hash = (document.get("metadata") or {}).get("source_hash")
        if existing_hash and new_hash and existing_hash != new_hash:
            raise ValueError(
                "Immutable document version was reused with different source bytes"
            )
        review_revision = int((existing.get("review") or {}).get("revision") or 0)
        if review_revision > 0:
            if existing.get("extracted_text_sha256") != document.get(
                "extracted_text_sha256"
            ):
                raise ValueError(
                    "Reviewed extraction differs from the redelivered extraction; "
                    "refusing to overwrite"
                )
            return key

    payload = encode()
    while len(payload) > limit:
        tables = document.get("tables") or []
        largest = max(
            tables,
            key=lambda table: len(table.get("rows") or []),
            default=None,
        )
        if largest and largest.get("rows"):
            rows = largest["rows"]
            remove_count = max(1, len(rows) // 10)
            del rows[-remove_count:]
            largest["rows_truncated"] = True
            largest["rows_omitted"] = (
                int(largest.get("rows_omitted") or 0) + remove_count
            )
            document["tables_truncated"] = True
        elif document.get("extracted_text"):
            current_text = document["extracted_text"]
            document["extracted_text"] = current_text[: max(1, len(current_text) // 2)]
            document["extracted_text_truncated"] = True
            # Keep extracted_text_sha256 tied to the original parser output.
            # A storage-trimmed preview must not change that identity.
        else:
            raise ValueError(
                "Structured extraction metadata exceeds the 9 MiB storage limit"
            )
        payload = encode()

    storage.put_bytes(key, payload, "application/json")
    return key


@log_methods
class IngestionService:
    """Orchestrate checkpointed extraction, chunking, embedding and Qdrant writes."""

    def __init__(
        self,
        *,
        storage: MinioStorage,
        document_processor: Any,
        chunker: Any,
        model_client: ModelServiceClient,
        cache: CacheManager,
        qdrant: QdrantIngestionStore,
    ) -> None:
        self.storage = storage
        self.document_processor = document_processor
        self.chunker = chunker
        self.model_client = model_client
        self.cache = cache
        self.qdrant = qdrant
        self.model_name = os.getenv(
            "RAG_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"
        )
        self.model_version = os.getenv(
            "RAG_EMBEDDING_MODEL_VERSION", "qwen3-embedding-0.6b-v1"
        )
        self.instruction_version = os.getenv(
            "RAG_DOCUMENT_INSTRUCTION_VERSION", "document-v1"
        )

    def process_message(self, message: Mapping[str, Any]) -> dict[str, Any]:
        """Compatibility entry point: verify a signed broker event, then process it."""
        event = verify_ingestion_event(
            message,
            secret=os.getenv("QDRANT_INGESTION_EVENT_SECRET"),
        )
        return self.process_verified_message(event)

    def process_verified_message(self, event: Mapping[str, Any]) -> dict[str, Any]:
        """Process an authenticated event and resume from a durable MinIO checkpoint."""
        if not isinstance(event, Mapping):
            raise ValueError("Verified ingestion event must be an object")

        document_id = str(event.get("doc_id", "")).strip()
        tenant_id = str(event.get("tenant_id", "")).strip()
        object_name = str(event.get("object_name", "")).strip()
        filename = str(event.get("filename", "document"))
        if not document_id or not tenant_id or not object_name:
            raise ValueError(
                "Ingestion event requires doc_id, trusted tenant_id and object_name"
            )

        document_version = str(
            event.get("document_version") or event.get("ingestion_id") or ""
        ).strip()
        if not document_version:
            raise ValueError(
                "Ingestion event requires document_version or ingestion_id"
            )

        # Download and hash the immutable source before considering a checkpoint.
        # A reused version ID with different bytes must never reuse old chunks.
        content = self.storage.get_bytes(object_name)
        source_hash = hashlib.sha256(content).hexdigest()
        suffix = Path(filename).suffix.lower()
        document_type_hint = str(event.get("document_type") or "unknown")
        category_hint = str(event.get("category") or "") or None

        parser_version = str(
            event.get("parser_version")
            or os.getenv("RAG_INGESTION_PARSER_VERSION", "parser-v1")
        )
        chunker_version = str(
            event.get("chunker_version")
            or os.getenv("RAG_INGESTION_CHUNKER_VERSION", "chunker-v1")
        )
        structured_version = os.getenv(
            "RAG_STRUCTURED_EXTRACTION_VERSION", "structured-v1"
        )
        checkpoint_manifest = {
            "source_hash": source_hash,
            "filename": filename,
            "suffix": suffix,
            "document_type_hint": document_type_hint,
            "category_hint": category_hint,
            "parser": _component_identity(
                self.document_processor,
                configured_version=parser_version,
            ),
            "chunker": _component_identity(
                self.chunker,
                configured_version=chunker_version,
            ),
            "structured_extraction_version": structured_version,
        }
        checkpoint_fingerprint = _canonical_sha256(checkpoint_manifest)

        checkpoint = self._read_processing_checkpoint(
            tenant_id=tenant_id,
            document_id=document_id,
            document_version=document_version,
            source_hash=source_hash,
            fingerprint=checkpoint_fingerprint,
        )

        if checkpoint is None:
            logger.info(
                "Ingestion extraction checkpoint miss: tenant_id=%s document_id=%s "
                "document_version=%s",
                tenant_id,
                document_id,
                document_version,
            )

            # Preserve the authoritative PDF/image processor (RTL, per-page OCR,
            # reading order, table correction and multi-frame image support).
            # Docling's native parsers handle the other explicitly supported formats.
            if suffix in NATIVE_DOCLING_SUFFIXES:
                source = extract_native_document(content, filename)
            else:
                extract_document = getattr(
                    self.document_processor, "extract_document", None
                )
                source = (
                    extract_document(content, filename)
                    if callable(extract_document)
                    else self.document_processor.extract_text(content, filename)
                )

            structured = extract_structured_document(
                source,
                filename=filename,
                document_type_hint=document_type_hint,
                category_hint=category_hint,
            )
            structured.setdefault("metadata", {})["source_hash"] = source_hash
            chunks = chunk_source(self.chunker, source)
            serializable_chunks = self._serialize_chunks(chunks)

            # Persist before Embedding/Qdrant. Any later Celery retry can reuse
            # the exact extracted text, chunk order and chunk metadata.
            self._write_processing_checkpoint(
                tenant_id=tenant_id,
                document_id=document_id,
                document_version=document_version,
                source_hash=source_hash,
                fingerprint=checkpoint_fingerprint,
                manifest=checkpoint_manifest,
                structured=structured,
                chunks=serializable_chunks,
            )
            chunks = serializable_chunks
        else:
            logger.info(
                "Ingestion extraction checkpoint hit: tenant_id=%s document_id=%s "
                "document_version=%s chunks=%d",
                tenant_id,
                document_id,
                document_version,
                len(checkpoint["chunks"]),
            )
            structured = checkpoint["structured"]
            chunks = checkpoint["chunks"]

        if not chunks:
            return {
                "document_id": document_id,
                "document_version": document_version,
                "tenant_id": tenant_id,
                "chunks": 0,
                "status": "skipped_empty_extraction",
            }

        vectors = self._embed_chunks(chunks, tenant_id)

        result = self.qdrant.upsert_chunks(
            document_id=document_id,
            document_version=document_version,
            tenant_id=tenant_id,
            chunks=chunks,
            vectors=vectors,
            document_metadata=self._document_metadata(
                event,
                structured,
                source_hash=source_hash,
            ),
            # Admin remains the publication authority. Keep this revision staged
            # until its approved publication workflow activates it.
            replace_document=False,
            publish=False,
        )

        write_structured_extraction_sidecar(
            self.storage,
            tenant_id=tenant_id,
            document_id=document_id,
            version_id=document_version,
            extraction=structured,
        )

        return {
            "document_id": result.document_id,
            "document_version": result.document_version,
            "tenant_id": result.tenant_id,
            "chunks": result.chunks_upserted,
            "status": "staged_pending_publication",
            "publication_status": "pending_admin_approval",
            "structured_extraction_status": "ready",
            "extracted_table_count": len(structured.get("tables") or []),
        }

    def _read_processing_checkpoint(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_version: str,
        source_hash: str,
        fingerprint: str,
    ) -> dict[str, Any] | None:
        key = _processing_checkpoint_object_key(
            tenant_id,
            document_id,
            document_version,
        )
        try:
            raw = self.storage.get_bytes(key)
        except Exception as exc:
            if _is_missing_storage_object(exc):
                return None
            raise

        try:
            checkpoint = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError(
                "Existing ingestion checkpoint is invalid; refusing to overwrite it"
            ) from None

        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("schema_version")
            != _EXTRACTION_CHECKPOINT_SCHEMA_VERSION
        ):
            raise ValueError(
                "Existing ingestion checkpoint has an unsupported schema version"
            )
        if checkpoint.get("source_hash") != source_hash:
            raise ValueError(
                "Immutable document version was reused with different source bytes; "
                "refusing to reuse its extraction checkpoint"
            )
        if checkpoint.get("fingerprint") != fingerprint:
            raise ValueError(
                "Ingestion checkpoint was created by a different parser/chunker "
                "configuration. Use a new document version or deliberately remove "
                "the checkpoint and its staging points before reprocessing."
            )

        structured = checkpoint.get("structured")
        chunks = checkpoint.get("chunks")
        if not isinstance(structured, dict) or not isinstance(chunks, list):
            raise ValueError("Existing ingestion checkpoint has an invalid payload")
        for chunk in chunks:
            if not isinstance(chunk, Mapping):
                raise ValueError("Existing ingestion checkpoint contains an invalid chunk")
            self._chunk_text(chunk)

        return {"structured": structured, "chunks": chunks}

    def _write_processing_checkpoint(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_version: str,
        source_hash: str,
        fingerprint: str,
        manifest: Mapping[str, Any],
        structured: Mapping[str, Any],
        chunks: Sequence[Mapping[str, Any]],
    ) -> str:
        key = _processing_checkpoint_object_key(
            tenant_id,
            document_id,
            document_version,
        )
        checkpoint = {
            "schema_version": _EXTRACTION_CHECKPOINT_SCHEMA_VERSION,
            "source_hash": source_hash,
            "fingerprint": fingerprint,
            "manifest": json_safe(dict(manifest)),
            "structured": json_safe(dict(structured)),
            "chunks": json_safe(list(chunks)),
        }
        payload = json.dumps(
            checkpoint,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(payload) > _EXTRACTION_CHECKPOINT_MAX_BYTES:
            raise ValueError(
                "Ingestion checkpoint exceeds the 64 MiB storage limit; "
                "refusing to continue without a durable extraction checkpoint"
            )

        # Recheck before writing. This also protects a redelivery from replacing
        # a checkpoint belonging to another immutable source/configuration.
        try:
            existing_raw = self.storage.get_bytes(key)
        except Exception as exc:
            if not _is_missing_storage_object(exc):
                raise
        else:
            try:
                existing = json.loads(existing_raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValueError(
                    "Existing ingestion checkpoint is invalid; refusing to overwrite it"
                ) from None
            if (
                not isinstance(existing, dict)
                or existing.get("schema_version")
                != _EXTRACTION_CHECKPOINT_SCHEMA_VERSION
            ):
                raise ValueError(
                    "Existing ingestion checkpoint has an unsupported schema version"
                )
            if existing.get("source_hash") != source_hash:
                raise ValueError(
                    "Immutable document version was reused with different source bytes"
                )
            if existing.get("fingerprint") != fingerprint:
                raise ValueError(
                    "An incompatible ingestion checkpoint already exists; "
                    "refusing to overwrite it"
                )
            # Another concurrent delivery may have completed the same checkpoint.
            return key

        self.storage.put_bytes(key, payload, "application/json")
        logger.info(
            "Persisted ingestion extraction checkpoint: tenant_id=%s "
            "document_id=%s document_version=%s chunks=%d bytes=%d",
            tenant_id,
            document_id,
            document_version,
            len(chunks),
            len(payload),
        )
        return key

    @classmethod
    def _serialize_chunks(cls, chunks: Sequence[Any]) -> list[dict[str, Any]]:
        """Convert supported chunk objects to JSON-safe mappings without losing metadata."""
        serialized: list[dict[str, Any]] = []
        for index, chunk in enumerate(chunks):
            if isinstance(chunk, str):
                value: Any = {"text": chunk}
            elif isinstance(chunk, Mapping):
                value = dict(chunk)
            elif is_dataclass(chunk):
                value = asdict(chunk)
            elif hasattr(chunk, "page_content"):
                value = {
                    "text": str(chunk.page_content),
                    "metadata": getattr(chunk, "metadata", {}) or {},
                }
            elif hasattr(chunk, "text"):
                value = {
                    "text": str(chunk.text),
                    "metadata": getattr(chunk, "metadata", {}) or {},
                }
            else:
                raise TypeError(
                    f"Unsupported chunk type at index {index}: {type(chunk).__name__}"
                )

            safe_value = json_safe(value)
            if not isinstance(safe_value, Mapping):
                raise TypeError(
                    f"Chunk at index {index} could not be serialized as an object"
                )
            normalized = dict(safe_value)
            cls._chunk_text(normalized)
            serialized.append(normalized)
        return serialized

    def _embed_chunks(
        self,
        chunks: Sequence[Any],
        tenant_id: str,
    ) -> list[list[float]]:
        texts = [self._chunk_text(chunk) for chunk in chunks]
        keys = [
            self.cache.document_embedding_key(
                tenant_id=tenant_id,
                text=text,
                model=self.model_name,
                model_version=self.model_version,
                instruction_version=self.instruction_version,
            )
            for text in texts
        ]
        unique_keys = list(dict.fromkeys(keys))
        cached = self.cache.get_embeddings(unique_keys)
        missing: dict[str, int] = {}
        for index, key in enumerate(keys):
            if key not in cached and key not in missing:
                missing[key] = index

        cache_hits = len(unique_keys) - len(missing)
        logger.info(
            "Document embedding cache: tenant_id=%s chunks=%d unique_chunks=%d "
            "hits=%d misses=%d cache_enabled=%s",
            tenant_id,
            len(keys),
            len(unique_keys),
            cache_hits,
            len(missing),
            self.cache.enabled,
        )

        if missing:
            missing_texts = [texts[index] for index in missing.values()]
            logger.info(
                "Requesting document embeddings: tenant_id=%s missing_chunks=%d",
                tenant_id,
                len(missing_texts),
            )
            vectors = self.model_client.embed_documents(missing_texts)
            try:
                vector_count = len(vectors)
            except TypeError:
                raise RuntimeError(
                    "Embedding service returned a non-sized vector collection"
                ) from None
            if vector_count != len(missing):
                raise RuntimeError(
                    "Embedding service returned an unexpected number of vectors: "
                    f"expected={len(missing)}, received={vector_count}"
                )

            new_values = dict(zip(missing, vectors, strict=True))
            self.cache.set_embeddings(
                new_values,
                ttl_seconds=self.cache.document_ttl_seconds,
            )
            cached.update(new_values)

        try:
            return [cached[key] for key in keys]
        except KeyError as exc:
            raise RuntimeError(
                "Embedding cache/model response did not provide every requested vector"
            ) from exc

    @staticmethod
    def _chunk_text(chunk: Any) -> str:
        if isinstance(chunk, str):
            text = chunk
        elif isinstance(chunk, Mapping):
            text = chunk.get(
                "text",
                chunk.get("page_content", chunk.get("content", "")),
            )
        else:
            text = getattr(
                chunk,
                "page_content",
                getattr(chunk, "text", ""),
            )
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Every chunk must contain non-empty text")
        return text

    @staticmethod
    def _document_metadata(
        event: Mapping[str, Any],
        structured: Mapping[str, Any] | None = None,
        *,
        source_hash: str | None = None,
    ) -> dict[str, Any]:
        fields = (
            "title", "document_type", "category", "issuer", "authority", "jurisdiction",
            "bank_id", "customer_id", "confidentiality", "access_scope", "allowed_roles",
            "allowed_user_ids", "is_current", "source_hash", "parser_name", "parser_version",
            "chunking_strategy", "chunker_version", "custom_metadata", "circular_number",
            "directive_number", "instruction_number", "reference_number", "regulation_number",
            "regulatory_scope", "authority_level", "amends_reference_number",
            "supersedes_reference_numbers", "related_reference_numbers",
            "regulatory_relation_review_status", "scope_source", "scope_confidence",
            "classification_review_required", "effective_date", "issue_date", "expiry_date",
            "financial_period", "fiscal_year",
        )
        metadata = {key: event[key] for key in fields if key in event}
        if source_hash and not metadata.get("source_hash"):
            metadata["source_hash"] = source_hash
        extraction_metadata = dict((structured or {}).get("metadata") or {})
        for key in (
            "issuer", "authority", "jurisdiction", "regulation_number", "circular_number",
            "effective_date", "issue_date", "expiry_date", "regulatory_scope",
            "authority_level", "reference_number", "amends_reference_number",
            "supersedes_reference_numbers", "related_reference_numbers",
            "regulatory_relations", "regulatory_relation_review_status",
            "scope_source", "scope_confidence",
        ):
            existing_value = metadata.get(key)
            missing_value = (
                existing_value is None
                or existing_value == ""
                or existing_value == "unknown"
                or existing_value == []
                or (
                    key == "regulatory_relation_review_status"
                    and existing_value == "none"
                )
            )
            if missing_value and extraction_metadata.get(key) is not None:
                metadata[key] = extraction_metadata[key]

        classification = (structured or {}).get("classification") or {}
        if classification.get("document_type"):
            upload_hint = metadata.get("document_type")
            if (
                upload_hint not in {None, "", "unknown"}
                and upload_hint != classification["document_type"]
            ):
                custom_metadata = metadata.get("custom_metadata")
                custom_metadata = (
                    dict(custom_metadata)
                    if isinstance(custom_metadata, Mapping)
                    else {}
                )
                custom_metadata["upload_document_type_hint"] = upload_hint
                metadata["custom_metadata"] = custom_metadata
            metadata["document_type"] = classification["document_type"]

        if classification:
            metadata["scope_source"] = classification.get("scope_source")
            metadata["scope_confidence"] = classification.get(
                "scope_confidence", 0.0
            )
            metadata["classification_review_required"] = bool(
                classification.get("review_required", True)
            )

        supplied_custom = metadata.get("custom_metadata")
        custom_metadata = (
            dict(supplied_custom)
            if isinstance(supplied_custom, Mapping)
            else {}
        )
        if structured:
            custom_metadata["structured_extraction"] = {
                "schema_version": structured.get("schema_version"),
                "classification": structured.get("classification"),
                "regulatory_metadata": {
                    key: extraction_metadata.get(key)
                    for key in (
                        "issuer", "authority", "regulation_number", "reference_number",
                        "circular_number", "regulatory_scope", "authority_level",
                        "amends_reference_number", "supersedes_reference_numbers",
                        "related_reference_numbers", "regulatory_relation_review_status",
                        "issue_date", "effective_date", "expiry_date", "date_calendar",
                    )
                    if extraction_metadata.get(key) is not None
                },
                "table_count": len(structured.get("tables") or []),
                "clause_count": len(structured.get("clauses") or []),
                "extracted_text_sha256": structured.get("extracted_text_sha256"),
                "extracted_text_truncated": structured.get(
                    "extracted_text_truncated", False
                ),
            }
        if custom_metadata:
            metadata["custom_metadata"] = custom_metadata

        metadata.update({
            "original_filename": event.get("filename"),
            "object_name": event.get("object_name"),
            "mime_type": event.get("content_type"),
            "file_extension": event.get("extension"),
            "embedding_model": os.getenv(
                "RAG_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"
            ),
            "embedding_version": os.getenv(
                "RAG_EMBEDDING_MODEL_VERSION", "qwen3-embedding-0.6b-v1"
            ),
            "embedding_dimension": int(
                os.getenv("RAG_EMBEDDING_DIMENSION", "1024")
            ),
        })
        return json_safe(metadata)

    def close(self) -> None:
        for resource in (self.qdrant, self.model_client, self.cache, self.storage):
            close = getattr(resource, "close", None)
            if callable(close):
                close()
