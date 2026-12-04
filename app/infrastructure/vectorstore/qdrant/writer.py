from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from typing import Any

from qdrant_client import models

from rag_common.qdrant.base import QdrantBase
from rag_common.qdrant.schemas import UpsertResult
from rag_common.qdrant.text_utils import json_safe, normalize_for_lexical_search_v2
from rag_common.qdrant.language_utils import detect_text_language, normalize_language_code

logger = logging.getLogger(__name__)

# Document-level fields are intentionally broad enough for bank/regulatory,
# corporate-financial, scientific, personal and general-purpose documents.
DOCUMENT_METADATA_FIELDS = frozenset(
    {
        "title",
        "document_type",
        "category",
        "subcategory",
        "issuer",
        "authority",
        "publisher",
        "source_system",
        "source_uri",
        "original_filename",
        "object_name",
        "mime_type",
        "file_extension",
        "language",
        "country",
        "jurisdiction",
        "regulatory_scope",
        "authority_level",
        "amends_reference_number",
        "supersedes_reference_numbers",
        "related_reference_numbers",
        "regulatory_relation_review_status",
        "scope_source",
        "scope_confidence",
        "classification_review_required",
        "bank_id",
        "organization_id",
        "customer_id",
        "department",
        "branch",
        "regulation_number",
        "circular_number",
        "directive_number",
        "instruction_number",
        "reference_number",
        "issue_date",
        "effective_date",
        "expiry_date",
        "document_version_label",
        "document_status",
        "is_current",
        "supersedes_doc_ids",
        "amendment_of",
        "product",
        "account_type",
        "facility_type",
        "currency",
        "financial_period",
        "fiscal_year",
        "company_name",
        "company_registration_number",
        "accounting_standard",
        "statement_type",
        "report_type",
        "consolidation_scope",
        "collateral_type",
        "interest_rate_type",
        "legal_basis",
        "related_document_ids",
        "source_page_count",
        "source_file_size",
        "ocr_confidence",
        "author",
        "authors",
        "tags",
        "keywords",
        "entities",
        "confidentiality",
        "access_scope",
        "allowed_roles",
        "allowed_user_ids",
        "ingestion_source",
        "source_hash",
        "parser_name",
        "parser_version",
        "chunking_strategy",
        "chunker_version",
        "embedding_model",
        "embedding_dimension",
        "embedding_version",
        "created_at",
        "updated_at",
    }
)

CHUNK_METADATA_FIELDS = frozenset(
    {
        "page_start",
        "page_end",
        "page_numbers",
        "section_heading",
        "section_path",
        "chunk_type",
        "table_id",
        "table_caption",
        "table_headers",
        "row_label",
        "row_start",
        "row_end",
        "char_start",
        "char_end",
        "token_count",
        "language",
        "source_locator",
        "paragraph_index",
        "sheet_name",
        "slide_number",
    }
)

_RESERVED_METADATA_FIELDS = frozenset(
    {
        "id",
        "tenant_id",
        "doc_id",
        "doc_version",
        "chunk_id",
        "chunk_index",
        "chunk_count",
        "text",
        "search_text",
        "ingestion_status",
        "schema_version",
        "ingested_at",
        "previous_chunk_id",
        "next_chunk_id",
    }
)




class QdrantIngestionStore(QdrantBase):
    """Write-side Qdrant adapter. Only the ingestion service should use this class."""

    def ensure_collection(self) -> None:
        """Create collection + payload indexes, or validate an existing collection."""
        collection = self.config.collection_name
        if not self.client.collection_exists(collection):
            try:
                distance = getattr(models.Distance, self.config.distance.upper(), None)
                if distance is None:
                    raise ValueError(f"Unsupported Qdrant distance: {self.config.distance}")
                self.client.create_collection(
                    collection_name=collection,
                    vectors_config={
                        self.config.dense_vector_name: models.VectorParams(
                            size=self.config.dense_vector_size,
                            distance=distance,
                        )
                    },
                    hnsw_config=models.HnswConfigDiff(
                        m=self.config.hnsw_m,
                        payload_m=self.config.hnsw_payload_m,
                        ef_construct=self.config.hnsw_ef_construct,
                    ),
                    on_disk_payload=self.config.on_disk_payload,
                )
            except Exception:
                # Handle concurrent worker startup: suppress only if another
                # process successfully created the collection in the meantime.
                if not self.client.collection_exists(collection):
                    raise

        collection_info = self.client.get_collection(collection)
        self._validate_dense_vector_config(collection_info)
        self._warn_if_hnsw_config_differs(collection_info)
        if self.config.ensure_indexes_on_startup:
            self.ensure_payload_indexes()

    def _warn_if_hnsw_config_differs(self, info: Any) -> None:
        """Warn rather than mutating an existing collection's HNSW topology."""
        hnsw = getattr(getattr(info, "config", None), "hnsw_config", None)
        if hnsw is None:
            return
        for field_name, expected in (
            ("m", self.config.hnsw_m),
            ("payload_m", self.config.hnsw_payload_m),
            ("ef_construct", self.config.hnsw_ef_construct),
        ):
            actual = getattr(hnsw, field_name, None)
            if actual is not None and actual != expected:
                logger.warning(
                    "Existing Qdrant collection %s has hnsw_config.%s=%s, "
                    "while environment config requests %s. Existing collections "
                    "are not altered by ensure_collection(); plan an explicit "
                    "migration/rebuild if this difference is unintended.",
                    self.config.collection_name,
                    field_name,
                    actual,
                    expected,
                )

    def ensure_payload_indexes(self) -> None:
        collection = self.config.collection_name

        tenant_schema = models.KeywordIndexParams(
            type=models.KeywordIndexType.KEYWORD,
            is_tenant=self.config.enable_tenant_index_optimization,
        )
        self.client.create_payload_index(
            collection_name=collection,
            field_name=self.config.tenant_field,
            field_schema=tenant_schema,
            wait=True,
        )

        self.client.create_payload_index(
            collection_name=collection,
            field_name=self.config.text_index_field,
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                lowercase=True,
                scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
            ),
            wait=True,
        )

        for field_name in self.config.keyword_index_fields:
            self.client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        for field_name in self.config.datetime_index_fields:
            self.client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.DATETIME,
                wait=True,
            )
        for field_name in self.config.integer_index_fields:
            self.client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.INTEGER,
                wait=True,
            )
        for field_name in self.config.bool_index_fields:
            self.client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.BOOL,
                wait=True,
            )

    def upsert_chunks(
        self,
        *,
        document_id: str,
        chunks: Sequence[Any],
        vectors: Sequence[Any],
        tenant_id: str | None = None,
        document_metadata: Mapping[str, Any] | None = None,
        chunk_metadata: Sequence[Mapping[str, Any] | None] | None = None,
        document_version: str | None = None,
        replace_document: bool = True,
        publish: bool = True,
    ) -> UpsertResult:
        """Upload a complete revision and optionally publish it.

        Points are uploaded as `staging` and counted before this method returns.
        When ``publish=False``, the Admin service remains the publication
        authority and the revision stays invisible to retrieval until
        ``publish_document_version`` is called.
        Empty extraction is a no-op by design: it never deletes a previous good
        revision. Call `delete_document()` explicitly for an intentional delete.
        """
        if not document_id or not str(document_id).strip():
            raise ValueError("document_id is required")
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks/vectors length mismatch: {len(chunks)} != {len(vectors)}")
        if chunk_metadata is not None and len(chunk_metadata) != len(chunks):
            raise ValueError("chunk_metadata length must match chunks length")

        actual_tenant = self._resolve_tenant(tenant_id, allow_shared=True)
        doc_meta = dict(document_metadata or {})
        chunk_infos: list[tuple[str, dict[str, Any]]] = []

        for index, chunk in enumerate(chunks):
            text, embedded_chunk_metadata = self._extract_chunk(chunk)
            if not text.strip():
                raise ValueError(f"Chunk at index {index} is empty")
            extra_chunk_meta = dict(chunk_metadata[index] or {}) if chunk_metadata else {}
            embedded_chunk_metadata.update(extra_chunk_meta)
            chunk_infos.append((text, embedded_chunk_metadata))

        version = str(document_version or self._derive_document_version(chunk_infos, doc_meta))

        if not chunk_infos:
            return UpsertResult(
                document_id=str(document_id),
                document_version=version,
                tenant_id=actual_tenant,
                chunks_upserted=0,
                points_deleted=0,
                skipped_empty=True,
            )

        # Validate and normalize each vector exactly once. When callers already
        # provide Python float lists, _validate_vector reuses the list instead
        # of making a second full copy.
        validated_vectors = [
            self._validate_vector(vector, index) for index, vector in enumerate(vectors)
        ]

        point_ids = [
            self._make_point_id(
                tenant_id=actual_tenant,
                document_id=str(document_id),
                document_version=version,
                chunk_index=index,
                text=text,
            )
            for index, (text, _) in enumerate(chunk_infos)
        ]
        now = datetime.now(timezone.utc).isoformat()

        def point_stream():
            # Generator keeps PointStruct creation lazy; upload_points performs
            # bounded batching and retries instead of materializing all points.
            for index, (text, chunk_meta) in enumerate(chunk_infos):
                payload = self._build_payload(
                    tenant_id=actual_tenant,
                    document_id=str(document_id),
                    document_version=version,
                    chunk_id=point_ids[index],
                    chunk_index=index,
                    chunk_count=len(chunk_infos),
                    text=text,
                    document_metadata=doc_meta,
                    chunk_metadata=chunk_meta,
                    ingested_at=now,
                    ingestion_status="staging",
                    previous_chunk_id=point_ids[index - 1] if index > 0 else None,
                    next_chunk_id=point_ids[index + 1] if index + 1 < len(point_ids) else None,
                )
                yield models.PointStruct(
                    id=point_ids[index],
                    vector={self.config.dense_vector_name: validated_vectors[index]},
                    payload=payload,
                )

        # upload_points provides lazy batching + retry support. Start with one
        # upload worker: Celery already parallelizes documents across processes.
        # Increase upload_parallelism only after measuring Qdrant CPU/disk/network.
        self.client.upload_points(
            collection_name=self.config.collection_name,
            points=point_stream(),
            batch_size=self.config.batch_size,
            parallel=self.config.upload_parallelism,
            max_retries=self.config.upload_max_retries,
            wait=False,
        )

        # wait=False means the upload API has accepted the operations, not that
        # all points are query-visible. Poll an exact, indexed count before publish.
        staging_filter = self._document_version_filter(
            tenant_id=actual_tenant,
            document_id=str(document_id),
            document_version=version,
            ingestion_status="staging",
        )
        self._wait_for_version_count(
            qdrant_filter=staging_filter,
            expected_count=len(point_ids),
            status_label="staging",
        )

        if publish:
            self.publish_document_version(
                document_id=str(document_id),
                document_version=version,
                tenant_id=actual_tenant,
                expected_chunks=len(point_ids),
                replace_document=replace_document,
            )

        deleted_count: int | None = 0
        if publish and replace_document:
            old_version_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key=self.config.tenant_field,
                        match=models.MatchValue(value=actual_tenant),
                    ),
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=str(document_id)),
                    ),
                ],
                must_not=[
                    models.FieldCondition(
                        key="doc_version",
                        match=models.MatchValue(value=version),
                    )
                ],
            )
            self.client.delete(
                collection_name=self.config.collection_name,
                points_selector=models.FilterSelector(filter=old_version_filter),
                wait=True,
            )
            deleted_count = None

        return UpsertResult(
            document_id=str(document_id),
            document_version=version,
            tenant_id=actual_tenant,
            chunks_upserted=len(point_ids),
            points_deleted=deleted_count,
        )

    def publish_document_version(
        self,
        *,
        document_id: str,
        document_version: str,
        tenant_id: str | None = None,
        expected_chunks: int | None = None,
        replace_document: bool = True,
    ) -> None:
        """Activate a previously staged version after Admin approval.

        The exact count is checked before and after the status transition. When
        replacing, older active revisions are archived only after the new
        revision is confirmed active; they are not physically deleted here.
        """
        actual_tenant = self._resolve_tenant(tenant_id, allow_shared=True)
        staging_filter = self._document_version_filter(
            tenant_id=actual_tenant,
            document_id=str(document_id),
            document_version=str(document_version),
            ingestion_status="staging",
        )
        active_filter = self._document_version_filter(
            tenant_id=actual_tenant,
            document_id=str(document_id),
            document_version=str(document_version),
            ingestion_status="active",
        )
        target_count = expected_chunks
        if target_count is None:
            result = self.client.count(
                collection_name=self.config.collection_name,
                count_filter=staging_filter,
                exact=True,
            )
            target_count = int(result.count)
        if target_count <= 0:
            raise ValueError("Cannot publish an empty or missing staged document version")

        self._wait_for_version_count(
            qdrant_filter=staging_filter,
            expected_count=target_count,
            status_label="staging",
        )
        self.client.set_payload(
            collection_name=self.config.collection_name,
            payload={"ingestion_status": "active"},
            points=models.FilterSelector(filter=staging_filter),
            wait=True,
        )
        self._wait_for_version_count(
            qdrant_filter=active_filter,
            expected_count=target_count,
            status_label="active",
        )

        if replace_document:
            old_active_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key=self.config.tenant_field,
                        match=models.MatchValue(value=actual_tenant),
                    ),
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=str(document_id)),
                    ),
                    models.FieldCondition(
                        key="ingestion_status",
                        match=models.MatchValue(value="active"),
                    ),
                ],
                must_not=[
                    models.FieldCondition(
                        key="doc_version",
                        match=models.MatchValue(value=str(document_version)),
                    )
                ],
            )
            self.client.set_payload(
                collection_name=self.config.collection_name,
                payload={"ingestion_status": "archived"},
                points=models.FilterSelector(filter=old_active_filter),
                wait=True,
            )

    def _document_version_filter(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_version: str,
        ingestion_status: str,
    ) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key=self.config.tenant_field,
                    match=models.MatchValue(value=tenant_id),
                ),
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=document_id),
                ),
                models.FieldCondition(
                    key="doc_version",
                    match=models.MatchValue(value=document_version),
                ),
                models.FieldCondition(
                    key="ingestion_status",
                    match=models.MatchValue(value=ingestion_status),
                ),
            ]
        )

    def _wait_for_version_count(
        self,
        *,
        qdrant_filter: models.Filter,
        expected_count: int,
        status_label: str,
    ) -> None:
        deadline = time.monotonic() + self.config.staging_wait_timeout_seconds
        poll_delay = self.config.staging_poll_interval_seconds
        while True:
            result = self.client.count(
                collection_name=self.config.collection_name,
                count_filter=qdrant_filter,
                exact=True,
            )
            actual_count = int(result.count)
            if actual_count == expected_count:
                return
            if actual_count > expected_count:
                raise RuntimeError(
                    f"Expected {expected_count} {status_label} points for the document "
                    f"revision, found {actual_count}. Check that document_version is "
                    "immutable and is not reused for changed content."
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for {expected_count} {status_label} points; "
                    f"Qdrant currently reports {actual_count}. The revision was not "
                    "published/deleted; inspect and clean up its staging points."
                )
            remaining = deadline - time.monotonic()
            time.sleep(min(poll_delay, max(remaining, 0.0)))
            # Avoid a tight count loop when the Qdrant write queue is under load.
            poll_delay = min(poll_delay * 1.5, 2.0)

    def delete_document(self, *, document_id: str, tenant_id: str | None = None) -> None:
        """Delete all versions/chunks for one document inside one tenant."""
        actual_tenant = self._resolve_tenant(tenant_id, allow_shared=True)
        qdrant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key=self.config.tenant_field,
                    match=models.MatchValue(value=actual_tenant),
                ),
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=str(document_id)),
                ),
            ]
        )
        self.client.delete(
            collection_name=self.config.collection_name,
            points_selector=models.FilterSelector(filter=qdrant_filter),
            wait=True,
        )

    def count_document(self, *, document_id: str, tenant_id: str | None = None) -> int:
        actual_tenant = self._resolve_tenant(tenant_id, allow_shared=True)
        qdrant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key=self.config.tenant_field,
                    match=models.MatchValue(value=actual_tenant),
                ),
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=str(document_id)),
                ),
                models.FieldCondition(
                    key="ingestion_status",
                    match=models.MatchValue(value="active"),
                ),
            ]
        )
        result = self.client.count(
            collection_name=self.config.collection_name,
            count_filter=qdrant_filter,
            exact=True,
        )
        return int(result.count)

    @staticmethod
    def _extract_chunk(chunk: Any) -> tuple[str, dict[str, Any]]:
        if isinstance(chunk, str):
            return chunk, {}
        if isinstance(chunk, Mapping):
            text = chunk.get("text", chunk.get("page_content", chunk.get("content")))
            if text is None:
                raise ValueError("Chunk mapping must include text/page_content/content")
            metadata = {k: v for k, v in chunk.items() if k not in {"text", "page_content", "content"}}
            nested = metadata.pop("metadata", None)
            if isinstance(nested, Mapping):
                metadata.update(nested)
            return str(text), metadata
        if hasattr(chunk, "page_content"):
            text = str(chunk.page_content)
            metadata = getattr(chunk, "metadata", {}) or {}
            return text, dict(metadata) if isinstance(metadata, Mapping) else {}
        if hasattr(chunk, "text"):
            text = str(chunk.text)
            metadata = getattr(chunk, "metadata", {}) or {}
            return text, dict(metadata) if isinstance(metadata, Mapping) else {}
        if is_dataclass(chunk):
            raw = asdict(chunk)
            text = raw.pop("text", raw.pop("content", None))
            if text is not None:
                nested = raw.pop("metadata", None)
                if isinstance(nested, Mapping):
                    raw.update(nested)
                return str(text), raw
        raise TypeError(
            "Unsupported chunk type. Use str, mapping with a text/content key, "
            "LangChain Document, or an object with a .text attribute."
        )

    def _build_payload(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_version: str,
        chunk_id: str,
        chunk_index: int,
        chunk_count: int,
        text: str,
        document_metadata: Mapping[str, Any],
        chunk_metadata: Mapping[str, Any],
        ingested_at: str,
        ingestion_status: str,
        previous_chunk_id: str | None,
        next_chunk_id: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.PAYLOAD_SCHEMA_VERSION,
            self.config.tenant_field: tenant_id,
            "doc_id": document_id,
            "doc_version": document_version,
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "chunk_count": chunk_count,
            "text": text,
            self.config.text_index_field: normalize_for_lexical_search_v2(
                self._compose_lexical_text(text, document_metadata, chunk_metadata)
            ),
            "ingestion_status": ingestion_status,
            "ingested_at": ingested_at,
        }
        list_valued_document_fields = {
            "allowed_roles",
            "allowed_user_ids",
            "authors",
            "entities",
            "keywords",
            "related_document_ids",
            "supersedes_doc_ids",
            "supersedes_reference_numbers",
            "related_reference_numbers",
            "tags",
        }
        for key in DOCUMENT_METADATA_FIELDS:
            value = document_metadata.get(key)
            if value is not None and key not in _RESERVED_METADATA_FIELDS:
                if key in list_valued_document_fields and isinstance(value, str):
                    value = [value]
                payload[key] = json_safe(value)

        for key in CHUNK_METADATA_FIELDS:
            value = chunk_metadata.get(key)
            if value is not None and key not in _RESERVED_METADATA_FIELDS:
                payload[key] = json_safe(value)

        # Language belongs to the chunk, not only the document: a single file
        # can contain Persian and English passages. Explicit chunk metadata wins,
        # then high-confidence script detection, then document-level metadata.
        language = (
            normalize_language_code(chunk_metadata.get("language"))
            or detect_text_language(text)
            or normalize_language_code(document_metadata.get("language"))
        )
        if language is not None:
            payload["language"] = language
        else:
            payload.pop("language", None)

        # Keep arbitrary domain-specific metadata without creating a new
        # collection schema for every customer or document family. Explicit
        # custom_metadata wins; other unrecognized top-level fields are retained.
        custom_metadata: dict[str, Any] = {}
        supplied_custom = document_metadata.get("custom_metadata") or document_metadata.get("metadata")
        if isinstance(supplied_custom, Mapping):
            custom_metadata.update(supplied_custom)
        known_document_fields = DOCUMENT_METADATA_FIELDS | _RESERVED_METADATA_FIELDS | {
            "custom_metadata", "metadata"
        }
        for key, value in document_metadata.items():
            if key not in known_document_fields and value is not None:
                custom_metadata.setdefault(key, value)
        if custom_metadata:
            payload["custom_metadata"] = json_safe(custom_metadata)

        # Preserve unrecognized per-chunk fields under chunk_metadata.
        extra_chunk_fields = {
            key: value
            for key, value in chunk_metadata.items()
            if key not in CHUNK_METADATA_FIELDS and key not in _RESERVED_METADATA_FIELDS
        }
        if extra_chunk_fields:
            payload["chunk_metadata"] = json_safe(extra_chunk_fields)

        if previous_chunk_id:
            payload["previous_chunk_id"] = previous_chunk_id
        if next_chunk_id:
            payload["next_chunk_id"] = next_chunk_id
        return payload

    @staticmethod
    def _compose_lexical_text(
        text: str,
        document_metadata: Mapping[str, Any],
        chunk_metadata: Mapping[str, Any],
    ) -> str:
        """Add high-value document identifiers/headings to the BM25 field."""
        fields = (
            "title",
            "document_type",
            "category",
            "issuer",
            "authority",
            "regulatory_scope",
            "authority_level",
            "regulation_number",
            "circular_number",
            "directive_number",
            "instruction_number",
            "reference_number",
            "amends_reference_number",
            "supersedes_reference_numbers",
            "related_reference_numbers",
            "company_name",
            "product",
            "tags",
            "keywords",
        )
        parts: list[str] = []
        for key in fields:
            value = document_metadata.get(key)
            if value is not None:
                if isinstance(value, (list, tuple, set)):
                    parts.extend(str(item) for item in value if item is not None)
                else:
                    parts.append(str(value))
        for key in ("section_heading", "section_path", "table_caption", "row_label"):
            value = chunk_metadata.get(key)
            if value is not None:
                if isinstance(value, (list, tuple, set)):
                    parts.extend(str(item) for item in value if item is not None)
                else:
                    parts.append(str(value))
        parts.append(text)
        # Keep order while avoiding repeated headings and duplicate text.
        return "\n".join(dict.fromkeys(part.strip() for part in parts if part and str(part).strip()))

    @staticmethod
    def _derive_document_version(
        chunk_infos: Sequence[tuple[str, Mapping[str, Any]]],
        document_metadata: Mapping[str, Any],
    ) -> str:
        """Build a stable revision key from extracted content and metadata."""
        volatile_or_pipeline_metadata = {
            "created_at",
            "updated_at",
            "ingested_at",
            "parser_name",
            "parser_version",
            "chunking_strategy",
            "chunker_version",
            "embedding_model",
            "embedding_version",
            "embedding_dimension",
            "ocr_confidence",
        }
        stable_metadata = {
            key: json_safe(value)
            for key, value in document_metadata.items()
            if key not in volatile_or_pipeline_metadata and value is not None
        }
        revision = {
            "document_metadata": stable_metadata,
            "chunks": [
                {"text": text, "metadata": json_safe(metadata)}
                for text, metadata in chunk_infos
            ],
        }
        canonical = json.dumps(
            revision,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return "sha256-" + hashlib.sha256(canonical).hexdigest()[:32]

    @staticmethod
    def _make_point_id(
        *, tenant_id: str, document_id: str, document_version: str, chunk_index: int, text: str
    ) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = f"rag:{tenant_id}:{document_id}:{document_version}:{chunk_index}:{digest}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, key))
