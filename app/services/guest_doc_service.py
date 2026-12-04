from __future__ import annotations

import csv
import io
import logging
import os
import re
import stat
import zipfile
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
from anyio import to_process

from rag_common.clients import ModelServiceClient
from rag_common.guest_attachments import (
    GuestAttachmentStore,
    GuestAttachmentSizeLimitError,  # [ASYNC-GUEST] final Redis quota outcome
)

from app.services.chunking import chunk_source, get_chunker
from app.services.document_processor import DoclingDocumentProcessor


logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".txt", ".md", ".csv", ".docx", ".xlsx", ".pptx",".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}

_OFFICE_EXTENSIONS = {".docx", ".xlsx", ".pptx"}

_MAX_OFFICE_ENTRIES = 4_000
_MAX_OFFICE_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
_MAX_OFFICE_MEMBER_BYTES = 20 * 1024 * 1024
_MAX_COMPRESSION_RATIO = 200

_MAX_PDF_PAGES = 500
_MAX_PPTX_SLIDES = 500

_MAX_XLSX_SHEETS = 30
_MAX_XLSX_ROWS = 10_000
_MAX_XLSX_COLUMNS = 100
_MAX_XLSX_CELLS = 100_000


class GuestDocumentError(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 422,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code

    def __reduce__(self):
        return (
            type(self),
            (self.code, str(self), self.status_code),
        )


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc

    if value <= 0:
        raise RuntimeError(f"{name} must be positive")

    return value


@dataclass(frozen=True, slots=True)
class GuestDocumentSettings:
    max_upload_bytes: int = 10 * 1024 * 1024
    max_document_text_chars: int = 120_000
    max_document_chunks: int = 160

    attachment_ttl_seconds: int = 3600
    max_uploads_per_session: int = 5
    max_attachment_session_bytes: int = 20 * 1024 * 1024
    redis_prefix: str = "rag:public_chat"

    moderation_url: str | None = None
    moderation_api_key: str | None = None
    moderation_model: str = "omni-moderation-latest"

    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_version: str = "qwen3-embedding-0.6b-v1"
    embedding_dimension: int = 1024

    @classmethod
    def from_env(cls) -> "GuestDocumentSettings":
        return cls(
            max_upload_bytes=_positive_int(
                "PUBLIC_CHAT_MAX_UPLOAD_BYTES", 10 * 1024 * 1024
            ),
            max_document_text_chars=_positive_int(
                "PUBLIC_CHAT_MAX_DOCUMENT_TEXT_CHARS", 120_000
            ),
            max_document_chunks=_positive_int(
                "PUBLIC_CHAT_MAX_DOCUMENT_CHUNKS", 160
            ),
            attachment_ttl_seconds=_positive_int(
                "PUBLIC_CHAT_ATTACHMENT_TTL_SECONDS", 3600
            ),
            max_uploads_per_session=_positive_int(
                "PUBLIC_CHAT_MAX_UPLOADS_PER_SESSION", 5
            ),
            max_attachment_session_bytes=_positive_int(
                "PUBLIC_CHAT_MAX_ATTACHMENT_SESSION_BYTES",
                20 * 1024 * 1024,
            ),
            redis_prefix=os.getenv(
                "PUBLIC_CHAT_REDIS_PREFIX", "rag:public_chat"
            ).strip(),
            moderation_url=os.getenv(
                "PUBLIC_CHAT_MODERATION_URL", ""
            ).strip() or None,
            moderation_api_key=os.getenv(
                "PUBLIC_CHAT_MODERATION_API_KEY", ""
            ).strip() or None,
            moderation_model=os.getenv(
                "PUBLIC_CHAT_MODERATION_MODEL",
                "omni-moderation-latest",
            ).strip(),
            embedding_model=os.getenv(
                "RAG_EMBEDDING_MODEL",
                "Qwen/Qwen3-Embedding-0.6B",
            ),
            embedding_version=os.getenv(
                "RAG_EMBEDDING_MODEL_VERSION",
                "qwen3-embedding-0.6b-v1",
            ),
            embedding_dimension=_positive_int(
                "RAG_EMBEDDING_DIMENSION", 1024
            ),
        )


@lru_cache(maxsize=1)
def _get_document_processor() -> DoclingDocumentProcessor:
    return DoclingDocumentProcessor()


@lru_cache(maxsize=1)
def _get_guest_chunker() -> Any:
    return get_chunker()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    return str(value)


def _normalize_chunk(item: Any) -> dict[str, Any]:
    if isinstance(item, str):
        raw: Mapping[str, Any] = {"text": item}
    elif isinstance(item, Mapping):
        raw = item
    else:
        raise GuestDocumentError(
            "invalid_chunk",
            "The document processor returned an invalid chunk.",
        )

    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        raise GuestDocumentError(
            "invalid_chunk",
            "The document processor returned an empty chunk.",
        )

    pages = raw.get("page_numbers") or raw.get("pages") or []

    try:
        page_numbers = sorted({
            int(page) for page in pages if page is not None
        })
    except (TypeError, ValueError):
        page_numbers = []

    page = (
        raw.get("page")
        or raw.get("page_start")
        or (page_numbers[0] if page_numbers else None)
    )

    metadata = {
        key: _json_safe(value)
        for key, value in raw.items()
        if key not in {"text", "page", "embedding"}
    }

    return {
        "text": text,
        "page": page,
        "metadata": metadata,
    }


def _validate_office_archive(content: bytes, suffix: str) -> None:
    required_member = {
        ".docx": "word/document.xml",
        ".xlsx": "xl/workbook.xml",
        ".pptx": "ppt/presentation.xml",
    }[suffix]

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()

            if len(members) > _MAX_OFFICE_ENTRIES:
                raise GuestDocumentError(
                    "unsafe_office_archive",
                    "The Office document contains too many internal files.",
                    413,
                )

            names = {item.filename for item in members}

            if required_member not in names:
                raise GuestDocumentError(
                    "invalid_office_archive",
                    "The uploaded Office document is invalid.",
                )

            total_uncompressed = 0

            for member in members:
                name = member.filename
                path = PurePosixPath(name)
                mode = member.external_attr >> 16

                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or "\\" in name
                    or stat.S_ISLNK(mode)
                ):
                    raise GuestDocumentError(
                        "unsafe_office_archive",
                        "The Office document contains an unsafe internal path.",
                    )

                if name.lower().endswith("vbaproject.bin"):
                    raise GuestDocumentError(
                        "unsupported_active_content",
                        "Office files containing VBA macros are not supported.",
                    )

                if member.file_size > _MAX_OFFICE_MEMBER_BYTES:
                    raise GuestDocumentError(
                        "unsafe_office_archive",
                        "An internal Office component is too large.",
                        413,
                    )

                total_uncompressed += member.file_size

                if total_uncompressed > _MAX_OFFICE_UNCOMPRESSED_BYTES:
                    raise GuestDocumentError(
                        "unsafe_office_archive",
                        "The expanded Office document exceeds the processing limit.",
                        413,
                    )

                if member.file_size and member.compress_size == 0:
                    raise GuestDocumentError(
                        "unsafe_office_archive",
                        "The Office document contains an invalid compressed component.",
                    )

                if (
                    member.compress_size
                    and member.file_size / member.compress_size
                    > _MAX_COMPRESSION_RATIO
                ):
                    raise GuestDocumentError(
                        "unsafe_office_archive",
                        "The Office document has an unsafe compression ratio.",
                        413,
                    )

            if suffix == ".pptx":
                slide_count = sum(
                    bool(re.fullmatch(
                        r"ppt/slides/slide\d+\.xml",
                        item.filename,
                    ))
                    for item in members
                )

                if slide_count > _MAX_PPTX_SLIDES:
                    raise GuestDocumentError(
                        "pptx_slide_limit",
                        "The presentation contains too many slides.",
                        413,
                    )

    except GuestDocumentError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        raise GuestDocumentError(
            "invalid_office_archive",
            "The Office document archive is invalid.",
        ) from exc


def _validate_pdf(content: bytes) -> None:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(content), strict=False)

        if reader.is_encrypted and reader.decrypt("") == 0:
            raise GuestDocumentError(
                "encrypted_pdf",
                "Password-protected PDFs are not supported.",
            )

        if len(reader.pages) > _MAX_PDF_PAGES:
            raise GuestDocumentError(
                "pdf_page_limit",
                "The PDF exceeds the maximum supported page count.",
                413,
            )

    except GuestDocumentError:
        raise
    except Exception as exc:
        raise GuestDocumentError(
            "invalid_pdf",
            "The uploaded PDF is invalid or cannot be opened.",
        ) from exc


def _validate_xlsx_dimensions(content: bytes) -> None:
    from openpyxl import load_workbook

    try:
        workbook = load_workbook(
            io.BytesIO(content),
            read_only=True,
            data_only=True,
        )

        try:
            if len(workbook.worksheets) > _MAX_XLSX_SHEETS:
                raise GuestDocumentError(
                    "xlsx_sheet_limit",
                    "The workbook contains too many worksheets.",
                    413,
                )

            for sheet in workbook.worksheets:
                rows = sheet.max_row
                columns = sheet.max_column

                if rows is None or columns is None:
                    raise GuestDocumentError(
                        "xlsx_cell_limit",
                        "The workbook dimensions cannot be validated.",
                        413,
                    )

                if (
                    rows > _MAX_XLSX_ROWS
                    or columns > _MAX_XLSX_COLUMNS
                    or rows * columns > _MAX_XLSX_CELLS
                ):
                    raise GuestDocumentError(
                        "xlsx_cell_limit",
                        "The workbook dimensions exceed the processing limit.",
                        413,
                    )

        finally:
            workbook.close()

    except GuestDocumentError:
        raise
    except Exception as exc:
        raise GuestDocumentError(
            "invalid_xlsx",
            "The uploaded workbook is invalid.",
        ) from exc


def _parse_csv(content: bytes) -> str:
    try:
        source = content.decode("utf-8-sig")
        rows = csv.reader(io.StringIO(source), strict=True)

        return "\n".join(
            " | ".join(cell.strip() for cell in row)
            for row in rows
        )

    except (UnicodeDecodeError, csv.Error) as exc:
        raise GuestDocumentError(
            "invalid_csv",
            "The CSV file must be valid UTF-8 CSV.",
        ) from exc


def _parse_and_chunk_guest_document(
    content: bytes,
    filename: str,
    max_chars: int,
) -> tuple[str, list[dict[str, Any]]]:
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise GuestDocumentError(
            "unsupported_file_type",
            "Supported files: PDF, TXT, MD, CSV, DOCX, XLSX and PPTX.",
            415,
        )

    if not content:
        raise GuestDocumentError(
            "empty_file",
            "The uploaded file is empty.",
            400,
        )

    if suffix in _OFFICE_EXTENSIONS:
        _validate_office_archive(content, suffix)

    if suffix == ".pdf":
        _validate_pdf(content)

    if suffix == ".xlsx":
        _validate_xlsx_dimensions(content)

    if suffix in {".txt", ".md"}:
        try:
            extracted_text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise GuestDocumentError(
                "invalid_text_encoding",
                "TXT and Markdown files must use UTF-8 encoding.",
            ) from exc

        source: Any = extracted_text

    elif suffix == ".csv":
        extracted_text = _parse_csv(content)
        source = extracted_text

    else:
        document = _get_document_processor().extract_document(
            content,
            filename,
        )
        extracted_text = document.export_to_markdown()
        source = document

    if not isinstance(extracted_text, str) or not extracted_text.strip():
        raise GuestDocumentError(
            "no_extractable_text",
            "No usable text was found in the document.",
        )

    if len(extracted_text) > max_chars:
        raise GuestDocumentError(
            "document_text_too_large",
            "Extracted document text exceeds the configured limit.",
            413,
        )

    raw_chunks = chunk_source(_get_guest_chunker(), source)
    
    chunks = [
        _normalize_chunk(item)
        for item in raw_chunks
    ]
    if suffix in {".txt", ".md", ".csv"}:
      for chunk in chunks:
          if chunk["page"] is None:
             chunk["page"] = 1
             
    if not chunks:
        raise GuestDocumentError(
            "no_extractable_text",
            "The document did not produce any usable chunks.",
        )

    return extracted_text, chunks


class GuestDocumentService:
    """Parse, moderate, embed and temporarily store one guest document."""

    def __init__(
        self,
        *,
        redis: Any,
        model_client: ModelServiceClient,
        settings: GuestDocumentSettings,
        attachments: Any | None = None,
    ) -> None:
        self.redis = redis
        self.model_client = model_client
        self.settings = settings

        self.attachments = attachments or GuestAttachmentStore(
            redis,
            prefix=settings.redis_prefix,
            ttl_seconds=settings.attachment_ttl_seconds,
            max_files=settings.max_uploads_per_session,
            max_session_bytes=settings.max_attachment_session_bytes,
            embedding_model=settings.embedding_model,
            embedding_version=settings.embedding_version,
        )

    async def process_upload(
        self,
        *,
        content: bytes,
        filename: str,
        session_hash: str,
    ) -> dict[str, Any]:
        if not content:
            raise GuestDocumentError(
                "empty_file",
                "The uploaded file is empty.",
                400,
            )

        if len(content) > self.settings.max_upload_bytes:
            raise GuestDocumentError(
                "file_too_large",
                "The file exceeds the guest upload size limit.",
                413,
            )

        try:
            extracted_text, chunks = await to_process.run_sync(
                _parse_and_chunk_guest_document,
                content,
                filename,
                self.settings.max_document_text_chars,
                cancellable=True,
            )
        except GuestDocumentError:
            raise
        except Exception as exc:
            logger.warning(
                "Guest document parsing failed (%s)",
                type(exc).__name__ , exc_info=True
            )
            raise GuestDocumentError(
                "document_parse_failed",
                "The document could not be processed.",
            ) from None

        if len(chunks) > self.settings.max_document_chunks:
            raise GuestDocumentError(
                "too_many_document_chunks",
                "The document contains too many chunks for a guest session.",
                413,
            )
            
        need_modetation = os.getenv("PUBLIC_CHAT_MODERATION_ACTIVE", "false").strip().lower() in {"1", "true", "yes", "on"}
        logger.info(f"PUBLIC_CHAT_MODERATION_ACTIVE: {need_modetation}")
        if(need_modetation):
            if await self._is_moderation_flagged(extracted_text):
                
                raise GuestDocumentError(
                    "content_not_allowed2",
                    "This document cannot be processed.",
                    422,
                )
            

        texts = [chunk["text"] for chunk in chunks]

        try:
            vectors = await self.model_client.aembed_documents(texts)
        except Exception as exc:
            logger.warning(
                "Guest document embedding failed (%s)",
                type(exc).__name__ , exc_info=True
            )
            raise GuestDocumentError(
                "embedding_unavailable",
                "The document could not be embedded.",
                503,
            ) from None

        if len(vectors) != len(chunks):
            raise GuestDocumentError(
                "embedding_unavailable",
                "The embedding service returned an invalid number of vectors.",
                503,
            )

        stored_chunks = []

        for chunk, vector in zip(chunks, vectors):
            if len(vector) != self.settings.embedding_dimension:
                raise GuestDocumentError(
                    "embedding_dimension_mismatch",
                    "The embedding service returned an unexpected vector dimension.",
                    503,
                )

            stored = {
                "text": chunk["text"],
                "page": chunk.get("page"),
                "embedding": vector,
                "metadata": chunk.get("metadata", {}),
            }
            stored_chunks.append(stored)

        try:
            return await self.attachments.add(
                session_hash=session_hash,
                filename=filename,
                chunks=stored_chunks,
            )
        except Exception:
            logger.warning(
                "Guest attachment Redis write failed",
                exc_info=True,
            )
            raise

    # [ASYNC-GUEST] Process a previously reserved (queued) attachment inside a
    # Celery worker. Unlike process_upload(), this method:
    #   - does NOT create a nested AnyIO process pool (Celery already isolates)
    #   - calls attachments.complete() to finalize the original reservation
    #   - maps GuestAttachmentSizeLimitError to a stable 413 outcome
    async def process_reserved_upload(
        self,
        *,
        content: bytes,
        filename: str,
        session_hash: str,
        attachment_id: str,
    ) -> dict[str, Any]:
        """Process an existing queued attachment inside a Celery worker."""
        if not content:
            raise GuestDocumentError(
                "empty_file",
                "The uploaded file is empty.",
                400,
            )

        if len(content) > self.settings.max_upload_bytes:
            raise GuestDocumentError(
                "file_too_large",
                "The file exceeds the guest upload size limit.",
                413,
            )

        # [ASYNC-GUEST] The Celery child process already isolates Docling.
        # Avoid creating a nested AnyIO process pool in the worker.
        try:
            extracted_text, chunks = _parse_and_chunk_guest_document(
                content,
                filename,
                self.settings.max_document_text_chars,
            )
        except GuestDocumentError:
            raise
        except Exception as exc:
            logger.warning(
                "Guest document parsing failed (%s)",
                type(exc).__name__,
                exc_info=True,
            )
            raise GuestDocumentError(
                "document_parse_failed",
                "The document could not be processed.",
            ) from None

        if len(chunks) > self.settings.max_document_chunks:
            raise GuestDocumentError(
                "too_many_document_chunks",
                "The document contains too many chunks for a guest session.",
                413,
            )

        # [ASYNC-GUEST] Preserve the existing feature flag. When the operator
        # intentionally disables moderation, no moderation HTTP call is made.
        moderation_enabled = (
            os.getenv("PUBLIC_CHAT_MODERATION_ACTIVE", "false").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if moderation_enabled and await self._is_moderation_flagged(extracted_text):
            raise GuestDocumentError(
                "content_not_allowed",
                "This document cannot be processed.",
                422,
            )

        texts = [chunk["text"] for chunk in chunks]

        try:
            vectors = await self.model_client.aembed_documents(texts)
        except Exception as exc:
            logger.warning(
                "Guest document embedding failed (%s)",
                type(exc).__name__,
                exc_info=True,
            )
            raise GuestDocumentError(
                "embedding_unavailable",
                "The document could not be embedded.",
                503,
            ) from None

        if len(vectors) != len(chunks):
            raise GuestDocumentError(
                "embedding_unavailable",
                "The embedding service returned an invalid number of vectors.",
                503,
            )

        stored_chunks: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, vectors):
            if len(vector) != self.settings.embedding_dimension:
                raise GuestDocumentError(
                    "embedding_dimension_mismatch",
                    "The embedding service returned an unexpected vector dimension.",
                    503,
                )

            stored_chunks.append({
                "text": chunk["text"],
                "page": chunk.get("page"),
                "embedding": vector,
                "metadata": chunk.get("metadata", {}),
            })

        # [ASYNC-GUEST] Complete the original reservation with the same ID.
        try:
            return await self.attachments.complete(
                session_hash=session_hash,
                attachment_id=attachment_id,
                filename=filename,
                chunks=stored_chunks,
            )
        except GuestAttachmentSizeLimitError:
            raise GuestDocumentError(
                "attachment_storage_limit",
                "The uploaded files exceed the temporary storage limit for this guest session.",
                413,
            ) from None

    async def _is_moderation_flagged(self, text: str) -> bool:
        settings = self.settings

        if not settings.moderation_url:
            raise GuestDocumentError(
                "moderation_unavailable1",
                "Document moderation is not configured.",
                503,
            )

        headers = {"Content-Type": "application/json"}

        if settings.moderation_api_key:
            headers["Authorization"] = (
                f"Bearer {settings.moderation_api_key}"
            )

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(8.0, connect=3.0),
                trust_env=False,
                follow_redirects=False,
            ) as client:
                async with client.stream(
                    "POST",
                    settings.moderation_url,
                    headers=headers,
                    json={
                        "model": settings.moderation_model,
                        "input": text,
                    },
                ) as response:
                    response.raise_for_status()

                    content_length = int(
                        response.headers.get("content-length", "0") or 0
                    )

                    if content_length > 262_144:
                        raise ValueError("Moderation response is too large")

                    body = bytearray()

                    async for part in response.aiter_bytes(
                        chunk_size=8192
                    ):
                        body.extend(part)

                        if len(body) > 262_144:
                            raise ValueError(
                                "Moderation response is too large"
                            )

            payload = json.loads(body)            
            flagged = payload["results"][0]["flagged"]

            if not isinstance(flagged, bool):
                raise ValueError("Invalid moderation response")

            return flagged

        except Exception as exc:
            logger.warning(
                "Guest document moderation failed (%s)",
                type(exc).__name__ , exc_info=True
            )
            raise GuestDocumentError(
                "moderation_unavailable1s",
                "The document could not be checked for safety.",
                503,
            ) from None

    async def aclose(self) -> None:
        close = getattr(self.model_client, "close", None)
        if callable(close):
            close()

        aclose = getattr(self.redis, "aclose", None)
        if callable(aclose):
            await aclose()