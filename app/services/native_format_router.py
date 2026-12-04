from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

NATIVE_DOCLING_SUFFIXES = frozenset({".txt", ".md", ".csv", ".docx", ".xlsx", ".pptx"})


@lru_cache(maxsize=1)
def _build_native_converter() -> Any:
    """Use Docling's built-in format-specific pipelines for non-PDF/image files."""
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


def extract_native_document(content: bytes, filename: str) -> Any:
    """Convert native formats to DoclingDocument; reject partial/failed parses."""
    if not content:
        raise ValueError("Uploaded document is empty.")
    suffix = Path(filename).suffix.lower()
    if suffix not in NATIVE_DOCLING_SUFFIXES:
        raise ValueError(f"Unsupported native Docling format: {suffix}")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        temporary.write(content)
        temporary_path = temporary.name

    try:
        result = _build_native_converter().convert(temporary_path)
        status = getattr(result, "status", None)
        status_name = getattr(status, "name", str(status).rsplit(".", 1)[-1]).upper()
        if status_name != "SUCCESS":
            raise RuntimeError(
                "Docling native conversion was not fully successful: "
                f"filename={Path(filename).name}, status={status_name}, "
                f"errors={getattr(result, 'errors', None)}"
            )
        document = getattr(result, "document", None)
        if document is None:
            raise RuntimeError(f"Docling native conversion returned no document: {Path(filename).name}")
        return document
    finally:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
