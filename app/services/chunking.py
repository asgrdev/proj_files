from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from typing import Any

from app.infrastructure.chunker.chunker import (
    AdvancedChunker,
    Chunk,
    get_chunker as _get_advanced_chunker,
)


def get_chunker(
    chunk_size: int = 400,
    overlap: int = 50,
    model_name: str = "gpt-4o",
    normalize_digits: bool = True,
) -> Any:
    """Return the built-in AdvancedChunker unless an explicit override is set.

    ``RAG_CHUNKER_FACTORY`` remains available for deployments that deliberately
    provide an external implementation. With the variable unset, Ingestion
    always uses the project's bundled, cached AdvancedChunker.
    """
    target = os.getenv("RAG_CHUNKER_FACTORY", "").strip()
    if target:
        if ":" not in target:
            raise RuntimeError(
                "RAG_CHUNKER_FACTORY must use MODULE:CALLABLE syntax, "
                "for example package.module:get_chunker"
            )
        module_name, attribute = target.split(":", 1)
        if not module_name.strip() or not attribute.strip():
            raise RuntimeError("RAG_CHUNKER_FACTORY contains an empty module or callable")
        factory = getattr(importlib.import_module(module_name), attribute)
        if not callable(factory):
            raise RuntimeError("RAG_CHUNKER_FACTORY target is not callable")
        return factory()

    return _get_advanced_chunker(
        chunk_size=chunk_size,
        overlap=overlap,
        model_name=model_name,
        normalize_digits=normalize_digits,
    )


def chunk_source(chunker: Any, source: Any) -> list[Any]:
    """Chunk a source and preserve metadata from structured Chunk objects.

    Older/custom chunkers exposing only ``chunk_text`` remain supported.
    AdvancedChunker returns dataclass Chunk values; map them to Qdrant writer
    records so section/page/type/token metadata is not lost at the adapter edge.
    """
    structured_chunk = getattr(chunker, "chunk", None)
    if callable(structured_chunk):
        produced = structured_chunk(source)
        normalized: list[Any] = []
        for item in produced:
            if isinstance(item, str):
                if not item.strip():
                    raise ValueError("Chunker returned an empty text chunk")
                normalized.append(item)
                continue
            if isinstance(item, Mapping):
                normalized.append(dict(item))
                continue
            text = getattr(item, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Chunker returned a chunk without non-empty text")
            raw_metadata = getattr(item, "metadata", None)
            metadata: dict[str, Any] = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
            headings = getattr(item, "headings", ()) or ()
            pages = getattr(item, "pages", ()) or ()
            kinds = getattr(item, "kinds", ()) or ()
            tokens = getattr(item, "tokens", None)
            if headings:
                metadata["section_path"] = list(headings)
                metadata["section_heading"] = str(headings[-1])
            if pages:
                page_numbers = sorted({int(page) for page in pages})
                metadata["page_numbers"] = page_numbers
                metadata["page_start"] = page_numbers[0]
                metadata["page_end"] = page_numbers[-1]
            if kinds:
                metadata["chunk_type"] = list(dict.fromkeys(str(kind) for kind in kinds))
            if tokens is not None:
                metadata["token_count"] = int(tokens)
            normalized.append({"text": text, **metadata})
        return normalized

    chunk_text = getattr(chunker, "chunk_text", None)
    if not callable(chunk_text):
        raise TypeError("Configured chunker must expose chunk() or chunk_text()")
    return list(chunk_text(text=source))


__all__ = ["AdvancedChunker", "Chunk", "chunk_source", "get_chunker"]
