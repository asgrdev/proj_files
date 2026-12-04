"""Built-in structure-aware document chunking for Ingestion."""

from .chunk import Chunk
from .chunker import AdvancedChunker, get_chunker

__all__ = ["AdvancedChunker", "Chunk", "get_chunker"]
