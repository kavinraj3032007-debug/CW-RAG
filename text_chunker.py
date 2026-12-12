"""Overlapping text chunking with source metadata preservation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from document_loader import DocumentSegment


class ChunkingError(ValueError):
    """Raised when chunking configuration is invalid."""


@dataclass(frozen=True)
class TextChunk:
    """A single chunk of document text with preserved provenance metadata."""

    text: str
    metadata: dict[str, Any]


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Prefer splitting near natural whitespace or sentence boundaries."""
    if max_end >= len(text):
        return len(text)

    min_search = start + max(1, (max_end - start) // 2)
    for sep in ("\n\n", "\n", ". ", "! ", "? ", " "):
        idx = text.rfind(sep, min_search, max_end)
        if idx != -1:
            return idx + len(sep)
    return max_end


def chunk_text(
    text: str,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """Split text into non-empty overlapping character chunks with metadata."""
    if chunk_size < 1:
        raise ChunkingError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ChunkingError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ChunkingError("chunk_overlap must be smaller than chunk_size.")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    base_meta = dict(metadata or {})
    chunks: list[TextChunk] = []
    start = 0
    text_len = len(cleaned)
    chunk_idx = 0

    while start < text_len:
        target_end = min(start + chunk_size, text_len)
        end = _find_split_end(cleaned, start, target_end)
        if end <= start:
            end = target_end

        piece = cleaned[start:end].strip()
        if piece:
            chunk_meta = dict(base_meta)
            chunk_meta["chunk_index"] = chunk_idx
            chunks.append(TextChunk(text=piece, metadata=chunk_meta))
            chunk_idx += 1

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_documents(
    segments: Sequence[DocumentSegment],
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """Chunk a sequence of DocumentSegments while preserving source metadata."""
    all_chunks: list[TextChunk] = []
    for segment in segments:
        segment_chunks = chunk_text(
            text=segment.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            metadata=segment.metadata,
        )
        all_chunks.extend(segment_chunks)
    return all_chunks
