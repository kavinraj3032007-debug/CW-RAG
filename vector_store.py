"""FAISS vector store wrapper for chunk embeddings and source metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from text_chunker import TextChunk


def _get_faiss() -> Any:
    """Import faiss lazily so module import remains fast and DLL-safe."""
    import faiss

    return faiss


class VectorStoreError(RuntimeError):
    """Raised when FAISS indexing or search fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with similarity score and source metadata."""

    text: str
    score: float
    metadata: dict[str, Any]


class FaissVectorStore:
    """Session-local FAISS IndexFlatIP vector store with metadata tracking."""

    def __init__(self) -> None:
        self._index: Any | None = None
        self._dimension: int | None = None
        self._chunks: list[TextChunk] = []

    @property
    def total_chunks(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._chunks)

    @property
    def is_empty(self) -> bool:
        """Return True when no chunks are indexed."""
        return self._index is None or len(self._chunks) == 0

    def clear(self) -> None:
        """Remove all vectors and chunk metadata from the store."""
        self._index = None
        self._dimension = None
        self._chunks = []

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> int:
        """Add document chunks and their normalized embeddings to the FAISS index."""
        chunk_list = list(chunks)
        if not chunk_list:
            return 0

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        if vectors.shape[0] != len(chunk_list):
            raise VectorStoreError(
                f"Mismatch between chunk count ({len(chunk_list)}) and embedding rows ({vectors.shape[0]})."
            )

        dim = int(vectors.shape[1])
        if dim <= 0:
            raise VectorStoreError("Embedding dimension must be positive.")

        if self._index is None:
            faiss = _get_faiss()
            self._dimension = dim
            self._index = faiss.IndexFlatIP(dim)
        elif self._dimension != dim:
            raise VectorStoreError(
                f"Embedding dimension mismatch: expected {self._dimension}, got {dim}."
            )

        try:
            self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))
            self._chunks.extend(chunk_list)
        except Exception as exc:
            raise VectorStoreError(f"Failed to add vectors to FAISS index: {exc}") from exc

        return len(chunk_list)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Search for the top-k most similar chunks. Handles empty index safely."""
        if self.is_empty or top_k <= 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        if self._dimension is not None and query_vec.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query embedding dimension ({query_vec.shape[1]}) does not match "
                f"index dimension ({self._dimension})."
            )

        k = min(int(top_k), len(self._chunks))
        try:
            scores, indices = self._index.search(
                np.ascontiguousarray(query_vec, dtype=np.float32),
                k,
            )
        except Exception as exc:
            raise VectorStoreError(f"FAISS similarity search failed: {exc}") from exc

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            numeric_score = float(score)
            if min_score is not None and numeric_score < min_score:
                continue
            chunk = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    text=chunk.text,
                    score=numeric_score,
                    metadata=dict(chunk.metadata),
                )
            )
        return results

    def get_document_stats(self) -> dict[str, int]:
        """Return a mapping of source filename -> number of indexed chunks."""
        counts: dict[str, int] = {}
        for chunk in self._chunks:
            source = str(chunk.metadata.get("source", "Unknown document"))
            counts[source] = counts.get(source, 0) + 1
        return counts

    def save(self, directory: str | Path) -> None:
        """Persist FAISS index and chunk metadata to a local directory."""
        if self.is_empty or self._index is None:
            return
        faiss = _get_faiss()
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(target / "index.faiss"))
        payload = [
            {"text": chunk.text, "metadata": chunk.metadata}
            for chunk in self._chunks
        ]
        (target / "chunks.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, directory: str | Path) -> bool:
        """Load a previously saved FAISS index and chunk metadata if present."""
        target = Path(directory)
        index_path = target / "index.faiss"
        chunks_path = target / "chunks.json"
        if not index_path.is_file() or not chunks_path.is_file():
            return False

        faiss = _get_faiss()
        index = faiss.read_index(str(index_path))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self._index = index
        self._dimension = index.d
        self._chunks = [
            TextChunk(text=item["text"], metadata=item["metadata"])
            for item in raw_chunks
        ]
        return True
