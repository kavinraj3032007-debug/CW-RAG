"""ChromaDB vector store wrapper for persistent document chunks and similarity retrieval."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import chromadb
import numpy as np
from chromadb.config import Settings

from text_chunker import TextChunk


class VectorStoreError(RuntimeError):
    """Raised when ChromaDB indexing or similarity search fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with similarity score and source metadata."""

    text: str
    score: float
    metadata: dict[str, Any]


def _sanitize_metadata_for_chroma(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert chunk metadata into ChromaDB-supported scalar types (no None values)."""
    clean: dict[str, str | int | float | bool] = {}
    for key, val in (metadata or {}).items():
        if val is None:
            continue
        if isinstance(val, (str, int, float, bool)):
            clean[str(key)] = val
        else:
            clean[str(key)] = str(val)
    if "source" not in clean:
        clean["source"] = "Unknown document"
    return clean


class ChromaVectorStore:
    """ChromaDB vector store supporting both persistent collections and ephemeral in-memory stores."""

    def __init__(
        self,
        collection_name: str | None = None,
        persist_directory: str | Path | None = None,
    ) -> None:
        self._persist_directory = (
            Path(persist_directory) if persist_directory is not None else None
        )
        if self._persist_directory is not None:
            self._persist_directory.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self._persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection_name = (collection_name or "rag_documents").strip()
        else:
            self._client = chromadb.EphemeralClient(
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection_name = (
                collection_name or f"ephemeral_{uuid.uuid4().hex[:12]}"
            ).strip()

        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Any:
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def total_chunks(self) -> int:
        """Return total number of indexed chunks in the ChromaDB collection."""
        try:
            return int(self._collection.count())
        except Exception:
            return 0

    @property
    def is_empty(self) -> bool:
        """Return True when the ChromaDB collection has zero chunks."""
        return self.total_chunks == 0

    def clear(self) -> None:
        """Delete and recreate the ChromaDB collection cleanly."""
        try:
            self._client.delete_collection(name=self._collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> int:
        """Add document chunks and precomputed embeddings to the ChromaDB collection."""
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

        if int(vectors.shape[1]) <= 0:
            raise VectorStoreError("Embedding dimension must be positive.")

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []
        embedding_rows: list[list[float]] = []

        for idx, (chunk, vec) in enumerate(zip(chunk_list, vectors)):
            ids.append(f"chunk_{uuid.uuid4().hex}_{idx}")
            documents.append(str(chunk.text))
            metadatas.append(_sanitize_metadata_for_chroma(dict(chunk.metadata)))
            embedding_rows.append([float(v) for v in vec])

        try:
            self._collection.add(
                ids=ids,
                documents=documents,
                embeddings=embedding_rows,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to add document chunks to ChromaDB: {exc}"
            ) from exc

        return len(chunk_list)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Search the ChromaDB collection for top-k most similar chunks."""
        total = self.total_chunks
        if total == 0 or top_k <= 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 2:
            query_vec = query_vec[0]

        n_results = min(int(top_k), total)
        try:
            raw = self._collection.query(
                query_embeddings=[[float(v) for v in query_vec]],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB similarity search failed: {exc}") from exc

        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for doc_text, meta, dist in zip(docs_list, metas_list, dists_list):
            # ChromaDB cosine space returns distance = 1 - cosine_similarity.
            similarity = float(1.0 - float(dist))
            if min_score is not None and similarity < min_score:
                continue
            clean_meta = dict(meta or {})
            if "page" not in clean_meta:
                clean_meta["page"] = None
            results.append(
                RetrievedChunk(
                    text=str(doc_text or ""),
                    score=similarity,
                    metadata=clean_meta,
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results

    def get_document_stats(self) -> dict[str, int]:
        """Return a mapping of source filename -> number of indexed chunks."""
        if self.is_empty:
            return {}
        try:
            records = self._collection.get(include=["metadatas"])
            metadatas = records.get("metadatas") or []
            counts: dict[str, int] = {}
            for meta in metadatas:
                source = str((meta or {}).get("source", "Unknown document"))
                counts[source] = counts.get(source, 0) + 1
            return counts
        except Exception:
            return {}


# Backward-compatible alias used by GlobalMemoryManager in conversation_memory.py
FaissVectorStore = ChromaVectorStore