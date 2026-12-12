"""Lazy local sentence-transformers embedding generator with L2 normalization."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np


class EmbeddingError(RuntimeError):
    """Raised when embedding model loading or inference fails."""


class EmbeddingManager:
    """Manages local embedding generation lazily so the UI starts immediately."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        model: Any | None = None,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model
        self._embed_fn = embed_fn

    @property
    def is_loaded(self) -> bool:
        """Return True if the embedding backend is already initialized."""
        return self._model is not None or self._embed_fn is not None

    def _ensure_loaded(
        self,
        status_callback: Callable[[str], None] | None = None,
    ) -> None:
        if self.is_loaded:
            return

        if status_callback is not None:
            status_callback(
                f"Loading local embedding model '{self.model_name}' (first run may download weights)..."
            )

        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{self.model_name}'. "
                "Verify internet access for first-time download or check local Hugging Face cache. "
                f"Details: {exc}"
            ) from exc

    @staticmethod
    def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize a 2D float32 array for cosine similarity with FAISS IndexFlatIP."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.size == 0:
            return arr
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (arr / norms).astype(np.float32)

    def embed_texts(
        self,
        texts: Sequence[str],
        status_callback: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        """Generate L2-normalized float32 embeddings for a sequence of texts."""
        text_list = [str(t) for t in texts]
        if not text_list:
            return np.empty((0, 0), dtype=np.float32)

        self._ensure_loaded(status_callback=status_callback)

        try:
            if self._embed_fn is not None:
                raw = self._embed_fn(text_list)
            else:
                raw = self._model.encode(
                    text_list,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            return self.normalize_vectors(np.asarray(raw, dtype=np.float32))
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to generate embeddings for {len(text_list)} text item(s): {exc}"
            ) from exc

    def embed_query(
        self,
        query: str,
        status_callback: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        """Generate a normalized 1D float32 embedding vector for a single query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingError("Cannot embed an empty query.")
        vectors = self.embed_texts([cleaned], status_callback=status_callback)
        return vectors[0]
