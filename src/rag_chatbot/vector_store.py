"""In-memory FAISS vector index."""

from __future__ import annotations

import logging

import numpy as np

from rag_chatbot.exceptions import VectorStoreError
from rag_chatbot.models import Chunk, SearchResult

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    def __init__(self) -> None:
        self._index = None
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def build(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        try:
            import faiss

            if not chunks or vectors.ndim != 2 or len(chunks) != len(vectors):
                raise VectorStoreError("Chunks and vectors must be non-empty and aligned.")
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(np.ascontiguousarray(vectors, dtype="float32"))
            self._index = index
            self._chunks = list(chunks)
            logger.info("FAISS index built vectors=%d dimensions=%d", len(chunks), vectors.shape[1])
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("FAISS index creation failed")
            raise VectorStoreError(f"Could not create vector index: {exc}") from exc

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        if self._index is None or not self._chunks:
            raise VectorStoreError("No documents have been indexed yet.")
        try:
            query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
            limit = min(max(top_k, 1), len(self._chunks))
            scores, indices = self._index.search(query, limit)
            results = [
                SearchResult(chunk=self._chunks[index], score=float(score))
                for score, index in zip(scores[0], indices[0])
                if index >= 0
            ]
            logger.info("Vector search complete top_k=%d results=%d", top_k, len(results))
            return results
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("FAISS search failed")
            raise VectorStoreError(f"Could not search vector index: {exc}") from exc

