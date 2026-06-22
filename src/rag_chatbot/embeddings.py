"""Local Sentence Transformers embedding service."""

from __future__ import annotations

import logging

import numpy as np

from rag_chatbot.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                logger.exception("Embedding model initialization failed")
                raise EmbeddingError(f"Could not load embedding model: {exc}") from exc
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise EmbeddingError("No text was provided for embedding.")
        try:
            vectors = self._get_model().encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            result = np.asarray(vectors, dtype="float32")
            logger.info("Embedded %d text item(s), dimensions=%d", len(texts), result.shape[1])
            return result
        except EmbeddingError:
            raise
        except Exception as exc:
            logger.exception("Embedding generation failed")
            raise EmbeddingError(f"Could not generate embeddings: {exc}") from exc

