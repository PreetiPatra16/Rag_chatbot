"""Orchestration for ingestion, retrieval, and generation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from rag_chatbot.chunker import TextChunker
from rag_chatbot.config import Settings
from rag_chatbot.document_loader import DocumentLoader
from rag_chatbot.embeddings import EmbeddingService
from rag_chatbot.exceptions import EmptyDocumentError, RetrievalError
from rag_chatbot.llm import GroqAnswerGenerator
from rag_chatbot.models import SearchResult
from rag_chatbot.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionSummary:
    files: int
    sections: int
    chunks: int


class RAGPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.settings.validate_chunking()
        self.loader = DocumentLoader(self.settings)
        self.chunker = TextChunker(self.settings.chunk_size, self.settings.chunk_overlap)
        self.embedder = EmbeddingService(self.settings.embedding_model)
        self.vector_store = FAISSVectorStore()
        self.generator = GroqAnswerGenerator(self.settings)

    @property
    def ready(self) -> bool:
        return self.vector_store.size > 0

    def ingest(self, files: list[tuple[str, bytes]]) -> IngestionSummary:
        if not files:
            raise EmptyDocumentError("Upload at least one document.")
        logger.info("Ingestion started files=%d", len(files))
        sections = []
        for filename, content in files:
            sections.extend(self.loader.load(filename, content))
        chunks = self.chunker.split(sections)
        if not chunks:
            raise EmptyDocumentError("The uploaded documents produced no usable chunks.")
        vectors = self.embedder.encode([chunk.text for chunk in chunks])
        self.vector_store.build(chunks, vectors)
        summary = IngestionSummary(len(files), len(sections), len(chunks))
        logger.info("Ingestion completed files=%d sections=%d chunks=%d", summary.files, summary.sections, summary.chunks)
        return summary

    def retrieve(self, question: str) -> list[SearchResult]:
        question = question.strip()
        if not question:
            raise RetrievalError("Enter a question before searching.")
        if not self.ready:
            raise RetrievalError("Process documents before asking a question.")
        query_vector = self.embedder.encode([question])[0]
        return self.vector_store.search(query_vector, self.settings.top_k)

    def ask(self, question: str) -> tuple[str, list[SearchResult]]:
        logger.info("Question received characters=%d", len(question.strip()))
        results = self.retrieve(question)
        answer = self.generator.answer(question.strip(), results)
        return answer, results

