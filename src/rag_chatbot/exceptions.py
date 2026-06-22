"""Application-specific exceptions exposed to the frontend."""


class RAGError(Exception):
    """Base exception for expected application failures."""


class ConfigurationError(RAGError):
    """Raised when required configuration is missing or invalid."""


class UnsupportedDocumentError(RAGError):
    """Raised when an uploaded document type is unsupported."""


class DocumentExtractionError(RAGError):
    """Raised when document text cannot be extracted."""


class EmptyDocumentError(DocumentExtractionError):
    """Raised when extraction produces no useful text."""


class EmbeddingError(RAGError):
    """Raised when embedding generation fails."""


class VectorStoreError(RAGError):
    """Raised when a vector index operation fails."""


class RetrievalError(RAGError):
    """Raised when relevant chunks cannot be retrieved."""


class GenerationError(RAGError):
    """Raised when the language model cannot generate an answer."""

