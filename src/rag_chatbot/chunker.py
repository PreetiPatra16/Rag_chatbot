"""Paragraph-aware text chunking with deterministic overlap."""

from __future__ import annotations

import re
from hashlib import sha1

from rag_chatbot.exceptions import ConfigurationError
from rag_chatbot.models import Chunk, TextSection


class TextChunker:
    def __init__(self, chunk_size: int = 1200, overlap: int = 200) -> None:
        if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
            raise ConfigurationError(
                "Chunk size must be positive and overlap must be smaller than it."
            )
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, sections: list[TextSection]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in sections:
            text = re.sub(r"[ \t]+", " ", section.text).strip()
            if not text:
                continue
            for index, piece in enumerate(self._split_text(text), start=1):
                identity = f"{section.source}:{section.location}:{index}:{piece}"
                chunks.append(
                    Chunk(
                        chunk_id=sha1(identity.encode("utf-8")).hexdigest()[:16],
                        text=piece,
                        source=section.source,
                        location=section.location,
                        metadata={**section.metadata, "chunk_number": index},
                    )
                )
        return chunks

    def _split_text(self, text: str) -> list[str]:
        pieces: list[str] = []
        start = 0
        length = len(text)
        while start < length:
            end = min(start + self.chunk_size, length)
            if end < length:
                boundary = max(
                    text.rfind("\n\n", start, end),
                    text.rfind(". ", start, end),
                    text.rfind("\n", start, end),
                )
                if boundary > start + self.chunk_size // 2:
                    end = boundary + (2 if text[boundary : boundary + 2] == ". " else 0)
            piece = text[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= length:
                break
            start = max(end - self.overlap, start + 1)
        return pieces

