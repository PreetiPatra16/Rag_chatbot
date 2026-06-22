"""Shared data models for ingestion and retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TextSection:
    text: str
    source: str
    location: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source: str
    location: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"{self.source} ({self.location})"


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float

