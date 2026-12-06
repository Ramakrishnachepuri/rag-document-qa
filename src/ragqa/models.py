"""Core data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A loaded source document (or one page of a PDF) before chunking."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A retrievable unit of text with provenance metadata."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", "unknown"))

    def citation_label(self) -> str:
        parts = [self.source]
        if "page" in self.metadata:
            parts.append(f"p.{self.metadata['page']}")
        if self.metadata.get("section"):
            parts.append(f"§ {self.metadata['section']}")
        return ", ".join(parts)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    retriever: str = ""


@dataclass
class Citation:
    index: int
    chunk_id: str
    source: str
    label: str
    snippet: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    contexts: list[ScoredChunk]
    mode: str
