"""Ingestion pipeline: load -> clean -> chunk (with metadata)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ragqa.ingestion.chunking import chunk_documents
from ragqa.ingestion.cleaning import clean_text
from ragqa.ingestion.loaders import load_bytes, load_path
from ragqa.models import Chunk, Document


class IngestionPipeline:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _process(self, docs: list[Document]) -> list[Chunk]:
        cleaned = [replace(d, text=clean_text(d.text)) for d in docs]
        cleaned = [d for d in cleaned if d.text]
        return chunk_documents(cleaned, self.chunk_size, self.chunk_overlap)

    def from_path(self, path: str | Path) -> list[Chunk]:
        return self._process(load_path(path))

    def from_bytes(self, data: bytes, filename: str) -> list[Chunk]:
        return self._process(load_bytes(data, filename))

    def from_text(self, text: str, source: str = "inline") -> list[Chunk]:
        return self._process([Document(text=text, metadata={"source": source, "type": "text"})])
