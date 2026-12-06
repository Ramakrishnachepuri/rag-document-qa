"""Boundary-aware chunking with overlap.

Text is split into units (paragraphs, then sentences, then words if needed) and the units are
packed greedily into chunks of at most ``chunk_size`` characters. Consecutive chunks share up to
``chunk_overlap`` characters of trailing units so that facts spanning a boundary stay retrievable.
"""

from __future__ import annotations

import hashlib
import re

from ragqa.models import Chunk, Document

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _units(text: str, chunk_size: int) -> list[str]:
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            units.append(para)
            continue
        for sent in _SENTENCE.split(para):
            sent = sent.strip()
            if len(sent) <= chunk_size:
                units.append(sent)
            else:  # pathological sentence: fall back to word windows
                words, buf = sent.split(), ""
                for w in words:
                    if buf and len(buf) + 1 + len(w) > chunk_size:
                        units.append(buf)
                        buf = w
                    else:
                        buf = f"{buf} {w}".strip()
                if buf:
                    units.append(buf)
    return units


def split_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
    units = _units(text, chunk_size)
    chunks: list[str] = []
    current: list[str] = []

    def length(parts: list[str]) -> int:
        return sum(len(p) for p in parts) + max(len(parts) - 1, 0)

    for unit in units:
        if current and length(current + [unit]) > chunk_size:
            chunks.append(" ".join(current))
            # carry trailing units forward as overlap
            overlap: list[str] = []
            for prev in reversed(current):
                if length([prev] + overlap) > chunk_overlap:
                    break
                overlap.insert(0, prev)
            current = overlap
            while current and length(current + [unit]) > chunk_size:
                current.pop(0)
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(
    documents: list[Document], chunk_size: int = 800, chunk_overlap: int = 120
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        pieces = split_text(doc.text, chunk_size, chunk_overlap)
        for i, piece in enumerate(pieces):
            meta = dict(doc.metadata)
            meta["chunk_index"] = i
            key = (
                f"{meta.get('source')}|{meta.get('page', '')}|{meta.get('section', '')}|{i}|{piece}"
            )
            chunk_id = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
            chunks.append(Chunk(id=chunk_id, text=piece, metadata=meta))
    return chunks
