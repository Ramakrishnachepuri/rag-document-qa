"""Optional second-stage reranking of retrieved candidates."""

from __future__ import annotations

from typing import Protocol

from ragqa.models import ScoredChunk


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk], k: int) -> list[ScoredChunk]: ...


class NoopReranker:
    def rerank(self, query: str, candidates: list[ScoredChunk], k: int) -> list[ScoredChunk]:
        return candidates[:k]


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly with a cross-encoder. More accurate than bi-encoder
    similarity, but slower, so it is applied only to the fused candidate set."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[ScoredChunk], k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self._model.predict([(query, c.chunk.text) for c in candidates])
        ranked = sorted(zip(candidates, scores, strict=False), key=lambda x: -float(x[1]))
        return [ScoredChunk(c.chunk, float(s), "rerank") for c, s in ranked[:k]]


def build_reranker(kind: str, model_name: str) -> Reranker:
    if kind in ("none", "", None):
        return NoopReranker()
    if kind == "cross-encoder":
        return CrossEncoderReranker(model_name)
    raise ValueError(f"Unknown reranker: {kind!r}")
