"""Sparse (BM25), dense (vector) and hybrid retrieval with reciprocal rank fusion."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from ragqa.embeddings import Embedder
from ragqa.models import Chunk, ScoredChunk
from ragqa.vectorstores import VectorStore

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    (
        "a about an and are as at be by can could do does for from has have how i in is it its "
        "me much many my of on or should that the there this to was were what when where which "
        "who why will with would you your"
    ).split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """In-memory Okapi BM25 with the Lucene IDF, idf = ln(1 + (N - df + 0.5) / (df + 0.5)).

    The Lucene IDF is always positive, so terms that appear in most (or all) documents of a tiny
    corpus still contribute a little instead of producing negative scores.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._tfs: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._df: Counter[str] = Counter()

    def add(self, chunks: Sequence[Chunk]) -> None:
        for c in chunks:
            toks = tokenize(c.text)
            tf = Counter(toks)
            self._chunks.append(c)
            self._tfs.append(tf)
            self._lengths.append(len(toks))
            self._df.update(tf.keys())

    def scores(self, query: str) -> np.ndarray:
        n = len(self._chunks)
        out = np.zeros(n, dtype=np.float64)
        if not n:
            return out
        avgdl = (sum(self._lengths) / n) or 1.0
        lengths = np.asarray(self._lengths, dtype=np.float64)
        norm = self.k1 * (1 - self.b + self.b * lengths / avgdl)
        for term in set(tokenize(query)):
            df = self._df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            tf = np.fromiter((t.get(term, 0) for t in self._tfs), dtype=np.float64, count=n)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            ScoredChunk(self._chunks[i], float(scores[i]), "bm25") for i in order if scores[i] > 0
        ]

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def __len__(self) -> int:
        return len(self._chunks)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[ScoredChunk]], k: int = 60
) -> list[ScoredChunk]:
    """Fuse several rankings: score(d) = sum over lists of 1 / (k + rank(d)), rank starting at 1.

    RRF only uses ranks, so it needs no calibration between BM25 scores and cosine similarities.
    """
    fused: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in ranked_lists:
        for rank, item in enumerate(ranking, start=1):
            fused[item.chunk.id] = fused.get(item.chunk.id, 0.0) + 1.0 / (k + rank)
            chunks.setdefault(item.chunk.id, item.chunk)
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))
    return [ScoredChunk(chunks[cid], fused[cid], "hybrid") for cid in order]


class HybridRetriever:
    MODES = ("hybrid", "vector", "bm25")

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25: BM25Index,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25 = bm25
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int = 4, mode: str = "hybrid") -> list[ScoredChunk]:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        dense: list[ScoredChunk] = []
        sparse: list[ScoredChunk] = []
        if mode in ("hybrid", "vector"):
            qv = self.embedder.embed([query])[0]
            dense = self.vector_store.search(qv, self.candidate_k)
        if mode in ("hybrid", "bm25"):
            sparse = self.bm25.search(query, self.candidate_k)
        if mode == "vector":
            return dense[:k]
        if mode == "bm25":
            return sparse[:k]
        return reciprocal_rank_fusion([dense, sparse], k=self.rrf_k)[:k]
