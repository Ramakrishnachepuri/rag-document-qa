"""RAGPipeline: wires ingestion, indexing, retrieval, reranking and generation together."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from ragqa.config import Settings
from ragqa.embeddings import Embedder, build_embedder
from ragqa.generation import Generator, build_generator, cited_indices
from ragqa.ingestion import IngestionPipeline
from ragqa.models import Answer, Chunk, Citation, ScoredChunk
from ragqa.reranking import Reranker, build_reranker
from ragqa.retrieval import BM25Index, HybridRetriever
from ragqa.vectorstores import NumpyVectorStore, VectorStore, build_vector_store


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        reranker: Reranker | None = None,
        vector_store: VectorStore | None = None,
    ):
        self.settings = settings or Settings()
        s = self.settings
        self.embedder = embedder or build_embedder(s)
        self.generator = generator or build_generator(s)
        self.reranker = reranker or build_reranker(s.reranker, s.reranker_model)
        self.ingestion = IngestionPipeline(s.chunk_size, s.chunk_overlap)
        self._store = vector_store
        self._bm25 = BM25Index()
        self._seen_ids: set[str] = set()
        self._lock = threading.Lock()
        if s.index_dir and (Path(s.index_dir) / "chunks.json").exists():
            self.load(s.index_dir)

    # ------------------------------------------------------------------ indexing
    @property
    def vector_store(self) -> VectorStore:
        if self._store is None:
            dim = self.embedder.dim or len(self.embedder.embed(["dimension probe"])[0])
            persist = self.settings.index_dir or None
            self._store = build_vector_store(self.settings.vector_store, dim, persist)
        return self._store

    @property
    def retriever(self) -> HybridRetriever:
        return HybridRetriever(
            self.embedder,
            self.vector_store,
            self._bm25,
            self.settings.candidate_k,
            self.settings.rrf_k,
        )

    def index_chunks(self, chunks: list[Chunk]) -> int:
        with self._lock:
            new = [c for c in chunks if c.id not in self._seen_ids]
            if not new:
                return 0
            vectors = self.embedder.embed([c.text for c in new])
            self.vector_store.add(new, vectors)
            self._bm25.add(new)
            self._seen_ids.update(c.id for c in new)
            return len(new)

    def ingest_path(self, path: str | Path) -> int:
        return self.index_chunks(self.ingestion.from_path(path))

    def ingest_bytes(self, data: bytes, filename: str) -> int:
        return self.index_chunks(self.ingestion.from_bytes(data, filename))

    def ingest_text(self, text: str, source: str = "inline") -> int:
        return self.index_chunks(self.ingestion.from_text(text, source))

    @property
    def num_chunks(self) -> int:
        return len(self._bm25)

    def sources(self) -> list[str]:
        return sorted({c.source for c in self._bm25.chunks})

    # ------------------------------------------------------------------ querying
    def retrieve(
        self, question: str, k: int | None = None, mode: str = "hybrid"
    ) -> list[ScoredChunk]:
        k = k or self.settings.top_k
        candidates = self.retriever.retrieve(question, k=self.settings.candidate_k, mode=mode)
        return self.reranker.rerank(question, candidates, k)

    def query(self, question: str, k: int | None = None, mode: str = "hybrid") -> Answer:
        contexts = self.retrieve(question, k, mode)
        text = self.generator.generate(question, contexts)
        citations = []
        for i in cited_indices(text, len(contexts)):
            c = contexts[i - 1].chunk
            snippet = c.text if len(c.text) <= 240 else c.text[:237] + "..."
            citations.append(Citation(i, c.id, c.source, c.citation_label(), snippet))
        return Answer(answer=text, citations=citations, contexts=contexts, mode=self.generator.mode)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        """Persist chunks (and vectors for numpy/faiss stores) so restarts skip re-embedding."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        store = self.vector_store
        if isinstance(store, NumpyVectorStore):
            store.save(d)
        else:
            (d / "chunks.json").write_text(
                json.dumps(
                    [
                        {"id": c.id, "text": c.text, "metadata": c.metadata}
                        for c in self._bm25.chunks
                    ]
                )
            )

    def load(self, directory: str | Path) -> None:
        d = Path(directory)
        store = self.vector_store
        if isinstance(store, NumpyVectorStore) and (d / "vectors.npy").exists():
            store.load(d)
            chunks = list(store._chunks)
        else:
            chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]
            if not len(store):
                store.add(chunks, self.embedder.embed([c.text for c in chunks]))
        self._bm25 = BM25Index()
        self._bm25.add(chunks)
        self._seen_ids = {c.id for c in chunks}
