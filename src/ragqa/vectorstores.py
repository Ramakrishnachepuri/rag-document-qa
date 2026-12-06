"""Vector stores behind a common interface: in-memory NumPy, FAISS, and Chroma."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from ragqa.models import Chunk, ScoredChunk


class VectorStore(Protocol):
    name: str

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def search(self, query_vector: np.ndarray, k: int) -> list[ScoredChunk]: ...

    def __len__(self) -> int: ...


class NumpyVectorStore:
    """Exact cosine search with a dense matrix. Zero dependencies; fine up to ~100k chunks."""

    name = "numpy"

    def __init__(self, dim: int):
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        self._vectors = np.vstack([self._vectors, np.asarray(vectors, dtype=np.float32)])
        self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int) -> list[ScoredChunk]:
        if not self._chunks:
            return []
        scores = self._vectors @ np.asarray(query_vector, dtype=np.float32).reshape(-1)
        k = min(k, len(self._chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [ScoredChunk(self._chunks[i], float(scores[i]), "vector") for i in top]

    def __len__(self) -> int:
        return len(self._chunks)

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self._vectors)
        (d / "chunks.json").write_text(
            json.dumps([{"id": c.id, "text": c.text, "metadata": c.metadata} for c in self._chunks])
        )

    def load(self, directory: str | Path) -> None:
        d = Path(directory)
        self._vectors = np.load(d / "vectors.npy").astype(np.float32)
        self._chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]


class FaissVectorStore(NumpyVectorStore):
    """FAISS inner-product index (exact, IndexFlatIP) over normalised vectors."""

    name = "faiss"

    def __init__(self, dim: int):
        import faiss

        super().__init__(dim)
        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dim)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        super().add(chunks, vectors)
        if chunks:
            self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, query_vector: np.ndarray, k: int) -> list[ScoredChunk]:
        if not self._chunks:
            return []
        q = np.ascontiguousarray(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))
        scores, ids = self._index.search(q, min(k, len(self._chunks)))
        return [
            ScoredChunk(self._chunks[i], float(s), "vector")
            for s, i in zip(scores[0], ids[0], strict=False)
            if i >= 0
        ]

    def load(self, directory: str | Path) -> None:
        super().load(directory)
        self._index = self._faiss.IndexFlatIP(self.dim)
        if len(self._chunks):
            self._index.add(np.ascontiguousarray(self._vectors))


class ChromaVectorStore:
    """Chroma collection (persistent if a directory is given, in-memory otherwise)."""

    name = "chroma"

    def __init__(self, dim: int, persist_dir: str | None = None, collection: str = "ragqa"):
        import chromadb

        self.dim = dim
        client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.Client()
        self._col = client.get_or_create_collection(collection, metadata={"hnsw:space": "ip"})

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        self._col.upsert(
            ids=[c.id for c in chunks],
            embeddings=np.asarray(vectors, dtype=np.float32).tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{k: v for k, v in c.metadata.items() if v is not None} for c in chunks],
        )

    def search(self, query_vector: np.ndarray, k: int) -> list[ScoredChunk]:
        n = len(self)
        if not n:
            return []
        res = self._col.query(
            query_embeddings=[np.asarray(query_vector, dtype=np.float32).tolist()],
            n_results=min(k, n),
        )
        out = []
        for cid, text, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=False,
        ):
            out.append(ScoredChunk(Chunk(cid, text, dict(meta or {})), 1.0 - float(dist), "vector"))
        return out

    def all_chunks(self) -> list[Chunk]:
        res = self._col.get()
        return [
            Chunk(cid, text, dict(meta or {}))
            for cid, text, meta in zip(res["ids"], res["documents"], res["metadatas"], strict=False)
        ]

    def __len__(self) -> int:
        return self._col.count()


def build_vector_store(kind: str, dim: int, persist_dir: str | None = None) -> VectorStore:
    kind = kind.lower()
    if kind == "auto":
        try:
            import faiss  # noqa: F401

            kind = "faiss"
        except ImportError:
            kind = "numpy"
    if kind == "faiss":
        return FaissVectorStore(dim)
    if kind == "numpy":
        return NumpyVectorStore(dim)
    if kind == "chroma":
        return ChromaVectorStore(dim, persist_dir)
    raise ValueError(f"Unknown vector store: {kind!r}")
