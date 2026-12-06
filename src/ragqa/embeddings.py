"""Embedding providers behind a small interface.

All embedders return L2-normalised float32 vectors, so inner product == cosine similarity.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from ragqa.config import Settings


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class SentenceTransformerEmbedder:
    """Local embeddings (default: all-MiniLM-L6-v2, 384 dims). Downloads the model on first use."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.name = model_name
        get_dim = (
            getattr(self._model, "get_embedding_dimension", None)
            or self._model.get_sentence_embedding_dimension
        )
        self.dim = int(get_dim())

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(texts, batch_size=32, show_progress_bar=False)
        return _normalize(vecs)


class OpenAIEmbedder:
    """Embeddings from any OpenAI-compatible /embeddings endpoint."""

    _DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        transport=None,
    ):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai embedder")
        import httpx

        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )
        self.name = model
        self.dim = self._DIMS.get(model, 0)

    def embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for start in range(0, len(texts), 256):
            batch = texts[start : start + 256]
            resp = self._client.post("/embeddings", json={"model": self.name, "input": batch})
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
        arr = np.asarray(out, dtype=np.float32)
        if arr.size:
            self.dim = arr.shape[1]
        return _normalize(arr) if arr.size else np.zeros((0, self.dim), dtype=np.float32)


_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Deterministic, dependency-free embedder (feature hashing of word unigrams + bigrams).

    It captures lexical overlap only, not semantics. It exists so tests, CI and offline demos
    run without downloading a model; use a real embedder for actual retrieval quality.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        toks = _TOKEN.findall(text.lower())
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for feat in self._features(text):
                h = int.from_bytes(hashlib.md5(feat.encode()).digest()[:8], "little")
                sign = 1.0 if (h >> 63) & 1 else -1.0
                vecs[i, h % self.dim] += sign
        return _normalize(vecs)


def build_embedder(settings: Settings) -> Embedder:
    kind = settings.embedder.lower()
    if kind in {"sentence-transformers", "local", "st"}:
        return SentenceTransformerEmbedder(settings.embedding_model)
    if kind == "openai":
        model = settings.embedding_model
        if model.startswith("sentence-transformers/"):
            model = "text-embedding-3-small"
        return OpenAIEmbedder(settings.openai_api_key, model, settings.openai_base_url)
    if kind == "hash":
        return HashingEmbedder()
    raise ValueError(f"Unknown embedder: {settings.embedder!r}")
