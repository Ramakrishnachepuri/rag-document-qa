"""Runtime configuration, read from environment variables (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


@dataclass
class Settings:
    # Embeddings: "sentence-transformers" (local), "openai", or "hash" (offline, no model)
    embedder: str = field(default_factory=lambda: _env("RAG_EMBEDDER", "sentence-transformers"))
    embedding_model: str = field(
        default_factory=lambda: _env(
            "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    # Vector store: "auto" (faiss if installed, else numpy), "faiss", "chroma", "numpy"
    vector_store: str = field(default_factory=lambda: _env("RAG_VECTOR_STORE", "auto"))
    # Generation: "auto" (openai if OPENAI_API_KEY is set, else extractive), "openai", "extractive"
    llm: str = field(default_factory=lambda: _env("RAG_LLM", "auto"))
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "gpt-4o-mini"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    openai_base_url: str = field(
        default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    # Reranking: "none" or "cross-encoder"
    reranker: str = field(default_factory=lambda: _env("RAG_RERANKER", "none"))
    reranker_model: str = field(
        default_factory=lambda: _env("RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    chunk_size: int = field(default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 120))
    top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 4))
    candidate_k: int = field(default_factory=lambda: _env_int("RAG_CANDIDATE_K", 20))
    rrf_k: int = field(default_factory=lambda: _env_int("RAG_RRF_K", 60))
    # Optional: persist the index here, and/or auto-ingest a folder of documents on startup
    index_dir: str = field(default_factory=lambda: _env("RAG_INDEX_DIR", ""))
    docs_dir: str = field(default_factory=lambda: _env("RAG_DOCS_DIR", ""))

    def resolved_llm(self) -> str:
        if self.llm == "auto":
            return "openai" if self.openai_api_key else "extractive"
        return self.llm
