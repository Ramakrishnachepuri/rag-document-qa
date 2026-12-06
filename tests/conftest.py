from __future__ import annotations

from pathlib import Path

import pytest

from ragqa.config import Settings
from ragqa.embeddings import HashingEmbedder
from ragqa.generation import ExtractiveGenerator
from ragqa.rag import RAGPipeline
from ragqa.reranking import NoopReranker

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


@pytest.fixture
def settings() -> Settings:
    s = Settings()
    s.embedder = "hash"
    s.vector_store = "numpy"
    s.llm = "extractive"
    s.reranker = "none"
    s.index_dir = ""
    s.docs_dir = ""
    s.openai_api_key = ""
    return s


@pytest.fixture
def pipeline(settings: Settings) -> RAGPipeline:
    """A pipeline with a tiny fake embedder: no model download, no API key."""
    return RAGPipeline(
        settings,
        embedder=HashingEmbedder(dim=256),
        generator=ExtractiveGenerator(),
        reranker=NoopReranker(),
    )


@pytest.fixture
def sample_docs() -> Path:
    return SAMPLE_DOCS
