"""FastAPI service exposing /health, /ingest and /query."""

from __future__ import annotations

from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ragqa import __version__
from ragqa.ingestion.loaders import SUPPORTED_EXTENSIONS
from ragqa.rag import RAGPipeline

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(4, ge=1, le=20)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"


class CitationOut(BaseModel):
    index: int
    chunk_id: str
    source: str
    label: str
    snippet: str


class ContextOut(BaseModel):
    chunk_id: str
    source: str
    label: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    mode: str
    citations: list[CitationOut]
    contexts: list[ContextOut]


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = "inline"


class IngestResponse(BaseModel):
    files: list[str]
    chunks_added: int
    total_chunks: int


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    app = FastAPI(title="RAG Document QA", version=__version__)
    state: dict[str, RAGPipeline] = {}

    def get_pipeline() -> RAGPipeline:
        if "pipeline" not in state:
            p = pipeline or RAGPipeline()
            if p.settings.docs_dir and p.num_chunks == 0:
                p.ingest_path(p.settings.docs_dir)
                _persist(p)
            state["pipeline"] = p
        return state["pipeline"]

    def _persist(p: RAGPipeline) -> None:
        if p.settings.index_dir:
            p.save(p.settings.index_dir)

    @app.get("/health")
    def health(p: RAGPipeline = Depends(get_pipeline)) -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "chunks": p.num_chunks,
            "sources": p.sources(),
            "embedder": p.embedder.name,
            "vector_store": p.vector_store.name,
            "generator": p.generator.mode,
        }

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(
        files: list[UploadFile] = File(...), p: RAGPipeline = Depends(get_pipeline)
    ) -> IngestResponse:
        added, names = 0, []
        for f in files:
            name = f.filename or "upload"
            suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
            if suffix not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    415,
                    f"Unsupported file type for {name!r}; "
                    f"use one of {sorted(SUPPORTED_EXTENSIONS)}",
                )
            data = await f.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{name!r} exceeds {MAX_UPLOAD_BYTES} bytes")
            try:
                added += p.ingest_bytes(data, name)
            except Exception as exc:  # malformed PDF etc.
                raise HTTPException(422, f"Could not parse {name!r}: {exc}") from exc
            names.append(name)
        _persist(p)
        return IngestResponse(files=names, chunks_added=added, total_chunks=p.num_chunks)

    @app.post("/ingest/text", response_model=IngestResponse)
    def ingest_text(
        req: IngestTextRequest, p: RAGPipeline = Depends(get_pipeline)
    ) -> IngestResponse:
        added = p.ingest_text(req.text, req.source)
        _persist(p)
        return IngestResponse(files=[req.source], chunks_added=added, total_chunks=p.num_chunks)

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest, p: RAGPipeline = Depends(get_pipeline)) -> QueryResponse:
        if p.num_chunks == 0:
            raise HTTPException(409, "No documents indexed yet. POST files to /ingest first.")
        ans = p.query(req.question, k=req.top_k, mode=req.mode)
        return QueryResponse(
            answer=ans.answer,
            mode=ans.mode,
            citations=[CitationOut(**c.__dict__) for c in ans.citations],
            contexts=[
                ContextOut(
                    chunk_id=sc.chunk.id,
                    source=sc.chunk.source,
                    label=sc.chunk.citation_label(),
                    score=sc.score,
                    text=sc.chunk.text,
                )
                for sc in ans.contexts
            ],
        )

    return app


app = create_app()
