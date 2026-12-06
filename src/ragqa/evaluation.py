"""Retrieval evaluation: hit rate@k and MRR@k over a small labelled question set.

A retrieved chunk counts as relevant when it comes from the expected source file AND contains
the expected answer span (case-insensitive). Matching on content rather than chunk ids keeps the
labels valid when chunking parameters change.

Usage:
    python -m ragqa.evaluation --embedder hash
    python -m ragqa.evaluation --embedder sentence-transformers --modes bm25 vector hybrid
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from ragqa.config import Settings
from ragqa.models import ScoredChunk
from ragqa.rag import RAGPipeline

_REPO = Path(__file__).resolve().parents[2]
ROOT = Path.cwd() if (Path.cwd() / "data" / "eval").exists() else _REPO
DEFAULT_DOCS = ROOT / "data" / "sample_docs"
DEFAULT_QA = ROOT / "data" / "eval" / "qa.jsonl"


@dataclass
class EvalResult:
    mode: str
    k: int
    n: int
    hit_rate: float
    mrr: float
    misses: list[str]


def is_relevant(sc: ScoredChunk, item: dict) -> bool:
    return (
        sc.chunk.source == item["source"]
        and item["answer_contains"].lower() in sc.chunk.text.lower()
    )


def load_qa(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate(pipeline: RAGPipeline, qa: list[dict], k: int = 4, mode: str = "hybrid") -> EvalResult:
    hits, rr, misses = 0, 0.0, []
    for item in qa:
        results = pipeline.retrieve(item["question"], k=k, mode=mode)
        rank = next((i for i, sc in enumerate(results, start=1) if is_relevant(sc, item)), None)
        if rank is None:
            misses.append(item["question"])
        else:
            hits += 1
            rr += 1.0 / rank
    n = len(qa)
    return EvalResult(mode, k, n, hits / n if n else 0.0, rr / n if n else 0.0, misses)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--docs", default=str(DEFAULT_DOCS))
    ap.add_argument("--qa", default=str(DEFAULT_QA))
    ap.add_argument("--embedder", default=None, help="sentence-transformers | openai | hash")
    ap.add_argument("--reranker", default=None, help="none | cross-encoder")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--chunk-overlap", type=int, default=None)
    ap.add_argument("--modes", nargs="+", default=["bm25", "vector", "hybrid"])
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--json", dest="json_out", default=None, help="write results to this file")
    args = ap.parse_args(argv)

    settings = Settings()
    settings.llm = "extractive"  # generation is not evaluated here; never call an API
    settings.vector_store = "numpy" if settings.vector_store == "chroma" else settings.vector_store
    settings.index_dir = ""
    if args.embedder:
        settings.embedder = args.embedder
    if args.reranker:
        settings.reranker = args.reranker
    if args.chunk_size:
        settings.chunk_size = args.chunk_size
    if args.chunk_overlap is not None:
        settings.chunk_overlap = args.chunk_overlap

    pipeline = RAGPipeline(settings)
    n_chunks = pipeline.ingest_path(args.docs)
    qa = load_qa(args.qa)

    print(
        f"Corpus: {args.docs}  ({n_chunks} chunks, chunk_size={settings.chunk_size}, "
        f"overlap={settings.chunk_overlap})"
    )
    print(
        f"Embedder: {pipeline.embedder.name} | reranker: {settings.reranker} | "
        f"questions: {len(qa)} | k={args.k}\n"
    )
    print(f"{'mode':<8} {'hit_rate@' + str(args.k):>12} {'MRR@' + str(args.k):>8}")
    results = []
    for mode in args.modes:
        r = evaluate(pipeline, qa, k=args.k, mode=mode)
        results.append(r)
        print(f"{r.mode:<8} {r.hit_rate:>12.3f} {r.mrr:>8.3f}")
        if args.show_misses and r.misses:
            for q in r.misses:
                print(f"    miss: {q}")
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "embedder": pipeline.embedder.name,
                    "reranker": settings.reranker,
                    "chunks": n_chunks,
                    "results": [r.__dict__ for r in results],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
