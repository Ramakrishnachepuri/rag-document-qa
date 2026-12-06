"""Ingest a file or folder into a persisted index (RAG_INDEX_DIR, default ./.index).

python scripts/ingest.py data/sample_docs
"""

from __future__ import annotations

import argparse
import os

from ragqa.config import Settings
from ragqa.rag import RAGPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", help="file or directory of .pdf/.md/.txt files")
    ap.add_argument("--index-dir", default=os.getenv("RAG_INDEX_DIR") or ".index")
    args = ap.parse_args()

    settings = Settings()
    settings.index_dir = args.index_dir
    pipeline = RAGPipeline(settings)
    added = pipeline.ingest_path(args.path)
    pipeline.save(args.index_dir)
    print(f"Added {added} chunks; index now holds {pipeline.num_chunks} chunks in {args.index_dir}")


if __name__ == "__main__":
    main()
