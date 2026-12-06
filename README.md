# RAG Document QA

[![CI](https://github.com/Ramakrishnachepuri/rag-document-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Ramakrishnachepuri/rag-document-qa/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A Retrieval-Augmented Generation (RAG) service for asking questions about your own PDF and Markdown documents, with answers that cite their sources.

It's built the way I'd build a data pipeline: clear stages, interfaces you can swap, settings in config, and an evaluation you can measure. Every component (embedder, vector store, reranker, LLM) is behind a small interface. The whole thing, demo and tests included, also runs **without an API key and without downloading a model**.

> Status: a portfolio and learning project. It is tested and runs end to end, but it has not been load-tested or used in production. See the [roadmap](#roadmap) for what a production deployment would still need.

---

## Features

- **Ingestion pipeline**: loads PDF (one document per page), Markdown (split on headings) and text. Cleans the text (unicode normalisation, PDF hyphenation repair, line unwrapping) and chunks it along paragraph and sentence boundaries with configurable overlap. Every chunk keeps `source`, `page`, `section` and `chunk_index` metadata and gets a stable content-hash ID, so ingestion is idempotent.
- **Embeddings**: local `sentence-transformers` (default `all-MiniLM-L6-v2`), any OpenAI-compatible `/embeddings` endpoint, or a dependency-free hashing embedder for offline tests and CI.
- **Vector stores behind one interface**: FAISS (`IndexFlatIP`), Chroma, or a plain NumPy store.
- **Hybrid retrieval**: BM25 (my own implementation, using the Lucene IDF) plus dense vector search, merged with **Reciprocal Rank Fusion**. You can also run `vector` or `bm25` alone.
- **Optional reranking** of the fused candidates with a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
- **Answer generation with citations**: any OpenAI-compatible chat API (OpenAI, vLLM, Ollama, LM Studio, ...) is prompted to cite passages as `[n]`, and the citations are parsed back into structured source references. With no key set, a **key-free extractive mode** returns the most relevant source sentences word for word, each with its citation, so it never makes up text.
- **FastAPI service**: `/health`, `/ingest` (multipart upload), `/ingest/text`, `/query`, with request validation and an optional index saved to disk.
- **Streamlit UI**: upload documents, pick a retrieval mode and `k`, and see the answer, its citations and the retrieved passages.
- **Evaluation**: hit-rate@k and MRR@k on an included labelled question set.
- **Engineering**: pytest suite (44 tests, no network or model downloads), Ruff, GitHub Actions CI, Dockerfile and docker-compose, Makefile.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / Markdown / TXT] --> B[Loaders<br/>page + section metadata]
        B --> C[Cleaning<br/>unicode, hyphenation, unwrap]
        C --> D[Chunking<br/>boundary-aware + overlap]
    end

    D --> E[Embedder<br/>sentence-transformers / OpenAI / hash]
    E --> F[(Vector store<br/>FAISS / Chroma / NumPy)]
    D --> G[(BM25 index)]

    subgraph Query
        Q[Question] --> H[Dense search]
        Q --> I[BM25 search]
        F --> H
        G --> I
        H --> J[Reciprocal Rank Fusion]
        I --> J
        J --> K[Reranker<br/>optional cross-encoder]
        K --> L[Generator<br/>OpenAI-compatible LLM or extractive]
        L --> M[Answer + citations]
    end

    API[FastAPI<br/>/ingest /query /health] -.-> D
    API -.-> Q
    UI[Streamlit UI] --> API
```

```
src/ragqa/
├── ingestion/        loaders.py · cleaning.py · chunking.py · pipeline.py
├── embeddings.py     Embedder protocol + SentenceTransformer / OpenAI / Hashing
├── vectorstores.py   VectorStore protocol + NumPy / FAISS / Chroma
├── retrieval.py      BM25Index · reciprocal_rank_fusion · HybridRetriever
├── reranking.py      Noop / CrossEncoder reranker
├── generation.py     prompt building · OpenAI-compatible LLM · extractive fallback · citation parsing
├── rag.py            RAGPipeline: wires it all together, save/load
├── api.py            FastAPI app
├── evaluation.py     hit-rate / MRR evaluation CLI
└── config.py         env-based settings
app/streamlit_app.py  UI · scripts/ingest.py  CLI ingestion · data/  sample docs + eval set
```

## Quickstart

### 1. Offline, in about a minute (no API key, no model download)

```bash
git clone https://github.com/Ramakrishnachepuri/rag-document-qa.git
cd rag-document-qa
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make test           # 44 tests
make api-offline    # hashing embedder + extractive answers, sample docs auto-ingested
```

The hashing embedder only matches words, not meaning. It's there so things run anywhere. For real retrieval quality, use step 2.

### 2. Local embeddings (recommended)

```bash
pip install -e ".[all]"          # sentence-transformers, faiss-cpu, streamlit
make api                         # all-MiniLM-L6-v2 is downloaded on first run (~90 MB)
make ui                          # in a second terminal → http://localhost:8501
```

### 3. With an LLM

```bash
cp .env.example .env             # set OPENAI_API_KEY (and optionally OPENAI_BASE_URL / RAG_LLM_MODEL)
set -a && source .env && set +a
make api
```

`RAG_LLM=auto` (the default) uses the LLM when a key is present and falls back to extractive mode when it isn't. To use a local model through Ollama, set `OPENAI_BASE_URL=http://localhost:11434/v1`, `OPENAI_API_KEY=ollama`, and `RAG_LLM_MODEL=llama3.1`.

### 4. Docker

```bash
docker compose up --build        # API on :8000, UI on :8501, sample docs auto-ingested
```

The index and the Hugging Face model cache are kept in named volumes. If a `.env` file exists, it's picked up.

## API examples

```bash
# Health and index stats
curl localhost:8000/health
# {"status":"ok","version":"0.1.0","chunks":24,"sources":[...],"embedder":"hashing-512","vector_store":"faiss","generator":"extractive"}

# Upload documents
curl -X POST localhost:8000/ingest \
  -F "files=@handbook.pdf" -F "files=@notes.md"
# -> {"files":["handbook.pdf","notes.md"],"chunks_added":<n>,"total_chunks":<n>}

# Ingest raw text
curl -X POST localhost:8000/ingest/text -H 'Content-Type: application/json' \
  -d '{"text": "The launch code word is PINEAPPLE-42.", "source": "memo.txt"}'

# Ask a question (mode: hybrid | vector | bm25)
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "What caused the checkout outage?", "top_k": 3, "mode": "hybrid"}'
```

Example response (offline extractive mode over the sample docs, shortened):

```json
{
  "answer": "On a Thursday afternoon the checkout service of the fictional retailer Kestrel Goods returned errors to about 18 percent of customers for 47 minutes. [1] The root cause was an expired TLS certificate on the internal session cache cluster, ... [1]",
  "mode": "extractive",
  "citations": [
    {"index": 1, "chunk_id": "…", "source": "postmortem-cache-outage.md",
     "label": "postmortem-cache-outage.md, § Summary", "snippet": "…"}
  ],
  "contexts": [
    {"chunk_id": "…", "source": "postmortem-cache-outage.md", "label": "…", "score": "…", "text": "…"}
  ]
}
```

Interactive docs are at `http://localhost:8000/docs`.

## Evaluation

`data/sample_docs/` holds four short documents I wrote for this repo: a pipeline runbook, a vector-search primer, a remote-work policy and an incident postmortem. The companies and facts in them are made up, so a model can't answer from memory. `data/eval/qa.jsonl` has 24 questions, mostly paraphrased so they don't reuse the documents' wording. A retrieved chunk counts as relevant if it comes from the expected file **and** contains the expected answer span. Matching on content instead of chunk IDs keeps the labels valid when chunking settings change.

```bash
make eval                                                   # all-MiniLM-L6-v2, k=4
python -m ragqa.evaluation --embedder hash                  # offline
python -m ragqa.evaluation --reranker cross-encoder         # with reranking
python -m ragqa.evaluation --chunk-size 300 --chunk-overlap 50 --show-misses
```

These are the results I got when running the commands above (24 questions, k = 4, CPU, sentence-transformers 6.3.0, torch 2.15 CPU, faiss-cpu 1.16.1):

| Setup | BM25 hit@4 / MRR | Vector hit@4 / MRR | Hybrid (RRF) hit@4 / MRR |
|---|---|---|---|
| MiniLM-L6-v2, chunk 800 / overlap 120 (24 chunks) | 0.958 / 0.889 | **1.000 / 0.931** | 1.000 / 0.910 |
| MiniLM-L6-v2, chunk 300 / overlap 50 (39 chunks) | 0.958 / 0.816 | **1.000 / 0.917** | 1.000 / 0.889 |
| MiniLM-L6-v2 + cross-encoder rerank, chunk 800 | 1.000 / 0.979 | 1.000 / 0.979 | 1.000 / 0.979 |
| Hashing embedder (offline), chunk 800 | 0.958 / 0.889 | 0.708 / 0.542 | 0.917 / 0.819 |

**How to read these honestly:**

- The corpus is tiny (24 to 39 chunks), so hit@4 tops out quickly. MRR is the more useful signal here. Treat these as a sanity check of the pipeline, not a benchmark. With 24 questions, one question moves hit rate by about 0.04.
- On this paraphrased set, dense retrieval alone beats hybrid on MRR. BM25 adds noise on questions that don't share words with the answer. Hybrid fusion pays off on exact identifiers, error codes and rare terms. The included questions don't test those much, and the unit tests cover that case separately.
- The cross-encoder raises MRR in every mode. With `candidate_k=20` over 24 chunks, it ends up reranking nearly the whole corpus, so all three modes converge. On a real corpus, the first stage matters much more.
- The hashing embedder only matches words. Its row shows why a semantic embedder is the default.

Generation quality (faithfulness, answer correctness) isn't scored yet. See the roadmap.

## Configuration

All settings are environment variables. See [`.env.example`](.env.example).

| Variable | Default | Options |
|---|---|---|
| `RAG_EMBEDDER` | `sentence-transformers` | `sentence-transformers`, `openai`, `hash` |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | any ST model / OpenAI embedding model |
| `RAG_VECTOR_STORE` | `auto` (FAISS if installed, else NumPy) | `faiss`, `chroma`, `numpy` |
| `RAG_LLM` | `auto` (LLM if `OPENAI_API_KEY` set) | `openai`, `extractive` |
| `OPENAI_BASE_URL` / `RAG_LLM_MODEL` | OpenAI / `gpt-4o-mini` | any OpenAI-compatible endpoint |
| `RAG_RERANKER` | `none` | `cross-encoder` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `120` characters | |
| `RAG_TOP_K` / `RAG_CANDIDATE_K` / `RAG_RRF_K` | `4` / `20` / `60` | |
| `RAG_INDEX_DIR` | empty (in-memory) | path where the index is saved |
| `RAG_DOCS_DIR` | empty | folder to auto-ingest on startup |

## Design decisions

- **Chunking along sentence boundaries, not fixed windows.** Units are packed in order: paragraph, then sentence, then words, the last only for very long sentences. Chunks then never split mid-sentence, and the overlap repeats whole sentences, so a fact that spans a chunk boundary still lands complete in at least one chunk.
- **Markdown is split on headings before chunking.** Each chunk keeps its section title. That makes citations like `runbook.md, § Backfills` possible and stops a chunk from mixing two unrelated sections.
- **Content-hash chunk IDs.** Re-uploading the same file adds nothing. The test suite checks this.
- **RRF instead of a weighted score blend.** BM25 scores have no fixed range, while cosine similarities sit between -1 and 1. RRF only uses ranks, so it needs no score normalisation or weight tuning, which makes it a sensible default before you have labelled data.
- **BM25 written from scratch with the Lucene IDF.** The common `rank_bm25` Okapi variant can give negative IDF on small corpora (a single document scores below zero). The Lucene form, `ln(1 + (N − df + 0.5)/(df + 0.5))`, is always positive. There's a regression test for this.
- **Retrieve broadly, rerank narrowly.** Hybrid retrieval brings back `candidate_k` candidates. The expensive cross-encoder only scores those.
- **Plain HTTP for OpenAI-compatible APIs.** Calls go through `httpx` instead of a vendor SDK, so the same code works against OpenAI, vLLM, Ollama or a gateway. Tests swap in a mock transport.
- **A key-free extractive fallback.** CI, tests and first-time users get a working system with no secrets. Because it only returns source sentences word for word, it can't make anything up. Its trade-off is that it can't combine facts into a new answer.
- **Tests never download a model.** The tests inject a tiny hashing embedder into the pipeline (dependency injection), so the suite runs in a few seconds offline.

## Development

```bash
make install-dev   # pip install -e ".[dev]"
make lint          # ruff check + ruff format --check
make test          # pytest
make eval-offline  # retrieval eval with the hashing embedder
```

CI (GitHub Actions) runs Ruff, pytest and an offline evaluation smoke test on Python 3.10 and 3.12.

## Roadmap

- [ ] Evaluate generation quality: faithfulness/groundedness and answer correctness (e.g. LLM-as-judge or RAGAS), plus a larger, harder eval set with identifier-heavy questions.
- [ ] Approximate indexes (FAISS HNSW/IVF) and benchmarks once the corpus grows past exact search.
- [ ] Incremental re-indexing and deletion by document. Today the index only grows.
- [ ] Streaming answers (SSE) and conversation memory for follow-up questions.
- [ ] Query rewriting / HyDE and metadata filters (by source, date, section).
- [ ] Auth, rate limiting, structured logging and tracing (OpenTelemetry) for any real deployment.
- [ ] OCR for scanned PDFs, and table-aware parsing.

## License

[MIT](LICENSE) © Ramakrishna Chepuri
