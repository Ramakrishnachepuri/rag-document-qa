install:
	pip install -e ".[all]"

install-dev:  ## light install: no model downloads, enough for tests
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

test:
	pytest

api:
	RAG_DOCS_DIR=data/sample_docs uvicorn ragqa.api:app --reload --port 8000

api-offline:  ## no model download, no API key
	RAG_EMBEDDER=hash RAG_LLM=extractive RAG_DOCS_DIR=data/sample_docs uvicorn ragqa.api:app --reload --port 8000

ui:
	streamlit run app/streamlit_app.py

ingest:
	python scripts/ingest.py data/sample_docs

eval:
	python -m ragqa.evaluation --show-misses

eval-offline:
	python -m ragqa.evaluation --embedder hash

docker-up:
	docker compose up --build

docker-down:
	docker compose down

.PHONY: install install-dev lint format test api api-offline ui ingest eval eval-offline docker-up docker-down
