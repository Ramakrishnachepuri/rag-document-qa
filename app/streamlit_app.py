"""Streamlit front end for the RAG Document QA API.

Run the API first (`make api`), then `make ui`. Set RAG_API_URL to point elsewhere.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="RAG Document QA", page_icon="📄", layout="wide")
st.title("📄 RAG Document QA")
st.caption("Ask questions about your PDFs and Markdown files. Answers cite their sources.")


def api_get(path: str):
    r = requests.get(f"{API_URL}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


with st.sidebar:
    st.header("Index")
    try:
        health = api_get("/health")
        st.success(f"API online · {health['chunks']} chunks")
        st.caption(
            f"Embedder: `{health['embedder']}`  \nVector store: `{health['vector_store']}`  \n"
            f"Generator: `{health['generator']}`"
        )
        if health["sources"]:
            with st.expander("Indexed sources"):
                for s in health["sources"]:
                    st.write(f"- {s}")
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API_URL}: {exc}")
        st.stop()

    uploads = st.file_uploader(
        "Add documents", type=["pdf", "md", "markdown", "txt"], accept_multiple_files=True
    )
    if uploads and st.button("Ingest", type="primary"):
        files = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploads
        ]
        with st.spinner("Chunking and embedding..."):
            r = requests.post(f"{API_URL}/ingest", files=files, timeout=600)
        if r.ok:
            body = r.json()
            st.success(f"Added {body['chunks_added']} chunks from {len(body['files'])} file(s)")
            st.rerun()
        else:
            st.error(r.text)

    st.header("Retrieval")
    mode = st.radio("Mode", ["hybrid", "vector", "bm25"], horizontal=True)
    top_k = st.slider("Passages (top k)", 1, 10, 4)

question = st.text_input("Question", placeholder="e.g. What caused the checkout outage?")
if question:
    with st.spinner("Retrieving and answering..."):
        r = requests.post(
            f"{API_URL}/query",
            json={"question": question, "top_k": top_k, "mode": mode},
            timeout=120,
        )
    if not r.ok:
        st.error(r.json().get("detail", r.text))
    else:
        out = r.json()
        st.subheader("Answer")
        st.write(out["answer"])
        st.caption(f"Generation mode: {out['mode']}")
        if out["citations"]:
            st.subheader("Citations")
            for c in out["citations"]:
                st.markdown(f"**[{c['index']}]** {c['label']}")
        st.subheader("Retrieved passages")
        for i, ctx in enumerate(out["contexts"], start=1):
            with st.expander(f"[{i}] {ctx['label']} · score {ctx['score']:.4f}"):
                st.write(ctx["text"])
