"""OpenAI-compatible providers, exercised against a mocked HTTP transport (no network, no key)."""

import json

import httpx
import numpy as np

from ragqa.embeddings import OpenAIEmbedder
from ragqa.generation import OpenAICompatibleLLM
from ragqa.models import Chunk, ScoredChunk


def test_chat_completion_request_and_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": " It is 42 [1]. "}}]})

    llm = OpenAICompatibleLLM(
        "sk-test",
        model="my-model",
        base_url="http://llm.local/v1",
        transport=httpx.MockTransport(handler),
    )
    ctx = [ScoredChunk(Chunk("c1", "The answer is 42.", {"source": "a.md"}), 1.0)]
    assert llm.generate("What is the answer?", ctx) == "It is 42 [1]."
    assert seen["url"] == "http://llm.local/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "my-model" and seen["body"]["temperature"] == 0.0
    assert "[1] (source: a.md)" in seen["body"]["messages"][1]["content"]


def test_openai_embedder_normalises_and_orders():
    def handler(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": [3.0, 4.0]} for i in range(len(inputs))][::-1]
        return httpx.Response(200, json={"data": data})

    emb = OpenAIEmbedder("sk-test", transport=httpx.MockTransport(handler))
    vecs = emb.embed(["a", "b"])
    assert vecs.shape == (2, 2) and emb.dim == 2
    np.testing.assert_allclose(vecs[0], [0.6, 0.8], rtol=1e-6)
