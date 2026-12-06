"""Answer generation with inline citations.

Two providers share one interface:
* ``OpenAICompatibleLLM`` calls any OpenAI-compatible /chat/completions endpoint
  (OpenAI, Azure-style gateways, vLLM, Ollama, LM Studio ...).
* ``ExtractiveGenerator`` needs no API key: it selects the sentences from the retrieved
  context that best overlap the question and returns them verbatim with citations.
  It never invents text, which makes it a safe default for demos, tests and CI.
"""

from __future__ import annotations

import re
from typing import Protocol

from ragqa.config import Settings
from ragqa.models import ScoredChunk
from ragqa.retrieval import tokenize

NO_ANSWER = "I could not find an answer to that in the indexed documents."

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite every claim with the passage number in square brackets, e.g. [1] or [2][3]. "
    "If the passages do not contain the answer, say you could not find it in the documents. "
    "Be concise."
)


def format_context(contexts: list[ScoredChunk]) -> str:
    blocks = []
    for i, sc in enumerate(contexts, start=1):
        blocks.append(f"[{i}] (source: {sc.chunk.citation_label()})\n{sc.chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, contexts: list[ScoredChunk]) -> list[dict[str, str]]:
    user = f"Context passages:\n\n{format_context(contexts)}\n\nQuestion: {question}\nAnswer:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class Generator(Protocol):
    mode: str

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str: ...


class OpenAICompatibleLLM:
    mode = "llm"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        temperature: float = 0.0,
        transport=None,
    ):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for LLM generation")
        import httpx

        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )
        self.model = model
        self.temperature = temperature

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str:
        if not contexts:
            return NO_ANSWER
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "messages": build_messages(question, contexts),
                "temperature": self.temperature,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


class ExtractiveGenerator:
    """Key-free fallback: return the most question-relevant sentences, each with a citation."""

    mode = "extractive"

    def __init__(self, max_sentences: int = 3, min_overlap: int = 1):
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str:
        q_terms = set(tokenize(question))
        if not contexts or not q_terms:
            return NO_ANSWER
        candidates: list[tuple[float, int, int, str]] = []
        for ci, sc in enumerate(contexts):
            for si, sent in enumerate(_SENT_SPLIT.split(sc.chunk.text)):
                sent = sent.strip()
                if len(sent) < 20:
                    continue
                overlap = len(q_terms & set(tokenize(sent)))
                if overlap < self.min_overlap:
                    continue
                # Prefer coverage of the question, then higher-ranked passages.
                score = overlap / len(q_terms) + 0.05 / (ci + 1)
                candidates.append((score, ci, si, sent))
        if not candidates:
            return NO_ANSWER
        ranked = sorted(candidates, key=lambda c: -c[0])
        # Drop weak matches: keep sentences scoring at least half as well as the best one.
        floor = ranked[0][0] * 0.5
        best = [c for c in ranked if c[0] >= floor][: self.max_sentences]
        best.sort(key=lambda c: (c[1], c[2]))  # keep reading order
        return " ".join(f"{sent} [{ci + 1}]" for _, ci, _, sent in best)


_CITE = re.compile(r"\[(\d+)\]")


def cited_indices(answer: str, n_contexts: int) -> list[int]:
    """1-based passage numbers referenced in the answer, in first-mention order."""
    seen: list[int] = []
    for m in _CITE.finditer(answer):
        i = int(m.group(1))
        if 1 <= i <= n_contexts and i not in seen:
            seen.append(i)
    return seen


def build_generator(settings: Settings) -> Generator:
    kind = settings.resolved_llm()
    if kind == "openai":
        return OpenAICompatibleLLM(
            settings.openai_api_key, settings.llm_model, settings.openai_base_url
        )
    if kind == "extractive":
        return ExtractiveGenerator()
    raise ValueError(f"Unknown LLM provider: {settings.llm!r}")
