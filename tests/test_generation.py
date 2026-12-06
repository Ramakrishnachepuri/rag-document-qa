from ragqa.config import Settings
from ragqa.generation import (
    NO_ANSWER,
    ExtractiveGenerator,
    build_generator,
    build_messages,
    cited_indices,
)
from ragqa.models import Chunk, ScoredChunk


def _ctx(*texts):
    return [
        ScoredChunk(Chunk(f"id{i}", t, {"source": f"doc{i}.md"}), 1.0) for i, t in enumerate(texts)
    ]


def test_extractive_answer_cites_supporting_passage():
    ctx = _ctx(
        "Bananas are yellow when ripe.", "The stipend for home office equipment is 750 dollars."
    )
    ans = ExtractiveGenerator().generate("How large is the home office stipend?", ctx)
    assert "750 dollars" in ans and "[2]" in ans


def test_extractive_returns_no_answer_without_overlap():
    assert (
        ExtractiveGenerator().generate("quantum chromodynamics?", _ctx("Cats sleep a lot."))
        == NO_ANSWER
    )
    assert ExtractiveGenerator().generate("anything", []) == NO_ANSWER


def test_cited_indices_filters_out_of_range_and_dupes():
    assert cited_indices("A [2] B [1][2] C [9] D [0]", 3) == [2, 1]


def test_prompt_contains_numbered_sources():
    msgs = build_messages("Q?", _ctx("alpha", "beta"))
    assert msgs[0]["role"] == "system" and "[1]" in msgs[0]["content"]
    assert (
        "[1] (source: doc0.md)" in msgs[1]["content"]
        and "[2] (source: doc1.md)" in msgs[1]["content"]
    )


def test_auto_mode_falls_back_to_extractive_without_key():
    s = Settings()
    s.llm, s.openai_api_key = "auto", ""
    assert build_generator(s).mode == "extractive"
