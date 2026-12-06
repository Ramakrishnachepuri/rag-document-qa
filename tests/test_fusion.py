import numpy as np
import pytest

from ragqa.embeddings import HashingEmbedder
from ragqa.models import Chunk, ScoredChunk
from ragqa.retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion, tokenize
from ragqa.vectorstores import FaissVectorStore, NumpyVectorStore


def _ranked(ids: list[str]) -> list[ScoredChunk]:
    return [ScoredChunk(Chunk(i, f"text {i}"), 1.0 / (r + 1)) for r, i in enumerate(ids)]


def test_rrf_scores_match_formula():
    fused = reciprocal_rank_fusion([_ranked(["a", "b", "c"]), _ranked(["b", "c", "d"])], k=60)
    scores = {s.chunk.id: s.score for s in fused}
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["d"] == pytest.approx(1 / 63)
    assert [s.chunk.id for s in fused][:2] == ["b", "c"]


def test_rrf_rewards_agreement_over_single_top_rank():
    fused = reciprocal_rank_fusion([_ranked(["x", "shared"]), _ranked(["y", "shared"])], k=1)
    # shared: 1/3 + 1/3 = 0.667 beats x or y: 1/2
    assert fused[0].chunk.id == "shared"


def test_rrf_handles_empty_lists_and_is_deterministic():
    assert reciprocal_rank_fusion([[], []]) == []
    a = reciprocal_rank_fusion([_ranked(["p", "q"]), _ranked(["q", "p"])])
    b = reciprocal_rank_fusion([_ranked(["p", "q"]), _ranked(["q", "p"])])
    assert [s.chunk.id for s in a] == [s.chunk.id for s in b]


def test_tokenize_drops_stopwords():
    assert tokenize("What is the RefineryLagHigh alert?") == ["refinerylaghigh", "alert"]


CORPUS = [
    Chunk("c1", "The error code E4012 means the disk quota was exceeded."),
    Chunk("c2", "Our cats enjoy sleeping in warm sunny places during the afternoon."),
    Chunk("c3", "Reciprocal rank fusion merges ranked lists using only their ranks."),
]


def test_bm25_finds_exact_identifier():
    idx = BM25Index()
    idx.add(CORPUS)
    assert idx.search("what does E4012 mean", 2)[0].chunk.id == "c1"
    assert idx.search("the of and", 2) == []  # only stopwords


@pytest.mark.parametrize("store_cls", [NumpyVectorStore, FaissVectorStore])
def test_vector_stores_agree(store_cls):
    pytest.importorskip("faiss") if store_cls is FaissVectorStore else None
    emb = HashingEmbedder(dim=128)
    store = store_cls(emb.dim)
    store.add(CORPUS, emb.embed([c.text for c in CORPUS]))
    res = store.search(emb.embed(["rank fusion of ranked lists"])[0], 2)
    assert res[0].chunk.id == "c3"
    assert len(store) == 3
    assert res[0].score >= res[1].score


def test_numpy_store_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        NumpyVectorStore(4).add(CORPUS, np.zeros((2, 4), dtype=np.float32))


def test_hybrid_retriever_modes():
    emb = HashingEmbedder(dim=128)
    store = NumpyVectorStore(emb.dim)
    store.add(CORPUS, emb.embed([c.text for c in CORPUS]))
    bm25 = BM25Index()
    bm25.add(CORPUS)
    r = HybridRetriever(emb, store, bm25, candidate_k=3)
    for mode in ("hybrid", "vector", "bm25"):
        hits = r.retrieve("disk quota error E4012", k=2, mode=mode)
        assert hits and hits[0].chunk.id == "c1"
        assert len(hits) <= 2
    with pytest.raises(ValueError):
        r.retrieve("x", mode="magic")


def test_bm25_single_document_scores_positive():
    idx = BM25Index()
    idx.add([Chunk("only", "The launch code word is PINEAPPLE-42.")])
    hits = idx.search("launch code word", 3)
    assert [h.chunk.id for h in hits] == ["only"] and hits[0].score > 0


def test_bm25_prefers_rarer_terms_and_shorter_docs():
    idx = BM25Index()
    idx.add(
        [
            Chunk("long", "apple " + "filler " * 50),
            Chunk("short", "apple banana"),
            Chunk("other", "banana cherry"),
        ]
    )
    assert idx.search("apple", 3)[0].chunk.id == "short"
