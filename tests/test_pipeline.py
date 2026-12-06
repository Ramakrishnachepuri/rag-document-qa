from ragqa.embeddings import HashingEmbedder
from ragqa.evaluation import evaluate, load_qa
from ragqa.rag import RAGPipeline


def test_ingest_directory_and_unanswerable(pipeline, sample_docs):
    n = pipeline.ingest_path(sample_docs)
    assert n == pipeline.num_chunks > 0
    assert set(pipeline.sources()) == {p.name for p in sample_docs.glob("*.md")}
    ans = pipeline.query("What is the boiling point of mercury on Venus?")
    assert ans.mode == "extractive"


def test_save_and_load_roundtrip(pipeline, sample_docs, settings, tmp_path):
    pipeline.ingest_path(sample_docs)
    pipeline.save(tmp_path)
    restored = RAGPipeline(settings, embedder=HashingEmbedder(dim=256))
    restored.load(tmp_path)
    assert restored.num_chunks == pipeline.num_chunks
    q = "How long do I have to return my laptop?"
    assert [c.chunk.id for c in restored.retrieve(q)] == [c.chunk.id for c in pipeline.retrieve(q)]


def test_evaluation_runs_on_sample_set(pipeline, sample_docs):
    pipeline.ingest_path(sample_docs)
    qa = load_qa(sample_docs.parent / "eval" / "qa.jsonl")
    result = evaluate(pipeline, qa, k=4, mode="bm25")
    assert result.n == len(qa) == 24
    assert 0.0 <= result.mrr <= result.hit_rate <= 1.0
