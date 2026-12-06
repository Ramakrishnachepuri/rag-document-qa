import pytest

from ragqa.ingestion import IngestionPipeline, clean_text, split_text
from ragqa.ingestion.chunking import chunk_documents
from ragqa.ingestion.loaders import load_bytes
from ragqa.models import Document


def _sentences(n: int) -> str:
    return " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(n))


def test_short_text_is_single_chunk():
    assert split_text("Just one short paragraph.", 100, 10) == ["Just one short paragraph."]


def test_chunks_respect_size_limit():
    chunks = split_text(_sentences(200), chunk_size=300, chunk_overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = split_text(_sentences(100), chunk_size=250, chunk_overlap=80)
    for a, b in zip(chunks, chunks[1:], strict=False):
        last_sentence_of_a = a.split(". ")[-1]
        assert last_sentence_of_a in b, "expected trailing sentence of a chunk to reappear"


def test_zero_overlap_has_no_repeats():
    chunks = split_text(_sentences(60), chunk_size=200, chunk_overlap=0)
    joined = " ".join(chunks)
    assert joined == _sentences(60)


def test_no_text_is_lost():
    text = _sentences(80)
    chunks = split_text(text, chunk_size=220, chunk_overlap=50)
    for i in range(80):
        assert any(f"Sentence number {i} " in c for c in chunks)


def test_overlong_sentence_is_split_by_words():
    long_sentence = "word " * 500
    chunks = split_text(long_sentence.strip(), chunk_size=100, chunk_overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    assert sum(c.count("word") for c in chunks) >= 500


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


def test_chunk_metadata_and_stable_ids():
    docs = [Document("Alpha beta gamma. " * 50, {"source": "a.md", "section": "Intro"})]
    first = chunk_documents(docs, 200, 40)
    second = chunk_documents(docs, 200, 40)
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)
    assert all(c.metadata["source"] == "a.md" and c.metadata["section"] == "Intro" for c in first)
    assert [c.metadata["chunk_index"] for c in first] == list(range(len(first)))


def test_markdown_sections_become_metadata():
    md = (
        b"# Title\n\nIntro text here.\n\n## Setup\n\nInstall things.\n\n```\n# not a heading\n```\n"
    )
    docs = load_bytes(md, "guide.md")
    assert [d.metadata.get("section") for d in docs] == ["Title", "Setup"]
    assert "# not a heading" in docs[1].text


def test_clean_text_unwraps_lines_and_fixes_hyphenation():
    raw = "This is a hard-\nwrapped line\nthat continues.\n\n\n\nNew   paragraph."
    assert clean_text(raw) == "This is a hardwrapped line that continues.\n\nNew paragraph."


def test_clean_text_keeps_list_items():
    assert clean_text("Steps:\n- one\n- two") == "Steps:\n- one\n- two"


def test_unsupported_extension():
    with pytest.raises(ValueError):
        load_bytes(b"data", "file.docx")


def test_pdf_loading_with_page_metadata():
    from tests.pdf_utils import make_pdf

    pdf = make_pdf(["First page about apples.", "Second page about oranges."])
    chunks = IngestionPipeline(200, 20).from_bytes(pdf, "fruit.pdf")
    assert [c.metadata["page"] for c in chunks] == [1, 2]
    assert "oranges" in chunks[1].text
    assert chunks[1].citation_label() == "fruit.pdf, p.2"
