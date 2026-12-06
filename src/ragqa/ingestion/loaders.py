"""Document loaders for PDF, Markdown and plain text."""

from __future__ import annotations

import io
import re
from pathlib import Path

from ragqa.models import Document

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def load_path(path: str | Path) -> list[Document]:
    """Load a file, or every supported file under a directory (recursively)."""
    path = Path(path)
    if path.is_dir():
        docs: list[Document] = []
        for p in sorted(path.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                docs.extend(load_bytes(p.read_bytes(), p.name))
        return docs
    return load_bytes(path.read_bytes(), path.name)


def load_bytes(data: bytes, filename: str) -> list[Document]:
    """Load raw file bytes. PDFs yield one Document per page; Markdown one per section."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix!r} ({filename})")
    if suffix == ".pdf":
        return _load_pdf(data, filename)
    text = data.decode("utf-8", errors="replace")
    if suffix in {".md", ".markdown"}:
        return _split_markdown_sections(text, filename)
    return [Document(text=text, metadata={"source": filename, "type": "text"})]


def _load_pdf(data: bytes, filename: str) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(
                Document(text=text, metadata={"source": filename, "type": "pdf", "page": i})
            )
    return docs


def _split_markdown_sections(text: str, filename: str) -> list[Document]:
    """Split Markdown on headings so each chunk can carry its section title as metadata."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            sections.append((match.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    docs = []
    for title, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        meta = {"source": filename, "type": "markdown"}
        if title:
            meta["section"] = title
        docs.append(Document(text=body, metadata=meta))
    return docs
