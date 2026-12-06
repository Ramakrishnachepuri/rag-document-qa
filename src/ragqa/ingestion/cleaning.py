"""Text normalisation applied before chunking."""

from __future__ import annotations

import re
import unicodedata

_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SINGLE_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")
_SPACES = re.compile(r"[ \t\f\v]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise unicode and whitespace, re-join hyphenated line breaks (common in PDFs),
    and unwrap hard-wrapped lines while preserving paragraph breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [line.rstrip() for line in text.split("\n")]
    # Keep list items and table rows on their own lines; unwrap everything else.
    joined: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        is_structural = (
            stripped[:2] in {"- ", "* ", "+ "}
            or stripped.startswith("|")
            or (stripped[:1].isdigit() and stripped[1:3].startswith(". "))
        )
        if joined and joined[-1] and line and not is_structural:
            joined[-1] = joined[-1] + " " + stripped
        else:
            joined.append(line)
    text = "\n".join(joined)
    text = _SPACES.sub(" ", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()
