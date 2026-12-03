"""Text loading, cleaning and chunking."""

from __future__ import annotations

import html
import re
from pathlib import Path

_TAG_RE = re.compile(r"<[^>]+>")
_BLOCK_TAG_RE = re.compile(r"</?(p|div|br|li|ul|ol|h[1-6]|tr)[^>]*>", re.IGNORECASE)
_SPACES_RE = re.compile(r"[ \t ]+")
_BULLET_RE = re.compile(r"^\s*([-*•●▪]|\d+[.)])\s+")


def html_to_text(raw: str) -> str:
    """Convert an HTML fragment (possibly HTML-escaped twice) to plain text with line breaks."""
    text = html.unescape(html.unescape(raw or ""))
    text = _BLOCK_TAG_RE.sub("\n", text)
    text = _TAG_RE.sub(" ", text)
    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def load_cv(path: str | Path) -> str:
    """Read a CV from a PDF or plain-text/Markdown file."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    return path.read_text(encoding="utf-8").strip()


def chunk_text(text: str, max_words: int = 60, min_words: int = 4) -> list[str]:
    """Split text into short passages for retrieval.

    Every bullet point or line becomes its own unit, so one requirement maps to one
    passage; consecutive short lines are merged up to ``max_words`` and very long
    paragraphs are split on sentence boundaries.
    """
    units: list[str] = []
    for line in text.splitlines():
        line = _BULLET_RE.sub("", line).strip()
        if not line:
            continue
        words = line.split()
        if len(words) <= max_words:
            units.append(line)
            continue
        sentence_buf: list[str] = []
        for sentence in re.split(r"(?<=[.;:!?])\s+", line):
            if sentence_buf and len(" ".join(sentence_buf + [sentence]).split()) > max_words:
                units.append(" ".join(sentence_buf))
                sentence_buf = []
            sentence_buf.append(sentence)
        if sentence_buf:
            units.append(" ".join(sentence_buf))

    chunks: list[str] = []
    buf: list[str] = []
    for unit in units:
        if len(unit.split()) >= min_words * 3:
            if buf:
                chunks.append(" ".join(buf))
                buf = []
            chunks.append(unit)
            continue
        buf.append(unit)
        if len(" ".join(buf).split()) >= min_words * 3:
            chunks.append(" ".join(buf))
            buf = []
    if buf:
        tail = " ".join(buf)
        if chunks and len(tail.split()) < min_words:
            chunks[-1] = f"{chunks[-1]} {tail}"
        else:
            chunks.append(tail)
    return chunks


def normalise(text: str) -> str:
    """Lower-case and collapse whitespace and quotes, for robust substring checks."""
    text = text.lower().replace("’", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip()
