"""Heading aware Markdown chunking with deterministic chunk ids.

Strategy, as documented in DESIGN.md section 5:
split on headings first, target about 300 to 500 tokens per chunk with
about 50 tokens of overlap inside a section, keep code blocks whole when
they fit, and record full provenance metadata on every chunk.
Token counts are approximated as whitespace separated words, which is
adequate and transparent for a corpus of this size.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class Document:
    doc_id: str
    title: str
    doc_type: str
    version: str
    body: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading_path: str
    chunk_index: int
    text: str
    char_start: int
    char_end: int


@dataclass
class ChunkingConfig:
    max_words: int = 450
    overlap_words: int = 50

    def __post_init__(self) -> None:
        if self.max_words <= 0:
            raise ValueError("max_words must be positive")
        if not (0 <= self.overlap_words < self.max_words):
            raise ValueError("overlap_words must be in [0, max_words)")


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Parse a simple YAML like front matter block delimited by --- lines."""
    if not raw.startswith("---"):
        return {}, raw
    lines = raw.splitlines()
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, raw
    meta: dict = {}
    for line in lines[1:end]:
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"').strip("'")
    body = "\n".join(lines[end + 1:])
    return meta, body


def parse_document(raw: str, fallback_doc_id: str = "unknown") -> Document:
    meta, body = parse_front_matter(raw)
    return Document(
        doc_id=meta.get("doc_id", fallback_doc_id),
        title=meta.get("title", ""),
        doc_type=meta.get("doc_type", ""),
        version=meta.get("version", ""),
        body=body,
        metadata=meta,
    )


def _split_sections(body: str) -> list[tuple[str, str, int]]:
    """Return (heading_path, section_text, char_start) per heading section."""
    sections: list[tuple[str, str, int]] = []
    stack: list[str] = []
    current_heading = ""
    current_lines: list[str] = []
    current_start = 0
    offset = 0

    def flush(end_offset: int) -> None:
        text = "\n".join(current_lines).strip()
        body_lines = [ln for ln in current_lines if not _HEADING_RE.match(ln)]
        if text and any(ln.strip() for ln in body_lines):
            sections.append((current_heading, text, current_start))

    for line in body.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush(offset)
            level = len(m.group(1))
            title = m.group(2).strip()
            stack = stack[: level - 1] + [title]
            current_heading = " > ".join(stack)
            current_lines = [line]
            current_start = offset
        else:
            if not current_lines and not current_heading:
                current_start = offset
            current_lines.append(line)
        offset += len(line) + 1
    flush(offset)
    return sections


def _split_long_text(text: str, config: ChunkingConfig) -> list[str]:
    words = text.split()
    if len(words) <= config.max_words:
        return [text]
    pieces: list[str] = []
    step = config.max_words - config.overlap_words
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + config.max_words])
        if piece:
            pieces.append(piece)
        if start + config.max_words >= len(words):
            break
    return pieces


def chunk_document(doc: Document, config: ChunkingConfig | None = None) -> list[Chunk]:
    cfg = config or ChunkingConfig()
    chunks: list[Chunk] = []
    index = 0
    for heading_path, section_text, sec_start in _split_sections(doc.body):
        for piece in _split_long_text(section_text, cfg):
            start = doc.body.find(piece[:40], sec_start) if piece else sec_start
            if start < 0:
                start = sec_start
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}-{index:03d}",
                doc_id=doc.doc_id,
                title=doc.title,
                heading_path=heading_path,
                chunk_index=index,
                text=piece,
                char_start=start,
                char_end=start + len(piece),
            ))
            index += 1
    return chunks
