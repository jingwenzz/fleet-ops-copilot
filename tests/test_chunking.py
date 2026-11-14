from fleet_ops_copilot.chunking import ChunkingConfig, chunk_document, parse_document

SAMPLE = """---
doc_id: sample-doc
title: Sample Doc
doc_type: manual
version: "1.0"
---

# Sample Doc

## First Section

Alpha beta gamma. The gateway LED is green when online.

## Second Section

Delta epsilon zeta. Battery below twenty percent is a warning.
"""


def test_front_matter_parsed():
    doc = parse_document(SAMPLE)
    assert doc.doc_id == "sample-doc"
    assert doc.title == "Sample Doc"
    assert "Sample Doc" in doc.body


def test_heading_boundaries():
    doc = parse_document(SAMPLE)
    chunks = chunk_document(doc)
    headings = [c.heading_path for c in chunks]
    assert any("First Section" in h for h in headings)
    assert any("Second Section" in h for h in headings)


def test_deterministic_chunk_ids():
    doc = parse_document(SAMPLE)
    a = [c.chunk_id for c in chunk_document(doc)]
    b = [c.chunk_id for c in chunk_document(doc)]
    assert a == b
    assert a[0] == "sample-doc-000"


def test_long_section_splits_with_overlap():
    body = " ".join(f"word{i}" for i in range(1000))
    raw = f"---\ndoc_id: long-doc\ntitle: Long\n---\n\n# Long\n\n## Only\n\n{body}\n"
    doc = parse_document(raw)
    chunks = chunk_document(doc, ChunkingConfig(max_words=200, overlap_words=50))
    assert len(chunks) > 1
    # overlap: the first word of chunk 1 also appears inside chunk 0
    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    assert second_words[0] in first_words
    assert len(first_words) <= 200
