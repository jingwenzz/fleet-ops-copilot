"""Corpus ingestion: parse, chunk, embed, and store."""
from __future__ import annotations

from pathlib import Path

from .chunking import Chunk, ChunkingConfig, chunk_document, parse_document
from .providers import EmbeddingProvider, FakeEmbeddingProvider
from .store import LocalVectorStore


def load_corpus(corpus_dir: str | Path) -> list:
    docs = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        docs.append(parse_document(raw, fallback_doc_id=path.stem))
    return docs


def ingest_corpus(
    corpus_dir: str | Path,
    provider: EmbeddingProvider | None = None,
    config: ChunkingConfig | None = None,
) -> tuple[LocalVectorStore, list[Chunk]]:
    emb = provider or FakeEmbeddingProvider()
    store = LocalVectorStore()
    all_chunks: list[Chunk] = []
    for doc in load_corpus(corpus_dir):
        chunks = chunk_document(doc, config=config)
        vectors = emb.embed_texts([c.text for c in chunks])
        store.add(chunks, vectors)
        all_chunks.extend(chunks)
    return store, all_chunks
