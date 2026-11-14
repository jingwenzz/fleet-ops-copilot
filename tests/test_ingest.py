from pathlib import Path

from fleet_ops_copilot.ingest import ingest_corpus, load_corpus
from fleet_ops_copilot.providers import FakeEmbeddingProvider

CORPUS = Path(__file__).resolve().parents[1] / "corpus"


def test_corpus_has_eight_documents():
    docs = load_corpus(CORPUS)
    assert len(docs) == 8
    assert all(d.doc_id and d.title for d in docs)


def test_ingest_produces_chunks_for_every_doc():
    store, chunks = ingest_corpus(CORPUS, provider=FakeEmbeddingProvider())
    assert len(store) == len(chunks)
    assert len(chunks) >= 16
    doc_ids = {c.doc_id for c in chunks}
    assert len(doc_ids) == 8


def test_store_search_and_persistence(tmp_path):
    store, chunks = ingest_corpus(CORPUS, provider=FakeEmbeddingProvider())
    provider = FakeEmbeddingProvider()
    results = store.search_by_vector(provider.embed_query("gateway LED amber"), k=3)
    assert len(results) == 3
    assert all(-1.0 <= score <= 1.0 for _, score in results)
    path = tmp_path / "store.json"
    store.save(path)
    from fleet_ops_copilot.store import LocalVectorStore
    loaded = LocalVectorStore.load(path)
    assert len(loaded) == len(store)
    assert loaded.all_chunks()[0].chunk_id == store.all_chunks()[0].chunk_id


def test_delete_by_doc_id():
    store, _ = ingest_corpus(CORPUS, provider=FakeEmbeddingProvider())
    before = len(store)
    removed = store.delete_by_doc_id("operations-faq")
    assert removed > 0
    assert len(store) == before - removed
    assert store.get("operations-faq-000") is None
