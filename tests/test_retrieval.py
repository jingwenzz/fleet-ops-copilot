from pathlib import Path

from fleet_ops_copilot.ingest import ingest_corpus
from fleet_ops_copilot.providers import FakeEmbeddingProvider
from fleet_ops_copilot.retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion

CORPUS = Path(__file__).resolve().parents[1] / "corpus"


def _retriever():
    store, _ = ingest_corpus(CORPUS, provider=FakeEmbeddingProvider())
    return HybridRetriever(store, provider=FakeEmbeddingProvider())


def test_bm25_finds_exact_error_code():
    retriever = _retriever()
    hits = retriever.search_bm25("FW VERIFY FAIL error code", k=3)
    assert hits[0][0].doc_id == "firmware-update-runbook"
    assert "Failure Handling" in hits[0][0].heading_path


def test_bm25_index_covers_all_chunks():
    store, chunks = ingest_corpus(CORPUS, provider=FakeEmbeddingProvider())
    index = BM25Index(chunks)
    assert len(index) == len(chunks)
    assert index.score("gateway LED amber", "gateway-device-manual-001") > 0.0
    assert index.score("nonexistenttermzz", "gateway-device-manual-001") == 0.0


def test_rrf_prefers_chunk_ranked_by_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], rrf_k=60)
    assert fused["a"] == fused["b"]
    assert fused["a"] > fused["c"]
    assert fused["a"] > fused["d"]


def test_hybrid_returns_sources_and_component_ranks():
    retriever = _retriever()
    results = retriever.search("What does a solid amber LED on the gateway mean?", k=5)
    assert len(results) == 5
    top = results[0]
    assert top.chunk.doc_id == "gateway-device-manual"
    assert "LED Codes" in top.chunk.heading_path
    assert top.bm25_rank is not None and top.vector_rank is not None
    assert top.score > 0.0


def test_hybrid_scores_are_sorted_descending():
    retriever = _retriever()
    results = retriever.search("how to roll back a configuration rollout", k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0].chunk.doc_id == "config-rollout-runbook"
