import json
from pathlib import Path

from fleet_ops_copilot.evaluation import evaluate_recall, load_golden_set
from fleet_ops_copilot.ingest import ingest_corpus, load_corpus
from fleet_ops_copilot.providers import FakeEmbeddingProvider
from fleet_ops_copilot.retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden_set.json"


def test_golden_set_schema_and_sources_exist():
    data = json.loads(GOLDEN.read_text(encoding="utf-8"))
    questions = data["questions"]
    assert len(questions) >= 20
    docs = {d.doc_id: d for d in load_corpus(ROOT / "corpus")}
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
    categories = {q["category"] for q in questions}
    assert categories == {
        "direct_fact", "procedure", "troubleshooting", "refusal", "agent",
    }
    for q in questions:
        assert q["question"] and q["reference_answer"]
        if q["category"] in {"direct_fact", "procedure", "troubleshooting"}:
            assert q["expected_doc_id"] in docs
            assert q["expected_heading"] in docs[q["expected_doc_id"]].body
        elif q["category"] == "refusal":
            assert q["expected_doc_id"] is None
        else:  # agent
            assert q["expected_tools"] and q["expected_answer_contains"]


def test_evaluate_recall_reports_all_methods():
    store, _ = ingest_corpus(ROOT / "corpus", provider=FakeEmbeddingProvider())
    retriever = HybridRetriever(store, provider=FakeEmbeddingProvider())
    questions = load_golden_set(GOLDEN)
    report = evaluate_recall(retriever, questions, ks=(1, 3, 5))
    answerable = [q for q in questions if q.get("expected_doc_id")]
    assert report["question_count"] == len(answerable) == 26
    for method in ("bm25", "vector", "hybrid"):
        for k in (1, 3, 5):
            value = report["recall"][method][f"recall@{k}"]
            assert 0.0 <= value <= 1.0
    recalls = [report["recall"]["hybrid"][f"recall@{k}"] for k in (1, 3, 5)]
    assert recalls == sorted(recalls)
