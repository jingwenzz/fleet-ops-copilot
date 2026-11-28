"""Run the retrieval recall evaluation and write the report files.

Usage:
    python eval/evaluate_recall.py

Writes eval/recall_report.json and eval/recall_report.md next to this
script. Uses the deterministic fake embedding provider, so the run works
offline with no API key. Report numbers come only from this run.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fleet_ops_copilot.chunking import ChunkingConfig  # noqa: E402
from fleet_ops_copilot.evaluation import evaluate_recall, load_golden_set  # noqa: E402
from fleet_ops_copilot.ingest import ingest_corpus  # noqa: E402
from fleet_ops_copilot.providers import FakeEmbeddingProvider  # noqa: E402
from fleet_ops_copilot.retrieval import HybridRetriever  # noqa: E402


def main() -> None:
    provider = FakeEmbeddingProvider()
    config = ChunkingConfig()
    store, chunks = ingest_corpus(ROOT / "corpus", provider=provider, config=config)
    retriever = HybridRetriever(store, provider=provider)
    questions = load_golden_set(ROOT / "eval" / "golden_set.json")
    result = evaluate_recall(retriever, questions, ks=(1, 3, 5))
    report = {
        "date": date.today().isoformat(),
        "golden_set": "eval/golden_set.json v2 (answerable questions only)",
        "corpus_documents": len({c.doc_id for c in chunks}),
        "corpus_chunks": len(chunks),
        "chunking": {"max_words": config.max_words, "overlap_words": config.overlap_words},
        "providers": {
            "embedding": "FakeEmbeddingProvider (deterministic, offline, not a real model)",
            "retrieval": "BM25 plus vector, fused with reciprocal rank fusion (rrf_k=60)",
        },
        **result,
    }
    out_dir = ROOT / "eval"
    (out_dir / "recall_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Retrieval Recall Report",
        "",
        f"Date: {report['date']}",
        f"Golden set: {report['golden_set']} ({report['question_count']} questions)",
        f"Corpus: {report['corpus_documents']} documents, {report['corpus_chunks']} chunks",
        f"Chunking: max_words={config.max_words}, overlap_words={config.overlap_words}",
        "Embedding provider: FakeEmbeddingProvider (deterministic, offline, not a real model)",
        "Retrieval: BM25 plus vector, fused with reciprocal rank fusion (rrf_k=60)",
        f"Hit rule: {report['hit_rule']}",
        "",
        "| Method | recall@1 | recall@3 | recall@5 |",
        "| --- | --- | --- | --- |",
    ]
    for method in ("bm25", "vector", "hybrid"):
        r = report["recall"][method]
        lines.append(
            f"| {method} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | {r['recall@5']:.3f} |"
        )
    lines += ["", "Per question detail is in recall_report.json.", ""]
    (out_dir / "recall_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["recall"], indent=2))
    print(f"questions={report['question_count']} chunks={report['corpus_chunks']}")


if __name__ == "__main__":
    main()
