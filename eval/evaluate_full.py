"""Run the full evaluation and write the report files.

Usage:
    python eval/evaluate_full.py

Runs, over golden set v2 (35 questions):
- retrieval recall@k for BM25, vector, and hybrid (answerable questions),
- QA groundedness and refusal correctness (DESIGN.md section 10 rubric,
  implemented in evaluation.judge_groundedness),
- agent tool sequence and answer fact checks,
- one documented limitation probe (the purple LED near miss from qa.py),
  reported separately and never counted in the metrics above.

Writes eval/full_report.json and eval/full_report.md next to this script.
Uses the deterministic fake embedding provider and the extractive language
model stand in, so the run works offline with no API key. Report numbers
come only from this run.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fleet_ops_copilot.agent import Agent, AgentTools  # noqa: E402
from fleet_ops_copilot.chunking import ChunkingConfig  # noqa: E402
from fleet_ops_copilot.evaluation import (  # noqa: E402
    evaluate_agent,
    evaluate_qa,
    evaluate_recall,
    load_golden_set,
)
from fleet_ops_copilot.ingest import ingest_corpus  # noqa: E402
from fleet_ops_copilot.providers import (  # noqa: E402
    ExtractiveLLMProvider,
    FakeEmbeddingProvider,
)
from fleet_ops_copilot.qa import QAService  # noqa: E402
from fleet_ops_copilot.retrieval import HybridRetriever  # noqa: E402

LIMITATION_PROBE = "What does a purple LED on the gateway mean?"


def main() -> None:
    provider = FakeEmbeddingProvider()
    config = ChunkingConfig()
    store, chunks = ingest_corpus(ROOT / "corpus", provider=provider, config=config)
    retriever = HybridRetriever(store, provider=provider)
    questions = load_golden_set(ROOT / "eval" / "golden_set.json")

    recall = evaluate_recall(retriever, questions, ks=(1, 3, 5))
    service = QAService(retriever, ExtractiveLLMProvider())
    qa = evaluate_qa(service, questions)
    agent = Agent(AgentTools(retriever))
    agent_eval = evaluate_agent(agent, questions)

    probe = service.answer(LIMITATION_PROBE)
    limitation_probe = {
        "question": LIMITATION_PROBE,
        "counted_in_metrics": False,
        "expected": "refusal, because the corpus never mentions a purple LED",
        "actual_refused": probe.refused,
        "answer": probe.answer,
        "note": (
            "Known limitation documented in qa.py: a near miss question that "
            "reuses the vocabulary of a real section can pass both refusal "
            "gates. The outcome of this run is recorded as observed."
        ),
    }

    report = {
        "date": date.today().isoformat(),
        "golden_set": "eval/golden_set.json v2",
        "corpus_documents": len({c.doc_id for c in chunks}),
        "corpus_chunks": len(chunks),
        "chunking": {"max_words": config.max_words, "overlap_words": config.overlap_words},
        "providers": {
            "embedding": "FakeEmbeddingProvider (deterministic, offline, not a real model)",
            "llm": "ExtractiveLLMProvider (deterministic offline stand in, not a real model)",
            "retrieval": "BM25 plus vector, fused with reciprocal rank fusion (rrf_k=60)",
        },
        "groundedness_rubric": (
            "An answer is grounded when every sentence is supported by the "
            "chunks it cites: the citation must resolve to a retrieved source "
            "chunk, and at least 90 percent of the sentence content tokens "
            "must appear in the cited chunk text (light prefix matching). "
            "This is a lexical support check, not semantic entailment."
        ),
        "recall": recall,
        "qa": qa,
        "agent": agent_eval,
        "limitation_probe": limitation_probe,
    }
    out_dir = ROOT / "eval"
    (out_dir / "full_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Full Evaluation Report",
        "",
        f"Date: {report['date']}",
        f"Golden set: {report['golden_set']} "
        f"({recall['question_count']} answerable, {qa['refusal_count']} refusal, "
        f"{agent_eval['case_count']} agent)",
        f"Corpus: {report['corpus_documents']} documents, {report['corpus_chunks']} chunks",
        f"Chunking: max_words={config.max_words}, overlap_words={config.overlap_words}",
        "Embedding provider: FakeEmbeddingProvider (deterministic, offline, not a real model)",
        "Language model: ExtractiveLLMProvider (deterministic offline stand in, not a real model)",
        "Retrieval: BM25 plus vector, fused with reciprocal rank fusion (rrf_k=60)",
        "",
        "## Retrieval recall",
        "",
        f"Hit rule: {recall['hit_rule']}",
        "",
        "| Method | recall@1 | recall@3 | recall@5 |",
        "| --- | --- | --- | --- |",
    ]
    for method in ("bm25", "vector", "hybrid"):
        r = recall["recall"][method]
        lines.append(
            f"| {method} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | {r['recall@5']:.3f} |"
        )
    lines += [
        "",
        "## Question answering",
        "",
        f"Answerable questions: {qa['answerable_count']}, answered: {qa['answered_count']} "
        f"(answer rate {qa['answer_rate']:.3f})",
        f"Grounded answers: {qa['grounded_count']} of {qa['answered_count']} answered "
        f"(grounded rate {qa['grounded_rate_of_answered']:.3f})",
        f"Refusal questions: {qa['refusal_count']}, correctly refused: "
        f"{qa['refusal_correct_count']} (refusal accuracy {qa['refusal_accuracy']:.3f})",
        "",
        f"Groundedness rubric: {report['groundedness_rubric']}",
        "",
        "## Agent",
        "",
        f"Cases: {agent_eval['case_count']}, tool sequence correct: "
        f"{agent_eval['tool_sequence_correct']} (accuracy {agent_eval['tool_sequence_accuracy']:.3f}), "
        f"passed overall: {agent_eval['passed']} (pass rate {agent_eval['pass_rate']:.3f})",
        "",
        "## Known limitation probe (not counted in the metrics)",
        "",
        f"Question: {LIMITATION_PROBE}",
        f"Expected: {limitation_probe['expected']}",
        f"Actual: {'refused' if limitation_probe['actual_refused'] else 'answered'}",
        "",
        "Per question detail, including every groundedness judgement, is in full_report.json.",
        "",
    ]
    (out_dir / "full_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"recall hybrid={recall['recall']['hybrid']}")
    print(f"qa answered={qa['answered_count']}/{qa['answerable_count']} "
          f"grounded={qa['grounded_count']} refusal={qa['refusal_correct_count']}/{qa['refusal_count']}")
    print(f"agent passed={agent_eval['passed']}/{agent_eval['case_count']}")
    print(f"limitation probe refused={limitation_probe['actual_refused']}")


if __name__ == "__main__":
    main()
