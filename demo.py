"""Scripted end to end demo for FleetOps Copilot.

Usage:
    python demo.py

Runs five fixed scenarios against the real pipeline, offline, with the
deterministic fake embedding provider and the extractive language model
stand in. No API key is required and no real model is called.

Scenarios:
1. Grounded question answering with citations (amber LED question).
2. Refusal when the corpus has no evidence (capital of France).
3. Agent diagnosis that combines a device status tool call with a
   document search (gw-002 not reporting to the cloud).
4. Agent diagnosis of a failed rollout (rollout-2026-11-b).
5. Agent handling of an unknown device id without inventing a state
   (gw-999).

All fleet data is fictional simulation data. The printed answers come
from this run only; nothing is hard coded in this script except the
scenario questions.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fleet_ops_copilot.agent import Agent, AgentTools  # noqa: E402
from fleet_ops_copilot.ingest import ingest_corpus  # noqa: E402
from fleet_ops_copilot.providers import (  # noqa: E402
    ExtractiveLLMProvider,
    FakeEmbeddingProvider,
)
from fleet_ops_copilot.qa import QAService  # noqa: E402
from fleet_ops_copilot.retrieval import HybridRetriever  # noqa: E402

CORPUS = ROOT / "corpus"


@dataclass
class ScenarioResult:
    title: str
    question: str
    kind: str
    answer: str
    refused: bool = False
    refusal_reason: str | None = None
    citations: list[str] | None = None
    tool_calls: list[str] | None = None


def build_services(corpus_dir: str | Path = CORPUS):
    """Wire the offline pipeline once and return (qa_service, agent, stats)."""
    provider = FakeEmbeddingProvider()
    store, chunks = ingest_corpus(corpus_dir, provider=provider)
    retriever = HybridRetriever(store, provider=provider)
    qa = QAService(retriever, ExtractiveLLMProvider())
    agent = Agent(AgentTools(retriever))
    stats = {
        "documents": len({c.doc_id for c in chunks}),
        "chunks": len(chunks),
    }
    return qa, agent, stats


def run_demo(corpus_dir: str | Path = CORPUS) -> list[ScenarioResult]:
    qa, agent, _stats = build_services(corpus_dir)
    results: list[ScenarioResult] = []

    response = qa.answer("What does a solid amber LED on the gateway mean?")
    results.append(ScenarioResult(
        title="Grounded answer with citations",
        question=response.question,
        kind="qa",
        answer=response.answer,
        refused=response.refused,
        refusal_reason=response.refusal_reason,
        citations=[
            f"[{c.doc_id}, {c.heading_path}]" for c in response.citations
        ],
    ))

    response = qa.answer("What is the capital of France?")
    results.append(ScenarioResult(
        title="Refusal when evidence is insufficient",
        question=response.question,
        kind="qa",
        answer=response.answer,
        refused=response.refused,
        refusal_reason=response.refusal_reason,
        citations=[],
    ))

    for title, question in [
        ("Agent diagnosis for a degraded gateway",
         "Why is gw-002 not reporting to the cloud?"),
        ("Agent diagnosis for a failed rollout",
         "Is rollout-2026-11-b in trouble?"),
        ("Agent handling of an unknown device",
         "What is the status of gw-999?"),
    ]:
        agent_response = agent.run(question)
        results.append(ScenarioResult(
            title=title,
            question=agent_response.question,
            kind="agent",
            answer=agent_response.answer,
            tool_calls=[
                f"step {log.step}: {log.tool_name}({log.arguments})"
                f" -> {log.result_summary}"
                for log in agent_response.tool_calls
            ],
        ))
    return results


def format_results(results: list[ScenarioResult], stats: dict) -> str:
    lines = [
        "FleetOps Copilot demo (offline, simulated fleet data)",
        f"Corpus: {stats['documents']} documents, {stats['chunks']} chunks",
        "Providers: FakeEmbeddingProvider and ExtractiveLLMProvider"
        " (deterministic stand ins, not real models)",
        "",
    ]
    for index, result in enumerate(results, start=1):
        lines.append(f"Scenario {index}: {result.title}")
        lines.append(f"Question: {result.question}")
        if result.kind == "qa" and result.refused:
            lines.append("Outcome: refused")
            lines.append(f"Reason: {result.refusal_reason}")
        else:
            lines.append(f"Answer: {result.answer}")
        if result.citations:
            lines.append("Citations: " + "; ".join(result.citations))
        if result.tool_calls:
            lines.append("Tool calls:")
            for entry in result.tool_calls:
                lines.append(f"  {entry}")
        lines.append("")
    lines.append(
        "Known limitation: a near miss question that reuses real section"
        " vocabulary (for example a purple LED, which the corpus never"
        " mentions) can still be answered. See README Limitations."
    )
    return "\n".join(lines)


def main() -> int:
    _qa, _agent, stats = build_services()
    results = run_demo()
    print(format_results(results, stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
