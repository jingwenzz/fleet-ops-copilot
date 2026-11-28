from pathlib import Path

from fleet_ops_copilot.agent import Agent, AgentTools
from fleet_ops_copilot.evaluation import (
    evaluate_agent,
    evaluate_qa,
    judge_groundedness,
    load_golden_set,
)
from fleet_ops_copilot.ingest import ingest_corpus
from fleet_ops_copilot.providers import ExtractiveLLMProvider, FakeEmbeddingProvider
from fleet_ops_copilot.qa import QAService
from fleet_ops_copilot.retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden_set.json"


def _stack():
    store, _ = ingest_corpus(ROOT / "corpus", provider=FakeEmbeddingProvider())
    retriever = HybridRetriever(store, provider=FakeEmbeddingProvider())
    service = QAService(retriever, ExtractiveLLMProvider())
    return retriever, service


def test_groundedness_judge_accepts_copied_sentence():
    _, service = _stack()
    response = service.answer("What does a solid amber LED on the gateway mean?")
    judgement = judge_groundedness(response)
    assert judgement["grounded"]
    assert judgement["sentences"]
    assert all(s["supported"] for s in judgement["sentences"])


def test_groundedness_judge_rejects_refusal():
    _, service = _stack()
    response = service.answer("What is the capital of France?")
    judgement = judge_groundedness(response)
    assert not judgement["grounded"]
    assert judgement["reason"] == "answer was refused"


def test_evaluate_qa_scores_answerable_and_refusal_separately():
    _, service = _stack()
    questions = load_golden_set(GOLDEN)
    result = evaluate_qa(service, questions)
    assert result["answerable_count"] == 26
    assert result["answered_count"] == 26
    assert result["refusal_count"] == 5
    assert result["refusal_correct_count"] == 5
    assert result["grounded_count"] >= 1
    assert len(result["per_question"]) == 31


def test_evaluate_agent_scores_tool_sequence_and_facts():
    retriever, _ = _stack()
    agent = Agent(AgentTools(retriever))
    questions = load_golden_set(GOLDEN)
    result = evaluate_agent(agent, questions)
    assert result["case_count"] == 4
    assert result["tool_sequence_correct"] >= 1
    for row in result["per_question"]:
        assert row["actual_tools"] == row["expected_tools"] or not row["tool_sequence_match"]
