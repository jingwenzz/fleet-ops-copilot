from pathlib import Path

from fleet_ops_copilot.evaluation import load_golden_set
from fleet_ops_copilot.ingest import ingest_corpus
from fleet_ops_copilot.providers import (
    Completion,
    ExtractiveLLMProvider,
    FakeEmbeddingProvider,
)
from fleet_ops_copilot.qa import QAConfig, QAService
from fleet_ops_copilot.retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
GOLDEN = ROOT / "eval" / "golden_set.json"


def _service(llm=None, config=None):
    store, _ = ingest_corpus(CORPUS, provider=FakeEmbeddingProvider())
    retriever = HybridRetriever(store, provider=FakeEmbeddingProvider())
    return QAService(retriever, llm or ExtractiveLLMProvider(), config=config)


def test_grounded_answer_carries_resolvable_citations():
    response = _service().answer("What does a solid amber LED on the gateway mean?")
    assert not response.refused
    assert response.refusal_reason is None
    assert "cannot reach the cloud" in response.answer
    assert response.citations
    top = response.citations[0]
    assert top.doc_id == "gateway-device-manual"
    assert "LED Codes" in top.heading_path
    source_ids = {r.chunk.chunk_id for r in response.sources}
    assert top.chunk_id in source_ids
    assert f"[{top.doc_id}, {top.heading_path}]" in response.answer


def test_procedure_answer_cites_the_runbook():
    response = _service().answer(
        "How do you roll back a configuration rollout to the previous version?"
    )
    assert not response.refused
    assert "previous configuration version" in response.answer
    assert any(
        c.doc_id == "config-rollout-runbook" and "Rollback" in c.heading_path
        for c in response.citations
    )


def test_faq_answer_uses_both_retention_facts():
    response = _service().answer(
        "How long does the platform retain uploaded telemetry and configuration history?"
    )
    assert not response.refused
    assert "ninety days" in response.answer
    assert "one year" in response.answer


def test_all_golden_questions_are_answered():
    service = _service()
    questions = [
        q for q in load_golden_set(GOLDEN)
        if q["category"] in {"direct_fact", "procedure", "troubleshooting"}
    ]
    refused = [q["id"] for q in questions if service.answer(q["question"]).refused]
    assert refused == []


def test_refusal_for_out_of_corpus_questions():
    service = _service()
    for question in (
        "What is the capital of France?",
        "How do I bake sourdough bread at home?",
        "Explain quantum entanglement in simple terms",
        "What is the stock price of the gateway company today?",
        "How do I reset the sensor node password?",
    ):
        response = service.answer(question)
        assert response.refused, question
        assert response.answer == ""
        assert response.refusal_reason
        assert response.citations == []
        assert response.sources == []


def test_refusal_for_empty_and_vague_questions():
    service = _service()
    assert service.answer("").refused
    assert service.answer("   ").refused
    assert service.answer("What is it?").refused


def test_model_level_refusal_when_gates_are_disabled():
    config = QAConfig(min_bm25_score=0.0, min_coverage=0.0)
    response = _service(config=config).answer("What is the capital of France?")
    assert response.refused
    assert "insufficient evidence" in response.refusal_reason


class _UncitedLLM:
    def complete(self, messages):
        return Completion(text="The gateway is fine and everything works.")


class _FabricatedCitationLLM:
    def complete(self, messages):
        return Completion(
            text="The gateway reboots itself. [secret-manual, Hidden Chapter]"
        )


class _PartiallyCitedLLM:
    def complete(self, messages):
        return Completion(
            text=(
                "A solid amber LED means the gateway cannot reach the cloud. "
                "[gateway-device-manual, Gateway Device Manual > LED Codes] "
                "It also dances on Tuesdays."
            )
        )


def test_uncited_answer_is_turned_into_refusal():
    response = _service(llm=_UncitedLLM()).answer(
        "What does a solid amber LED on the gateway mean?"
    )
    assert response.refused
    assert "grounding validation" in response.refusal_reason
    assert response.answer == ""


def test_fabricated_citation_is_turned_into_refusal():
    response = _service(llm=_FabricatedCitationLLM()).answer(
        "What does a solid amber LED on the gateway mean?"
    )
    assert response.refused
    assert "does not resolve" in response.refusal_reason


def test_partially_cited_answer_is_turned_into_refusal():
    response = _service(llm=_PartiallyCitedLLM()).answer(
        "What does a solid amber LED on the gateway mean?"
    )
    assert response.refused
    assert "without a citation" in response.refusal_reason


def test_response_dict_shape_for_evaluation_and_demo():
    response = _service().answer("When are the planned maintenance windows?")
    data = response.to_dict()
    assert data["refused"] is False
    assert "Tuesdays" in data["answer"]
    assert data["citations"][0]["doc_id"] == "operations-faq"
    assert data["sources"][0]["chunk_id"] == data["citations"][0]["chunk_id"]
    assert len(data["retrieved"]) == 8
    refused = _service().answer("What is the capital of France?").to_dict()
    assert refused["refused"] is True
    assert refused["answer"] == ""
    assert refused["citations"] == []
    assert len(refused["retrieved"]) == 8


def test_extractive_provider_is_deterministic():
    provider = ExtractiveLLMProvider()
    service = _service(llm=provider)
    first = service.answer("What is the most common cause of battery drain in a sensor node?")
    second = service.answer("What is the most common cause of battery drain in a sensor node?")
    assert first.answer == second.answer
    assert "weak signal" in first.answer
