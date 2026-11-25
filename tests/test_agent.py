from pathlib import Path

from fleet_ops_copilot.agent import (
    Agent,
    AgentTools,
    ToolCall,
)
from fleet_ops_copilot.ingest import ingest_corpus
from fleet_ops_copilot.providers import FakeEmbeddingProvider
from fleet_ops_copilot.retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"


def _tools():
    store, _ = ingest_corpus(CORPUS, provider=FakeEmbeddingProvider())
    retriever = HybridRetriever(store, provider=FakeEmbeddingProvider())
    return AgentTools(retriever)


def _agent(**kwargs):
    return Agent(_tools(), **kwargs)


def test_device_status_known_device():
    result = _tools().get_device_status("gw-002")
    assert result["found"] is True
    assert result["status"] == "degraded"
    assert result["error_state"] == "cloud_unreachable"
    assert result["simulation"] is True


def test_device_status_unknown_device_is_not_found_not_invented():
    result = _tools().get_device_status("gw-999")
    assert result["found"] is False
    assert "gw-999" in result["error"]
    assert "status" not in result


def test_rollout_status_known_and_unknown():
    tools = _tools()
    result = tools.get_rollout_status("rollout-2026-11-b")
    assert result["found"] is True
    assert result["phase"] == "failed"
    assert result["failed"] == 8
    assert result["target_count"] == 50
    missing = tools.get_rollout_status("rollout-1999-01-z")
    assert missing["found"] is False


def test_search_docs_returns_chunks_with_sources():
    result = _tools().search_docs(
        "gateway solid amber LED cannot reach the cloud", k=3
    )
    assert result["found"] is True
    assert result["results"]
    top = result["results"][0]
    assert top["doc_id"] in {
        "gateway-device-manual",
        "connectivity-loss-guide",
    }
    assert top["heading_path"]
    assert top["chunk_id"]


def test_agent_diagnosis_combines_device_status_and_docs():
    response = _agent().run("Why is gw-002 not reporting to the cloud?")
    assert response.completed is True
    assert response.limit_reached is False
    names = [c.tool_name for c in response.tool_calls]
    assert names == ["get_device_status", "search_docs"]
    assert "cannot reach the cloud" in response.answer
    assert "simulated" in response.answer
    assert "[" in response.answer and "]" in response.answer


def test_agent_healthy_device_needs_no_doc_search():
    response = _agent().run("What is the status of sensor-001?")
    assert response.completed is True
    assert [c.tool_name for c in response.tool_calls] == ["get_device_status"]
    assert "active" in response.answer
    assert "86 percent" in response.answer


def test_agent_failed_rollout_combines_rollout_status_and_docs():
    response = _agent().run("Is rollout-2026-11-b in trouble?")
    assert response.completed is True
    names = [c.tool_name for c in response.tool_calls]
    assert names == ["get_rollout_status", "search_docs"]
    assert "failed" in response.answer
    assert "8" in response.answer


def test_agent_document_question_uses_search_docs_only():
    response = _agent().run(
        "How do you roll back a configuration rollout to the previous version?"
    )
    assert response.completed is True
    assert [c.tool_name for c in response.tool_calls] == ["search_docs"]
    assert "config-rollout-runbook" in response.answer


def test_agent_unknown_device_says_not_found():
    response = _agent().run("What is the status of gw-999?")
    assert response.completed is True
    assert "cannot be confirmed" in response.answer
    assert [c.tool_name for c in response.tool_calls] == ["get_device_status"]


def test_tool_call_log_records_every_call():
    response = _agent().run("Why is gw-002 not reporting to the cloud?")
    assert len(response.tool_calls) == 2
    for index, log in enumerate(response.tool_calls, start=1):
        assert log.step == index
        assert log.timestamp
        assert log.tool_name
        assert log.arguments
        assert log.result_summary
        assert log.duration_ms >= 0
        assert log.ok is True
    as_dict = response.to_dict()
    assert as_dict["tool_calls"][0]["tool_name"] == "get_device_status"


class _AlwaysSearchPlanner:
    def next_call(self, question, observations):
        return ToolCall("search_docs", {"query": question, "k": 1})


def test_step_limit_ends_run_with_partial_answer():
    response = _agent(planner=_AlwaysSearchPlanner(), max_steps=3).run(
        "What does a solid amber LED on the gateway mean?"
    )
    assert response.completed is False
    assert response.limit_reached is True
    assert len(response.tool_calls) == 3
    assert "step limit" in response.answer
    assert "could not be confirmed" in response.answer


class _ExplodingTools(AgentTools):
    def dispatch(self, call):
        raise RuntimeError("simulated tool failure")


def test_tool_error_is_an_observation_not_a_crash():
    store, _ = ingest_corpus(CORPUS, provider=FakeEmbeddingProvider())
    retriever = HybridRetriever(store, provider=FakeEmbeddingProvider())
    agent = Agent(_ExplodingTools(retriever))
    response = agent.run("What is the status of sensor-001?")
    assert response.completed is False
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].ok is False
    assert "tool error" in response.tool_calls[0].result_summary
    assert "could not be confirmed" in response.answer
