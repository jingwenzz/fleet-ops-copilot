from pathlib import Path

import demo

ROOT = Path(__file__).resolve().parents[1]


def test_demo_runs_five_scenarios():
    results = demo.run_demo(ROOT / "corpus")
    assert len(results) == 5


def test_demo_grounded_scenario_has_citations():
    results = demo.run_demo(ROOT / "corpus")
    grounded = results[0]
    assert grounded.refused is False
    assert grounded.citations
    assert "amber" in grounded.answer.lower()


def test_demo_refusal_scenario_is_refused():
    results = demo.run_demo(ROOT / "corpus")
    refusal = results[1]
    assert refusal.refused is True
    assert refusal.refusal_reason


def test_demo_agent_scenarios_log_tool_calls():
    results = demo.run_demo(ROOT / "corpus")
    diagnosis = results[2]
    assert diagnosis.tool_calls
    joined = " ".join(diagnosis.tool_calls)
    assert "get_device_status" in joined
    assert "search_docs" in joined
    unknown = results[4]
    assert "gw-999" in unknown.answer
    assert "cannot be confirmed" in unknown.answer or "could not" in unknown.answer or "not" in unknown.answer.lower()
