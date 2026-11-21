import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from fleet_ops_copilot.api import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_health_reports_corpus_and_providers(client):
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["documents"] == 8
    assert data["chunks"] == 26


def test_ask_returns_grounded_answer_with_citations(client):
    response = client.post(
        "/ask", json={"question": "What does a solid amber LED on the gateway mean?"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is False
    assert "cannot reach the cloud" in data["answer"]
    assert data["citations"][0]["doc_id"] == "gateway-device-manual"


def test_ask_refuses_out_of_corpus_question(client):
    response = client.post("/ask", json={"question": "What is the capital of France?"})
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is True
    assert data["answer"] == ""
    assert data["refusal_reason"]


def test_ask_rejects_invalid_k(client):
    response = client.post("/ask", json={"question": "gateway LED", "k": 99})
    assert response.status_code == 422
