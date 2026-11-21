"""HTTP layer for the QA service, built with FastAPI.

This module is deliberately thin: all retrieval, refusal, generation,
and citation validation logic lives in qa.py. FastAPI is used only at
this edge, as stated in DESIGN.md section 2.

Run locally after installing the api extra:

    pip install -e ".[api]"
    uvicorn fleet_ops_copilot.api:app --app-dir src

Then:

    curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
        -d '{"question": "What does a solid amber LED on the gateway mean?"}'

The default wiring uses the deterministic fake embedding provider and
the extractive language model stand in, so the service runs offline
with no API key. Real providers plug in behind the same interfaces.
"""
from __future__ import annotations

from pathlib import Path

try:
    from fastapi import FastAPI
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover, depends on environment
    raise ImportError(
        "the API layer needs the api extra: pip install -e \".[api]\""
    ) from exc

from .ingest import ingest_corpus
from .providers import ExtractiveLLMProvider, FakeEmbeddingProvider
from .qa import QAConfig, QAService
from .retrieval import HybridRetriever

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[2] / "corpus"


class AskRequest(BaseModel):
    question: str
    k: int | None = Field(default=None, ge=1, le=10)


def create_app(
    corpus_dir: str | Path | None = None,
    qa_config: QAConfig | None = None,
) -> FastAPI:
    provider = FakeEmbeddingProvider()
    store, chunks = ingest_corpus(corpus_dir or DEFAULT_CORPUS_DIR, provider=provider)
    retriever = HybridRetriever(store, provider=provider)
    service = QAService(retriever, ExtractiveLLMProvider(), config=qa_config)

    app = FastAPI(title="FleetOps Copilot", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "documents": len({c.doc_id for c in chunks}),
            "chunks": len(chunks),
            "embedding_provider": "FakeEmbeddingProvider (deterministic, offline)",
            "llm_provider": "ExtractiveLLMProvider (deterministic, offline, not a real model)",
        }

    @app.post("/ask")
    def ask(request: AskRequest) -> dict:
        return service.answer(request.question, k=request.k).to_dict()

    return app


app = create_app()
