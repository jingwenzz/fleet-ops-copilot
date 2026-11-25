# FleetOps Copilot

Device operations assistant that answers questions over operations documents with citations, refuses when evidence is insufficient, and uses tools over simulated fleet data for diagnosis.

Status: early build. Corpus ingestion, chunking, hybrid retrieval (BM25 plus vector, fused with reciprocal rank fusion), the grounded question answering service, and the agent tool calling loop over simulated fleet data are in place, with a first recall evaluation in `eval/`. The full evaluation is built in a later step and is not claimed here.

All fleet and document content in `corpus/` is fictional simulation data for a portfolio project.

## Layout

- `corpus/`: self authored Markdown operations documents with front matter metadata.
- `src/fleet_ops_copilot/`: chunking, provider interfaces, local vector store, ingestion, hybrid retrieval, recall evaluation, the QA service (`qa.py`), its FastAPI layer (`api.py`), the simulated fleet data (`fleet_data.py`), and the agent loop (`agent.py`).
- `eval/`: golden set v1 and the recall evaluation script with its generated report.
- `tests/`: offline tests using a deterministic fake embedding provider. No API key is required.
- `DESIGN.md`: architecture, corpus plan, and evaluation plan.

## Run tests

```bash
python -m pytest
```

## Ask questions

The QA service answers only from retrieved chunks, cites every sentence as [doc_id, heading], and refuses when the evidence is too weak. Refusal is decided by two calibrated gates (top BM25 score and question token coverage) plus a mechanical citation check on the generated answer, so an uncited or fabricated answer is turned into a refusal instead of being returned.

```bash
pip install -e ".[api]"
uvicorn fleet_ops_copilot.api:app --app-dir src
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
    -d '{"question": "What does a solid amber LED on the gateway mean?"}'
```

The default language model is a deterministic extractive stand in that copies the strongest source sentences with their citations. It is not a real model. A real provider can be wired behind the same interface once an API key is supplied.

## Agent

The agent answers questions that need fleet state, not just documents. It runs a hand written decide, call, observe loop with three tools: `get_device_status` and `get_rollout_status` over the simulated fleet table in `fleet_data.py`, and `search_docs` over the hybrid retriever. A deterministic rule based planner routes the question: status tools for a specific device or rollout, document search for how and why questions, and both combined for a diagnosis (fetch the state first, then search the matching troubleshooting guide). Every tool call is logged with its step, timestamp, arguments, result summary, and duration, and the log is part of the response. The loop stops after at most 6 tool calls and then returns a partial answer that states what could not be confirmed. An unknown device or rollout id returns a not found result, and the agent says so instead of guessing a state.

## Limitations

Small self authored corpus, simulated data only, fake embedding provider for offline tests, and no production deployment claims. The extractive language model stand in may include a sibling sentence from the same document section (for example another LED state from the same list); every sentence is still copied from a cited source, but precise selection waits on a real language model. A near miss question that reuses the vocabulary of a real section (asking about a purple LED, which the corpus never mentions) can pass the refusal gates, because its words overlap a genuine chunk; the citation still points at the real source so a reader can verify the answer.
