# FleetOps Copilot

Device operations assistant that answers questions over operations documents with citations, refuses when evidence is insufficient, and uses tools over simulated fleet data for diagnosis.

Status: v1 complete. Corpus ingestion, chunking, hybrid retrieval (BM25 plus vector, fused with reciprocal rank fusion), the grounded question answering service, the agent tool calling loop over simulated fleet data, the full evaluation over golden set v2, and a scripted end to end demo are in place. See `RESUME_BULLETS.md` for the resume draft grounded in the evaluation report.

All fleet and document content in `corpus/` is fictional simulation data for a portfolio project.

## Layout

- `corpus/`: self authored Markdown operations documents with front matter metadata.
- `src/fleet_ops_copilot/`: chunking, provider interfaces, local vector store, ingestion, hybrid retrieval, recall evaluation, the QA service (`qa.py`), its FastAPI layer (`api.py`), the simulated fleet data (`fleet_data.py`), and the agent loop (`agent.py`).
- `eval/`: golden set v2 (35 questions: 26 answerable, 5 refusal, 4 agent), the recall evaluation script, and the full evaluation script with its generated reports.
- `tests/`: offline tests using a deterministic fake embedding provider. No API key is required.
- `demo.py`: scripted end to end demo with five scenarios (grounded answer, refusal, two agent diagnoses, unknown device).
- `RESUME_BULLETS.md`: resume bullet draft, every claim traced to code or to the evaluation report.
- `DESIGN.md`: architecture, corpus plan, and evaluation plan.

## Run tests

```bash
python -m pytest
```

## Demo

```bash
python demo.py
```

The demo runs five fixed scenarios against the real offline pipeline: a grounded answer with citations for the amber LED question, a refusal for a question the corpus does not cover, an agent diagnosis for gateway gw-002 that combines `get_device_status` with `search_docs`, an agent diagnosis for the failed rollout-2026-11-b, and an unknown device (gw-999) that the agent reports as unconfirmed instead of inventing a state. Tool call logs are printed for the agent scenarios.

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

## Evaluation

```bash
python eval/evaluate_full.py
```

The full evaluation runs golden set v2 and writes `eval/full_report.json` and `eval/full_report.md`. It reports retrieval recall@k for BM25, vector, and hybrid separately, QA groundedness under a documented lexical rubric (every answer sentence must be supported by the chunks it cites, at least 90 percent content token overlap), refusal correctness on questions the corpus deliberately does not answer, and agent tool sequence and answer fact checks. One known limitation probe (a purple LED question the corpus never mentions) is run and reported separately, never counted in the metrics. All numbers come from the actual run with the deterministic fake embedding provider and the extractive language model stand in, so they measure this offline pipeline, not a real model.

## Limitations

Small self authored corpus, simulated data only, fake embedding provider for offline tests, and no production deployment claims. The extractive language model stand in may include a sibling sentence from the same document section (for example another LED state from the same list); every sentence is still copied from a cited source, but precise selection waits on a real language model. A near miss question that reuses the vocabulary of a real section (asking about a purple LED, which the corpus never mentions) can pass the refusal gates, because its words overlap a genuine chunk; the citation still points at the real source so a reader can verify the answer.
