# Resume Bullets Draft

Every claim below traces to code in this repository or to
`eval/full_report.md` (generated 2026-11-28 from golden set v2). No
claim assumes a real language model: the offline pipeline uses a
deterministic fake embedding provider and an extractive language model
stand in, and the bullets say so where it matters.

## Bullets

- Built FleetOps Copilot, a device operations assistant in Python that
  answers questions over a self authored corpus of 8 operations
  documents (26 chunks) with per sentence citations, and refuses when
  retrieved evidence is too weak instead of guessing.
- Implemented the retrieval core by hand: heading based chunking with
  overlap, an Okapi BM25 index, vector search over a local store, and
  reciprocal rank fusion for hybrid retrieval, behind pluggable
  embedding and language model provider interfaces so the offline test
  suite runs with no API key.
- Designed two calibrated refusal gates (top BM25 score and question
  token coverage) plus a mechanical citation validation step that
  converts an uncited or fabricated answer into a refusal; thresholds
  were set from measured scores on the golden set and on out of corpus
  probes, not chosen in the abstract.
- Built a hand written agent loop (decide, call, observe) with three
  tools, `get_device_status`, `get_rollout_status`, and `search_docs`,
  over simulated fleet data, with a 6 step limit, a full tool call log
  on every run, and explicit unconfirmed answers for unknown device or
  rollout ids.
- Created a 35 question golden set (26 answerable, 5 refusal, 4 agent)
  and a full evaluation that reports retrieval recall@k per method,
  QA groundedness under a documented lexical rubric, refusal accuracy,
  and agent tool sequence accuracy. Measured results: hybrid
  recall@5 0.962, grounded answers 26 of 26, refusals 5 of 5, agent
  cases 4 of 4.
- Reported limitations honestly in the evaluation: BM25 alone reached
  recall@5 1.000 and beat the hybrid on this corpus because the fake
  embedding carries weak semantic signal, and a near miss question
  (a purple LED the corpus never mentions) still passes the refusal
  gates. Both findings are documented in the report and the README.
- Exposed the QA service through a thin FastAPI layer (`/health` and
  `/ask`) and covered the pipeline with an offline test suite
  (54 tests passing at v1 wrap up, including demo scenario tests).

## Short version (pick two or three for a one page resume)

- Built a cited, refusal aware RAG assistant for device operations in
  Python, with hand written BM25 plus vector hybrid retrieval and a
  mechanical citation check that turns unsupported answers into
  refusals.
- Added a tool calling agent over simulated fleet data (device status,
  rollout status, document search) with logged tool calls and a step
  limit, and evaluated the whole system on a 35 question golden set:
  grounded 26 of 26, refusal 5 of 5, agent 4 of 4.
