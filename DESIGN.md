# FleetOps Copilot Design

Status: design for v1, written before any implementation code.
Scope source: PLAN.md. Anything not listed in the v1 scope of PLAN.md is out of scope here.

## 1. Purpose

FleetOps Copilot is an AI application layer for device operations. It answers questions over a small, self authored set of operations documents with citations, refuses to answer when the retrieved evidence is insufficient, and can call tools to look up simulated device and rollout status before giving a diagnosis path. A small golden evaluation set measures retrieval and answer quality so that every claim about the system can be traced to code or to a real evaluation report.

It completes a three project portfolio chain: MiniServe covers the inference layer, device-rollout covers the device platform layer, and this project covers the AI application layer.

## 2. V1 scope and non goals

In scope, exactly as in PLAN.md:

1. A versioned corpus of self authored Markdown operations documents.
2. Ingestion with a documented chunking strategy, a pluggable embedding provider interface, and a local vector store. Tests use a deterministic fake embedding provider by default, so the full test suite runs with no API key.
3. Hybrid retrieval combining BM25 and vector search, returning chunks with source attribution.
4. A question answering service whose answers are grounded in retrieved chunks and carry citations, with an explicit refusal path when evidence is insufficient.
5. An agent tool calling loop with three tools over simulated fleet data: get_device_status, get_rollout_status, and search_docs. Every tool call is logged.
6. An evaluation set of about 30 golden questions measuring retrieval recall@k and answer groundedness, producing an evaluation report.
7. A scripted end to end demo and a README that states the limitations.

Out of scope:

1. No lock in to any real LLM vendor. A real provider is only wired in after Zhang supplies an API key. No provider call result is ever fabricated.
2. No polished frontend, no multi user support, no production deployment claims.
3. No framework magic around the core. Chunking, retrieval, and the agent loop are implemented directly in this codebase. Frameworks are used only at the edges, namely FastAPI for the HTTP service and the test runner.
4. No real operations data. All fleet data is simulated and labelled as simulation wherever it appears.

## 3. Architecture

Components: Ingestion parses, chunks, and embeds Markdown docs into a local vector store plus a BM25 index. The hybrid retriever returns top k chunks to the QA service, which produces a grounded answer with citations or a refusal. The agent loop decides, calls tools, observes, and repeats, logging every tool call. The evaluation harness runs the golden set and writes a report. The full ASCII diagram and the component responsibility table are in the local DESIGN.md file of the same name; reproduce the section text faithfully from the pasted content in this task and keep the component table rows: Ingestion, Retriever, QA service, Agent loop, Tools, Evaluation with their responsibilities and must not do notes as written in section 3 of the source document, which states Ingestion must not call a real provider in tests, Retriever must not generate answer text, QA service must not answer from model memory, Agent loop must not loop without a step limit, Tools must not invent state not in the simulated data, and Evaluation must not report numbers that were not produced by a run.

## 4. Corpus plan

The corpus is small, self authored, and versioned with the repository. Planned document set for corpus v1 (about 8 to 10 documents): device manuals for gateway and sensor node, configuration rollout and firmware update runbooks, connectivity loss, battery drain, and failed rollout troubleshooting guides, and an operations FAQ. Corpus rules: front matter with doc_id, title, doc_type, version, and a simulation notice; meaningful headings; self contained facts; golden questions traceable to chunks; corpus changes versioned with code.

## 5. Ingestion and chunking

Split on Markdown headings first. Target chunk size is about 300 to 500 tokens, with about 50 tokens of overlap inside one section. Tables and code blocks are kept whole when they fit. Every chunk records chunk_id, doc_id, title, heading path, chunk index, and character offsets. chunk_id is deterministic, derived from doc_id and chunk index. A local vector store sits behind a small interface, and the BM25 index is built from the same chunk records.

## 6. Provider interfaces

All model access goes through provider interfaces. EmbeddingProvider provides embed_texts, embed_query, and dimension. LLMProvider provides complete over Message objects and returns a Completion. A deterministic fake embedding provider ships with the codebase and is the default in tests. A real provider is added only behind the same interface and only after an API key is provided. Every evaluation report records which providers produced its numbers.

## 7. Retrieval design

Hybrid retrieval: BM25 scores chunks lexically, vector search scores by cosine similarity, and the two lists are fused with reciprocal rank fusion. The retriever returns top k chunks with chunk_id, doc_id, title, heading path, fusion score, and component ranks. k is a parameter and evaluation reports state the k they used.

## 8. Question answering design

The QA service uses FastAPI and a strict grounding contract: retrieve first, answer only from retrieved chunks, cite every factual sentence as [doc_id, heading], and refuse with a short explanation when evidence is insufficient. The response separates answer text, citations, retrieved chunks used, and a refused flag.

## 9. Agent design

Tools: get_device_status takes device_id and returns status, firmware version, last seen, battery, and error state from the simulated fleet table. get_rollout_status takes rollout_id and returns phase, target count, succeeded, failed, pending, and current step from the simulated rollout table. search_docs takes query and k and returns ranked chunks with sources. The loop is a hand written decide, call, observe cycle with a hard limit of 6 tool calls per question. Every tool call is logged with step number, timestamp, tool name, arguments, result summary, and duration. Tool errors are observations, not crashes.

## 10. Evaluation plan

About 30 golden questions with question text, expected source doc_id, reference answer, and category. Metrics are retrieval recall@k, groundedness checked with a documented rubric, and refusal correctness. Numbers only come from an actual run, and reports record date, corpus version, chunking parameters, providers, and k values.

## 11. Testing strategy

Unit tests for chunking, BM25, rank fusion, and the agent loop. Integration tests that ingest the real corpus with the fake provider. Refusal tests with questions outside the corpus. All tests run offline with no API key.

## 12. Demo and README plan

A scripted end to end scenario covering ingestion, a document question, a troubleshooting question, an agent diagnosis question, and a refusal question. The README explains the system, how to run it, how evaluation works, and its limitations.

## 13. Design self check against PLAN.md

Every PLAN.md v1 item maps to a section of this design: corpus to section 4, chunking and providers to sections 5 and 6, hybrid retrieval to section 7, grounded QA to section 8, agent tools to section 9, evaluation to section 10, and demo and README to section 12. No item outside the PLAN.md v1 scope has been added.
