# Full Evaluation Report

Date: 2026-11-28
Golden set: eval/golden_set.json v2 (26 answerable, 5 refusal, 4 agent)
Corpus: 8 documents, 26 chunks
Chunking: max_words=450, overlap_words=50
Embedding provider: FakeEmbeddingProvider (deterministic, offline, not a real model)
Language model: ExtractiveLLMProvider (deterministic offline stand in, not a real model)
Retrieval: BM25 plus vector, fused with reciprocal rank fusion (rrf_k=60)

## Retrieval recall

Hit rule: a top k chunk matching both expected_doc_id and expected_heading

| Method | recall@1 | recall@3 | recall@5 |
| --- | --- | --- | --- |
| bm25 | 0.885 | 1.000 | 1.000 |
| vector | 0.654 | 0.846 | 0.923 |
| hybrid | 0.731 | 0.962 | 0.962 |

## Question answering

Answerable questions: 26, answered: 26 (answer rate 1.000)
Grounded answers: 26 of 26 answered (grounded rate 1.000)
Refusal questions: 5, correctly refused: 5 (refusal accuracy 1.000)

Groundedness rubric: An answer is grounded when every sentence is supported by the chunks it cites: the citation must resolve to a retrieved source chunk, and at least 90 percent of the sentence content tokens must appear in the cited chunk text (light prefix matching). This is a lexical support check, not semantic entailment.

## Agent

Cases: 4, tool sequence correct: 4 (accuracy 1.000), passed overall: 4 (pass rate 1.000)

## Known limitation probe (not counted in the metrics)

Question: What does a purple LED on the gateway mean?
Expected: refusal, because the corpus never mentions a purple LED
Actual: answered

Per question detail, including every groundedness judgement, is in full_report.json.
