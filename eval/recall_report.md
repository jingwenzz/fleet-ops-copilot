# Retrieval Recall Report

Date: 2026-11-28
Golden set: eval/golden_set.json v2 (answerable questions only) (26 questions)
Corpus: 8 documents, 26 chunks
Chunking: max_words=450, overlap_words=50
Embedding provider: FakeEmbeddingProvider (deterministic, offline, not a real model)
Retrieval: BM25 plus vector, fused with reciprocal rank fusion (rrf_k=60)
Hit rule: a top k chunk matching both expected_doc_id and expected_heading

| Method | recall@1 | recall@3 | recall@5 |
| --- | --- | --- | --- |
| bm25 | 0.885 | 1.000 | 1.000 |
| vector | 0.654 | 0.846 | 0.923 |
| hybrid | 0.731 | 0.962 | 0.962 |

Per question detail is in recall_report.json.
