"""Retrieval recall evaluation over the golden set.

A question counts as a hit at k when any chunk in the top k results matches
both the expected doc_id and the expected heading. Metrics are computed
separately for BM25 only, vector only, and the hybrid fusion, so the effect
of fusion is visible. Numbers in a report come only from an actual run of
this module, as required by DESIGN.md section 10.
"""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import HybridRetriever


def load_golden_set(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["questions"]


def _is_hit(results, expected_doc_id: str, expected_heading: str) -> bool:
    for item in results:
        chunk = item.chunk if hasattr(item, "chunk") else item[0]
        if chunk.doc_id == expected_doc_id and expected_heading in chunk.heading_path:
            return True
    return False


def evaluate_recall(
    retriever: HybridRetriever,
    questions: list[dict],
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict:
    max_k = max(ks)
    methods = ("bm25", "vector", "hybrid")
    hits: dict[str, dict[int, int]] = {m: {k: 0 for k in ks} for m in methods}
    per_question: list[dict] = []
    for q in questions:
        ranked = {
            "bm25": retriever.search_bm25(q["question"], k=max_k),
            "vector": retriever.search_vector(q["question"], k=max_k),
            "hybrid": retriever.search(q["question"], k=max_k),
        }
        row: dict = {
            "id": q["id"],
            "category": q["category"],
            "expected_doc_id": q["expected_doc_id"],
            "expected_heading": q["expected_heading"],
        }
        for method in methods:
            row[method] = {}
            for k in ks:
                hit = _is_hit(ranked[method][:k], q["expected_doc_id"], q["expected_heading"])
                row[method][f"hit@{k}"] = hit
                if hit:
                    hits[method][k] += 1
            top = ranked[method][0]
            top_chunk = top.chunk if hasattr(top, "chunk") else top[0]
            row[f"{method}_top1"] = f"{top_chunk.doc_id} / {top_chunk.heading_path}"
        per_question.append(row)
    n = len(questions)
    recall = {
        m: {f"recall@{k}": (hits[m][k] / n if n else 0.0) for k in ks}
        for m in methods
    }
    return {
        "question_count": n,
        "ks": list(ks),
        "hit_rule": "a top k chunk matching both expected_doc_id and expected_heading",
        "recall": recall,
        "per_question": per_question,
    }
