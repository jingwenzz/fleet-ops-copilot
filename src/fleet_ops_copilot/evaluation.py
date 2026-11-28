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


ANSWERABLE_CATEGORIES = ("direct_fact", "procedure", "troubleshooting")


def evaluate_recall(
    retriever: HybridRetriever,
    questions: list[dict],
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict:
    # Only questions with an expected source can be recall scored. Refusal
    # and agent questions from golden set v2 are scored by evaluate_qa and
    # evaluate_agent instead.
    questions = [q for q in questions if q.get("expected_doc_id")]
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


# ---------------------------------------------------------------------------
# Groundedness, refusal correctness, and agent tool use (golden set v2).
#
# Groundedness rubric (DESIGN.md section 10, metric 2), applied mechanically
# so every judgement can be audited from the saved report:
#
# 1. Split the answer into sentences, each with the citations attached to it.
# 2. A citation supports a sentence only when it resolves to a chunk that
#    was retrieved for that question and is listed among the answer sources.
# 3. A sentence is supported when at least 90 percent of its content tokens
#    (stopwords removed, light prefix matching as in the extractive
#    provider) appear in the union of its cited chunks. A sentence copied
#    verbatim from its cited chunk scores 1.0 by construction.
# 4. An answer is grounded when it is not refused, has at least one
#    sentence, and every sentence is supported.
#
# The 0.90 threshold leaves room for tokenisation differences (numbers and
# hyphenated words) while still failing a sentence that introduces facts
# absent from its citation. This is a lexical support check, not a semantic
# entailment judgement; that limitation is stated in the report.
# ---------------------------------------------------------------------------

import re

from .providers import _token_match
from .qa import QAService, content_tokens
from .retrieval import tokenize

GROUNDED_TOKEN_THRESHOLD = 0.90

_CITATION_RE = re.compile(r"\[([A-Za-z0-9\-]+),\s*([^\]]+)\]")
# One answer sentence plus the citation groups that immediately follow it.
# Consuming the citations inside the match keeps them from leaking into
# the next sentence segment.
_SEGMENT_RE = re.compile(
    r"(?P<sentence>[^.!?]+[.!?])\s*(?P<citations>(?:\[[^\]]+\]\s*)*)"
)


def _sentence_support(sentence: str, cited_texts: list[str]) -> float:
    tokens = content_tokens(sentence)
    if not tokens:
        return 1.0
    cited_tokens: set[str] = set()
    for text in cited_texts:
        cited_tokens |= set(tokenize(text))
    supported = sum(
        1 for t in tokens if any(_token_match(t, ct) for ct in cited_tokens)
    )
    return supported / len(tokens)


def judge_groundedness(response) -> dict:
    """Apply the rubric above to one QAService response."""
    if response.refused:
        return {"grounded": False, "reason": "answer was refused", "sentences": []}
    # A long section can be split into several chunks that share one
    # (doc_id, heading_path) key, so keep every source text per key.
    sources: dict[tuple[str, str], list[str]] = {}
    for r in response.sources:
        sources.setdefault((r.chunk.doc_id, r.chunk.heading_path), []).append(r.chunk.text)
    sentences: list[dict] = []
    for match in _SEGMENT_RE.finditer(response.answer):
        segment = match.group("sentence")
        citations = [
            (d, h.strip())
            for d, h in _CITATION_RE.findall(match.group("citations"))
        ]
        cited_texts = [
            text for k in citations if k in sources for text in sources[k]
        ]
        unresolved = [k for k in citations if k not in sources]
        support = _sentence_support(segment, cited_texts) if cited_texts else 0.0
        sentences.append({
            "sentence": segment.strip(),
            "citations": [f"[{d}, {h}]" for d, h in citations],
            "unresolved_citations": [f"[{d}, {h}]" for d, h in unresolved],
            "token_support": round(support, 3),
            "supported": bool(cited_texts) and not unresolved
            and support >= GROUNDED_TOKEN_THRESHOLD,
        })
    grounded = bool(sentences) and all(s["supported"] for s in sentences)
    return {
        "grounded": grounded,
        "reason": "all sentences supported by their citations" if grounded
        else "at least one sentence is not supported by its citations",
        "sentences": sentences,
    }


def evaluate_qa(service: QAService, questions: list[dict]) -> dict:
    """Score answerable questions (answered, grounded) and refusal
    questions (refused) separately, per DESIGN.md section 10."""
    answerable = [q for q in questions if q["category"] in ANSWERABLE_CATEGORIES]
    refusal = [q for q in questions if q["category"] == "refusal"]
    rows: list[dict] = []
    answered = 0
    grounded_count = 0
    for q in answerable:
        response = service.answer(q["question"])
        judgement = judge_groundedness(response)
        if not response.refused:
            answered += 1
            if judgement["grounded"]:
                grounded_count += 1
        rows.append({
            "id": q["id"], "category": q["category"], "kind": "answerable",
            "refused": response.refused,
            "refusal_reason": response.refusal_reason,
            "answer": response.answer,
            "grounded": judgement["grounded"] if not response.refused else None,
            "groundedness": judgement,
        })
    refusal_correct = 0
    for q in refusal:
        response = service.answer(q["question"])
        correct = response.refused
        refusal_correct += int(correct)
        rows.append({
            "id": q["id"], "category": q["category"], "kind": "refusal",
            "refused": response.refused,
            "refusal_reason": response.refusal_reason,
            "answer": response.answer,
            "correct": correct,
        })
    return {
        "answerable_count": len(answerable),
        "answered_count": answered,
        "answer_rate": answered / len(answerable) if answerable else 0.0,
        "grounded_count": grounded_count,
        "grounded_rate_of_answered": grounded_count / answered if answered else 0.0,
        "refusal_count": len(refusal),
        "refusal_correct_count": refusal_correct,
        "refusal_accuracy": refusal_correct / len(refusal) if refusal else 0.0,
        "per_question": rows,
    }


def evaluate_agent(agent, questions: list[dict]) -> dict:
    """Score agent questions: the tool call sequence must match the
    expected sequence exactly, and the answer must contain every expected
    fact (case insensitive). Both conditions are reported separately."""
    cases = [q for q in questions if q["category"] == "agent"]
    rows: list[dict] = []
    seq_ok = facts_ok = passed = 0
    for q in cases:
        response = agent.run(q["question"])
        tools = [c.tool_name for c in response.tool_calls]
        seq_match = tools == q["expected_tools"]
        missing = [
            s for s in q["expected_answer_contains"]
            if s.lower() not in response.answer.lower()
        ]
        facts_match = not missing
        seq_ok += int(seq_match)
        facts_ok += int(facts_match)
        passed += int(seq_match and facts_match)
        rows.append({
            "id": q["id"], "category": q["category"],
            "expected_tools": q["expected_tools"], "actual_tools": tools,
            "tool_sequence_match": seq_match,
            "missing_answer_facts": missing,
            "answer_facts_match": facts_match,
            "passed": seq_match and facts_match,
            "answer": response.answer,
        })
    n = len(cases)
    return {
        "case_count": n,
        "tool_sequence_correct": seq_ok,
        "tool_sequence_accuracy": seq_ok / n if n else 0.0,
        "answer_facts_correct": facts_ok,
        "passed": passed,
        "pass_rate": passed / n if n else 0.0,
        "per_question": rows,
    }
