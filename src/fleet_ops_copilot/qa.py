"""Grounded question answering with citations and explicit refusal.

Implements the contract in DESIGN.md section 8:

1. Retrieve first. The answer may only use facts present in the retrieved
   chunks, which are passed to the language model as numbered context
   blocks.
2. Every factual sentence in the answer carries at least one citation of
   the form [doc_id, heading], resolvable to a retrieved chunk. The
   service validates this mechanically after generation: an answer whose
   citations are missing, unresolvable, or fewer than its sentences is
   discarded and turned into a refusal, never returned as is.
3. Refusal is a first class outcome, produced before generation when the
   evidence is weak, and after generation when the model reports
   insufficient evidence or its answer fails validation.

Refusal gates (pre generation), calibrated on real runs of this corpus,
not chosen in the abstract:

- min_bm25_score: the top BM25 score must reach 5.0. Measured on golden
  set v1, every answerable question scores at least 6.14, while a probe
  set of out of corpus questions (geography, cooking, stock prices,
  quantum physics, an undocumented password reset) scores at most 4.91.
  The fused reciprocal rank fusion score cannot be used for this gate:
  it depends only on ranks, so even unrelated questions score about
  0.032 at rank one. BM25 carries the absolute lexical signal.
- min_coverage: at least 0.40 of the question content tokens must appear
  somewhere in the retrieved chunks. The weakest golden question
  measures 0.43; the geography and quantum probes measure 0.0 and the
  stock price probe 0.20.

Known limitation, stated plainly: a near miss question that reuses the
vocabulary of a real section (asking about a purple LED, which the corpus
never mentions) can pass both gates, because its words overlap a genuine
chunk. The citation on such an answer still points at the real source,
so a reader can verify it. Closing that gap needs semantic evidence
checking with a real embedding and language model, which waits on an
API key by design.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .providers import INSUFFICIENT_EVIDENCE, LLMProvider, Message
from .retrieval import HybridRetriever, RetrievalResult, tokenize

_STOPWORDS = frozenset({
    "what", "does", "the", "a", "an", "is", "are", "how", "do", "did",
    "you", "to", "of", "on", "in", "for", "when", "it", "its", "and",
    "or", "be", "with", "at", "by", "from", "that", "this", "should",
    "if", "was", "were", "i", "me", "my", "we", "our", "they", "them",
    "can", "could", "would", "will", "shall", "may", "might", "must",
    "have", "has", "had", "been", "being", "am",
})

_CITATION_RE = re.compile(r"\[([A-Za-z0-9\-]+),\s*([^\]]+)\]")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]|[^.!?]+$")

SYSTEM_PROMPT = (
    "You are FleetOps Copilot, a device operations assistant. Answer the "
    "question using only the context chunks provided. Do not use any "
    "knowledge that is not in the context. Cite every sentence of your "
    "answer with at least one citation of the form [doc_id, heading], "
    "copied exactly from the context block headers. If the context does "
    f"not contain enough evidence to answer, reply with exactly "
    f"{INSUFFICIENT_EVIDENCE} and nothing else."
)


def content_tokens(text: str) -> set[str]:
    """Question tokens that carry meaning, with stopwords removed."""
    return {t for t in tokenize(text) if t not in _STOPWORDS and len(t) > 1}


@dataclass
class QAConfig:
    # top_k is 8, not the 5 used for recall reporting: measured on golden
    # set v1, the expected chunk for the hardest question (data retention)
    # sits at hybrid rank 6, so a top 5 context would silently drop its
    # evidence. Eight leaves margin without flooding the prompt.
    top_k: int = 8
    min_bm25_score: float = 5.0
    min_coverage: float = 0.40


@dataclass
class Citation:
    doc_id: str
    heading_path: str
    chunk_id: str

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "heading_path": self.heading_path,
            "chunk_id": self.chunk_id,
        }


@dataclass
class QAResponse:
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    citations: list[Citation] = field(default_factory=list)
    sources: list[RetrievalResult] = field(default_factory=list)
    retrieved: list[RetrievalResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        def result_dict(r: RetrievalResult) -> dict:
            return {
                "chunk_id": r.chunk.chunk_id,
                "doc_id": r.chunk.doc_id,
                "title": r.chunk.title,
                "heading_path": r.chunk.heading_path,
                "text": r.chunk.text,
                "score": r.score,
                "bm25_rank": r.bm25_rank,
                "vector_rank": r.vector_rank,
                "bm25_score": r.bm25_score,
                "vector_score": r.vector_score,
            }

        return {
            "question": self.question,
            "answer": self.answer,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "citations": [c.to_dict() for c in self.citations],
            "sources": [result_dict(r) for r in self.sources],
            "retrieved": [result_dict(r) for r in self.retrieved],
        }


def build_prompt(question: str, results: list[RetrievalResult]) -> list[Message]:
    """Assemble the messages for the language model: the grounding
    contract as the system prompt, then the question and the retrieved
    chunks as delimited context blocks the provider can cite from."""
    blocks = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        blocks.append(
            f"<<<CHUNK chunk_id={c.chunk_id} doc_id={c.doc_id} "
            f"heading={c.heading_path}>>>\n{c.text}\n<<<END>>>"
        )
    user = f"Question: {question}\n\nContext:\n" + "\n\n".join(blocks)
    return [Message(role="system", content=SYSTEM_PROMPT), Message(role="user", content=user)]


def _validate_answer(
    text: str, results: list[RetrievalResult]
) -> tuple[list[Citation], str | None]:
    """Check the grounding contract on a generated answer.

    Returns the resolved citations, or an error string when the answer
    has no citations, cites a chunk that was not retrieved, or has more
    sentences than citations.
    """
    by_key: dict[tuple[str, str], RetrievalResult] = {
        (r.chunk.doc_id, r.chunk.heading_path): r for r in results
    }
    found = _CITATION_RE.findall(text)
    if not found:
        return [], "answer contains no citations"
    citations: list[Citation] = []
    seen: set[str] = set()
    for doc_id, heading in found:
        key = (doc_id, heading.strip())
        match = by_key.get(key)
        if match is None:
            return [], f"citation [{doc_id}, {heading.strip()}] does not resolve to a retrieved chunk"
        if match.chunk.chunk_id not in seen:
            seen.add(match.chunk.chunk_id)
            citations.append(Citation(
                doc_id=doc_id,
                heading_path=heading.strip(),
                chunk_id=match.chunk.chunk_id,
            ))
    body = _CITATION_RE.sub("", text)
    sentences = [s for s in _SENTENCE_RE.findall(body) if s.strip()]
    if len(found) < len(sentences):
        return [], "answer has sentences without a citation"
    return citations, None


class QAService:
    """Retrieval, refusal gates, generation, and citation validation,
    independent of any HTTP framework. The FastAPI layer in api.py is a
    thin wrapper around this class."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMProvider,
        config: QAConfig | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._config = config or QAConfig()

    def _refuse(
        self, question: str, reason: str, retrieved: list[RetrievalResult]
    ) -> QAResponse:
        return QAResponse(
            question=question,
            answer="",
            refused=True,
            refusal_reason=reason,
            retrieved=retrieved,
        )

    def answer(self, question: str, k: int | None = None) -> QAResponse:
        question = (question or "").strip()
        if not question:
            return self._refuse(question, "the question is empty", [])
        tokens = content_tokens(question)
        if not tokens:
            return self._refuse(
                question,
                "the question has no specific terms to search for",
                [],
            )
        top_k = k or self._config.top_k
        results = self._retriever.search(question, k=top_k)
        if not results:
            return self._refuse(question, "no documents were retrieved", [])
        top_bm25 = self._retriever.search_bm25(question, k=1)
        top_bm25_score = top_bm25[0][1] if top_bm25 else 0.0
        if top_bm25_score < self._config.min_bm25_score:
            return self._refuse(
                question,
                "retrieved evidence is too weak: top BM25 score "
                f"{top_bm25_score:.2f} is below the threshold "
                f"{self._config.min_bm25_score:.2f}",
                results,
            )
        covered: set[str] = set()
        for r in results:
            covered |= set(tokenize(r.chunk.text))
        coverage = len(tokens & covered) / len(tokens)
        if coverage < self._config.min_coverage:
            return self._refuse(
                question,
                "retrieved evidence does not cover the question: "
                f"content token coverage {coverage:.2f} is below the "
                f"threshold {self._config.min_coverage:.2f}",
                results,
            )
        completion = self._llm.complete(build_prompt(question, results))
        text = completion.text.strip()
        if text == INSUFFICIENT_EVIDENCE:
            return self._refuse(
                question,
                "the model reported insufficient evidence in the retrieved context",
                results,
            )
        citations, error = _validate_answer(text, results)
        if error is not None:
            return self._refuse(
                question,
                f"the generated answer failed grounding validation: {error}",
                results,
            )
        cited_ids = {c.chunk_id for c in citations}
        sources = [r for r in results if r.chunk.chunk_id in cited_ids]
        return QAResponse(
            question=question,
            answer=text,
            refused=False,
            refusal_reason=None,
            citations=citations,
            sources=sources,
            retrieved=results,
        )
