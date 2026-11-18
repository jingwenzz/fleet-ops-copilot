"""Hybrid retrieval: BM25 plus vector search fused with reciprocal rank fusion.

Implemented directly, as documented in DESIGN.md section 7. BM25 catches
exact operations terms such as error codes and LED states, vector search
catches paraphrases, and reciprocal rank fusion combines the two ranked
lists without any score normalisation between their different scales.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk
from .providers import EmbeddingProvider, FakeEmbeddingProvider
from .store import LocalVectorStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Okapi BM25 over a fixed set of chunks, built from the same chunk
    records the vector store holds, so both retrievers see identical ids."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = {c.chunk_id: c for c in chunks}
        self._k1 = k1
        self._b = b
        self._tf: dict[str, Counter] = {}
        self._dl: dict[str, int] = {}
        df: Counter = Counter()
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            self._tf[chunk.chunk_id] = counts
            self._dl[chunk.chunk_id] = len(tokens)
            for term in counts:
                df[term] += 1
        self._df = df
        self._n = len(chunks)
        self._avgdl = (sum(self._dl.values()) / self._n) if self._n else 0.0

    def __len__(self) -> int:
        return self._n

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def score(self, query: str, chunk_id: str) -> float:
        counts = self._tf.get(chunk_id)
        if counts is None or self._avgdl == 0.0:
            return 0.0
        dl = self._dl[chunk_id]
        total = 0.0
        for term in tokenize(query):
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            denom = tf + self._k1 * (1.0 - self._b + self._b * dl / self._avgdl)
            total += self._idf(term) * (tf * (self._k1 + 1.0) / denom)
        return total

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        scored = [
            (self._chunks[cid], self.score(query, cid)) for cid in self._chunks
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return scored[:k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], rrf_k: int = 60
) -> dict[str, float]:
    """Fuse ranked chunk id lists. A chunk at rank r (1 based) in a list
    contributes 1 / (rrf_k + r) to its fused score."""
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return fused


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    bm25_score: float | None
    vector_score: float | None


class HybridRetriever:
    """Returns the top k chunks with source attribution and the component
    ranks, so a result can be explained, not just returned."""

    def __init__(
        self,
        store: LocalVectorStore,
        provider: EmbeddingProvider | None = None,
        rrf_k: int = 60,
    ) -> None:
        self._store = store
        self._provider = provider or FakeEmbeddingProvider()
        self._rrf_k = rrf_k
        self._bm25 = BM25Index(store.all_chunks())

    @property
    def bm25_index(self) -> BM25Index:
        return self._bm25

    def search_bm25(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        return self._bm25.search(query, k=k)

    def search_vector(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        query_vec = self._provider.embed_query(query)
        return self._store.search_by_vector(query_vec, k=k)

    def search(self, query: str, k: int = 5, candidate_k: int | None = None) -> list[RetrievalResult]:
        pool = candidate_k or max(k * 4, 20)
        pool = min(pool, len(self._store)) if len(self._store) else pool
        bm25_hits = self.search_bm25(query, k=pool)
        vector_hits = self.search_vector(query, k=pool)
        bm25_rank = {c.chunk_id: i + 1 for i, (c, _) in enumerate(bm25_hits)}
        vector_rank = {c.chunk_id: i + 1 for i, (c, _) in enumerate(vector_hits)}
        bm25_score = {c.chunk_id: s for c, s in bm25_hits}
        vector_score = {c.chunk_id: s for c, s in vector_hits}
        fused = reciprocal_rank_fusion(
            [
                [c.chunk_id for c, _ in bm25_hits],
                [c.chunk_id for c, _ in vector_hits],
            ],
            rrf_k=self._rrf_k,
        )
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        results: list[RetrievalResult] = []
        for chunk_id, score in ordered[:k]:
            chunk = self._store.get(chunk_id)
            if chunk is None:
                continue
            results.append(RetrievalResult(
                chunk=chunk,
                score=score,
                bm25_rank=bm25_rank.get(chunk_id),
                vector_rank=vector_rank.get(chunk_id),
                bm25_score=bm25_score.get(chunk_id),
                vector_score=vector_score.get(chunk_id),
            ))
        return results
