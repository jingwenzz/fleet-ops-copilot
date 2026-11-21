"""Pluggable provider interfaces and a deterministic fake embedding provider.

All model access goes through these interfaces. Tests use the fake provider
by default so the full suite runs offline with no API key.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@runtime_checkable
class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...

    @property
    def dimension(self) -> int:
        ...


@dataclass
class Message:
    role: str
    content: str


@dataclass
class Completion:
    text: str


@runtime_checkable
class LLMProvider(Protocol):
    def complete(self, messages: list[Message]) -> Completion:
        ...


#: Exact reply an LLM provider returns when the provided context does not
#: support an answer. The QA service maps this sentinel to a refusal.
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

_STOPWORDS = frozenset({
    "what", "does", "the", "a", "an", "is", "are", "how", "do", "did",
    "you", "to", "of", "on", "in", "for", "when", "it", "its", "and",
    "or", "be", "with", "at", "by", "from", "that", "this", "should",
    "if", "was", "were", "i", "me", "my", "we", "our", "they", "them",
    "can", "could", "would", "will", "shall", "may", "might", "must",
    "have", "has", "had", "been", "being", "am", "an",
})

_CHUNK_BLOCK_RE = re.compile(
    r"<<<CHUNK chunk_id=(?P<chunk_id>\S+) doc_id=(?P<doc_id>\S+) "
    r"heading=(?P<heading>.*?)>>>\n(?P<text>.*?)<<<END>>>",
    re.DOTALL,
)
_QUESTION_RE = re.compile(r"^Question:\s*(.+)$", re.MULTILINE)
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 1}


def _token_match(a: str, b: str) -> bool:
    """Two tokens match when equal, or when one is a prefix of the other
    and the shorter has at least four characters, so retain matches
    retains and retained, and state matches states."""
    if a == b:
        return True
    if min(len(a), len(b)) < 4:
        return False
    return a.startswith(b) or b.startswith(a)


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.extend(s.strip() for s in _SENTENCE_RE.findall(line) if s.strip())
    return out


class ExtractiveLLMProvider:
    """Deterministic offline stand in for a generative language model.

    It reads the context blocks the QA service placed in the prompt,
    scores every sentence in those blocks by how many distinct question
    content tokens it matches (with light prefix matching, so retain
    matches retains and retained), and returns the strongest sentences,
    each
    followed by its citation in the form [doc_id, heading]. Sentences are
    kept only when they reach 60 percent of the best sentence score, which
    keeps loosely related sentences out of the answer. When no sentence
    contains any question content token, it returns the
    INSUFFICIENT_EVIDENCE sentinel instead of inventing text.

    This provider extracts and copies source sentences. It does not
    paraphrase, summarise, or reason, and it must never be presented as a
    real language model. A real provider can replace it behind the same
    LLMProvider interface once an API key is supplied.
    """

    def __init__(self, max_sentences: int = 4) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        self._max_sentences = max_sentences

    def complete(self, messages: list[Message]) -> Completion:
        prompt = "\n".join(m.content for m in messages if m.role == "user")
        q_match = _QUESTION_RE.search(prompt)
        question_tokens = _content_tokens(q_match.group(1)) if q_match else set()
        scored: list[tuple[int, int, int, str, str, str]] = []
        for block_idx, block in enumerate(_CHUNK_BLOCK_RE.finditer(prompt)):
            for sent_idx, sentence in enumerate(_sentences(block.group("text"))):
                sentence_tokens = set(_tokenize(sentence))
                score = sum(
                    1
                    for qt in question_tokens
                    if any(_token_match(qt, st) for st in sentence_tokens)
                )
                if score > 0:
                    scored.append((
                        score, block_idx, sent_idx, sentence,
                        block.group("doc_id"), block.group("heading"),
                    ))
        if not scored:
            return Completion(text=INSUFFICIENT_EVIDENCE)
        best = max(s[0] for s in scored)
        keep_at = max(1, int(0.6 * best + 0.999))
        kept = [s for s in scored if s[0] >= keep_at]
        kept.sort(key=lambda s: (-s[0], s[1], s[2]))
        kept = kept[: self._max_sentences]
        kept.sort(key=lambda s: (s[1], s[2]))
        parts = [
            f"{sentence} [{doc_id}, {heading}]"
            for _, _, _, sentence, doc_id, heading in kept
        ]
        return Completion(text=" ".join(parts))


class FakeEmbeddingProvider:
    """Deterministic embedding provider for tests and offline demos.

    Hashes each token into a fixed dimension vector using a stable hash,
    accumulates counts, and L2 normalizes. Identical texts always produce
    identical vectors. This is not a real model and must never be presented
    as one.
    """

    def __init__(self, dimension: int = 64) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        for token in _tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)
