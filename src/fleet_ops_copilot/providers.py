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
