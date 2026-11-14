"""Local file based vector store behind a small interface."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .chunking import Chunk


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class LocalVectorStore:
    """Stores chunks with embeddings in memory, with JSON persistence."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        for chunk, vec in zip(chunks, vectors):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = list(vec)

    def delete_by_doc_id(self, doc_id: str) -> int:
        ids = [cid for cid, c in self._chunks.items() if c.doc_id == doc_id]
        for cid in ids:
            del self._chunks[cid]
            del self._vectors[cid]
        return len(ids)

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def all_chunks(self) -> list[Chunk]:
        return [self._chunks[k] for k in sorted(self._chunks)]

    def search_by_vector(self, query_vec: list[float], k: int = 5) -> list[tuple[Chunk, float]]:
        scored = [
            (self._chunks[cid], _cosine(query_vec, vec))
            for cid, vec in self._vectors.items()
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return scored[:k]

    def save(self, path: str | Path) -> None:
        data = {
            "chunks": [
                {
                    "chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title,
                    "heading_path": c.heading_path, "chunk_index": c.chunk_index,
                    "text": c.text, "char_start": c.char_start, "char_end": c.char_end,
                    "vector": self._vectors[c.chunk_id],
                }
                for c in self.all_chunks()
            ]
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LocalVectorStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        chunks, vectors = [], []
        for item in data["chunks"]:
            vec = item.pop("vector")
            chunks.append(Chunk(**item))
            vectors.append(vec)
        store.add(chunks, vectors)
        return store
