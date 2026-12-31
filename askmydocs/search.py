"""Retrieval: vector similarity plus a small keyword re-rank, with a guard and a refusal rule."""

from __future__ import annotations

from dataclasses import dataclass, field

from .guard import find_injection
from .index import chunk_id
from .embed import Embedder, tokenize

VECTOR_WEIGHT = 0.75
KEYWORD_WEIGHT = 0.25


@dataclass
class Hit:
    chunk: dict
    cos: float          # cosine similarity of the vectors
    coverage: float     # share of the question's words found in the chunk
    score: float        # combined score used for ranking and refusal

    def as_dict(self) -> dict:
        return {
            "id": chunk_id(self.chunk),
            "file": self.chunk["file"],
            "start_line": self.chunk["start_line"],
            "end_line": self.chunk["end_line"],
            "text": self.chunk["text"],
            "cos": self.cos,
            "coverage": self.coverage,
            "score": self.score,
        }


@dataclass
class SearchResult:
    question: str
    hits: list[Hit] = field(default_factory=list)
    blocked: list[dict] = field(default_factory=list)  # chunks held back by the guard
    top_score: float = 0.0
    refused: bool = False


def cosine(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def search(index: dict, embedder: Embedder, question: str, top_k: int, min_score: float) -> SearchResult:
    """Find the best chunks for a question.

    1. Cosine similarity between the question vector and every chunk vector.
    2. A small re-rank: 75% vector score + 25% keyword coverage.
       The keyword part helps exact names and codes; the vector part
       carries the rest.
    3. Chunks that contain prompt-injection text are moved to `blocked`.
    4. If the best score is below min_score, the result is refused.
    """
    result = SearchResult(question=question)
    q_terms = set(tokenize(question))
    q_vector = embedder.embed(question)

    scored: list[Hit] = []
    for chunk in index["chunks"]:
        reason = find_injection(chunk["text"])
        if reason:
            result.blocked.append({"id": chunk_id(chunk), "file": chunk["file"], "start_line": chunk["start_line"], "reason": reason})
            continue
        chunk_terms = set(tokenize(chunk["text"]))
        coverage = (len(q_terms & chunk_terms) / len(q_terms)) if q_terms else 0.0
        cos = cosine(q_vector, chunk["vector"])
        score = VECTOR_WEIGHT * max(cos, 0.0) + KEYWORD_WEIGHT * coverage
        scored.append(Hit(chunk=chunk, cos=round(cos, 4), coverage=round(coverage, 4), score=round(score, 4)))

    scored.sort(key=lambda h: (h.score, h.cos), reverse=True)
    result.hits = scored[:top_k]
    result.top_score = result.hits[0].score if result.hits else 0.0
    result.refused = not result.hits or result.top_score < min_score
    return result
