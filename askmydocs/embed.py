"""Text to vectors.

Two embedders:

- HashingEmbedder (default): pure Python, no downloads, no network.
  It is a bag-of-features embedder: words, word pairs and character
  4-grams are hashed into a fixed-size vector (the "hashing trick").
  It finds passages that share words and word pieces. It does NOT
  understand synonyms ("time off" vs "vacation"). Good for offline use
  and tests, honest about its limits.

- SentenceTransformerEmbedder (optional): real sentence embeddings from
  the `sentence-transformers` package. Understands meaning. Needs
  `pip install sentence-transformers` and a one-time model download.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from .errors import ConfigError, EmbedderUnavailable

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an the and or but if then else of to in on at by for with from as is are was were be been being
    am do does did doing have has had having i me my we our you your he she it its they them their this
    that these those there here what which who whom when where why how can could should would will shall
    may might must not no nor so than too very just about into over after before under again further
    also any all each few more most other some such only own same up down out off
    much many get gets got give gives given need needs want wants use uses using used
    make makes made take takes taken tell please hi hello hey okay ok
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words, stopwords removed, simple plural folding."""
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text.lower()):
        if len(raw) < 2 and not raw.isdigit():
            continue
        if raw in STOPWORDS:
            continue
        if len(raw) > 3 and raw.endswith("ies"):
            raw = raw[:-3] + "y"
        elif len(raw) > 3 and raw.endswith("s") and not raw.endswith(("ss", "us", "is")):
            raw = raw[:-1]
        tokens.append(raw)
    return tokens


def _feature_id(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    index = value % dim
    sign = 1.0 if (value >> 63) & 1 else -1.0
    return index, sign


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic hashing bag-of-features embedder. No dependencies."""

    def __init__(self, dim: int = 512):
        if dim < 32:
            raise ValueError("dim must be at least 32")
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = tokenize(text)
        features: list[tuple[str, float]] = []

        for tok in tokens:
            features.append(("w:" + tok, 1.0))
            if len(tok) >= 5:
                padded = "^" + tok + "$"
                for i in range(len(padded) - 3):
                    features.append(("c:" + padded[i : i + 4], 0.3))
        for a, b in zip(tokens, tokens[1:]):
            features.append(("b:" + a + "_" + b, 0.7))

        for feature, weight in features:
            index, sign = _feature_id(feature, self.dim)
            vector[index] += sign * weight

        # Sub-linear term frequency: repeats count, but with less and less weight.
        for i, value in enumerate(vector):
            if value:
                vector[i] = math.copysign(math.log1p(abs(value)), value)

        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            return vector
        return [round(v / norm, 6) for v in vector]


class SentenceTransformerEmbedder:
    """Real semantic embeddings through the optional sentence-transformers package."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbedderUnavailable(
                "model = \"sentence-transformers\" needs the sentence-transformers package. "
                "Run: pip install sentence-transformers"
            ) from exc
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbedderUnavailable(f"cannot load embedding model {model_name}: {exc}") from exc
        self.name = f"sentence-transformers:{model_name}"
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=True)
        return [round(float(v), 6) for v in vector]


def make_embedder(model: str = "hashing", embedding_model: str = "all-MiniLM-L6-v2") -> Embedder:
    if model == "hashing":
        return HashingEmbedder()
    if model == "sentence-transformers":
        return SentenceTransformerEmbedder(embedding_model)
    raise ConfigError(f"unknown embedding model: {model}")
