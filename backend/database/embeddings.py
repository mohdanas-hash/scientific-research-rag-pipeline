"""Embedding generation with SentenceTransformers default and offline hashing fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Protocol

from config import settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int
    model_name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic L2-normalized feature-hashing embedder (zero external deps).

    Useful for fast unit tests, CI, and offline integration with Person 1
    before sentence-transformers weights are downloaded.
    """

    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim or settings.embedding_dim
        self.model_name = f"local-hashing-{self.dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        # Add unigrams and bigrams for decent lexical-semantic recall.
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class SentenceTransformerEmbedder:
    """Dense embedding model powered by sentence-transformers (default: all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self._model = SentenceTransformer(self.model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def get_embedder(backend: str | None = None, model_name: str | None = None, dim: int | None = None) -> Embedder:
    """Instantiate an embedder based on EMBEDDING_BACKEND (auto | sentence_transformers | hashing)."""
    choice = (backend or settings.embedding_backend).lower()
    if choice == "hashing":
        return HashingEmbedder(dim=dim)
    if choice == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name=model_name)
    # auto mode: prefer SentenceTransformers, gracefully fall back to hashing
    try:
        return SentenceTransformerEmbedder(model_name=model_name)
    except Exception as exc:
        logger.info("SentenceTransformers unavailable (%s); falling back to HashingEmbedder.", exc)
        return HashingEmbedder(dim=dim)
