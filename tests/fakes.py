"""A deterministic embedder for tests. It does not load a model."""

from __future__ import annotations

import hashlib
import re

from research_assistant.embeddings import l2_normalise


class FakeEmbedder:
    """Bag-of-tokens vectors. The same text always maps to the same unit vector."""

    def __init__(self, model_name: str = "fake-embedder", dimension: int = 32) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0.")
        self.model_name = model_name
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vector[_bucket(token, self.dimension)] += 1.0
        if not any(vector):
            vector[0] = 1.0
        return l2_normalise(vector)


def _bucket(token: str, dimension: int) -> int:
    digest = hashlib.sha256(token.encode()).digest()
    return int.from_bytes(digest[:4], "little") % dimension
