"""Turn text into vectors.

``Embedder`` is the only surface the rest of the app needs. The sentence-transformers
implementation is the one the UI uses. A test double can satisfy the same two
methods without downloading a model. Vectors are L2-normalised so a dot product
is cosine similarity.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Protocol


class Embedder(Protocol):
    """Encodes documents and queries with one model.

    Both methods return L2-normalised vectors of length ``dimension``. Using
    one model for both sides is required: the numbers are only comparable
    when they come from the same encoder.
    """

    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of chunk texts. Empty input returns an empty list."""

    def embed_query(self, text: str) -> list[float]:
        """Encode one search query with the same model and normalisation."""


def l2_normalise(vector: list[float]) -> list[float]:
    """Scale ``vector`` to unit length. A zero vector is returned unchanged."""
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return list(vector)
    return [value / norm for value in vector]


class SentenceTransformerEmbedder:
    """Local embedder. The model object is cached per model name.

    ``device`` is CPU. Install the CPU wheel of PyTorch before this package
    so pip does not fetch a CUDA build. See the README.
    """

    def __init__(self, model_name: str) -> None:
        cleaned = model_name.strip()
        if not cleaned:
            raise ValueError("EMBEDDING_MODEL must not be empty.")
        self.model_name = cleaned
        self._model = load_sentence_transformer(cleaned)
        reader = getattr(self._model, "get_embedding_dimension", None)
        if not callable(reader):
            reader = self._model.get_sentence_embedding_dimension
        dimension = reader()
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(f"Could not read the vector size for {cleaned}.")
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        matrix = self._model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [_as_unit_vector(row) for row in matrix.tolist()]

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        return vectors[0]


@lru_cache(maxsize=4)
def load_sentence_transformer(model_name: str):
    """Load a model once per process. The cache key is the model name."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def _as_unit_vector(values: list[float]) -> list[float]:
    vector = [float(value) for value in values]
    return l2_normalise(vector)
