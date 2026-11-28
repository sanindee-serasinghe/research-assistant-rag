"""Optional check of the real MiniLM model. Skipped unless RUN_SLOW_TESTS=1."""

from __future__ import annotations

import math
import os

import pytest

pytestmark = pytest.mark.slow


@pytest.mark.skipif(
    os.environ.get("RUN_SLOW_TESTS") != "1",
    reason="Downloads the embedding model. Set RUN_SLOW_TESTS=1 to run.",
)
def test_minilm_normalises_and_ranks_related_text_higher() -> None:
    from research_assistant.embeddings import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    vectors = embedder.embed_documents(
        [
            "Photosynthesis converts sunlight into glucose in plant cells.",
            "The Pythagorean theorem relates the sides of a right triangle.",
        ]
    )
    query = embedder.embed_query("How do plants use sunlight?")
    assert embedder.dimension == len(query) == len(vectors[0])
    for vector in (*vectors, query):
        norm = math.sqrt(sum(value * value for value in vector))
        assert math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)

    def dot(left: list[float], right: list[float]) -> float:
        return sum(a * b for a, b in zip(left, right, strict=True))

    assert dot(query, vectors[0]) > dot(query, vectors[1])
