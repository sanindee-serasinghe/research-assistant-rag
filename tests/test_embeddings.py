"""Embedding helpers. The real model is not downloaded here."""

from __future__ import annotations

import math

from tests.fakes import FakeEmbedder

from research_assistant.embeddings import l2_normalise


def test_l2_normalise_makes_a_unit_vector() -> None:
    vector = l2_normalise([3.0, 4.0])
    assert vector == [0.6, 0.8]
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0)


def test_l2_normalise_leaves_a_zero_vector_alone() -> None:
    assert l2_normalise([0.0, 0.0]) == [0.0, 0.0]


def test_fake_embedder_is_deterministic_and_shared_by_queries() -> None:
    embedder = FakeEmbedder()
    first = embedder.embed_documents(["Alpha finding", "Omega finding"])
    second = embedder.embed_query("Alpha finding")
    assert len(first) == 2
    assert len(first[0]) == embedder.dimension
    assert first[0] == second
    assert first[0] != first[1]
    for vector in first:
        norm = math.sqrt(sum(value * value for value in vector))
        assert math.isclose(norm, 1.0)


def test_fake_embedder_empty_batch() -> None:
    assert FakeEmbedder().embed_documents([]) == []
