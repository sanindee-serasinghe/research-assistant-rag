"""Chroma index tests. Vectors are supplied directly or by the fake embedder."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from tests.fakes import FakeEmbedder

from research_assistant.models import Chunk, ChunkStrategy
from research_assistant.vector_store import (
    ChromaVectorStore,
    ModelMismatchError,
    VectorStoreError,
)


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _chunk(doc_id: str, filename: str, page: int, index: int, text: str) -> Chunk:
    payload = f"{doc_id}:{page}:{index}:{text}".encode()
    return Chunk(
        chunk_id=hashlib.sha256(payload).hexdigest(),
        doc_id=doc_id,
        filename=filename,
        page_number=page,
        chunk_index=index,
        text=text,
        strategy=ChunkStrategy.FIXED,
    )


def _store(tmp_path: Path, model: str = "fake-embedder") -> ChromaVectorStore:
    return ChromaVectorStore(tmp_path / "chroma", model)


def test_upsert_is_idempotent_and_metadata_round_trips(tmp_path: Path) -> None:
    store = _store(tmp_path)
    doc_id = _digest("paper")
    chunks = [
        _chunk(doc_id, "paper.pdf", 1, 0, "Alpha finding on the first page."),
        _chunk(doc_id, "paper.pdf", 3, 1, "Omega finding on the third page."),
    ]
    vectors = FakeEmbedder().embed_documents([chunk.text for chunk in chunks])
    store.upsert(chunks, vectors, page_count=3)
    store.upsert(chunks, vectors, page_count=3)
    documents = store.list_documents()
    assert len(documents) == 1
    assert documents[0].doc_id == doc_id
    assert documents[0].filename == "paper.pdf"
    assert documents[0].chunk_count == 2
    assert documents[0].page_count == 3
    stored = store.chunks_for_document(doc_id)
    assert [chunk.page_number for chunk in stored] == [1, 3]
    assert [chunk.chunk_index for chunk in stored] == [0, 1]
    assert stored[0].chunk_id == chunks[0].chunk_id
    assert stored[1].text == chunks[1].text


def test_query_uses_cosine_similarity_and_respects_top_k(tmp_path: Path) -> None:
    store = _store(tmp_path)
    alpha = _chunk(_digest("a"), "alpha.pdf", 1, 0, "alpha")
    beta = _chunk(_digest("b"), "beta.pdf", 2, 0, "beta")
    store.upsert([alpha], [[1.0, 0.0, 0.0]], page_count=1)
    store.upsert([beta], [[0.0, 1.0, 0.0]], page_count=2)
    hits = store.query([1.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0].filename == "alpha.pdf"
    assert hits[0].page_number == 1
    assert hits[0].doc_id == alpha.doc_id
    assert hits[0].chunk_index == 0
    assert hits[0].chunk_id == alpha.chunk_id
    assert hits[0].distance == pytest.approx(0.0)
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].score == pytest.approx(1.0 - hits[0].distance)
    both = store.query([1.0, 0.0, 0.0], top_k=5)
    assert [hit.filename for hit in both] == ["alpha.pdf", "beta.pdf"]
    assert both[1].score == pytest.approx(0.0)


def test_delete_removes_one_document(tmp_path: Path) -> None:
    store = _store(tmp_path)
    keep = _chunk(_digest("keep"), "keep.pdf", 1, 0, "keep this")
    drop = _chunk(_digest("drop"), "drop.pdf", 4, 0, "drop this")
    embedder = FakeEmbedder()
    store.upsert([keep], embedder.embed_documents([keep.text]), page_count=1)
    store.upsert([drop], embedder.embed_documents([drop.text]), page_count=4)
    store.delete_document(drop.doc_id)
    assert store.has_document(keep.doc_id)
    assert not store.has_document(drop.doc_id)
    names = {item.filename for item in store.list_documents()}
    assert names == {"keep.pdf"}


def test_replace_document_drops_stale_chunk_ids(tmp_path: Path) -> None:
    store = _store(tmp_path)
    doc_id = _digest("revise")
    original = [
        _chunk(doc_id, "notes.pdf", 1, 0, "first wording"),
        _chunk(doc_id, "notes.pdf", 1, 1, "second wording"),
    ]
    embedder = FakeEmbedder()
    store.upsert(
        original,
        embedder.embed_documents([chunk.text for chunk in original]),
        page_count=1,
    )
    revised = [_chunk(doc_id, "notes.pdf", 1, 0, "first wording revised")]
    store.replace_document(
        revised,
        embedder.embed_documents([revised[0].text]),
        page_count=1,
    )
    stored = store.chunks_for_document(doc_id)
    assert [chunk.text for chunk in stored] == ["first wording revised"]
    assert store.list_documents()[0].chunk_count == 1


def test_refuses_to_mix_embedding_models(tmp_path: Path) -> None:
    path = tmp_path / "chroma"
    first = ChromaVectorStore(path, "model-a")
    chunk = _chunk(_digest("one"), "one.pdf", 1, 0, "hello")
    first.upsert([chunk], [[1.0, 0.0]], page_count=1)
    with pytest.raises(ModelMismatchError, match="model-a"):
        ChromaVectorStore(path, "model-b")


def test_empty_index_search_returns_nothing(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.query([1.0, 0.0, 0.0], top_k=4) == []
    assert store.list_documents() == []


def test_upsert_rejects_a_ragged_batch(tmp_path: Path) -> None:
    store = _store(tmp_path)
    chunk = _chunk(_digest("bad"), "bad.pdf", 1, 0, "text")
    with pytest.raises(VectorStoreError, match="counts must match"):
        store.upsert([chunk], [], page_count=1)
