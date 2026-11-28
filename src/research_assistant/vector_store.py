"""Persistent chunk index backed by Chroma.

The collection uses cosine distance. Callers pass L2-normalised vectors, so
Chroma's distance is ``1 - cosine_similarity``. Search results expose that
distance and a score of ``1 - distance`` (higher is closer).

A FAISS store can replace this class if it implements the same methods. The
UI talks to those methods only.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError, NotFoundError

from research_assistant.models import Chunk, IndexedDocument, SearchHit, StoredChunk

logger = logging.getLogger("research_assistant.vectors")

COLLECTION_NAME = "research_chunks"
_COSINE = "cosine"

# Chroma phones home unless this is set. Do it before the client is built.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


class VectorStoreError(Exception):
    """The index could not be read or written. The message is safe to show."""


class ModelMismatchError(VectorStoreError):
    """The folder was built with a different embedding model."""


class ChromaVectorStore:
    """One cosine collection on disk at ``path``.

    Chunk ids are the Chroma ids, so upserting the same chunk replaces it.
    Re-indexing a document should still call ``delete_document`` first: a new
    chunk size produces new ids, and the old rows would otherwise remain.
    """

    def __init__(self, path: Path | str, embedding_model: str) -> None:
        cleaned = embedding_model.strip()
        if not cleaned:
            raise ValueError("embedding_model must not be empty.")
        self._embedding_model = cleaned
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        try:
            self._client: ClientAPI = chromadb.PersistentClient(
                path=str(self.path),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._open_collection()
        except ModelMismatchError:
            raise
        except ChromaError as exc:
            raise VectorStoreError(
                f"Could not open the vector index in {self.path.name}: {exc.__class__.__name__}."
            ) from exc

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    def upsert(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        *,
        page_count: int | None = None,
    ) -> None:
        """Insert or replace chunks. The same chunk id is stored once."""
        if len(chunks) != len(vectors):
            raise VectorStoreError(
                f"Received {len(chunks)} chunks and {len(vectors)} vectors. "
                "Those counts must match."
            )
        if not chunks:
            return
        if page_count is not None and page_count < 0:
            raise ValueError("page_count must be 0 or greater.")
        self._check_vector_widths(vectors)
        try:
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=vectors,
                documents=[chunk.text for chunk in chunks],
                metadatas=[_metadata(chunk, page_count) for chunk in chunks],
            )
        except ChromaError as exc:
            raise VectorStoreError(f"Could not store chunks: {exc.__class__.__name__}.") from exc
        logger.info("Upserted %s chunks into %s", len(chunks), self.path.name)

    def replace_document(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        *,
        page_count: int | None = None,
    ) -> None:
        """Replace every stored chunk for one document.

        New rows are upserted by chunk id. Ids that belonged to the document
        but are not in ``chunks`` are deleted, so a change of chunk size does
        not leave the old pieces behind.
        """
        if not chunks:
            return
        doc_ids = {chunk.doc_id for chunk in chunks}
        if len(doc_ids) != 1:
            raise VectorStoreError("replace_document accepts chunks from one document.")
        doc_id = chunks[0].doc_id
        previous = {chunk.chunk_id for chunk in self.chunks_for_document(doc_id)}
        self.upsert(chunks, vectors, page_count=page_count)
        stale = sorted(previous - {chunk.chunk_id for chunk in chunks})
        if not stale:
            return
        try:
            self._collection.delete(ids=stale)
        except ChromaError as exc:
            raise VectorStoreError(
                f"Could not drop old chunks for {doc_id[:12]}: {exc.__class__.__name__}."
            ) from exc

    def delete_document(self, doc_id: str) -> None:
        """Remove every chunk whose metadata ``doc_id`` matches."""
        try:
            self._collection.delete(where={"doc_id": doc_id})
        except ChromaError as exc:
            raise VectorStoreError(
                f"Could not delete document {doc_id[:12]}: {exc.__class__.__name__}."
            ) from exc
        logger.info("Deleted vectors for doc=%s", doc_id[:12])

    def has_document(self, doc_id: str) -> bool:
        try:
            found = self._collection.get(where={"doc_id": doc_id}, limit=1, include=[])
        except ChromaError as exc:
            raise VectorStoreError(
                f"Could not look up document {doc_id[:12]}: {exc.__class__.__name__}."
            ) from exc
        return bool(found.get("ids"))

    def query(self, vector: list[float], top_k: int) -> list[SearchHit]:
        """Return the closest chunks. ``top_k`` must be at least 1.

        Chroma cosine distance is ``1 - cosine_similarity`` for the vectors
        we store (they are L2-normalised). The score is that similarity.
        """
        if top_k <= 0:
            raise ValueError("TOP_K must be greater than 0.")
        if not vector:
            raise VectorStoreError("The query vector is empty.")
        try:
            count = self._collection.count()
        except ChromaError as exc:
            raise VectorStoreError(
                f"Could not read the vector index: {exc.__class__.__name__}."
            ) from exc
        if count == 0:
            return []
        try:
            result = self._collection.query(
                query_embeddings=[vector],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
        except ChromaError as exc:
            raise VectorStoreError(f"Search failed: {exc.__class__.__name__}.") from exc
        return _hits_from_query(result)

    def list_documents(self) -> list[IndexedDocument]:
        """One row per document id currently in the collection."""
        try:
            stored = self._collection.get(include=["metadatas"])
        except ChromaError as exc:
            raise VectorStoreError(
                f"Could not list indexed documents: {exc.__class__.__name__}."
            ) from exc
        grouped: dict[str, IndexedDocument] = {}
        counts: dict[str, int] = {}
        metadatas = stored.get("metadatas") or []
        for metadata in metadatas:
            if not metadata:
                continue
            doc_id = str(metadata.get("doc_id", ""))
            filename = str(metadata.get("filename", ""))
            if not doc_id or not filename:
                continue
            counts[doc_id] = counts.get(doc_id, 0) + 1
            page_count = _optional_int(metadata.get("page_count"))
            grouped[doc_id] = IndexedDocument(
                doc_id=doc_id,
                filename=filename,
                chunk_count=counts[doc_id],
                page_count=page_count,
            )
        documents = list(grouped.values())
        documents.sort(key=lambda item: item.filename.lower())
        return documents

    def chunks_for_document(self, doc_id: str) -> list[StoredChunk]:
        """Chunks for one document, ordered by chunk index."""
        try:
            stored = self._collection.get(
                where={"doc_id": doc_id},
                include=["documents", "metadatas"],
            )
        except ChromaError as exc:
            raise VectorStoreError(
                f"Could not read chunks for {doc_id[:12]}: {exc.__class__.__name__}."
            ) from exc
        chunks: list[StoredChunk] = []
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        for text, metadata in zip(documents, metadatas, strict=False):
            parsed = _stored_chunk(text, metadata)
            if parsed is not None:
                chunks.append(parsed)
        chunks.sort(key=lambda item: item.chunk_index)
        return chunks

    def _open_collection(self):
        try:
            collection = self._client.get_collection(COLLECTION_NAME)
        except NotFoundError:
            return self._client.create_collection(
                name=COLLECTION_NAME,
                metadata={
                    "hnsw:space": _COSINE,
                    "embedding_model": self._embedding_model,
                },
            )
        metadata = collection.metadata or {}
        space = str(metadata.get("hnsw:space", ""))
        if space != _COSINE:
            raise VectorStoreError(
                f"The index in {self.path} uses distance {space or 'unknown'}. "
                "This app expects cosine. Choose a new CHROMA_DIR."
            )
        stored_model = str(metadata.get("embedding_model", ""))
        if stored_model != self._embedding_model:
            raise ModelMismatchError(
                "This index was built with embedding model "
                f"{stored_model or 'unknown'}. The configured model is "
                f"{self._embedding_model}. Similarity would not mean anything "
                "if those were mixed. Set EMBEDDING_MODEL back, or point "
                "CHROMA_DIR at an empty folder."
            )
        return collection

    def _check_vector_widths(self, vectors: list[list[float]]) -> None:
        width = len(vectors[0])
        if width == 0 or any(len(vector) != width for vector in vectors):
            raise VectorStoreError("Every vector in one batch must have the same non-zero length.")


def _metadata(chunk: Chunk, page_count: int | None) -> dict[str, str | int]:
    metadata: dict[str, str | int] = {
        "doc_id": chunk.doc_id,
        "filename": chunk.filename,
        "page": chunk.page_number,
        "chunk_index": chunk.chunk_index,
        "chunk_id": chunk.chunk_id,
    }
    if page_count is not None:
        metadata["page_count"] = page_count
    return metadata


def _hits_from_query(result: dict) -> list[SearchHit]:
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    hits: list[SearchHit] = []
    for chunk_id, text, metadata, distance in zip(
        ids, documents, metadatas, distances, strict=False
    ):
        stored = _stored_chunk(text, metadata, fallback_id=str(chunk_id))
        if stored is None:
            continue
        cosine_distance = float(distance)
        hits.append(
            SearchHit(
                chunk_id=stored.chunk_id,
                doc_id=stored.doc_id,
                filename=stored.filename,
                page_number=stored.page_number,
                chunk_index=stored.chunk_index,
                text=stored.text,
                distance=cosine_distance,
                score=1.0 - cosine_distance,
            )
        )
    return hits


def _stored_chunk(
    text: object,
    metadata: object,
    fallback_id: str | None = None,
) -> StoredChunk | None:
    if not isinstance(text, str) or not text.strip():
        return None
    if not isinstance(metadata, dict):
        return None
    doc_id = str(metadata.get("doc_id", ""))
    filename = str(metadata.get("filename", ""))
    chunk_id = str(metadata.get("chunk_id") or fallback_id or "")
    page = _optional_int(metadata.get("page"))
    index = _optional_int(metadata.get("chunk_index"))
    if not doc_id or not filename or not chunk_id or page is None or index is None:
        return None
    if page < 1 or index < 0:
        return None
    return StoredChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        filename=filename,
        page_number=page,
        chunk_index=index,
        text=text,
    )


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None
