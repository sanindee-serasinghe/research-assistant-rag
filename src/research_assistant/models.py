"""Records produced by PDF extraction and chunking.

A chunk belongs to one page. Phase 5 cites that page, so a chunk is not allowed
to mix text from two pages. Embeddings are not stored here.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChunkStrategy(StrEnum):
    """How a page's text is split.

    ``recursive`` prefers paragraph, then line, then sentence breaks.
    ``fixed`` cuts every ``chunk_size`` characters and is the baseline.
    """

    RECURSIVE = "recursive"
    FIXED = "fixed"


class Page(BaseModel):
    """One PDF page after text cleaning. ``text`` may be empty."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(ge=1)
    text: str


class Document(BaseModel):
    """A PDF that was accepted for processing.

    ``doc_id`` is the SHA-256 of the raw file bytes. The same bytes produce
    the same id even if the filename differs, which is how duplicates are
    skipped. ``pages`` includes blank pages so later page numbers stay correct.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    filename: str = Field(min_length=1)
    page_count: int = Field(ge=0)
    pages: list[Page]
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def pages_are_complete(self) -> Document:
        if self.page_count != len(self.pages):
            raise ValueError("page_count must equal the number of pages.")
        numbers = [page.page_number for page in self.pages]
        if numbers != list(range(1, self.page_count + 1)):
            raise ValueError("pages must be numbered 1..page_count in order.")
        return self


class Chunk(BaseModel):
    """A piece of one page, ready for a later embedding step.

    ``chunk_id`` is a SHA-256 of the document, page, index, strategy, and
    text. The same inputs always produce the same id. ``chunk_index`` counts
    from 0 across the whole document, in page order.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    doc_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    strategy: ChunkStrategy


class IndexedDocument(BaseModel):
    """A document already stored in the vector index."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    filename: str = Field(min_length=1)
    chunk_count: int = Field(ge=0)
    page_count: int | None = Field(default=None, ge=0)


class StoredChunk(BaseModel):
    """A chunk read back from the index, without a similarity score."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    doc_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)


class SearchHit(StoredChunk):
    """A stored chunk plus how close it was to the query.

    ``distance`` is Chroma's cosine distance (0 means the same direction).
    ``score`` is cosine similarity, ``1 - distance``. Higher is closer.
    """

    score: float
    distance: float
