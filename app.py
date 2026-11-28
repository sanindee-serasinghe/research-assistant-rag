"""Phase 3 UI: index PDF chunks locally and search them.

The index is a Chroma folder on disk. Answers from a language model are still
a later phase. The API key is never written to the page, and neither is the
raw PDF.
"""

from __future__ import annotations

import logging
import time

import streamlit as st
from pydantic import ValidationError

from research_assistant.config import Settings, format_validation_errors
from research_assistant.document_processor import (
    DocumentProcessingError,
    chunk_document,
    content_sha256,
    extract_document,
    safe_filename,
)
from research_assistant.embeddings import Embedder
from research_assistant.logging_config import configure_logging
from research_assistant.models import ChunkStrategy, Document, IndexedDocument
from research_assistant.runtime import build_runtime
from research_assistant.vector_store import ChromaVectorStore, ModelMismatchError, VectorStoreError

_PREVIEW_CHUNKS = 2
_PREVIEW_CHARS = 400


def main() -> None:
    st.set_page_config(page_title="Research assistant", layout="wide")
    st.title("Research assistant")
    st.caption("Phase 3 of 9: embeddings and search")

    try:
        settings = Settings()
    except ValidationError as exc:
        configure_logging()
        safe_errors = format_validation_errors(exc)
        logging.getLogger("research_assistant.app").warning(
            "Configuration is invalid: %s",
            " | ".join(safe_errors),
        )
        st.warning("The application started, but the configuration is not valid yet.")
        for line in safe_errors:
            st.error(line)
        st.markdown(
            "Copy `.env.example` to `.env`, then set the provider and any key it needs. "
            "Keys stay in the environment and are not shown on this page."
        )
        return

    if settings.public_summary_contains_secret():
        st.error("Refusing to render configuration because a secret would be visible.")
        return

    configure_logging(settings.log_level)
    summary = settings.public_summary()
    logging.getLogger("research_assistant.app").info(
        "Setup complete for provider %s, model %s",
        summary["llm_provider"],
        summary["model"],
    )
    try:
        embedder, store = _runtime(settings)
    except ModelMismatchError as exc:
        st.error(str(exc))
        return
    except VectorStoreError as exc:
        st.error(str(exc))
        return

    _render_provider(summary)
    chunk_size, chunk_overlap, strategy, top_k, uploads = _render_sidebar(settings)
    if chunk_overlap >= chunk_size:
        st.error(
            "Chunk overlap must be smaller than chunk size "
            f"(got overlap={chunk_overlap}, size={chunk_size})."
        )
        return
    _ingest_uploads(settings, uploads, embedder, store, chunk_size, chunk_overlap, strategy)
    _render_documents(store)
    _render_search(embedder, store, top_k)


def _runtime(settings: Settings) -> tuple[Embedder, ChromaVectorStore]:
    cached = st.session_state.get("index_runtime")
    if cached is None:
        cached = build_runtime(settings)
        st.session_state["index_runtime"] = cached
    return cached


def _render_provider(summary: dict[str, str]) -> None:
    st.success("Setup is complete.")
    st.subheader("Configured LLM")
    st.markdown(f"**Provider:** {summary['llm_provider']}")
    st.markdown(f"**Model:** `{summary['model']}`")
    st.markdown(f"**API key:** {summary['api_key']}")
    st.markdown(
        "The key itself is not displayed. Gemini and Groq keys are read from the environment only."
    )
    with st.expander("Other settings"):
        st.markdown(f"**Embedding model:** `{summary['embedding_model']}`")
        st.markdown(f"**Chroma directory:** `{summary['chroma_dir']}`")
        st.markdown(f"**Max upload:** {summary['max_upload_mb']} MB")
        st.markdown(f"**Max pages:** {summary['max_pages']}")
    st.info(
        "Search returns the closest stored chunks. It does not ask a model to write an answer yet. "
        "The index stays in the Chroma folder after a refresh."
    )


def _render_sidebar(
    settings: Settings,
) -> tuple[int, int, ChunkStrategy, int, list[object]]:
    st.sidebar.header("PDFs")
    st.sidebar.caption(
        f"Up to {settings.max_upload_mb} MB and {settings.max_pages} pages per file. "
        "Indexed chunks stay in the local Chroma folder."
    )
    uploader_key = int(st.session_state.get("uploader_key", 0))
    uploads = st.sidebar.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploads-{uploader_key}",
        help="New files are embedded and stored. The same bytes are skipped.",
    )
    st.sidebar.header("Chunking")
    st.sidebar.caption(
        "These values are used when a file is indexed. Stored chunks are not rebuilt."
    )
    chunk_size = int(
        st.sidebar.number_input(
            "Chunk size",
            min_value=1,
            max_value=20000,
            value=int(settings.chunk_size),
            step=50,
            help="Maximum characters in a chunk.",
        )
    )
    chunk_overlap = int(
        st.sidebar.number_input(
            "Chunk overlap",
            min_value=0,
            max_value=19999,
            value=int(settings.chunk_overlap),
            step=10,
            help="Characters repeated between neighbouring chunks on the same page.",
        )
    )
    strategy_label = st.sidebar.selectbox(
        "Strategy",
        options=[ChunkStrategy.RECURSIVE.value, ChunkStrategy.FIXED.value],
        index=0 if settings.chunk_strategy is ChunkStrategy.RECURSIVE else 1,
        format_func=lambda value: (
            "Recursive (paragraphs and sentences)" if value == "recursive" else "Fixed size"
        ),
    )
    top_k = int(
        st.sidebar.number_input(
            "Top K",
            min_value=1,
            max_value=50,
            value=int(settings.top_k),
            step=1,
            help="How many chunks semantic search returns.",
        )
    )
    return chunk_size, chunk_overlap, ChunkStrategy(strategy_label), top_k, list(uploads or [])


def _ingest_uploads(
    settings: Settings,
    uploads: list[object],
    embedder: Embedder,
    store: ChromaVectorStore,
    chunk_size: int,
    chunk_overlap: int,
    strategy: ChunkStrategy,
) -> None:
    documents: dict[str, Document] = st.session_state.setdefault("documents", {})
    handled: set[str] = set(st.session_state.get("handled_uploads", []))
    timings: dict[str, float] = st.session_state.setdefault("index_times", {})
    log = logging.getLogger("research_assistant.app")
    max_bytes = settings.max_upload_mb * 1024 * 1024

    for upload in uploads:
        filename = safe_filename(upload.name)
        data = upload.getvalue()
        digest = content_sha256(data)
        notice = f"{digest}:{filename}"
        if store.has_document(digest) or digest in documents:
            if notice not in handled:
                existing = documents.get(digest)
                loaded_as = existing.filename if existing is not None else filename
                st.sidebar.warning(
                    f"Skipped {filename}: the same content is already loaded as {loaded_as}."
                )
                handled.add(notice)
            continue
        if notice in handled:
            continue
        try:
            document = extract_document(
                data,
                filename,
                max_bytes=max_bytes,
                max_pages=settings.max_pages,
            )
        except DocumentProcessingError as exc:
            st.sidebar.error(str(exc))
            handled.add(notice)
            log.info("Rejected upload %s: %s", filename, exc)
            continue
        documents[document.doc_id] = document
        chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=strategy,
        )
        if not chunks:
            handled.add(notice)
            log.info("No text to index for %s", document.filename)
            continue
        try:
            with st.spinner(f"Indexing {document.filename}…"):
                started = time.perf_counter()
                vectors = embedder.embed_documents([chunk.text for chunk in chunks])
                store.replace_document(chunks, vectors, page_count=document.page_count)
                elapsed = time.perf_counter() - started
        except VectorStoreError as exc:
            st.sidebar.error(str(exc))
            handled.add(notice)
            continue
        timings[document.doc_id] = elapsed
        handled.add(notice)
        st.sidebar.success(
            f"Indexed {document.filename}: {_count(len(chunks), 'chunk', 'chunks')} "
            f"in {elapsed:.2f}s."
        )
        log.info(
            "Indexed %s chunks=%s seconds=%.2f doc=%s",
            document.filename,
            len(chunks),
            elapsed,
            document.doc_id[:12],
        )

    st.session_state["documents"] = documents
    st.session_state["handled_uploads"] = sorted(handled)
    st.session_state["index_times"] = timings


def _render_documents(store: ChromaVectorStore) -> None:
    documents: dict[str, Document] = st.session_state.get("documents", {})
    timings: dict[str, float] = st.session_state.get("index_times", {})
    try:
        indexed = store.list_documents()
    except VectorStoreError as exc:
        st.error(str(exc))
        return
    if not indexed and not documents:
        st.markdown("No PDFs indexed yet. Use the sidebar to upload one or more files.")
        return

    shown = {item.doc_id for item in indexed}
    st.subheader("Indexed documents")
    for item in indexed:
        _render_one(store, item, documents.get(item.doc_id), timings.get(item.doc_id))
    for doc_id, document in documents.items():
        if doc_id in shown:
            continue
        # Uploaded, but nothing was indexed (for example a scan).
        pages = _count(document.page_count, "page", "pages")
        st.markdown(f"**{document.filename}** — {pages}, 0 chunks")
        for warning in document.warnings:
            st.warning(f"{document.filename}: {warning}")


def _render_one(
    store: ChromaVectorStore,
    item: IndexedDocument,
    document: Document | None,
    elapsed: float | None,
) -> None:
    title, button = st.columns([5, 1])
    page_label = (
        f"{_count(item.page_count, 'page', 'pages')}, " if item.page_count is not None else ""
    )
    title.markdown(
        f"**{item.filename}** — {page_label}{_count(item.chunk_count, 'chunk', 'chunks')}"
    )
    caption = f"Document id {item.doc_id[:12]}"
    if elapsed is not None:
        caption += f" · indexed in {elapsed:.2f}s"
    title.caption(caption)
    if button.button("Remove", key=f"remove-{item.doc_id}"):
        _remove_document(store, item.doc_id)
        st.rerun()
    if document is not None:
        for warning in document.warnings:
            st.warning(f"{document.filename}: {warning}")
    stored = store.chunks_for_document(item.doc_id)
    if not stored:
        return
    with st.expander(f"Preview of the first chunks in {item.filename}"):
        for chunk in stored[:_PREVIEW_CHUNKS]:
            st.markdown(
                f"Chunk {chunk.chunk_index} · page {chunk.page_number} · `{chunk.chunk_id[:12]}`"
            )
            preview = chunk.text[:_PREVIEW_CHARS]
            if len(chunk.text) > _PREVIEW_CHARS:
                preview += "…"
            st.text(preview)


def _render_search(embedder: Embedder, store: ChromaVectorStore, top_k: int) -> None:
    st.subheader("Semantic search")
    st.caption("Scores are cosine similarity. 1 is the same direction, 0 is unrelated.")
    query = st.text_input("Search the index", placeholder="A phrase from the papers")
    if not query or not query.strip():
        return
    try:
        with st.spinner("Searching…"):
            started = time.perf_counter()
            vector = embedder.embed_query(query.strip())
            hits = store.query(vector, top_k)
            elapsed = time.perf_counter() - started
    except VectorStoreError as exc:
        st.error(str(exc))
        return
    st.caption(f"{_count(len(hits), 'result', 'results')} in {elapsed:.2f}s.")
    if not hits:
        st.markdown("The index has no chunks yet.")
        return
    for hit in hits:
        st.markdown(f"**{hit.filename}** · page {hit.page_number} · score {hit.score:.3f}")
        preview = hit.text[:_PREVIEW_CHARS]
        if len(hit.text) > _PREVIEW_CHARS:
            preview += "…"
        st.text(preview)


def _count(amount: int, singular: str, plural: str) -> str:
    return f"{amount} {singular if amount == 1 else plural}"


def _remove_document(store: ChromaVectorStore, doc_id: str) -> None:
    store.delete_document(doc_id)
    documents: dict[str, Document] = st.session_state.get("documents", {})
    documents.pop(doc_id, None)
    handled = [
        item
        for item in st.session_state.get("handled_uploads", [])
        if not item.startswith(f"{doc_id}:")
    ]
    timings: dict[str, float] = st.session_state.get("index_times", {})
    timings.pop(doc_id, None)
    st.session_state["documents"] = documents
    st.session_state["handled_uploads"] = handled
    st.session_state["index_times"] = timings
    st.session_state["uploader_key"] = int(st.session_state.get("uploader_key", 0)) + 1


main()
