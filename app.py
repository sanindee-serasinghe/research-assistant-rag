"""Phase 2 UI: configuration, PDF upload, and an in-memory chunk preview.

Uploads live in the Streamlit session only. Refreshing the page drops them.
There is no vector database until phase 3. The API key is never written to
the page.
"""

from __future__ import annotations

import logging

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
from research_assistant.logging_config import configure_logging
from research_assistant.models import ChunkStrategy, Document

_PREVIEW_CHUNKS = 2
_PREVIEW_CHARS = 400


def main() -> None:
    st.set_page_config(page_title="Research assistant", layout="wide")
    st.title("Research assistant")
    st.caption("Phase 2 of 9: PDF processing and chunking")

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
    _render_provider(summary)
    chunk_size, chunk_overlap, strategy, uploads = _render_sidebar(settings)
    if chunk_overlap >= chunk_size:
        st.error(
            "Chunk overlap must be smaller than chunk size "
            f"(got overlap={chunk_overlap}, size={chunk_size})."
        )
        return
    _ingest_uploads(settings, uploads)
    _render_documents(chunk_size, chunk_overlap, strategy)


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
        st.markdown(f"**Max upload:** {summary['max_upload_mb']} MB")
        st.markdown(f"**Max pages:** {summary['max_pages']}")
        st.markdown(f"**Embedding model:** `{summary['embedding_model']}`")
        st.markdown(f"**Top K:** {summary['top_k']}")
    st.info(
        "Uploads stay in this browser session. Refreshing the page drops them. "
        "Embeddings, answers, and citations are planned for later phases."
    )


def _render_sidebar(
    settings: Settings,
) -> tuple[int, int, ChunkStrategy, list[object]]:
    st.sidebar.header("PDFs")
    st.sidebar.caption(
        f"Up to {settings.max_upload_mb} MB and {settings.max_pages} pages per file. "
        "The type check uses the PDF header, not the filename."
    )
    uploader_key = int(st.session_state.get("uploader_key", 0))
    uploads = st.sidebar.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploads-{uploader_key}",
        help="Files are held in memory for this session only.",
    )
    st.sidebar.header("Chunking")
    st.sidebar.caption("These controls start from your settings and apply to every loaded PDF.")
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
    return chunk_size, chunk_overlap, ChunkStrategy(strategy_label), list(uploads or [])


def _ingest_uploads(settings: Settings, uploads: list[object]) -> None:
    documents: dict[str, Document] = st.session_state.setdefault("documents", {})
    order: list[str] = st.session_state.setdefault("document_order", [])
    handled: set[str] = set(st.session_state.get("handled_uploads", []))
    log = logging.getLogger("research_assistant.app")
    max_bytes = settings.max_upload_mb * 1024 * 1024

    for upload in uploads:
        filename = safe_filename(upload.name)
        data = upload.getvalue()
        digest = content_sha256(data)
        notice = f"{digest}:{filename}"
        if digest in documents:
            if notice not in handled:
                st.sidebar.warning(
                    f"Skipped {filename}: the same content is already loaded "
                    f"as {documents[digest].filename}."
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
        order.append(document.doc_id)
        handled.add(notice)
        log.info(
            "Stored %s pages=%s doc=%s",
            document.filename,
            document.page_count,
            document.doc_id[:12],
        )

    st.session_state["documents"] = documents
    st.session_state["document_order"] = order
    st.session_state["handled_uploads"] = sorted(handled)


def _render_documents(chunk_size: int, chunk_overlap: int, strategy: ChunkStrategy) -> None:
    documents: dict[str, Document] = st.session_state.get("documents", {})
    order: list[str] = list(st.session_state.get("document_order", []))
    if not order:
        st.markdown("No PDFs loaded yet. Use the sidebar to upload one or more files.")
        return

    st.subheader("Loaded documents")
    for doc_id in order:
        document = documents[doc_id]
        chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=strategy,
        )
        title, button = st.columns([5, 1])
        title.markdown(
            f"**{document.filename}** — {_count(document.page_count, 'page', 'pages')}, "
            f"{_count(len(chunks), 'chunk', 'chunks')}"
        )
        title.caption(f"Document id {document.doc_id[:12]}")
        if button.button("Remove", key=f"remove-{doc_id}"):
            _remove_document(doc_id)
            st.rerun()
        for warning in document.warnings:
            st.warning(f"{document.filename}: {warning}")
        if not chunks:
            continue
        with st.expander(f"Preview of the first chunks in {document.filename}"):
            for chunk in chunks[:_PREVIEW_CHUNKS]:
                st.markdown(
                    f"Chunk {chunk.chunk_index} · page {chunk.page_number} · "
                    f"`{chunk.chunk_id[:12]}`"
                )
                preview = chunk.text[:_PREVIEW_CHARS]
                if len(chunk.text) > _PREVIEW_CHARS:
                    preview += "…"
                st.text(preview)


def _count(amount: int, singular: str, plural: str) -> str:
    return f"{amount} {singular if amount == 1 else plural}"


def _remove_document(doc_id: str) -> None:
    documents: dict[str, Document] = st.session_state.get("documents", {})
    documents.pop(doc_id, None)
    order = [item for item in st.session_state.get("document_order", []) if item != doc_id]
    handled = [
        item
        for item in st.session_state.get("handled_uploads", [])
        if not item.startswith(f"{doc_id}:")
    ]
    st.session_state["documents"] = documents
    st.session_state["document_order"] = order
    st.session_state["handled_uploads"] = handled
    # Clearing the widget stops a removed file from being ingested again on the next run.
    st.session_state["uploader_key"] = int(st.session_state.get("uploader_key", 0)) + 1


main()
