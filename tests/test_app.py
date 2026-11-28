"""The page shows the provider, and an upload reports pages and chunks."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest
from tests.fakes import FakeEmbedder

from research_assistant.vector_store import ChromaVectorStore

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
_SECRET = "phase1-gemini-secret-value"


@pytest.fixture(autouse=True)
def _local_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """App tests must not download an embedding model or touch data/chroma."""

    def build_runtime(settings: object) -> tuple[FakeEmbedder, ChromaVectorStore]:
        del settings
        embedder = FakeEmbedder()
        store = ChromaVectorStore(tmp_path / "chroma", embedder.model_name)
        return embedder, store

    monkeypatch.setattr("research_assistant.runtime.build_runtime", build_runtime)


def _visible(app: AppTest) -> str:
    roots = [app]
    sidebar = getattr(app, "sidebar", None)
    if sidebar is not None:
        roots.append(sidebar)
    chunks: list[str] = []
    for root in roots:
        for name in (
            "title",
            "header",
            "subheader",
            "caption",
            "markdown",
            "success",
            "error",
            "warning",
            "info",
            "text",
        ):
            elements = getattr(root, name, ())
            for element in elements:
                value = getattr(element, "value", "")
                chunks.append(str(value))
    return "\n".join(chunks)


def test_page_shows_the_provider_and_hides_the_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", _SECRET)
    monkeypatch.setenv("GEMINI_MODEL", "test-model-marker")

    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()

    assert not app.exception, app.exception
    text = _visible(app)
    assert "Setup is complete." in text
    assert "gemini" in text
    assert "test-model-marker" in text
    assert _SECRET not in text
    assert "loaded" in text


def test_ollama_page_is_complete_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()

    assert not app.exception, app.exception
    text = _visible(app)
    assert "Setup is complete." in text
    assert "ollama" in text
    assert "not used (local model)" in text
    assert "llama3.2" in text


def test_invalid_configuration_stays_on_the_page_without_the_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GEMINI_API_KEY", _SECRET)

    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()

    assert not app.exception, app.exception
    text = _visible(app)
    assert "Setup is complete." not in text
    assert "GROQ_API_KEY" in text
    assert _SECRET not in text


def _pdf(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    try:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text, fontsize=11)
        return pdf.tobytes()
    finally:
        pdf.close()


def test_upload_shows_page_and_chunk_counts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    data = _pdf(
        [
            "Alpha finding on the first page.",
            "",
            "Omega finding on the third page.",
        ]
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    app.sidebar.file_uploader[0].upload("study.pdf", data, "application/pdf").run()

    assert not app.exception, app.exception
    text = _visible(app)
    assert "study.pdf" in text
    assert "3 pages, 2 chunks" in text
    assert "No extractable text on page 2." in text
    assert "Alpha finding" in text
    assert "Omega finding" in text


def test_duplicate_upload_is_skipped_and_a_non_pdf_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    data = _pdf(["Only one copy of this text."])

    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    app.sidebar.file_uploader[0].set_value(
        [
            ("first.pdf", data, "application/pdf"),
            ("second.pdf", data, "application/pdf"),
            ("notes.pdf", b"not a pdf", "application/pdf"),
        ]
    ).run()

    assert not app.exception, app.exception
    text = _visible(app)
    assert "first.pdf" in text
    assert "1 page, 1 chunk" in text
    assert "Skipped second.pdf" in text
    assert "notes.pdf is not a PDF" in text
    assert text.count("1 page, 1 chunk") == 1


def test_search_returns_the_closer_page(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    data = _pdf(
        [
            "Alpha finding about photosynthesis in green leaves.",
            "Omega finding about triangles and right angles.",
        ]
    )
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    app.sidebar.file_uploader[0].upload("topics.pdf", data, "application/pdf").run()
    app.text_input[0].set_value("alpha photosynthesis leaves").run()

    assert not app.exception, app.exception
    text = _visible(app)
    assert "topics.pdf" in text
    assert "2 pages, 2 chunks" in text
    score_lines = [line for line in text.splitlines() if "score" in line]
    assert score_lines
    assert "page 1" in score_lines[0]
    assert "Alpha finding" in text
