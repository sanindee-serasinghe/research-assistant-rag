"""The placeholder page shows the provider and never the key."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
_SECRET = "phase1-gemini-secret-value"


def _visible(app: AppTest) -> str:
    chunks: list[str] = []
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
        elements = getattr(app, name, ())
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
