"""Isolate tests from the developer environment.

No test should read a real API key or open a network connection. Clearing the
settings variables means a shell that already has ``GEMINI_API_KEY`` cannot
change the result.
"""

from __future__ import annotations

import pytest

_SETTINGS_ENV = (
    "LLM_PROVIDER",
    "GEMINI_MODEL",
    "GROQ_MODEL",
    "OLLAMA_MODEL",
    "OLLAMA_BASE_URL",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "CHUNK_STRATEGY",
    "TOP_K",
    "EMBEDDING_MODEL",
    "CHROMA_DIR",
    "MAX_UPLOAD_MB",
    "MAX_PAGES",
    "LOG_LEVEL",
)


@pytest.fixture(autouse=True)
def _clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _SETTINGS_ENV:
        monkeypatch.delenv(name, raising=False)
