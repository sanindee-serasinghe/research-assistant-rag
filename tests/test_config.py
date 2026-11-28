"""Settings validation. These tests must pass with no API key and no network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from research_assistant import LLMProvider
from research_assistant.config import Settings, format_validation_errors

_SECRET = "phase1-gemini-secret-value"
_GROQ_SECRET = "phase1-groq-secret-value"


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"llm_provider": "ollama"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def messages(exc: ValidationError) -> str:
    return " ".join(format_validation_errors(exc))


def test_package_exposes_a_version() -> None:
    import research_assistant

    assert isinstance(research_assistant.__version__, str)
    assert research_assistant.__version__


def test_default_provider_is_gemini() -> None:
    assert Settings.model_fields["llm_provider"].default is LLMProvider.GEMINI


def test_gemini_default_requires_a_key() -> None:
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)
    text = messages(caught.value)
    assert "GEMINI_API_KEY" in text
    assert "ollama" in text


def test_ollama_is_valid_without_any_key() -> None:
    settings = make_settings()
    assert settings.llm_provider is LLMProvider.OLLAMA
    assert settings.api_key_status == "not used (local model)"
    assert settings.gemini_api_key is None
    assert settings.groq_api_key is None


def test_ollama_name_is_case_insensitive() -> None:
    settings = make_settings(llm_provider=" Ollama ")
    assert settings.llm_provider is LLMProvider.OLLAMA
    assert settings.active_model == "llama3.2"


def test_openai_is_rejected() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(llm_provider="openai")
    text = messages(caught.value)
    assert "OpenAI" in text
    assert "gemini" in text
    assert "groq" in text
    assert "ollama" in text


def test_gemini_rejects_a_missing_key() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(llm_provider="gemini")
    assert "GEMINI_API_KEY is required" in messages(caught.value)


def test_gemini_rejects_a_blank_key() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(llm_provider="gemini", gemini_api_key="   ")
    assert "GEMINI_API_KEY is required" in messages(caught.value)


def test_gemini_accepts_a_key_and_hides_it() -> None:
    settings = make_settings(llm_provider="gemini", gemini_api_key=_SECRET)
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == _SECRET
    assert settings.api_key_status == "loaded"
    assert settings.active_model == "gemini-3.5-flash-lite"
    assert _SECRET not in settings.public_summary()["api_key"]
    assert settings.public_summary_contains_secret() is False


def test_groq_requires_its_own_key_even_if_gemini_key_is_set() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(llm_provider="groq", gemini_api_key=_SECRET)
    assert "GROQ_API_KEY is required" in messages(caught.value)


def test_groq_accepts_its_key() -> None:
    settings = make_settings(llm_provider="groq", groq_api_key=_GROQ_SECRET)
    assert settings.active_model == "openai/gpt-oss-20b"
    assert settings.groq_api_key is not None
    assert settings.groq_api_key.get_secret_value() == _GROQ_SECRET
    assert _GROQ_SECRET not in str(settings)
    assert _GROQ_SECRET not in repr(settings)


def test_secret_is_absent_from_dump_str_and_repr() -> None:
    settings = make_settings(
        llm_provider="gemini",
        gemini_api_key=_SECRET,
        groq_api_key=_GROQ_SECRET,
    )
    dumped = settings.model_dump(mode="json")
    assert dumped["gemini_api_key"] == "**********"
    assert dumped["groq_api_key"] == "**********"
    assert _SECRET not in str(dumped)
    assert _GROQ_SECRET not in str(dumped)
    assert _SECRET not in str(settings)
    assert _SECRET not in repr(settings)


def test_formatter_omits_secret_values_from_an_invalid_settings_error() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(llm_provider="gemini", gemini_api_key=_SECRET, top_k=0)
    rendered = messages(caught.value)
    assert _SECRET not in rendered
    assert "TOP_K" in rendered
    assert "greater than 0" in rendered


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(chunk_size=100, chunk_overlap=100)
    text = messages(caught.value)
    assert "CHUNK_OVERLAP must be smaller than CHUNK_SIZE" in text
    assert "overlap=100" in text
    assert "size=100" in text

    with pytest.raises(ValidationError) as caught_larger:
        make_settings(chunk_size=100, chunk_overlap=101)
    assert "overlap=101" in messages(caught_larger.value)


def test_overlap_may_be_zero() -> None:
    settings = make_settings(chunk_size=100, chunk_overlap=0)
    assert settings.chunk_overlap == 0


def test_negative_overlap_is_rejected() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(chunk_overlap=-1)
    assert "CHUNK_OVERLAP must be 0 or greater" in messages(caught.value)


def test_chunk_size_must_be_positive() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(chunk_size=0)
    assert "CHUNK_SIZE must be greater than 0" in messages(caught.value)


def test_top_k_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        make_settings(top_k=-3)
    settings = make_settings(top_k=1)
    assert settings.top_k == 1


def test_max_upload_must_be_positive() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(max_upload_mb=0)
    assert "MAX_UPLOAD_MB must be greater than 0" in messages(caught.value)


def test_blank_embedding_model_and_chroma_dir_are_rejected() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(embedding_model="  ")
    assert "EMBEDDING_MODEL must not be empty" in messages(caught.value)
    with pytest.raises(ValidationError) as caught_dir:
        make_settings(chroma_dir="")
    assert "CHROMA_DIR must not be empty" in messages(caught_dir.value)


def test_ollama_url_must_be_http() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(ollama_base_url="localhost:11434")
    assert "OLLAMA_BASE_URL" in messages(caught.value)
    settings = make_settings(ollama_base_url="http://127.0.0.1:11434/")
    assert settings.ollama_base_url == "http://127.0.0.1:11434"


def test_unknown_log_level_is_rejected() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(log_level="verbose")
    assert "LOG_LEVEL" in messages(caught.value)


def test_numeric_settings_accept_numeric_strings() -> None:
    settings = make_settings(
        chunk_size="500",
        chunk_overlap="40",
        top_k="3",
        max_upload_mb="15",
    )
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 40
    assert settings.top_k == 3
    assert settings.max_upload_mb == 15


def test_non_numeric_top_k_names_the_env_var() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(top_k="many")
    assert "TOP_K" in messages(caught.value)


def test_chunk_strategy_accepts_only_the_two_splitters() -> None:
    assert make_settings().chunk_strategy.value == "recursive"
    assert make_settings(chunk_strategy=" Fixed ").chunk_strategy.value == "fixed"
    with pytest.raises(ValidationError) as caught:
        make_settings(chunk_strategy="semantic")
    assert "CHUNK_STRATEGY" in messages(caught.value)


def test_max_pages_must_be_positive() -> None:
    with pytest.raises(ValidationError) as caught:
        make_settings(max_pages=0)
    assert "MAX_PAGES must be greater than 0" in messages(caught.value)


def test_defaults_satisfy_the_chunk_rule() -> None:
    settings = make_settings()
    assert settings.chunk_overlap < settings.chunk_size
    assert settings.top_k > 0
    assert settings.max_upload_mb > 0
    assert settings.embedding_model.startswith("sentence-transformers/")
    assert settings.chroma_dir == "data/chroma"


def test_extra_fields_are_ignored() -> None:
    settings = make_settings(not_a_setting="ignored")
    assert not hasattr(settings, "not_a_setting")


def test_dotenv_file_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=ollama\nCHUNK_SIZE=500\nCHUNK_OVERLAP=50\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)
    assert settings.llm_provider is LLMProvider.OLLAMA
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 50


def test_environment_overrides_dotenv(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=gemini\nGEMINI_API_KEY=from-the-file\nTOP_K=2\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("TOP_K", "7")
    settings = Settings(_env_file=env_file)
    assert settings.llm_provider is LLMProvider.OLLAMA
    assert settings.top_k == 7


def test_default_constructor_reads_dotenv_from_the_working_directory(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LLM_PROVIDER=ollama\n", encoding="utf-8")
    settings = Settings()
    assert settings.llm_provider is LLMProvider.OLLAMA


def test_empty_env_key_does_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)
    assert "GEMINI_API_KEY is required" in messages(caught.value)
