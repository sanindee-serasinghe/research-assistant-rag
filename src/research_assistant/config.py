"""Environment configuration for the research assistant.

Settings cover the free LLM providers and the PDF limits used by extraction.
``.env`` files are read by pydantic-settings through python-dotenv. Environment
variables win over the file. A missing ``.env`` is not an error by itself.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import (
    Field,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from research_assistant.logging_config import LOG_LEVELS
from research_assistant.models import ChunkStrategy


class LLMProvider(StrEnum):
    """Free providers this project is allowed to call."""

    GEMINI = "gemini"
    GROQ = "groq"
    OLLAMA = "ollama"


_PROVIDER_NAMES = ", ".join(provider.value for provider in LLMProvider)

_ENV_NAMES = {
    "llm_provider": "LLM_PROVIDER",
    "gemini_model": "GEMINI_MODEL",
    "groq_model": "GROQ_MODEL",
    "ollama_model": "OLLAMA_MODEL",
    "ollama_base_url": "OLLAMA_BASE_URL",
    "gemini_api_key": "GEMINI_API_KEY",
    "groq_api_key": "GROQ_API_KEY",
    "chunk_size": "CHUNK_SIZE",
    "chunk_overlap": "CHUNK_OVERLAP",
    "chunk_strategy": "CHUNK_STRATEGY",
    "top_k": "TOP_K",
    "embedding_model": "EMBEDDING_MODEL",
    "chroma_dir": "CHROMA_DIR",
    "max_upload_mb": "MAX_UPLOAD_MB",
    "max_pages": "MAX_PAGES",
    "log_level": "LOG_LEVEL",
}


def _has_secret(value: SecretStr | None) -> bool:
    if value is None:
        return False
    return bool(value.get_secret_value().strip())


def format_validation_errors(exc: ValidationError) -> list[str]:
    """Return messages that are safe to show on a page or in a log.

    ``str(exc)`` can include the values that were submitted. These lines use
    only the field name and the message, so an API key in the input is not
    repeated.
    """
    lines: list[str] = []
    for error in exc.errors():
        message = str(error.get("msg", "Invalid configuration"))
        prefix = "Value error, "
        if message.startswith(prefix):
            message = message[len(prefix) :]
        location = _location(error.get("loc", ()))
        lines.append(f"{location}: {message}" if location else message)
    return lines


def _location(loc: object) -> str:
    if not isinstance(loc, tuple):
        return ""
    names = [str(part) for part in loc if part != "__root__"]
    return ".".join(_ENV_NAMES.get(name, name.upper()) for name in names)


class Settings(BaseSettings):
    """Settings from the process environment and an optional ``.env`` file.

    Field names map to ``UPPER_SNAKE`` environment variables. Constructing a
    ``Settings`` object is the validation step: a Gemini or Groq provider
    without its key raises, and Ollama does not need a key.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,
    )

    llm_provider: LLMProvider = LLMProvider.GEMINI
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-20b"
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://127.0.0.1:11434"
    gemini_api_key: SecretStr | None = Field(default=None, repr=False)
    groq_api_key: SecretStr | None = Field(default=None, repr=False)
    chunk_size: int = 800
    chunk_overlap: int = 120
    chunk_strategy: ChunkStrategy = ChunkStrategy.RECURSIVE
    top_k: int = 4
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: str = "data/chroma"
    max_upload_mb: int = 20
    max_pages: int = 200
    log_level: str = "INFO"

    @field_validator("chunk_strategy", mode="before")
    @classmethod
    def normalise_strategy(cls, value: object) -> object:
        if isinstance(value, ChunkStrategy):
            return value
        if not isinstance(value, str):
            raise ValueError("CHUNK_STRATEGY must be recursive or fixed.")
        cleaned = value.strip().lower()
        allowed = {item.value for item in ChunkStrategy}
        if cleaned not in allowed:
            raise ValueError(
                f"CHUNK_STRATEGY must be recursive or fixed (got {value!r}). "
                "recursive keeps paragraph and sentence breaks. fixed is a character window."
            )
        return cleaned

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalise_provider(cls, value: object) -> object:
        if isinstance(value, LLMProvider):
            return value
        if not isinstance(value, str):
            raise ValueError(
                f"LLM_PROVIDER must be one of {_PROVIDER_NAMES}. "
                "Paid providers, including OpenAI, are not supported."
            )
        cleaned = value.strip().lower()
        allowed = {provider.value for provider in LLMProvider}
        if cleaned not in allowed:
            raise ValueError(
                f"LLM_PROVIDER must be one of {_PROVIDER_NAMES} (got {value!r}). "
                "Paid providers, including OpenAI, are not supported."
            )
        return cleaned

    @field_validator(
        "gemini_model",
        "groq_model",
        "ollama_model",
        "embedding_model",
        "chroma_dir",
    )
    @classmethod
    def must_not_be_blank(cls, value: str, info: ValidationInfo) -> str:
        cleaned = value.strip()
        if not cleaned:
            field_name = info.field_name or "value"
            env_name = _ENV_NAMES.get(field_name, field_name.upper())
            raise ValueError(f"{env_name} must not be empty.")
        return cleaned

    @field_validator("ollama_base_url")
    @classmethod
    def check_ollama_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(
                "OLLAMA_BASE_URL must start with http:// or https:// "
                f"(got {value!r}). The local default is http://127.0.0.1:11434."
            )
        return cleaned

    @field_validator("chunk_size")
    @classmethod
    def check_chunk_size(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("CHUNK_SIZE must be greater than 0.")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def check_chunk_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("CHUNK_OVERLAP must be 0 or greater.")
        return value

    @field_validator("top_k")
    @classmethod
    def check_top_k(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(
                "TOP_K must be greater than 0. It is the number of chunks "
                "retrieval will pass to the model."
            )
        return value

    @field_validator("max_upload_mb")
    @classmethod
    def check_max_upload(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("MAX_UPLOAD_MB must be greater than 0.")
        return value

    @field_validator("max_pages")
    @classmethod
    def check_max_pages(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(
                "MAX_PAGES must be greater than 0. It caps how many pages extraction will read."
            )
        return value

    @field_validator("log_level")
    @classmethod
    def check_log_level(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if cleaned not in LOG_LEVELS:
            allowed = ", ".join(sorted(LOG_LEVELS))
            raise ValueError(f"LOG_LEVEL must be one of {allowed} (got {value!r}).")
        return cleaned

    @field_serializer("gemini_api_key", "groq_api_key")
    def hide_secret(self, value: SecretStr | None) -> str | None:
        if not _has_secret(value):
            return None
        return "**********"

    @model_validator(mode="after")
    def check_relationships(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE "
                f"(got overlap={self.chunk_overlap}, size={self.chunk_size}). "
                "Overlap is the text repeated between neighbouring chunks. "
                "If it is at least as large as the chunk, splitting stops making progress."
            )
        if self.llm_provider is LLMProvider.GEMINI and not _has_secret(self.gemini_api_key):
            raise ValueError(
                "GEMINI_API_KEY is required when LLM_PROVIDER is gemini. "
                "Create a free key in Google AI Studio, copy .env.example to .env, "
                "and set GEMINI_API_KEY. Set LLM_PROVIDER=ollama to run a local model "
                "without a key."
            )
        if self.llm_provider is LLMProvider.GROQ and not _has_secret(self.groq_api_key):
            raise ValueError(
                "GROQ_API_KEY is required when LLM_PROVIDER is groq. "
                "Create a free key in the Groq console, copy .env.example to .env, "
                "and set GROQ_API_KEY. Ollama does not need a key."
            )
        return self

    @property
    def active_model(self) -> str:
        if self.llm_provider is LLMProvider.GEMINI:
            return self.gemini_model
        if self.llm_provider is LLMProvider.GROQ:
            return self.groq_model
        return self.ollama_model

    @property
    def api_key_status(self) -> str:
        """A label for the UI. This never returns the key itself."""
        if self.llm_provider is LLMProvider.OLLAMA:
            return "not used (local model)"
        return "loaded"

    def public_summary(self) -> dict[str, str]:
        """Values that are safe to print. API keys are not included."""
        return {
            "llm_provider": self.llm_provider.value,
            "model": self.active_model,
            "api_key": self.api_key_status,
            "embedding_model": self.embedding_model,
            "chunk_size": str(self.chunk_size),
            "chunk_overlap": str(self.chunk_overlap),
            "chunk_strategy": self.chunk_strategy.value,
            "max_pages": str(self.max_pages),
            "top_k": str(self.top_k),
            "chroma_dir": self.chroma_dir,
            "max_upload_mb": str(self.max_upload_mb),
            "ollama_base_url": self.ollama_base_url,
            "log_level": self.log_level,
        }

    def public_summary_contains_secret(self) -> bool:
        """True when a real key would be visible in :meth:`public_summary`."""
        blob = "\n".join(self.public_summary().values())
        for secret in (self.gemini_api_key, self.groq_api_key):
            if secret is None:
                continue
            raw = secret.get_secret_value().strip()
            if raw and raw in blob:
                return True
        return False

    def __str__(self) -> str:
        parts = [f"{key}={value}" for key, value in self.public_summary().items()]
        return "Settings(" + ", ".join(parts) + ")"
