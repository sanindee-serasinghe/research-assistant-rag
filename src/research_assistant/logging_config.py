"""Logging for the research assistant.

The package logger writes to stderr. A formatter scrubs two well-known API
key shapes from the finished line. That is a backstop. Callers still must not
log secrets or document text.
"""

from __future__ import annotations

import logging
import re

LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_HANDLER_NAME = "research-assistant"
_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),
)


def redact_text(text: str) -> str:
    """Replace known Gemini and Groq key shapes with a placeholder."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


class RedactingFormatter(logging.Formatter):
    """Apply :func:`redact_text` after the log line has been rendered."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_text(super().format(record))


def configure_logging(level: str = "INFO") -> None:
    """Attach one stderr handler to the ``research_assistant`` logger.

    Safe to call on every Streamlit rerun. Does not log configuration values.
    """
    resolved = _resolve_level(level)
    logger = logging.getLogger("research_assistant")
    logger.setLevel(resolved)
    logger.propagate = False
    for handler in logger.handlers:
        if handler.name == _HANDLER_NAME:
            handler.setLevel(resolved)
            return
    handler = logging.StreamHandler()
    handler.name = _HANDLER_NAME
    handler.setLevel(resolved)
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)


def _resolve_level(level: str) -> int:
    name = level.strip().upper()
    if name not in LOG_LEVELS:
        allowed = ", ".join(sorted(LOG_LEVELS))
        raise ValueError(f"LOG_LEVEL must be one of {allowed} (got {level!r}).")
    value = logging.getLevelName(name)
    if not isinstance(value, int):
        raise ValueError(f"LOG_LEVEL must be one of {', '.join(sorted(LOG_LEVELS))}.")
    return value
