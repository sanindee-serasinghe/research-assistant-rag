"""Logging setup. No network, and no real keys."""

from __future__ import annotations

import logging

import pytest

from research_assistant.logging_config import (
    RedactingFormatter,
    configure_logging,
    redact_text,
)


@pytest.fixture
def package_logger() -> logging.Logger:
    logger = logging.getLogger("research_assistant")
    snapshot = (list(logger.handlers), logger.level, logger.propagate)
    logger.handlers = [
        handler for handler in logger.handlers if handler.name != "research-assistant"
    ]
    yield logger
    handlers, level, propagate = snapshot
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def test_redact_text_leaves_ordinary_sentences_alone() -> None:
    assert redact_text("provider gemini, model gemini-3.5-flash-lite") == (
        "provider gemini, model gemini-3.5-flash-lite"
    )


def test_formatter_redacts_a_google_style_key() -> None:
    secret = "AIza" + ("b" * 35)
    formatter = RedactingFormatter("%(message)s")
    record = logging.LogRecord(
        name="research_assistant",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="provider key %s",
        args=(secret,),
        exc_info=None,
    )
    rendered = formatter.format(record)
    assert secret not in rendered
    assert "[REDACTED]" in rendered


def test_formatter_redacts_a_groq_style_key() -> None:
    secret = "gsk_" + ("c" * 24)
    assert secret not in redact_text(f"got {secret} from the env")
    assert "[REDACTED]" in redact_text(f"got {secret} from the env")


def test_configure_logging_is_idempotent(package_logger: logging.Logger) -> None:
    configure_logging("INFO")
    count = len(package_logger.handlers)
    configure_logging("DEBUG")
    assert len(package_logger.handlers) == count
    assert package_logger.level == logging.DEBUG
    assert package_logger.propagate is False


def test_configure_logging_rejects_an_unknown_level(package_logger: logging.Logger) -> None:
    before = list(package_logger.handlers)
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        configure_logging("verbose")
    assert package_logger.handlers == before
    assert all(handler.name != "research-assistant" for handler in package_logger.handlers)
