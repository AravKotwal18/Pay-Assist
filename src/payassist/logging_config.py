"""Centralized, redaction-safe standard-library logging for PayAssist."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from payassist.guardrails import redact_card_numbers, redact_secrets

ROOT_LOGGER_NAME = "payassist"
DEFAULT_LOG_LEVEL = "INFO"
_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# Additional generic credential/header patterns beyond guardrails.redact_secrets.
_EXTRA_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(Authorization\s*:\s*(?:Bearer|Basic|Token)\s+)[^\s,;\"']+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED_TOKEN]",
    ),
    (
        re.compile(
            r"\b((?:secret|password|passwd|access_token|refresh_token|api[-_]?token)\s*[=:]\s*)[^\s,;\"']+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)


def sanitize_log_text(text: str) -> str:
    """Redact API keys, auth headers/tokens, and 13-19 digit PANs from log text."""
    if not isinstance(text, str):
        text = str(text)
    cleaned = redact_secrets(text)
    for pattern, replacement in _EXTRA_SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return redact_card_numbers(cleaned)


class RedactingFormatter(logging.Formatter):
    """Formatter that scrubs secrets and PANs from formatted exception tracebacks."""

    def formatException(self, ei: Any) -> str:
        return sanitize_log_text(super().formatException(ei))


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs credentials and PANs before emission."""

    def filter(self, record: logging.LogRecord) -> bool:
        rendered = record.getMessage()
        sanitized = sanitize_log_text(rendered)
        if sanitized != rendered:
            record.msg = sanitized
            record.args = ()
        elif isinstance(record.msg, str):
            record.msg = sanitize_log_text(record.msg)

        if record.exc_text:
            record.exc_text = sanitize_log_text(record.exc_text)
        return True


def _resolve_log_level(level: str | None = None) -> int:
    raw = (level or os.getenv("PAYASSIST_LOG_LEVEL") or DEFAULT_LOG_LEVEL).strip().upper()
    numeric = logging.getLevelName(raw)
    if isinstance(numeric, int):
        return numeric
    return logging.INFO


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure the ``payassist`` root logger idempotently for Streamlit reruns."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(_resolve_log_level(level))

    if not any(getattr(f, "_payassist_redactor", False) for f in logger.filters):
        redactor = RedactingFilter()
        redactor._payassist_redactor = True  # type: ignore[attr-defined]
        logger.addFilter(redactor)

    if not any(getattr(h, "_payassist_handler", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(RedactingFormatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
        handler.addFilter(RedactingFilter())
        handler._payassist_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger within the ``payassist`` hierarchy."""
    if name == ROOT_LOGGER_NAME or name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
