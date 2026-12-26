"""Tests for PayAssist P1-A centralized logging and sensitive data redaction."""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.assistant import ProviderError, build_gemini_generate_fn  # noqa: E402
from payassist.logging_config import (  # noqa: E402
    ROOT_LOGGER_NAME,
    RedactingFilter,
    RedactingFormatter,
    configure_logging,
    get_logger,
    sanitize_log_text,
)
from payassist.policies import load_policy_chunks  # noqa: E402
from payassist.reconciliation import ReconciliationInputError, parse_settlement_json  # noqa: E402


def test_sanitize_log_text_redacts_keys_tokens_auth_headers_and_pans() -> None:
    fake_api_key = "AIzaSyFakeLoggingTestKey1234567890"
    fake_bearer = "Bearer eyJhbGciOiJIUzI1NiIsFakeToken999"
    fake_pan_dash = "4111-2222-3333-4242"
    fake_pan_space = "5500 0000 0000 9876"
    fake_auth_header = "Authorization: Bearer superSecretHeaderTok123"
    fake_kv = "LLM_API_KEY=raw_env_secret_value access_token=tok_abc_123 password=mySecretPass!"

    raw = (
        f"Failure with {fake_api_key}, {fake_bearer}, "
        f"card={fake_pan_dash}, alt={fake_pan_space}, "
        f"{fake_auth_header}, {fake_kv}"
    )
    cleaned = sanitize_log_text(raw)

    for secret in (
        fake_api_key,
        "eyJhbGciOiJIUzI1NiIsFakeToken999",
        "4111-2222-3333-4242",
        "5500 0000 0000 9876",
        "superSecretHeaderTok123",
        "raw_env_secret_value",
        "tok_abc_123",
        "mySecretPass!",
    ):
        assert secret not in cleaned

    assert "**** **** **** 4242" in cleaned
    assert "**** **** **** 9876" in cleaned


def test_sanitize_log_text_preserves_normal_operational_messages() -> None:
    normal = "Gemini request completed for account_id=1 in 2026-12 (txn_1006, $64.25 USD)."
    assert sanitize_log_text(normal) == normal


def test_configure_logging_is_idempotent_and_respects_env_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PAYASSIST_LOG_LEVEL", "WARNING")
    root = configure_logging()
    assert root.name == ROOT_LOGGER_NAME
    assert root.level == logging.WARNING

    initial_handlers = [h for h in root.handlers if getattr(h, "_payassist_handler", False)]
    assert len(initial_handlers) == 1

    # Repeated Streamlit reruns must not add duplicate handlers or filters.
    configure_logging()
    configure_logging()
    after_handlers = [h for h in root.handlers if getattr(h, "_payassist_handler", False)]
    after_filters = [f for f in root.filters if getattr(f, "_payassist_redactor", False)]
    assert len(after_handlers) == 1
    assert len(after_filters) == 1

    # Invalid log level falls back cleanly to INFO.
    monkeypatch.setenv("PAYASSIST_LOG_LEVEL", "NOT_A_LEVEL")
    assert configure_logging().level == logging.INFO


def test_emitted_log_records_are_redacted_before_reaching_handler() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RedactingFilter())

    test_logger = get_logger("test_redaction")
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(handler)
    try:
        secret_key = "AIzaSyEmittedLogSecretKey0000000"
        secret_pan = "4111 2222 3333 7777"
        test_logger.error("Upstream error %s for card %s", secret_key, secret_pan)
    finally:
        test_logger.removeHandler(handler)

    emitted = stream.getvalue()
    assert secret_key not in emitted
    assert "4111 2222 3333 7777" not in emitted
    assert "[REDACTED_API_KEY]" in emitted
    assert "**** **** **** 7777" in emitted


def test_module_loggers_emit_safe_metadata_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    caplog.set_level(logging.WARNING, logger=ROOT_LOGGER_NAME)
    fake_key = "AIzaSyModuleLogSecretKey12345678"

    class _FailingModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            raise RuntimeError(f"429 rate limit exceeded for key {fake_key}")

    class _FailingClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = _FailingModels()

    monkeypatch.setattr("google.genai.Client", _FailingClient)
    gen_fn = build_gemini_generate_fn(api_key=fake_key, sleep_fn=lambda _d: None)

    with pytest.raises(ProviderError):
        gen_fn([{"role": "user", "text": "Show spending"}], [], "system")

    with pytest.raises(ReconciliationInputError):
        parse_settlement_json("{bad_json_with_secret_4111222233334444")

    with pytest.raises(FileNotFoundError):
        load_policy_chunks(tmp_path / "missing_policies")

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert fake_key not in combined_logs
    assert "4111222233334444" not in combined_logs
    assert "category=rate_limit" in combined_logs
    assert "will_retry=True" in combined_logs
    assert "json_decode_error" in combined_logs
    assert "Policy directory unavailable" in combined_logs


def test_redacting_formatter_scrubs_secrets_in_exception_tracebacks() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(RedactingFormatter())
    handler.addFilter(RedactingFilter())

    exc_logger = get_logger("test_exc_redaction")
    exc_logger.setLevel(logging.ERROR)
    exc_logger.addHandler(handler)

    fake_key = "AIzaSyTracebackSecretKey00000000"
    fake_bearer = "Bearer eyJFakeTracebackToken123456"
    try:
        try:
            raise RuntimeError(f"Auth failed with {fake_key} and {fake_bearer}")
        except RuntimeError:
            exc_logger.exception("Unhandled failure during request")
        try:
            raise ValueError("Invalid month format")
        except ValueError:
            exc_logger.exception("Ordinary validation failure")
    finally:
        exc_logger.removeHandler(handler)

    output = stream.getvalue()
    assert fake_key not in output
    assert "eyJFakeTracebackToken123456" not in output
    assert "[REDACTED_API_KEY]" in output
    assert "Bearer [REDACTED_TOKEN]" in output
    assert "RuntimeError:" in output
    assert "Traceback (most recent call last):" in output
    assert "ValueError: Invalid month format" in output
