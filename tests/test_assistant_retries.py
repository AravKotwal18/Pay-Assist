"""Tests for PayAssist P1-C2 Gemini transient-failure retry resilience."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors as genai_errors

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.assistant import (  # noqa: E402
    MAX_GEMINI_ATTEMPTS,
    GeminiAssistant,
    ProviderError,
    build_gemini_generate_fn,
)
from payassist.database import get_support_tickets, setup_database  # noqa: E402


def _patch_client(monkeypatch: pytest.MonkeyPatch, side_effects: list[Any]) -> list[int]:
    attempts: list[int] = []

    class _FakeModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            attempts.append(len(attempts) + 1)
            outcome = side_effects.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = _FakeModels()

    monkeypatch.setattr("google.genai.Client", _FakeClient)
    return attempts


@pytest.mark.parametrize(
    "transient_exc",
    [
        genai_errors.ClientError(429, {"error": {"message": "rate limit"}}),
        genai_errors.ServerError(503, {"error": {"message": "service unavailable"}}),
        TimeoutError("socket timed out"),
        ConnectionError("connection reset"),
        httpx.TimeoutException("httpx timed out"),
        httpx.ConnectError("httpx connect failed"),
        httpx.RemoteProtocolError("httpx protocol error"),
    ],
)
def test_transient_failures_retry_and_succeed(
    monkeypatch: pytest.MonkeyPatch,
    transient_exc: Exception,
) -> None:
    attempts = _patch_client(
        monkeypatch,
        [transient_exc, transient_exc, SimpleNamespace(text="Recovered response.", function_calls=None)],
    )
    delays: list[float] = []
    gen_fn = build_gemini_generate_fn(api_key="AIzaSyFakeRetryKey00000000", sleep_fn=delays.append)

    turn = gen_fn([{"role": "user", "text": "Show my recent transactions"}], [], "sys")
    assert turn.text == "Recovered response."
    assert len(attempts) == 3
    assert len(delays) == 2
    assert all(0.0 < d <= 2.0 for d in delays)


def test_exhausted_retries_raise_safe_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    exc_503 = genai_errors.ServerError(503, {"error": {"message": "unavailable"}})
    attempts = _patch_client(monkeypatch, [exc_503, exc_503, exc_503])
    delays: list[float] = []
    gen_fn = build_gemini_generate_fn(api_key="AIzaSyFakeRetryKey00000000", sleep_fn=delays.append)

    with pytest.raises(ProviderError):
        gen_fn([{"role": "user", "text": "Show my recent transactions"}], [], "sys")
    assert len(attempts) == MAX_GEMINI_ATTEMPTS
    assert len(delays) == MAX_GEMINI_ATTEMPTS - 1


@pytest.mark.parametrize(
    "non_retryable_exc",
    [
        genai_errors.ClientError(401, {"error": {"message": "unauthorized"}}),
        genai_errors.ClientError(403, {"error": {"message": "forbidden"}}),
        genai_errors.ClientError(400, {"error": {"message": "bad request"}}),
        ValueError("unexpected non-transient error"),
    ],
)
def test_non_retryable_errors_fail_on_first_attempt(
    monkeypatch: pytest.MonkeyPatch,
    non_retryable_exc: Exception,
) -> None:
    attempts = _patch_client(monkeypatch, [non_retryable_exc])
    delays: list[float] = []
    gen_fn = build_gemini_generate_fn(api_key="AIzaSyFakeRetryKey00000000", sleep_fn=delays.append)

    with pytest.raises(ProviderError):
        gen_fn([{"role": "user", "text": "Show my recent transactions"}], [], "sys")
    assert len(attempts) == 1
    assert delays == []


def test_retries_never_duplicate_tool_execution_or_ticket_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = setup_database(":memory:")
    try:
        tool_call_response = SimpleNamespace(
            text=None,
            function_calls=[
                SimpleNamespace(
                    name="create_support_ticket",
                    args={"ticket_type": "dispute", "summary": "Duplicate charge"},
                )
            ],
            candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
        )
        transient_429 = genai_errors.ClientError(429, {"error": {"message": "rate limit"}})
        final_response = SimpleNamespace(text="Ticket created.", function_calls=None)

        attempts = _patch_client(
            monkeypatch,
            [tool_call_response, transient_429, final_response],
        )
        delays: list[float] = []
        gen_fn = build_gemini_generate_fn(
            api_key="AIzaSyFakeRetryKey00000000",
            sleep_fn=delays.append,
        )
        assistant = GeminiAssistant(conn, account_id=1, generate_fn=gen_fn)
        reply = assistant.ask("Open a dispute ticket", allow_write_confirmed=True)

        assert reply.text == "Ticket created."
        assert len(attempts) == 3  # 1 for tool call + 2 for final response (after 429)
        assert len(delays) == 1
        assert len(reply.tool_events) == 1
        assert len(get_support_tickets(conn, account_id=1)) == 1
    finally:
        conn.close()
