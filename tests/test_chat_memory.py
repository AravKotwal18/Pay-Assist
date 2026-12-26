"""Tests for PayAssist persistent multi-turn conversation memory (P1-A)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.assistant import (  # noqa: E402
    GeminiAssistant,
    ModelTurn,
    ToolCall,
    trim_message_history,
)
from payassist.database import setup_database  # noqa: E402


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    conn = setup_database(":memory:")
    yield conn
    conn.close()


def test_trim_message_history_always_starts_on_user_turn() -> None:
    messages = [
        {"role": "user", "text": "Turn 1"},
        {"role": "model_tool_calls", "tool_calls": [{"name": "get_failed_payments", "args": {}}]},
        {"role": "tool_responses", "responses": [{"tool": "get_failed_payments", "result": {}}]},
        {"role": "model", "text": "Reply 1"},
        {"role": "user", "text": "Turn 2"},
        {"role": "model", "text": "Reply 2"},
    ]
    trimmed = trim_message_history(messages, max_messages=4)
    assert [m["role"] for m in trimmed] == ["user", "model"]
    assert trimmed[0]["text"] == "Turn 2"


def test_assistant_restores_initial_messages_and_retains_followup_context(
    db_conn: sqlite3.Connection,
) -> None:
    observed_turn2_messages: list[dict[str, Any]] = []

    def fake_generate_1(
        messages: list[dict[str, Any]],
        _tools: list[dict[str, Any]],
        _sys: str,
    ) -> ModelTurn:
        if len(messages) == 1:
            return ModelTurn(
                tool_calls=(ToolCall(name="get_monthly_spending", args={"year_month": "2026-12"}),)
            )
        return ModelTurn(text="You spent $129.19 USD in December 2026.")

    first = GeminiAssistant(db_conn, account_id=1, generate_fn=fake_generate_1)
    first.ask("How much did I spend in December 2026?")

    def fake_generate_2(
        messages: list[dict[str, Any]],
        _tools: list[dict[str, Any]],
        _sys: str,
    ) -> ModelTurn:
        observed_turn2_messages.extend(messages)
        return ModelTurn(text="Compared to December's $129.19 USD, let's check November.")

    restored = GeminiAssistant(
        db_conn,
        account_id=1,
        generate_fn=fake_generate_2,
        initial_messages=first.messages,
    )
    reply = restored.ask("What about the previous month?")

    assert "December's $129.19 USD" in reply.text
    assert [m["role"] for m in observed_turn2_messages] == [
        "user",
        "model_tool_calls",
        "tool_responses",
        "model",
        "user",
    ]


def test_streamlit_chat_preserves_context_isolates_accounts_and_avoids_duplicates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "test_app.db"))
    monkeypatch.setenv("LLM_API_KEY", "AIzaSyFakeKeyForAppTests00000000")

    captured_histories: list[list[dict[str, Any]]] = []

    def fake_build_gemini_generate_fn(*_args: Any, **_kwargs: Any):
        def _gen(
            messages: list[dict[str, Any]],
            _tools: list[dict[str, Any]],
            _sys: str,
        ) -> ModelTurn:
            captured_histories.append(list(messages))
            if messages[-1]["role"] == "tool_responses":
                return ModelTurn(text="December spending was $129.19 USD.")
            last_user = messages[-1]["text"]
            if "December" in last_user:
                return ModelTurn(
                    tool_calls=(
                        ToolCall(name="get_monthly_spending", args={"year_month": "2026-12"}),
                    )
                )
            if any("December" in m.get("text", "") for m in messages if m["role"] == "user"):
                if "previous" in last_user.lower():
                    return ModelTurn(text="Following up on December: checking prior month.")
            return ModelTurn(text=f"Fresh reply to: {last_user}")

        return _gen

    monkeypatch.setattr("payassist.assistant.build_gemini_generate_fn", fake_build_gemini_generate_fn)

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    # Turn 1 on Account 1
    at.chat_input[0].set_value("Card 4111-2222-3333-4242 in December?").run(timeout=15)
    assert not at.exception
    assert len(at.session_state["chat_history_1"]) == 2
    # Card number was redacted before persisting in session_state
    assert "4111" not in at.session_state["chat_history_1"][0]["text"]
    assert "**** **** **** 4242" in at.session_state["chat_history_1"][0]["text"]

    # Turn 2 follow-up on Account 1 references Turn 1
    at.chat_input[0].set_value("What about the previous month?").run(timeout=15)
    assert not at.exception
    assert len(at.session_state["chat_history_1"]) == 4
    assert "Following up on December" in at.session_state["chat_history_1"][3]["text"]

    # Bare Streamlit rerun must not duplicate messages
    at.run(timeout=15)
    assert len(at.session_state["chat_history_1"]) == 4

    # Switch to Account 2: starts with isolated empty history
    at.sidebar.selectbox[0].set_value(2).run(timeout=15)
    assert at.session_state["chat_history_2"] == []
    assert at.session_state["llm_messages_2"] == []

    at.chat_input[0].set_value("Hello from account 2").run(timeout=15)
    assert len(at.session_state["chat_history_2"]) == 2
    # Account 2's prompt did not see Account 1's December message
    assert "Fresh reply to: Hello from account 2" in at.session_state["chat_history_2"][1]["text"]
    assert len(at.session_state["chat_history_1"]) == 4

    # New conversation button clears Account 2 history without affecting Account 1
    at.button(key="clear_chat_2").click().run(timeout=15)
    assert at.session_state["chat_history_2"] == []
    assert at.session_state["llm_messages_2"] == []
    assert len(at.session_state["chat_history_1"]) == 4



def test_trim_chat_history_preserves_complete_turns_and_tool_sequences() -> None:
    from payassist.assistant import trim_chat_history

    messages = [
        {"role": "user", "text": "u1"},
        {"role": "model", "tool_calls": [{"name": "get_recent_transactions", "args": {}}]},
        {"role": "tool", "tool_results": [{"name": "get_recent_transactions", "result": {}}]},
        {"role": "model", "text": "m1"},
        {"role": "user", "text": "u2"},
        {"role": "model", "text": "m2"},
    ]
    trimmed = trim_chat_history(messages, max_messages=4)
    assert trimmed[0]["role"] == "user"
    assert trimmed == [{"role": "user", "text": "u2"}, {"role": "model", "text": "m2"}]
