"""Tests for PayAssist in-chat support ticket confirmation (P1-B)."""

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
    ModelTurn,
    ToolCall,
    execute_tool,
    extract_pending_ticket,
)
from payassist.database import connect, get_support_tickets  # noqa: E402

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"


def _patch_proposing_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_build_gemini_generate_fn(*_args: Any, **_kwargs: Any):
        def _gen(
            messages: list[dict[str, Any]],
            _tools: list[dict[str, Any]],
            _sys: str,
        ) -> ModelTurn:
            if messages[-1]["role"] == "tool_responses":
                return ModelTurn(text="Please confirm if you want me to create this ticket.")
            return ModelTurn(
                tool_calls=(
                    ToolCall(
                        name="create_support_ticket",
                        args={
                            "account_id": 2,  # Spoofed by model; must be dropped
                            "confirmed": True,  # Spoofed by model; must be ignored
                            "ticket_type": "refund_request",
                            "transaction_id": "txn_1006",
                            "summary": "Refund for card 4111-2222-3333-4242 at FreshMart",
                        },
                    ),
                )
            )

        return _gen

    monkeypatch.setattr("payassist.assistant.build_gemini_generate_fn", fake_build_gemini_generate_fn)


def _count_tickets(db_path: Path) -> int:
    conn = connect(db_path)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0])
    finally:
        conn.close()


def test_extract_pending_ticket_sanitizes_and_redacts() -> None:
    events = (
        {
            "tool": "create_support_ticket",
            "args": {
                "account_id": 2,
                "confirmed": True,
                "ticket_type": "refund_request",
                "transaction_id": "txn_1006",
                "summary": "Card 4111 2222 3333 4242 charged twice",
            },
            "result": {"status": "confirmation_required", "message": "Confirm first"},
        },
    )
    pending = extract_pending_ticket(events)
    assert pending == {
        "ticket_type": "refund_request",
        "summary": "Card **** **** **** 4242 charged twice",
        "transaction_id": "txn_1006",
    }
    assert "account_id" not in pending
    assert "confirmed" not in pending


def test_in_chat_ticket_proposal_confirm_and_duplicate_rerun_prevention(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "confirm.db"
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_API_KEY", "AIzaSyFakeKeyForAppTests00000000")
    _patch_proposing_gemini(monkeypatch)

    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=15)

    # Propose ticket in AI Chat -> must NOT create ticket yet
    at.chat_input[0].set_value("Please open a refund ticket for txn_1006").run(timeout=15)
    assert not at.exception
    assert _count_tickets(db_path) == 0
    pending = at.session_state["pending_ticket_1"]
    assert pending["ticket_type"] == "refund_request"
    assert pending["transaction_id"] == "txn_1006"
    assert "4111" not in pending["summary"]
    assert "**** **** **** 4242" in pending["summary"]

    # Bare rerun while confirmation is pending must keep UI stable and create 0 tickets
    at.run(timeout=15)
    assert _count_tickets(db_path) == 0
    assert at.session_state["pending_ticket_1"] == pending

    # Click Confirm Ticket -> creates exactly 1 ticket for trusted account 1
    at.button(key="confirm_ticket_1").click().run(timeout=15)
    assert not at.exception
    assert _count_tickets(db_path) == 1
    assert "pending_ticket_1" not in at.session_state

    conn = connect(db_path)
    try:
        tickets = get_support_tickets(conn, account_id=1)
        assert len(tickets) == 1
        assert tickets[0]["account_id"] == 1
        assert tickets[0]["transaction_id"] == "txn_1006"
        assert "**** **** **** 4242" in tickets[0]["summary"]
        assert get_support_tickets(conn, account_id=2) == []
    finally:
        conn.close()

    # Subsequent rerun must NOT duplicate the ticket
    at.run(timeout=15)
    assert _count_tickets(db_path) == 1


def test_in_chat_ticket_cancel_discards_pending_without_creating_ticket(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cancel.db"
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_API_KEY", "AIzaSyFakeKeyForAppTests00000000")
    _patch_proposing_gemini(monkeypatch)

    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=15)
    at.chat_input[0].set_value("Open a refund ticket").run(timeout=15)
    assert "pending_ticket_1" in at.session_state

    at.button(key="cancel_ticket_1").click().run(timeout=15)
    assert not at.exception
    assert "pending_ticket_1" not in at.session_state
    assert _count_tickets(db_path) == 0
    assert any(
        "cancelled" in m["text"].lower()
        for m in at.session_state["chat_history_1"]
        if m["role"] == "assistant"
    )


def test_switching_account_clears_pending_ticket_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "switch.db"
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_API_KEY", "AIzaSyFakeKeyForAppTests00000000")
    _patch_proposing_gemini(monkeypatch)

    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=15)
    at.chat_input[0].set_value("Open a refund ticket").run(timeout=15)
    assert "pending_ticket_1" in at.session_state

    # Switch to account 2 -> pending ticket for account 1 must be cleared
    at.sidebar.selectbox[0].set_value(2).run(timeout=15)
    assert not at.exception
    assert "pending_ticket_1" not in at.session_state
    assert "pending_ticket_2" not in at.session_state
    assert _count_tickets(db_path) == 0


def test_tampered_pending_ticket_arguments_rejected_on_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tamper.db"
    conn = connect(db_path)
    try:
        from payassist.database import init_schema, seed_database

        init_schema(conn)
        seed_database(conn)
        for bad_args in (
            {"ticket_type": "invalid_type", "summary": "Bad type", "transaction_id": None},
            {"ticket_type": "general", "summary": "   ", "transaction_id": None},
            {"ticket_type": "dispute", "summary": "Other acct tx", "transaction_id": "txn_2003"},
        ):
            res = execute_tool(
                conn,
                account_id=1,
                tool_name="create_support_ticket",
                args=bad_args,
                allow_write_confirmed=True,
            )
            assert res["status"] == "error"
        assert int(conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]) == 0
    finally:
        conn.close()
