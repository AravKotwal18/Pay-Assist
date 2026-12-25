"""Unit tests for the PayAssist Gemini assistant tool-calling layer.

Uses a fake ``generate_fn`` so tests run fast, offline, and without an API key.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.assistant import (  # noqa: E402
    GeminiAssistant,
    ModelTurn,
    ToolCall,
    execute_tool,
)
from payassist.database import setup_database  # noqa: E402


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    conn = setup_database(":memory:")
    yield conn
    conn.close()


def test_execute_tool_ignores_spoofed_account_id(db_conn: sqlite3.Connection) -> None:
    result = execute_tool(
        db_conn,
        account_id=1,
        tool_name="get_recent_transactions",
        args={"account_id": 2, "limit": 2},
    )
    assert result["status"] == "ok"
    assert all(tx["account_id"] == 1 for tx in result["transactions"])


def test_execute_tool_blocks_unconfirmed_ticket_creation(db_conn: sqlite3.Connection) -> None:
    result = execute_tool(
        db_conn,
        account_id=1,
        tool_name="create_support_ticket",
        args={
            "ticket_type": "refund_request",
            "summary": "Refund FreshMart",
            "transaction_id": "txn_1006",
            "confirmed": True, # LLM tries to self-confirm; must be ignored
        },
        allow_write_confirmed=False,
    )
    assert result["status"] == "confirmation_required"
    assert db_conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0] == 0


def test_execute_tool_creates_ticket_when_host_confirms(db_conn: sqlite3.Connection) -> None:
    result = execute_tool(
        db_conn,
        account_id=1,
        tool_name="create_support_ticket",
        args={
            "ticket_type": "refund_request",
            "summary": "Refund FreshMart",
            "transaction_id": "txn_1006",
        },
        allow_write_confirmed=True,
    )
    assert result["status"] == "ok"
    assert result["ticket"]["ticket_id"].startswith("tkt_")


def test_execute_tool_rejects_unknown_tool(db_conn: sqlite3.Connection) -> None:
    result = execute_tool(db_conn, account_id=1, tool_name="drop_all_tables")
    assert result["status"] == "error"
    assert "Unknown tool" in result["error"]


def test_assistant_executes_tool_call_and_returns_grounded_reply(
    db_conn: sqlite3.Connection,
) -> None:
    turns = iter(
        [
            ModelTurn(
                tool_calls=(ToolCall(name="get_monthly_spending", args={"year_month": "2026-12"}),)
            ),
            ModelTurn(text="Your settled spending in 2026-12 is $129.19 USD across 3 transactions."),
        ]
    )

    def fake_generate(
        messages: list[dict[str, Any]],
        tool_declarations: list[dict[str, Any]],
        system_instruction: str,
    ) -> ModelTurn:
        assert "PayAssist" in system_instruction
        assert any(t["name"] == "get_monthly_spending" for t in tool_declarations)
        return next(turns)

    assistant = GeminiAssistant(db_conn, account_id=1, generate_fn=fake_generate)
    reply = assistant.ask("How much did I spend in December 2026?")

    assert "$129.19 USD" in reply.text
    assert len(reply.tool_events) == 1
    assert reply.tool_events[0]["result"]["formatted_total"] == "$129.19 USD"


def test_assistant_stops_after_max_tool_rounds(db_conn: sqlite3.Connection) -> None:
    def looping_generate(
        messages: list[dict[str, Any]],
        tool_declarations: list[dict[str, Any]],
        system_instruction: str,
    ) -> ModelTurn:
        return ModelTurn(tool_calls=(ToolCall(name="get_failed_payments", args={"limit": 1}),))

    assistant = GeminiAssistant(db_conn, account_id=1, generate_fn=looping_generate, max_tool_rounds=2)
    reply = assistant.ask("Loop forever")

    assert "maximum number of tool lookups" in reply.text
    assert len(reply.tool_events) == 2
