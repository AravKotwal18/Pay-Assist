"""Unit tests for the PayAssist rule-based CLI prototype."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.cli import run_cli  # noqa: E402
from payassist.database import setup_database  # noqa: E402


def _run_with_inputs(conn: sqlite3.Connection, inputs: list[str]) -> list[str]:
    answers = iter(inputs)
    outputs: list[str] = []
    run_cli(conn, input_fn=lambda _prompt: next(answers), output_fn=outputs.append, initial_account_id=1)
    return outputs


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    conn = setup_database(":memory:")
    yield conn
    conn.close()


def test_cli_recent_and_monthly_spending(db_conn: sqlite3.Connection) -> None:
    outputs = _run_with_inputs(
        db_conn,
        [
            "1", "2",       # 2 recent transactions
            "3", "2026-12", # monthly spending for December 2026
            "0",            # exit
        ],
    )
    joined = "\n".join(outputs)
    assert "txn_1009" in joined
    assert "txn_1008" in joined
    assert "$129.19 USD" in joined
    assert "across 3 transaction(s)." in joined
    assert "Goodbye!" in joined


def test_cli_ticket_requires_yes_confirmation(db_conn: sqlite3.Connection) -> None:
    outputs = _run_with_inputs(
        db_conn,
        [
            "5", "refund_request", "txn_1006", "Please refund", "no",
            "6",
            "0",
        ],
    )
    joined = "\n".join(outputs)
    assert "requires explicit confirmation" in joined
    assert "No support tickets found." in joined


def test_cli_ticket_created_when_confirmed_and_account_switch(db_conn: sqlite3.Connection) -> None:
    outputs = _run_with_inputs(
        db_conn,
        [
            "5", "refund_request", "txn_1006", "Please refund", "yes",
            "6",
            "7", "2",
            "2", # failed payments for account 2
            "0",
        ],
    )
    joined = "\n".join(outputs)
    assert "Created ticket tkt_" in joined
    assert "Please refund" in joined
    assert "Switched to account 2 (David Patel)." in joined
    assert "txn_2002" in joined
    assert "suspected_fraud" in joined


def test_cli_handles_invalid_menu_and_bad_month(db_conn: sqlite3.Connection) -> None:
    outputs = _run_with_inputs(
        db_conn,
        [
            "99",
            "3", "2026-99",
            "0",
        ],
    )
    joined = "\n".join(outputs)
    assert "Invalid option." in joined
    assert "Error: year_month must be in YYYY-MM format" in joined
