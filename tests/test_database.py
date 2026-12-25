"""Unit tests for the PayAssist SQLite database foundation."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

# Allow running tests directly without installing the package yet.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.database import (  # noqa: E402
    get_failed_payments,
    get_monthly_spending,
    get_recent_transactions,
    seed_database,
    setup_database,
)


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    conn = setup_database(":memory:")
    yield conn
    conn.close()


def test_seed_is_idempotent(db_conn: sqlite3.Connection) -> None:
    seed_database(db_conn)
    account_count = db_conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
    tx_count = db_conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    assert account_count == 2
    assert tx_count == 12


def test_recent_transactions_are_scoped_and_ordered(db_conn: sqlite3.Connection) -> None:
    results = get_recent_transactions(db_conn, account_id=1, limit=3)
    assert len(results) == 3
    assert all(tx["account_id"] == 1 for tx in results)
    assert [tx["transaction_id"] for tx in results] == ["txn_1009", "txn_1008", "txn_1007"]


def test_recent_transactions_rejects_invalid_limit(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError):
        get_recent_transactions(db_conn, account_id=1, limit=0)


def test_failed_payments_returns_only_failed_for_account(db_conn: sqlite3.Connection) -> None:
    results = get_failed_payments(db_conn, account_id=1)
    assert [tx["transaction_id"] for tx in results] == ["txn_1007", "txn_1004"]
    assert all(tx["status"] == "failed" for tx in results)
    assert all(tx["failure_reason"] is not None for tx in results)
    assert all(tx["account_id"] == 1 for tx in results)


def test_monthly_spending_counts_only_settled(db_conn: sqlite3.Connection) -> None:
    # Account 1 in 2026-12: settled are 4999 + 6425 + 1495 = 12919 cents
    # (failed 2199 and pending 3200 are excluded)
    dec_spending = get_monthly_spending(db_conn, account_id=1, year_month="2026-12")
    assert dec_spending == {
        "account_id": 1,
        "year_month": "2026-12",
        "transaction_count": 3,
        "total_cents": 12919,
    }


def test_monthly_spending_returns_zero_when_no_settled(db_conn: sqlite3.Connection) -> None:
    result = get_monthly_spending(db_conn, account_id=1, year_month="2025-01")
    assert result["transaction_count"] == 0
    assert result["total_cents"] == 0


def test_monthly_spending_rejects_bad_month_format(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError):
        get_monthly_spending(db_conn, account_id=1, year_month="2026-13")


def test_failed_status_requires_failure_reason(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        db_conn.execute(
            """
            INSERT INTO transactions
                (transaction_id, account_id, amount_cents, currency, status, merchant, timestamp, failure_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("txn_bad_1", 1, 1000, "USD", "failed", "Test Shop", "2026-12-22T10:00:00Z", None),
        )


def test_foreign_key_rejects_unknown_account(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        db_conn.execute(
            """
            INSERT INTO transactions
                (transaction_id, account_id, amount_cents, currency, status, merchant, timestamp, failure_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("txn_bad_2", 999, 1000, "USD", "settled", "Ghost Shop", "2026-12-22T10:00:00Z", None),
        )
