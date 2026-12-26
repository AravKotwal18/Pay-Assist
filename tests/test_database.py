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
    insert_support_ticket,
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


def test_file_backed_connection_enables_wal_busy_timeout_and_foreign_keys(tmp_path: Path) -> None:
    db_file = tmp_path / "wal_check.db"
    conn = setup_database(db_file)
    try:
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(journal).lower() == "wal"
        assert int(busy) == 5000
        assert int(fk) == 1
    finally:
        conn.close()


def test_in_memory_connection_remains_compatible() -> None:
    conn = setup_database(":memory:")
    try:
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(journal).lower() == "memory"
        assert int(busy) == 5000
        assert int(fk) == 1
    finally:
        conn.close()


def test_repeated_setup_preserves_existing_records(tmp_path: Path) -> None:
    db_file = tmp_path / "repeat_init.db"
    conn1 = setup_database(db_file)
    try:
        insert_support_ticket(
            conn1,
            ticket_id="tkt_persist_1",
            account_id=1,
            transaction_id="txn_1006",
            ticket_type="refund_request",
            summary="Existing ticket",
            created_at="2026-12-22T10:00:00Z",
        )
    finally:
        conn1.close()

    conn2 = setup_database(db_file)
    try:
        row = conn2.execute(
            "SELECT ticket_id FROM support_tickets WHERE ticket_id = ?",
            ("tkt_persist_1",),
        ).fetchone()
        assert row is not None
        assert row["ticket_id"] == "tkt_persist_1"
    finally:
        conn2.close()


def test_concurrent_setup_database_initializes_safely(tmp_path: Path) -> None:
    import threading

    db_file = tmp_path / "concurrent_init.db"
    barrier = threading.Barrier(4)
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            barrier.wait(timeout=5)
            c = setup_database(db_file)
            try:
                rows = get_recent_transactions(c, account_id=1, limit=5)
                assert len(rows) == 5
            finally:
                c.close()
        except Exception as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert errors == []


def test_lock_contention_exceeding_busy_timeout_raises_database_error(tmp_path: Path) -> None:
    from payassist.database import DatabaseError, connect

    db_file = tmp_path / "lock_timeout.db"
    setup_database(db_file).close()

    holder = connect(db_file)
    contender = connect(db_file)
    try:
        contender.execute("PRAGMA busy_timeout = 50;")
        holder.execute("BEGIN EXCLUSIVE;")
        with pytest.raises(DatabaseError, match="busy or locked"):
            insert_support_ticket(
                contender,
                ticket_id="tkt_locked_1",
                account_id=1,
                transaction_id="txn_1006",
                ticket_type="general",
                summary="Should fail on lock",
                created_at="2026-12-22T10:00:00Z",
            )
    finally:
        holder.rollback()
        holder.close()
        contender.close()



def test_connect_closes_connection_when_pragma_fails(monkeypatch) -> None:
    import sqlite3
    from payassist.database import DatabaseError, connect

    closed = False

    class _FailingConn:
        row_factory = None

        def execute(self, sql: str):
            if "busy_timeout" in sql:
                raise sqlite3.OperationalError("simulated pragma failure")
            return self

        def fetchone(self):
            return ("delete",)

        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(sqlite3, "connect", lambda *_args, **_kwargs: _FailingConn())
    with pytest.raises(DatabaseError):
        connect(":memory:")
    assert closed is True
