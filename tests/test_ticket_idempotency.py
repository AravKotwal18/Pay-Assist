"""Tests for P3-A support-ticket idempotency and unique open-ticket index."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from payassist.database import connect, setup_database
from payassist.tools import create_support_ticket


def test_first_submission_creates_and_duplicate_reuses_open_ticket(tmp_path: Path) -> None:
    conn = setup_database(tmp_path / "tickets.db")
    try:
        first = create_support_ticket(
            conn,
            account_id=1,
            ticket_type="refund_request",
            summary="Requesting refund for settled order",
            transaction_id="txn_1001",
            confirmed=True,
        )
        assert first["created"] is True
        assert first["reused"] is False

        second = create_support_ticket(
            conn,
            account_id=1,
            ticket_type="refund_request",
            summary="Duplicate click for same order",
            transaction_id="txn_1001",
            confirmed=True,
        )
        assert second["created"] is False
        assert second["reused"] is True
        assert second["ticket_id"] == first["ticket_id"]
    finally:
        conn.close()


def test_different_categories_and_transactions_create_separate_tickets(tmp_path: Path) -> None:
    conn = setup_database(tmp_path / "tickets_diff.db")
    try:
        t1 = create_support_ticket(
            conn,
            account_id=1,
            ticket_type="refund_request",
            summary="Refund inquiry",
            transaction_id="txn_1001",
            confirmed=True,
        )
        t2 = create_support_ticket(
            conn,
            account_id=1,
            ticket_type="dispute",
            summary="Dispute inquiry",
            transaction_id="txn_1001",
            confirmed=True,
        )
        t3 = create_support_ticket(
            conn,
            account_id=1,
            ticket_type="refund_request",
            summary="Different transaction",
            transaction_id="txn_1002",
            confirmed=True,
        )
        assert len({t1["ticket_id"], t2["ticket_id"], t3["ticket_id"]}) == 3
    finally:
        conn.close()


def test_different_accounts_remain_isolated(tmp_path: Path) -> None:
    conn = setup_database(tmp_path / "tickets_accounts.db")
    try:
        t_acct1 = create_support_ticket(
            conn,
            account_id=1,
            ticket_type="general",
            summary="Account 1 inquiry",
            transaction_id="txn_1001",
            confirmed=True,
        )
        t_acct2 = create_support_ticket(
            conn,
            account_id=2,
            ticket_type="general",
            summary="Account 2 inquiry",
            transaction_id="txn_2001",
            confirmed=True,
        )
        assert t_acct1["ticket_id"] != t_acct2["ticket_id"]
        assert t_acct1["account_id"] == 1
        assert t_acct2["account_id"] == 2
    finally:
        conn.close()


def test_resolved_ticket_does_not_block_new_ticket(tmp_path: Path) -> None:
    conn = setup_database(tmp_path / "tickets_resolved.db")
    try:
        first = create_support_ticket(
            conn,
            account_id=1,
            ticket_type="refund_request",
            summary="Initial request",
            transaction_id="txn_1001",
            confirmed=True,
        )
        with conn:
            conn.execute(
                "UPDATE support_tickets SET status = 'resolved' WHERE ticket_id = ?",
                (first["ticket_id"],),
            )

        second = create_support_ticket(
            conn,
            account_id=1,
            ticket_type="refund_request",
            summary="Follow-up request after resolution",
            transaction_id="txn_1001",
            confirmed=True,
        )
        assert second["created"] is True
        assert second["reused"] is False
        assert second["ticket_id"] != first["ticket_id"]
    finally:
        conn.close()


def test_concurrent_duplicate_submissions_produce_one_open_ticket(tmp_path: Path) -> None:
    db_file = tmp_path / "tickets_concurrent.db"
    setup_conn = setup_database(db_file)
    setup_conn.close()

    def _submit(_idx: int) -> str:
        c = connect(db_file)
        try:
            res = create_support_ticket(
                c,
                account_id=1,
                ticket_type="refund_request",
                summary="Concurrent duplicate",
                transaction_id="txn_1001",
                confirmed=True,
            )
            return res["ticket_id"]
        finally:
            c.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        ticket_ids = list(pool.map(_submit, range(4)))

    assert len(set(ticket_ids)) == 1
    check_conn = connect(db_file)
    try:
        count = check_conn.execute(
            """
            SELECT COUNT(*) FROM support_tickets
            WHERE account_id = 1 AND transaction_id = 'txn_1001'
              AND ticket_type = 'refund_request' AND status IN ('open', 'in_review')
            """
        ).fetchone()[0]
        assert count == 1
    finally:
        check_conn.close()


def test_legacy_duplicate_open_tickets_migrated_safely_and_idempotently(tmp_path: Path) -> None:
    import sqlite3
    from payassist.database import _migrate_duplicate_open_tickets, init_schema

    db_file = tmp_path / "legacy_dups.db"
    raw = sqlite3.connect(db_file)
    raw.row_factory = sqlite3.Row
    raw.executescript(
        """
        CREATE TABLE accounts (
            account_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        );
        CREATE TABLE transactions (
            transaction_id TEXT PRIMARY KEY,
            account_id INTEGER NOT NULL,
            amount_cents INTEGER NOT NULL,
            currency TEXT NOT NULL DEFAULT 'USD',
            status TEXT NOT NULL,
            merchant TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            failure_reason TEXT
        );
        CREATE TABLE support_tickets (
            ticket_id TEXT PRIMARY KEY,
            account_id INTEGER NOT NULL,
            transaction_id TEXT,
            ticket_type TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        INSERT INTO accounts VALUES (1, 'Alice', 'alice@example.com', '2026-01-01T00:00:00Z');
        INSERT INTO transactions VALUES ('txn_1001', 1, 1000, 'USD', 'settled', 'Store', '2026-12-01T00:00:00Z', NULL);
        INSERT INTO support_tickets VALUES ('tkt_old', 1, 'txn_1001', 'refund_request', 'open', 'Oldest', '2026-12-01T01:00:00Z');
        INSERT INTO support_tickets VALUES ('tkt_new', 1, 'txn_1001', 'refund_request', 'in_review', 'Newer', '2026-12-01T02:00:00Z');
        """
    )
    raw.close()

    # Simulate interrupted migration (run migration helper, then full setup_database)
    c1 = connect(db_file)
    _migrate_duplicate_open_tickets(c1)
    c1.close()

    conn = setup_database(db_file)
    try:
        # Idempotent rerun
        init_schema(conn)
        rows = conn.execute(
            "SELECT ticket_id, status, summary FROM support_tickets ORDER BY created_at ASC"
        ).fetchall()
        assert len(rows) == 2
        assert rows[0]["ticket_id"] == "tkt_old"
        assert rows[0]["status"] == "open"
        assert rows[1]["ticket_id"] == "tkt_new"
        assert rows[1]["status"] == "closed"
        assert rows[1]["summary"].count("[migrated: closed duplicate open ticket]") == 1
    finally:
        conn.close()
