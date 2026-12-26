"""SQLite database foundation for PayAssist.

Provides:
- Connection management with foreign keys enabled and dict-like rows.
- Schema creation for ``accounts`` and ``transactions``.
- Deterministic, idempotent synthetic seed data for local learning.
- Parameterized, read-only query functions scoped to ``account_id``.

All currency amounts are stored and calculated as integer minor units
(cents) to avoid floating-point rounding bugs.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from payassist.logging_config import get_logger

DEFAULT_DB_PATH = Path("data/payassist.db")
MAX_LIMIT = 50
SQLITE_BUSY_TIMEOUT_MS = 5000
_REQUIRED_TABLES = frozenset({"accounts", "transactions", "support_tickets"})
_YEAR_MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_INITIALIZED_DB_PATHS: set[str] = set()
_INIT_LOCK = threading.Lock()
logger = get_logger(__name__)


class DatabaseError(RuntimeError):
    """Safe, user-facing database error that hides internal paths and tracebacks."""


def _safe_sqlite_message(exc: sqlite3.Error) -> str:
    msg = str(exc).lower()
    if "locked" in msg or "busy" in msg:
        return "The payment database is temporarily busy or locked. Please try again."
    if "not a database" in msg or "malformed" in msg or "corrupt" in msg:
        return "The payment database file is corrupted or unreadable."
    if "unable to open" in msg or "readonly" in msg or "permission" in msg:
        return "The payment database could not be accessed."
    return "A database error occurred while accessing payment records."

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    currency TEXT NOT NULL DEFAULT 'USD' CHECK (length(currency) = 3),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'frozen', 'closed')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id TEXT PRIMARY KEY,
    account_id INTEGER NOT NULL,
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    currency TEXT NOT NULL DEFAULT 'USD' CHECK (length(currency) = 3),
    status TEXT NOT NULL CHECK (status IN ('settled', 'pending', 'failed', 'refunded')),
    merchant TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    failure_reason TEXT,
    FOREIGN KEY (account_id) REFERENCES accounts (account_id)
        ON DELETE RESTRICT,
    CHECK (
        (status = 'failed' AND failure_reason IS NOT NULL)
        OR (status != 'failed' AND failure_reason IS NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_transactions_account_timestamp
ON transactions (account_id, timestamp DESC);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id TEXT PRIMARY KEY,
    account_id INTEGER NOT NULL,
    transaction_id TEXT,
    ticket_type TEXT NOT NULL CHECK (ticket_type IN ('refund_request', 'dispute', 'failed_payment', 'general')),
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'in_review', 'resolved', 'closed')),
    summary TEXT NOT NULL CHECK (length(trim(summary)) > 0),
    created_at TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES accounts (account_id)
        ON DELETE RESTRICT,
    FOREIGN KEY (transaction_id) REFERENCES transactions (transaction_id)
        ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_support_tickets_account_created
ON support_tickets (account_id, created_at DESC);

CREATE UNIQUE INDEX IF NOT EXISTS idx_support_tickets_open_unique
ON support_tickets (account_id, transaction_id, ticket_type)
WHERE transaction_id IS NOT NULL AND status IN ('open', 'in_review');
"""

# Completely synthetic accounts for development and testing.
SEED_ACCOUNTS: tuple[tuple[int, str, str, str, str, str], ...] = (
    (1, "Maya Lin", "maya.lin@example.com", "USD", "active", "2026-08-10T09:15:00Z"),
    (2, "David Patel", "david.patel@example.com", "USD", "active", "2026-09-02T14:30:00Z"),
)

# Completely synthetic transactions across multiple months and statuses.
# Columns: (transaction_id, account_id, amount_cents, currency, status, merchant, timestamp, failure_reason)
SEED_TRANSACTIONS: tuple[tuple[str, int, int, str, str, str, str, str | None], ...] = (
    # Account 1 — Maya Lin (November 2026)
    ("txn_1001", 1, 4999, "USD", "settled", "CloudNote Pro", "2026-11-03T10:12:00Z", None),
    ("txn_1002", 1, 1850, "USD", "settled", "Bean & Leaf Coffee", "2026-11-08T08:45:00Z", None),
    ("txn_1003", 1, 12900, "USD", "refunded", "Nordic Home Goods", "2026-11-12T16:20:00Z", None),
    ("txn_1004", 1, 7500, "USD", "failed", "Metro Gym Membership", "2026-11-18T06:00:00Z", "insufficient_funds"),
    # Account 1 — Maya Lin (December 2026)
    ("txn_1005", 1, 4999, "USD", "settled", "CloudNote Pro", "2026-12-03T10:12:00Z", None),
    ("txn_1006", 1, 6425, "USD", "settled", "FreshMart Grocery", "2026-12-07T18:05:00Z", None),
    ("txn_1007", 1, 2199, "USD", "failed", "StreamBox Plus", "2026-12-10T02:15:00Z", "card_expired"),
    ("txn_1008", 1, 3200, "USD", "pending", "CityRide Transit", "2026-12-19T21:40:00Z", None),
    ("txn_1009", 1, 1495, "USD", "settled", "PageTurn Books", "2026-12-21T13:05:00Z", None),
    # Account 2 — David Patel (November & December 2026)
    ("txn_2001", 2, 8999, "USD", "settled", "PeakHosting Cloud", "2026-11-15T11:30:00Z", None),
    ("txn_2002", 2, 4200, "USD", "failed", "AeroTickets", "2026-12-04T09:50:00Z", "suspected_fraud"),
    ("txn_2003", 2, 2750, "USD", "settled", "GreenBowl Kitchen", "2026-12-14T19:22:00Z", None),
)


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and Row factory."""
    if db_path != ":memory:":
        if not str(db_path).strip():
            raise ValueError("db_path must not be empty")
        path = Path(db_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.exception("Failed to create database directory")
            raise DatabaseError("The payment database directory could not be created.") from None
        target = str(path)
    else:
        target = ":memory:"

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(target, timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
        if target != ":memory:":
            current_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            if current_mode != "wal":
                conn.execute("PRAGMA journal_mode = WAL;")
        return conn
    except sqlite3.Error as exc:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        logger.exception("Failed to connect to SQLite database")
        raise DatabaseError(_safe_sqlite_message(exc)) from None


def _migrate_duplicate_open_tickets(conn: sqlite3.Connection) -> None:
    """Close newer duplicate active tickets before creating the unique partial index.

    Preserves all historical records, keeping the oldest active ticket open and
    marking newer duplicates as 'closed' with a migration note.
    """
    table_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'support_tickets'"
    ).fetchone()
    if table_exists is None:
        return

    duplicate_groups = conn.execute(
        """
        SELECT account_id, transaction_id, ticket_type
        FROM support_tickets
        WHERE transaction_id IS NOT NULL
          AND status IN ('open', 'in_review')
        GROUP BY account_id, transaction_id, ticket_type
        HAVING COUNT(*) > 1
        """
    ).fetchall()
    if not duplicate_groups:
        return

    note = " [migrated: closed duplicate open ticket]"
    with conn:
        for group in duplicate_groups:
            rows = conn.execute(
                """
                SELECT rowid, summary
                FROM support_tickets
                WHERE account_id = ?
                  AND transaction_id = ?
                  AND ticket_type = ?
                  AND status IN ('open', 'in_review')
                ORDER BY created_at ASC, rowid ASC
                """,
                (group["account_id"], group["transaction_id"], group["ticket_type"]),
            ).fetchall()
            for dup in rows[1:]:
                summary = str(dup["summary"])
                updated_summary = summary if note in summary else f"{summary}{note}"
                conn.execute(
                    """
                    UPDATE support_tickets
                    SET status = 'closed', summary = ?
                    WHERE rowid = ?
                    """,
                    (updated_summary, dup["rowid"]),
                )


def init_schema(conn: sqlite3.Connection) -> None:
    """Create the database tables and indexes if they do not exist."""
    try:
        _migrate_duplicate_open_tickets(conn)
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    except sqlite3.Error as exc:
        logger.exception("Failed to initialize SQLite schema")
        raise DatabaseError(_safe_sqlite_message(exc)) from None


def seed_database(conn: sqlite3.Connection) -> None:
    """Insert synthetic accounts and transactions idempotently."""
    try:
        with conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO accounts
                    (account_id, full_name, email, currency, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                SEED_ACCOUNTS,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO transactions
                    (transaction_id, account_id, amount_cents, currency, status, merchant, timestamp, failure_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                SEED_TRANSACTIONS,
            )
    except sqlite3.IntegrityError:
        raise
    except sqlite3.Error as exc:
        logger.exception("Failed to seed SQLite database")
        raise DatabaseError(_safe_sqlite_message(exc)) from None


def _is_database_initialized(conn: sqlite3.Connection) -> bool:
    """Return True only when all required tables exist and seed accounts are present."""
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('accounts', 'transactions', 'support_tickets')"
        ).fetchall()
        if {str(r["name"]) for r in rows} != _REQUIRED_TABLES:
            return False
        has_account = conn.execute("SELECT 1 FROM accounts LIMIT 1").fetchone()
        return has_account is not None
    except sqlite3.Error as exc:
        logger.exception("Failed to inspect SQLite initialization state")
        raise DatabaseError(_safe_sqlite_message(exc)) from None


def setup_database(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create tables, seed synthetic data, and return the open connection."""
    if db_path == ":memory:":
        conn = connect(db_path)
        init_schema(conn)
        seed_database(conn)
        return conn

    resolved_key = str(Path(db_path).resolve())
    if resolved_key in _INITIALIZED_DB_PATHS:
        conn = connect(db_path)
        if _is_database_initialized(conn):
            return conn
        conn.close()

    with _INIT_LOCK:
        conn = connect(db_path)
        if not _is_database_initialized(conn):
            init_schema(conn)
            seed_database(conn)
        _INITIALIZED_DB_PATHS.add(resolved_key)
        return conn


def _validate_account_id(account_id: int) -> None:
    if not isinstance(account_id, int) or isinstance(account_id, bool) or account_id < 1:
        raise ValueError("account_id must be a positive integer")


def _validate_positive_limit(limit: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if limit > MAX_LIMIT:
        raise ValueError(f"limit must not exceed {MAX_LIMIT}")


def _validate_year_month(year_month: str) -> None:
    if not _YEAR_MONTH_PATTERN.match(year_month):
        raise ValueError("year_month must be in YYYY-MM format (e.g., '2026-12')")


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def get_recent_transactions(
    conn: sqlite3.Connection,
    account_id: int,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Return the most recent transactions for a single account."""
    _validate_account_id(account_id)
    _validate_positive_limit(limit)
    try:
        cursor = conn.execute(
            """
            SELECT
                transaction_id,
                account_id,
                amount_cents,
                currency,
                status,
                merchant,
                timestamp,
                failure_reason
            FROM transactions
            WHERE account_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (account_id, limit),
        )
        return _rows_to_dicts(cursor.fetchall())
    except sqlite3.Error as exc:
        logger.exception("Failed to query recent transactions for account_id=%s", account_id)
        raise DatabaseError(_safe_sqlite_message(exc)) from None


def get_failed_payments(
    conn: sqlite3.Connection,
    account_id: int,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Return failed payment transactions for a single account."""
    _validate_account_id(account_id)
    _validate_positive_limit(limit)
    try:
        cursor = conn.execute(
            """
            SELECT
                transaction_id,
                account_id,
                amount_cents,
                currency,
                status,
                merchant,
                timestamp,
                failure_reason
            FROM transactions
            WHERE account_id = ?
              AND status = 'failed'
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (account_id, limit),
        )
        return _rows_to_dicts(cursor.fetchall())
    except sqlite3.Error as exc:
        logger.exception("Failed to query failed payments for account_id=%s", account_id)
        raise DatabaseError(_safe_sqlite_message(exc)) from None


def get_monthly_spending(
    conn: sqlite3.Connection,
    account_id: int,
    year_month: str,
) -> dict[str, Any]:
    """Return total settled spending (in cents) and count for an account in YYYY-MM.

    Only ``settled`` transactions are counted; pending, failed, and refunded
    transactions are excluded.
    """
    _validate_account_id(account_id)
    _validate_year_month(year_month)
    try:
        cursor = conn.execute(
            """
            SELECT
                COUNT(*) AS transaction_count,
                COALESCE(SUM(amount_cents), 0) AS total_cents
            FROM transactions
            WHERE account_id = ?
              AND status = 'settled'
              AND strftime('%Y-%m', timestamp) = ?
            """,
            (account_id, year_month),
        )
        row = cursor.fetchone()
    except sqlite3.Error as exc:
        logger.exception("Failed to query monthly spending for account_id=%s", account_id)
        raise DatabaseError(_safe_sqlite_message(exc)) from None
    return {
        "account_id": account_id,
        "year_month": year_month,
        "transaction_count": int(row["transaction_count"]),
        "total_cents": int(row["total_cents"]),
    }


def get_transactions_for_reconciliation(
    conn: sqlite3.Connection,
    account_id: int,
    year_month: str | None = None,
) -> list[dict[str, Any]]:
    """Return all transactions for ``account_id`` without ``MAX_LIMIT`` truncation.

    Optionally filters to a ``YYYY-MM`` month. Used by the deterministic
    reconciliation engine so large accounts are never silently truncated.
    """
    _validate_account_id(account_id)
    if year_month is not None:
        _validate_year_month(year_month)
    try:
        if year_month is not None:
            cursor = conn.execute(
                """
                SELECT
                    transaction_id,
                    account_id,
                    amount_cents,
                    currency,
                    status,
                    merchant,
                    timestamp,
                    failure_reason
                FROM transactions
                WHERE account_id = ?
                  AND strftime('%Y-%m', timestamp) = ?
                ORDER BY timestamp DESC, transaction_id ASC
                """,
                (account_id, year_month),
            )
        else:
            cursor = conn.execute(
                """
                SELECT
                    transaction_id,
                    account_id,
                    amount_cents,
                    currency,
                    status,
                    merchant,
                    timestamp,
                    failure_reason
                FROM transactions
                WHERE account_id = ?
                ORDER BY timestamp DESC, transaction_id ASC
                """,
                (account_id,),
            )
        return _rows_to_dicts(cursor.fetchall())
    except sqlite3.Error as exc:
        logger.exception(
            "Failed to query reconciliation transactions for account_id=%s", account_id
        )
        raise DatabaseError(_safe_sqlite_message(exc)) from None


def get_transaction_by_id(
    conn: sqlite3.Connection,
    account_id: int,
    transaction_id: str,
) -> dict[str, Any] | None:
    """Return a single transaction scoped to ``account_id``, or ``None`` if not found."""
    _validate_account_id(account_id)
    try:
        cursor = conn.execute(
            """
            SELECT
                transaction_id,
                account_id,
                amount_cents,
                currency,
                status,
                merchant,
                timestamp,
                failure_reason
            FROM transactions
            WHERE account_id = ?
              AND transaction_id = ?
            """,
            (account_id, transaction_id),
        )
        row = cursor.fetchone()
    except sqlite3.Error as exc:
        logger.exception("Failed to look up transaction for account_id=%s", account_id)
        raise DatabaseError(_safe_sqlite_message(exc)) from None
    return dict(row) if row is not None else None


def _get_open_support_ticket(
    conn: sqlite3.Connection,
    account_id: int,
    transaction_id: str,
    ticket_type: str,
) -> dict[str, Any] | None:
    """Return an existing open/in_review ticket for (account_id, transaction_id, ticket_type)."""
    cursor = conn.execute(
        """
        SELECT
            ticket_id,
            account_id,
            transaction_id,
            ticket_type,
            status,
            summary,
            created_at
        FROM support_tickets
        WHERE account_id = ?
          AND transaction_id = ?
          AND ticket_type = ?
          AND status IN ('open', 'in_review')
        ORDER BY created_at DESC, rowid DESC
        LIMIT 1
        """,
        (account_id, transaction_id, ticket_type),
    )
    row = cursor.fetchone()
    return dict(row) if row is not None else None


def insert_support_ticket(
    conn: sqlite3.Connection,
    ticket_id: str,
    account_id: int,
    transaction_id: str | None,
    ticket_type: str,
    summary: str,
    created_at: str,
) -> dict[str, Any]:
    """Insert a new support ticket or reuse an existing open/in_review duplicate."""
    try:
        if transaction_id is not None:
            existing = _get_open_support_ticket(conn, account_id, transaction_id, ticket_type)
            if existing is not None:
                existing["created"] = False
                existing["reused"] = True
                return existing

        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO support_tickets
                        (ticket_id, account_id, transaction_id, ticket_type, status, summary, created_at)
                    VALUES (?, ?, ?, ?, 'open', ?, ?)
                    """,
                    (ticket_id, account_id, transaction_id, ticket_type, summary, created_at),
                )
        except sqlite3.IntegrityError:
            if transaction_id is not None:
                existing = _get_open_support_ticket(conn, account_id, transaction_id, ticket_type)
                if existing is not None:
                    existing["created"] = False
                    existing["reused"] = True
                    return existing
            raise

        cursor = conn.execute(
            """
            SELECT
                ticket_id,
                account_id,
                transaction_id,
                ticket_type,
                status,
                summary,
                created_at
            FROM support_tickets
            WHERE ticket_id = ?
              AND account_id = ?
            """,
            (ticket_id, account_id),
        )
        result = dict(cursor.fetchone())
        result["created"] = True
        result["reused"] = False
        return result
    except sqlite3.IntegrityError:
        raise
    except sqlite3.Error as exc:
        logger.exception("Failed to insert support ticket for account_id=%s", account_id)
        raise DatabaseError(_safe_sqlite_message(exc)) from None


def get_support_tickets(
    conn: sqlite3.Connection,
    account_id: int,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Return the most recent support tickets for a single account."""
    _validate_account_id(account_id)
    _validate_positive_limit(limit)
    try:
        cursor = conn.execute(
            """
            SELECT
                ticket_id,
                account_id,
                transaction_id,
                ticket_type,
                status,
                summary,
                created_at
            FROM support_tickets
            WHERE account_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (account_id, limit),
        )
        return _rows_to_dicts(cursor.fetchall())
    except sqlite3.Error as exc:
        logger.exception("Failed to query support tickets for account_id=%s", account_id)
        raise DatabaseError(_safe_sqlite_message(exc)) from None
