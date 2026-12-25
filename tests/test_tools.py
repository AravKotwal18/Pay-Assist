"""Unit tests for PayAssist deterministic support tools."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.database import setup_database  # noqa: E402
from payassist.tools import (  # noqa: E402
    ConfirmationRequiredError,
    check_refund_eligibility,
    create_support_ticket,
    format_amount,
    get_account_summary,
)

FIXED_NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    conn = setup_database(":memory:")
    yield conn
    conn.close()


def test_format_amount_uses_integer_math() -> None:
    assert format_amount(4999) == "$49.99 USD"
    assert format_amount(5) == "$0.05 USD"
    assert format_amount(0) == "$0.00 USD"
    assert format_amount(-1250, "EUR") == "-12.50 EUR"


def test_refund_eligible_for_recent_settled_transaction(db_conn: sqlite3.Connection) -> None:
    # txn_1006 settled on 2026-12-07 (16 days before FIXED_NOW) for 6425 cents
    result = check_refund_eligibility(db_conn, account_id=1, transaction_id="txn_1006", as_of=FIXED_NOW)
    assert result.eligible is True
    assert result.reason_code == "eligible"
    assert result.refund_amount_cents == 6425
    assert result.currency == "USD"


def test_refund_denied_for_expired_window(db_conn: sqlite3.Connection) -> None:
    # txn_1001 settled on 2026-11-03 (50 days before FIXED_NOW)
    result = check_refund_eligibility(db_conn, account_id=1, transaction_id="txn_1001", as_of=FIXED_NOW)
    assert result.eligible is False
    assert result.reason_code == "window_expired"
    assert result.refund_amount_cents == 0


@pytest.mark.parametrize(
    ("tx_id", "expected_reason"),
    [
        ("txn_1008", "status_pending"),
        ("txn_1007", "status_failed"),
        ("txn_1003", "status_refunded"),
    ],
)
def test_refund_denied_for_non_settled_statuses(
    db_conn: sqlite3.Connection,
    tx_id: str,
    expected_reason: str,
) -> None:
    result = check_refund_eligibility(db_conn, account_id=1, transaction_id=tx_id, as_of=FIXED_NOW)
    assert result.eligible is False
    assert result.reason_code == expected_reason
    assert result.refund_amount_cents == 0


def test_refund_check_is_scoped_to_account(db_conn: sqlite3.Connection) -> None:
    # txn_2003 belongs to account 2, not account 1
    result = check_refund_eligibility(db_conn, account_id=1, transaction_id="txn_2003", as_of=FIXED_NOW)
    assert result.eligible is False
    assert result.reason_code == "transaction_not_found"


def test_create_ticket_requires_explicit_confirmation(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(ConfirmationRequiredError):
        create_support_ticket(
            db_conn,
            account_id=1,
            ticket_type="refund_request",
            summary="Request refund for FreshMart Grocery",
            transaction_id="txn_1006",
            confirmed=False,
        )
    count = db_conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
    assert count == 0


def test_create_ticket_rejects_other_accounts_transaction(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(LookupError):
        create_support_ticket(
            db_conn,
            account_id=1,
            ticket_type="dispute",
            summary="Unrecognized charge",
            transaction_id="txn_2003",
            confirmed=True,
        )


def test_create_ticket_persists_when_confirmed(db_conn: sqlite3.Connection) -> None:
    ticket = create_support_ticket(
        db_conn,
        account_id=1,
        ticket_type="refund_request",
        summary="  Request refund for FreshMart Grocery  ",
        transaction_id="txn_1006",
        confirmed=True,
        created_at=FIXED_NOW,
    )
    assert ticket["ticket_id"].startswith("tkt_")
    assert ticket["account_id"] == 1
    assert ticket["transaction_id"] == "txn_1006"
    assert ticket["status"] == "open"
    assert ticket["summary"] == "Request refund for FreshMart Grocery"
    assert ticket["created_at"] == "2026-12-23T12:00:00Z"


def test_create_ticket_rejects_invalid_type_or_blank_summary(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError):
        create_support_ticket(db_conn, 1, "unknown", "Help", confirmed=True)
    with pytest.raises(ValueError):
        create_support_ticket(db_conn, 1, "general", "   ", confirmed=True)


def test_get_account_summary_combines_read_only_views(db_conn: sqlite3.Connection) -> None:
    create_support_ticket(
        db_conn,
        account_id=1,
        ticket_type="failed_payment",
        summary="Why did StreamBox Plus fail?",
        transaction_id="txn_1007",
        confirmed=True,
        created_at=FIXED_NOW,
    )
    summary = get_account_summary(db_conn, account_id=1, year_month="2026-12", recent_limit=2)
    assert summary["monthly_spending"]["total_cents"] == 12919
    assert len(summary["recent_transactions"]) == 2
    assert len(summary["failed_payments"]) == 2
    assert len(summary["support_tickets"]) == 1
