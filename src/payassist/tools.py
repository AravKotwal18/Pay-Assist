"""Deterministic support tools and business rules for PayAssist.

This module sits between the future interface/assistant layers and
``payassist.database``. All rules (refund eligibility, money formatting,
confirmation checks, and ticket creation) are enforced here in plain Python
so an LLM never guesses or bypasses policy.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from payassist.database import (
    get_failed_payments,
    get_monthly_spending,
    get_recent_transactions,
    get_support_tickets,
    get_transaction_by_id,
    insert_support_ticket,
)
from payassist.guardrails import redact_card_numbers

REFUND_WINDOW_DAYS = 30
MAX_SUMMARY_LENGTH = 500
VALID_TICKET_TYPES = frozenset({"refund_request", "dispute", "failed_payment", "general"})


class ConfirmationRequiredError(Exception):
    """Raised when a state-changing action is attempted without confirmation."""


@dataclass(frozen=True)
class RefundEligibility:
    """Structured result of a deterministic refund eligibility check."""

    transaction_id: str
    eligible: bool
    reason_code: str
    explanation: str
    refund_amount_cents: int
    currency: str


def format_amount(amount_cents: int, currency: str = "USD") -> str:
    """Format integer minor units as a display string without using floats."""
    if not isinstance(amount_cents, int) or isinstance(amount_cents, bool):
        raise ValueError("amount_cents must be an integer")
    sign = "-" if amount_cents < 0 else ""
    major, minor = divmod(abs(amount_cents), 100)
    prefix = "$" if currency == "USD" else ""
    return f"{sign}{prefix}{major}.{minor:02d} {currency}"


def _parse_utc_timestamp(raw_timestamp: str) -> datetime:
    """Parse an ISO 8601 UTC timestamp string (with trailing 'Z' or offset)."""
    normalized = raw_timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_timestamp(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_refund_eligibility(
    conn: sqlite3.Connection,
    account_id: int,
    transaction_id: str,
    as_of: datetime | None = None,
) -> RefundEligibility:
    """Determine whether a transaction is eligible for a standard refund.

    Rules:
    1. Transaction must exist and belong to ``account_id``.
    2. Status must be ``settled`` (not pending, failed, or already refunded).
    3. Transaction must be within ``REFUND_WINDOW_DAYS`` (30 days) of ``as_of``.
    """
    tx = get_transaction_by_id(conn, account_id, transaction_id)
    if tx is None:
        return RefundEligibility(
            transaction_id=transaction_id,
            eligible=False,
            reason_code="transaction_not_found",
            explanation="No matching transaction was found for this account.",
            refund_amount_cents=0,
            currency="USD",
        )

    status = tx["status"]
    currency = tx["currency"]
    amount_cents = int(tx["amount_cents"])

    if status != "settled":
        explanations = {
            "pending": "Pending authorizations have not settled yet and cannot be refunded.",
            "failed": "Failed payments were not charged, so no refund is needed.",
            "refunded": "This transaction has already been refunded.",
        }
        return RefundEligibility(
            transaction_id=transaction_id,
            eligible=False,
            reason_code=f"status_{status}",
            explanation=explanations.get(status, f"Transactions with status '{status}' cannot be refunded."),
            refund_amount_cents=0,
            currency=currency,
        )

    reference_time = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
    tx_time = _parse_utc_timestamp(tx["timestamp"])
    days_elapsed = (reference_time - tx_time).days

    if days_elapsed > REFUND_WINDOW_DAYS:
        return RefundEligibility(
            transaction_id=transaction_id,
            eligible=False,
            reason_code="window_expired",
            explanation=(
                f"This transaction is {days_elapsed} days old, which exceeds the "
                f"{REFUND_WINDOW_DAYS}-day standard refund window."
            ),
            refund_amount_cents=0,
            currency=currency,
        )

    return RefundEligibility(
        transaction_id=transaction_id,
        eligible=True,
        reason_code="eligible",
        explanation=(
            f"Eligible for a full refund of {format_amount(amount_cents, currency)} "
            f"({days_elapsed} days since settlement, within {REFUND_WINDOW_DAYS}-day window)."
        ),
        refund_amount_cents=amount_cents,
        currency=currency,
    )


def create_support_ticket(
    conn: sqlite3.Connection,
    account_id: int,
    ticket_type: str,
    summary: str,
    transaction_id: str | None = None,
    confirmed: bool = False,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """Create a support ticket for an account after explicit confirmation.

    Raises:
        ValueError: If ``ticket_type`` is invalid or ``summary`` is blank.
        LookupError: If ``transaction_id`` does not exist for ``account_id``.
        ConfirmationRequiredError: If ``confirmed`` is not ``True``.
    """
    if ticket_type not in VALID_TICKET_TYPES:
        allowed = ", ".join(sorted(VALID_TICKET_TYPES))
        raise ValueError(f"ticket_type must be one of: {allowed}")

    cleaned_summary = redact_card_numbers(summary.strip())
    if not cleaned_summary:
        raise ValueError("summary must not be empty")
    if len(cleaned_summary) > MAX_SUMMARY_LENGTH:
        raise ValueError(f"summary must not exceed {MAX_SUMMARY_LENGTH} characters")

    if transaction_id is not None:
        tx = get_transaction_by_id(conn, account_id, transaction_id)
        if tx is None:
            raise LookupError(f"Transaction '{transaction_id}' not found for account {account_id}")

    if confirmed is not True:
        raise ConfirmationRequiredError(
            "Creating a support ticket changes account records and requires explicit confirmation "
            "(pass confirmed=True)."
        )

    ticket_id = f"tkt_{uuid4().hex[:8]}"
    timestamp = _format_utc_timestamp(created_at or datetime.now(timezone.utc))
    return insert_support_ticket(
        conn=conn,
        ticket_id=ticket_id,
        account_id=account_id,
        transaction_id=transaction_id,
        ticket_type=ticket_type,
        summary=cleaned_summary,
        created_at=timestamp,
    )


def get_account_summary(
    conn: sqlite3.Connection,
    account_id: int,
    year_month: str,
    recent_limit: int = 5,
) -> dict[str, Any]:
    """Return a read-only snapshot of an account's transactions, spending, and tickets."""
    return {
        "account_id": account_id,
        "monthly_spending": get_monthly_spending(conn, account_id, year_month),
        "recent_transactions": get_recent_transactions(conn, account_id, limit=recent_limit),
        "failed_payments": get_failed_payments(conn, account_id),
        "support_tickets": get_support_tickets(conn, account_id),
    }
