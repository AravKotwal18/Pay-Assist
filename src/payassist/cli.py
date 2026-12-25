"""Rule-based command-line interface (CLI) prototype for PayAssist.

Uses only the deterministic database and support tool layers — no AI/LLM yet.
Accepting injectable ``input_fn`` and ``output_fn`` makes the menu loop easy
to understand and unit-test without fragile terminal mocking.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Callable

from dotenv import find_dotenv, load_dotenv

from payassist.database import (
    DEFAULT_DB_PATH,
    DatabaseError,
    get_failed_payments,
    get_monthly_spending,
    get_recent_transactions,
    get_support_tickets,
    setup_database,
)
from payassist.tools import (
    VALID_TICKET_TYPES,
    ConfirmationRequiredError,
    check_refund_eligibility,
    create_support_ticket,
    format_amount,
)

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]

MENU_TEXT = """
--- PayAssist (Account {account_id}: {account_name}) ---
1. View recent transactions
2. View failed payments
3. View monthly spending (YYYY-MM)
4. Check refund eligibility
5. Create a support ticket
6. View support tickets
7. Switch account
0. Exit
"""


def _get_accounts(conn: sqlite3.Connection) -> dict[int, str]:
    rows = conn.execute("SELECT account_id, full_name FROM accounts ORDER BY account_id").fetchall()
    return {int(row["account_id"]): str(row["full_name"]) for row in rows}


def _format_transaction(tx: dict[str, object]) -> str:
    amount = format_amount(int(tx["amount_cents"]), str(tx["currency"]))
    base = (
        f"- {tx['transaction_id']} | {tx['timestamp'][:10]} | "
        f"{tx['merchant']} | {amount} | {tx['status']}"
    )
    if tx.get("failure_reason"):
        return f"{base} (reason: {tx['failure_reason']})"
    return base


def _handle_recent_transactions(
    conn: sqlite3.Connection,
    account_id: int,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> None:
    raw_limit = input_fn("How many recent transactions? [5]: ").strip()
    limit = int(raw_limit) if raw_limit else 5
    txs = get_recent_transactions(conn, account_id, limit=limit)
    if not txs:
        output_fn("No transactions found.")
        return
    for tx in txs:
        output_fn(_format_transaction(tx))


def _handle_failed_payments(
    conn: sqlite3.Connection,
    account_id: int,
    output_fn: OutputFn,
) -> None:
    failed = get_failed_payments(conn, account_id)
    if not failed:
        output_fn("No failed payments found.")
        return
    for tx in failed:
        output_fn(_format_transaction(tx))


def _handle_monthly_spending(
    conn: sqlite3.Connection,
    account_id: int,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> None:
    year_month = input_fn("Enter month (YYYY-MM, e.g. 2026-12): ").strip()
    result = get_monthly_spending(conn, account_id, year_month)
    total = format_amount(int(result["total_cents"]))
    output_fn(
        f"Settled spending for {year_month}: {total} "
        f"across {result['transaction_count']} transaction(s)."
    )


def _handle_refund_check(
    conn: sqlite3.Connection,
    account_id: int,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> None:
    tx_id = input_fn("Enter transaction ID (e.g. txn_1006): ").strip()
    eligibility = check_refund_eligibility(conn, account_id, tx_id)
    status_label = "ELIGIBLE" if eligibility.eligible else "NOT ELIGIBLE"
    output_fn(f"{status_label} ({eligibility.reason_code}): {eligibility.explanation}")


def _handle_create_ticket(
    conn: sqlite3.Connection,
    account_id: int,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> None:
    allowed = ", ".join(sorted(VALID_TICKET_TYPES))
    ticket_type = input_fn(f"Ticket type ({allowed}): ").strip()
    tx_id_raw = input_fn("Transaction ID (optional, press Enter to skip): ").strip()
    tx_id = tx_id_raw or None
    summary = input_fn("Short summary: ").strip()

    confirmation = input_fn(
        f"Confirm creating a '{ticket_type}' ticket for account {account_id}? (yes/no): "
    ).strip().lower()
    confirmed = confirmation in {"y", "yes"}

    ticket = create_support_ticket(
        conn=conn,
        account_id=account_id,
        ticket_type=ticket_type,
        summary=summary,
        transaction_id=tx_id,
        confirmed=confirmed,
    )
    output_fn(f"Created ticket {ticket['ticket_id']} (status: {ticket['status']}).")


def _handle_view_tickets(
    conn: sqlite3.Connection,
    account_id: int,
    output_fn: OutputFn,
) -> None:
    tickets = get_support_tickets(conn, account_id)
    if not tickets:
        output_fn("No support tickets found.")
        return
    for t in tickets:
        tx_part = f" | tx: {t['transaction_id']}" if t["transaction_id"] else ""
        output_fn(
            f"- {t['ticket_id']} | {t['ticket_type']} | {t['status']}{tx_part} | {t['summary']}"
        )


def _handle_switch_account(
    accounts: dict[int, str],
    current_account_id: int,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> int:
    output_fn("Available accounts:")
    for acc_id, name in accounts.items():
        output_fn(f"  {acc_id}: {name}")
    raw = input_fn("Enter account ID: ").strip()
    selected = int(raw)
    if selected not in accounts:
        output_fn(f"Unknown account ID: {selected}")
        return current_account_id
    output_fn(f"Switched to account {selected} ({accounts[selected]}).")
    return selected


def run_cli(
    conn: sqlite3.Connection,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    initial_account_id: int | None = None,
) -> None:
    """Run the interactive PayAssist CLI loop until the user exits."""
    accounts = _get_accounts(conn)
    if not accounts:
        raise RuntimeError("No accounts found in the database. Seed the database first.")

    account_id = initial_account_id if initial_account_id in accounts else next(iter(accounts))
    output_fn("Welcome to PayAssist (rule-based CLI prototype).")

    while True:
        output_fn(MENU_TEXT.format(account_id=account_id, account_name=accounts[account_id]))
        choice = input_fn("Choose an option: ").strip()

        if choice == "0":
            output_fn("Goodbye!")
            return

        try:
            if choice == "1":
                _handle_recent_transactions(conn, account_id, input_fn, output_fn)
            elif choice == "2":
                _handle_failed_payments(conn, account_id, output_fn)
            elif choice == "3":
                _handle_monthly_spending(conn, account_id, input_fn, output_fn)
            elif choice == "4":
                _handle_refund_check(conn, account_id, input_fn, output_fn)
            elif choice == "5":
                _handle_create_ticket(conn, account_id, input_fn, output_fn)
            elif choice == "6":
                _handle_view_tickets(conn, account_id, output_fn)
            elif choice == "7":
                account_id = _handle_switch_account(accounts, account_id, input_fn, output_fn)
            else:
                output_fn("Invalid option. Please choose 0 through 7.")
        except (ValueError, LookupError, ConfirmationRequiredError) as exc:
            output_fn(f"Error: {exc}")


def main(output_fn: OutputFn = print) -> None:
    """CLI entry point loading ``.env`` and using ``PAYASSIST_DB_PATH``."""
    load_dotenv(find_dotenv(usecwd=True))
    db_path = os.getenv("PAYASSIST_DB_PATH", str(DEFAULT_DB_PATH))
    try:
        conn = setup_database(db_path)
    except DatabaseError as exc:
        output_fn(f"Database error: {exc}")
        return
    try:
        run_cli(conn, output_fn=output_fn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
