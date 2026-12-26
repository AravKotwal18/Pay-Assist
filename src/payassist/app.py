"""Streamlit web interface for PayAssist.

This module is strictly a presentation layer: all data access, business rules,
policy retrieval, guardrails, and Gemini tool calling live in their own modules.

Run locally with:
    streamlit run src/payassist/app.py
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

# Ensure ``src`` is importable when launched via ``streamlit run src/payassist/app.py``.
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.assistant import (  # noqa: E402
    MAX_HISTORY_MESSAGES,
    GeminiAssistant,
    ProviderError,
    build_gemini_generate_fn,
    execute_tool,
    extract_pending_ticket,
    trim_chat_history,
)
from payassist.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    DatabaseError,
    connect,
    get_failed_payments,
    get_monthly_spending,
    get_recent_transactions,
    get_support_tickets,
    setup_database,
)
from payassist.guardrails import detect_suspicious_prompt, validate_user_message  # noqa: E402
from payassist.health import check_system_health
from payassist.logging_config import configure_logging, get_logger  # noqa: E402
from payassist.policies import search_policies  # noqa: E402
from payassist.reconciliation import (  # noqa: E402
    MAX_REPORT_BYTES,
    RECONCILIATION_CATEGORIES,
    ReconciliationInputError,
    ReconciliationReport,
    SettlementRecord,
    parse_settlement_csv,
    parse_settlement_json,
    reconcile_transactions,
)
from payassist.tools import (  # noqa: E402
    VALID_TICKET_TYPES,
    ConfirmationRequiredError,
    check_refund_eligibility,
    create_support_ticket,
    format_amount,
)

load_dotenv()
logger = get_logger(__name__)


@st.cache_data(ttl=30, show_spinner=False)
def _cached_dashboard_data(
    db_path: str,
    account_id: int,
    year_month: str,
) -> dict[str, Any]:
    """Cache read-only account-scoped dashboard aggregates for 30 seconds."""
    conn = connect(db_path)
    try:
        recent = get_recent_transactions(conn, account_id, limit=50)
        failed = get_failed_payments(conn, account_id, limit=10)
        spending = get_monthly_spending(conn, account_id, year_month)
        return {
            "recent": recent,
            "failed": failed,
            "spending": spending,
        }
    finally:
        conn.close()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_system_health(db_path: str, gemini_ready: bool) -> dict[str, Any]:
    """Cache read-only startup health diagnostics for 60 seconds."""
    report = check_system_health(db_path=db_path, gemini_key_configured=gemini_ready)
    return {
        "overall_status": report.overall_status,
        "components": [
            {"name": c.name, "status": c.status, "message": c.message}
            for c in report.components
        ],
    }


def _resolve_gemini_api_key() -> str | None:
    """Return configured Gemini API key in priority order, or None if unavailable.

    Priority:
    1. ``st.secrets["LLM_API_KEY"]`` (Streamlit Cloud Secrets)
    2. ``os.getenv("LLM_API_KEY")`` (local ``.env`` / environment)
    3. ``os.getenv("GEMINI_API_KEY")`` (fallback environment variable)
    """
    try:
        secret_val = st.secrets["LLM_API_KEY"]
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        # Local runs without .streamlit/secrets.toml or missing key raise an error.
        pass

    for env_name in ("LLM_API_KEY", "GEMINI_API_KEY"):
        env_val = os.getenv(env_name)
        if isinstance(env_val, str) and env_val.strip():
            return env_val.strip()

    return None


def _format_tx_rows(transactions: list[dict[str, object]]) -> list[dict[str, str]]:
    return [
        {
            "ID": str(tx["transaction_id"]),
            "Date": str(tx["timestamp"])[:10],
            "Merchant": str(tx["merchant"]),
            "Amount": format_amount(int(tx["amount_cents"]), str(tx["currency"])),
            "Status": str(tx["status"]),
            "Failure Reason": str(tx["failure_reason"] or "—"),
        }
        for tx in transactions
    ]


def _filter_transactions_by_month(
    transactions: list[dict[str, object]],
    year_month: str,
) -> list[dict[str, object]]:
    """Return transactions whose ISO timestamp falls within ``YYYY-MM``."""
    month = year_month.strip()
    if not month:
        return list(transactions)
    return [tx for tx in transactions if str(tx.get("timestamp", "")).startswith(month)]


def _build_spending_trend_rows(
    transactions: list[dict[str, object]],
    year_month: str | None = None,
) -> list[dict[str, object]]:
    """Aggregate settled transaction amounts by date (ascending) without inventing data."""
    source = (
        _filter_transactions_by_month(transactions, year_month)
        if year_month is not None
        else transactions
    )
    totals_by_date: dict[str, int] = {}
    for tx in source:
        if str(tx.get("status", "")) != "settled":
            continue
        date_key = str(tx.get("timestamp", ""))[:10]
        if not date_key:
            continue
        totals_by_date[date_key] = totals_by_date.get(date_key, 0) + int(tx["amount_cents"])

    use_short_label = year_month is not None and len(year_month.strip()) == 7
    return [
        {
            "Date": date_key[5:] if use_short_label else date_key,
            "Settled Spending ($)": round(totals_by_date[date_key] / 100.0, 2),
        }
        for date_key in sorted(totals_by_date)
    ]


def _build_status_distribution_rows(transactions: list[dict[str, object]]) -> list[dict[str, object]]:
    """Count transactions per status in a deterministic display order."""
    counts: dict[str, int] = {}
    for tx in transactions:
        status = str(tx.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1

    ordered = ["settled", "failed", "pending", "refunded"]
    extras = [s for s in sorted(counts) if s not in ordered]
    return [{"Status": s, "Count": counts[s]} for s in (*ordered, *extras) if s in counts]


def _tx_column_config() -> dict[str, object]:
    return {
        "ID": st.column_config.TextColumn("ID", width="small"),
        "Date": st.column_config.TextColumn("Date", width="small"),
        "Merchant": st.column_config.TextColumn("Merchant", width="medium"),
        "Amount": st.column_config.TextColumn("Amount", width="small"),
        "Status": st.column_config.TextColumn("Status", width="small"),
        "Failure Reason": st.column_config.TextColumn("Failure Reason", width="medium"),
    }


_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_csv_cell(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    if text and text[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


def _parse_uploaded_settlement_bytes(filename: str, raw_bytes: bytes) -> list[SettlementRecord]:
    """Validate uploaded bytes and parse CSV or JSON settlement records."""
    if len(raw_bytes) > MAX_REPORT_BYTES:
        raise ReconciliationInputError(
            f"Uploaded file exceeds maximum allowed size of {MAX_REPORT_BYTES} bytes."
        )
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise ReconciliationInputError("Uploaded settlement file must be valid UTF-8 text.") from None

    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        return parse_settlement_csv(raw_text)
    if ext == ".json":
        return parse_settlement_json(raw_text)
    raise ReconciliationInputError("Only .csv and .json files are supported.")


def _build_synthetic_settlement_csv(account_id: int) -> str:
    """Return a deterministic synthetic settlement CSV for demo/testing."""
    if account_id == 1:
        return (
            "transaction_id,amount,currency,status,settled_at,merchant\n"
            "txn_1005,49.99,USD,settled,2026-12-03T10:15:00Z,CloudNote Pro\n"
            "txn_1005,49.99,USD,settled,2026-12-03T10:16:00Z,CloudNote Pro\n"
            "txn_1006,64.00,USD,settled,2026-12-07T18:10:00Z,FreshMart Grocery\n"
            "txn_1007,21.99,USD,settled,2026-12-10T02:20:00Z,StreamBox Plus\n"
            "txn_9999,18.50,USD,settled,2026-12-22T09:00:00Z,Unknown External Merchant\n"
        )
    return (
        "transaction_id,amount,currency,status,settled_at,merchant\n"
        "txn_2003,27.50,USD,settled,2026-12-14T19:25:00Z,GreenBowl Kitchen\n"
        "txn_2002,42.00,USD,settled,2026-12-04T09:55:00Z,AeroTickets\n"
        "txn_9998,15.00,USD,settled,2026-12-22T09:00:00Z,Unknown External Merchant\n"
    )


def _format_reconciliation_rows(
    report: ReconciliationReport,
    category_filter: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item in report.items:
        if category_filter == "discrepancies_only" and item.category == "matched":
            continue
        if category_filter not in ("all", "discrepancies_only") and item.category != category_filter:
            continue
        int_amt = (
            format_amount(item.internal_amount_cents, item.internal_currency or "USD")
            if item.internal_amount_cents is not None
            else "—"
        )
        ext_amt = (
            format_amount(item.external_amount_cents, item.external_currency or "USD")
            if item.external_amount_cents is not None
            else "—"
        )
        rows.append(
            {
                "Transaction ID": item.transaction_id,
                "Category": item.category,
                "Internal Amount": int_amt,
                "Internal Currency": item.internal_currency or "—",
                "External Amount": ext_amt,
                "External Currency": item.external_currency or "—",
                "Internal Status": item.internal_status or "—",
                "External Status": item.external_status or "—",
                "Detail": item.detail,
            }
        )
    return rows


def _export_reconciliation_csv(report: ReconciliationReport) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "transaction_id",
            "category",
            "internal_amount_cents",
            "internal_currency",
            "external_amount_cents",
            "external_currency",
            "internal_status",
            "external_status",
            "detail",
        ]
    )
    for item in report.items:
        writer.writerow(
            [
                _safe_csv_cell(item.transaction_id),
                _safe_csv_cell(item.category),
                _safe_csv_cell(item.internal_amount_cents),
                _safe_csv_cell(item.internal_currency),
                _safe_csv_cell(item.external_amount_cents),
                _safe_csv_cell(item.external_currency),
                _safe_csv_cell(item.internal_status),
                _safe_csv_cell(item.external_status),
                _safe_csv_cell(item.detail),
            ]
        )
    return buf.getvalue()


def _export_reconciliation_json(report: ReconciliationReport) -> str:
    payload = {
        "summary": asdict(report.summary),
        "items": [asdict(item) for item in report.items],
    }
    return json.dumps(payload, indent=2)


def main() -> None:
    configure_logging()
    st.set_page_config(
        page_title="PayAssist — Payment Support Assistant",
        page_icon=":material/account_balance_wallet:",
        layout="wide",
    )
    st.html(
        """
        <style>
        @media (max-width: 768px) {
            [role="tablist"] {
                overflow-x: auto !important;
                flex-wrap: nowrap !important;
                scrollbar-width: thin;
                -webkit-overflow-scrolling: touch;
                padding-bottom: 4px;
            }
            [role="tab"] {
                flex: 0 0 auto !important;
                white-space: nowrap !important;
            }
        }
        </style>
        """
    )
    st.title("PayAssist", anchor=False)
    st.caption(
        "Payment Support Assistant · Deterministic SQLite & business rules · Local policy RAG · Gemini AI"
    )
    configured_key = _resolve_gemini_api_key()
    with st.container(horizontal=True):
        st.badge("Sandbox Mode", icon=":material/shield:", color="green")
        if configured_key or st.session_state.get("byok_gemini_api_key", "").strip():
            st.badge("AI Chat Ready", icon=":material/smart_toy:", color="green")
        else:
            st.badge("AI Chat: BYOK Required", icon=":material/key:", color="orange")

    db_path = os.getenv("PAYASSIST_DB_PATH", str(DEFAULT_DB_PATH))
    try:
        conn = setup_database(db_path)
    except (DatabaseError, ValueError) as exc:
        st.error(str(exc))
        return

    try:
        rows = conn.execute(
            "SELECT account_id, full_name, email FROM accounts ORDER BY account_id"
        ).fetchall()
        accounts = {int(r["account_id"]): f"{r['full_name']} ({r['email']})" for r in rows}

        with st.sidebar:
            st.header("Account Scope", icon=":material/manage_accounts:")
            with st.container(border=True):
                account_id = st.selectbox(
                    "Select customer account",
                    options=list(accounts.keys()),
                    format_func=lambda aid: accounts[aid],
                )
                prev_account_id = st.session_state.get("active_account_id")
                if prev_account_id is not None and prev_account_id != account_id:
                    st.session_state.pop(f"pending_ticket_{prev_account_id}", None)
                    st.session_state.pop(f"recon_source_{prev_account_id}", None)
                    st.session_state.pop(f"recon_report_{prev_account_id}", None)
                    st.session_state.pop(f"recon_report_scope_{prev_account_id}", None)
                    st.session_state.pop(f"recon_upload_sig_{prev_account_id}", None)
                st.session_state["active_account_id"] = account_id
                year_month = st.text_input("Spending month (YYYY-MM)", value="2026-12")
            st.caption("All queries and actions are strictly scoped to the selected account.")

            gemini_ready = bool(_resolve_gemini_api_key())
            health = _cached_system_health(db_path, gemini_ready)
            status_labels = {
                "healthy": "Healthy",
                "degraded": "Degraded",
                "unhealthy": "Unhealthy",
            }
            with st.expander(
                f"System Diagnostics: {status_labels.get(health['overall_status'], health['overall_status'])}",
                expanded=False,
            ):
                for component in health["components"]:
                    comp_label = status_labels.get(component["status"], component["status"])
                    st.caption(f"**{component['name'].title()}** ({comp_label}): {component['message']}")

        tab_overview, tab_refunds, tab_tickets, tab_policies, tab_chat, tab_reconcile = st.tabs(
            [
                ":material/dashboard: Overview",
                ":material/verified_user: Refund Check",
                ":material/confirmation_number: Support Tickets",
                ":material/policy: Policy Search",
                ":material/smart_toy: AI Chat (Gemini)",
                ":material/balance: Reconciliation",
            ]
        )

        with tab_overview:
            try:
                dashboard = _cached_dashboard_data(db_path, account_id, year_month.strip())
                recent = dashboard["recent"]
                failed = dashboard["failed"]
                spending = dashboard["spending"]
                col1, col2, col3 = st.columns(3)
                col1.metric(
                    f"Settled Spending ({year_month})",
                    format_amount(int(spending["total_cents"])),
                    border=True,
                )
                col2.metric(
                    "Settled Transactions",
                    str(spending["transaction_count"]),
                    border=True,
                )
                col3.metric(
                    "Failed Payments",
                    str(len(failed)),
                    border=True,
                )
            except ValueError as exc:
                recent = get_recent_transactions(conn, account_id, limit=50)
                failed = get_failed_payments(conn, account_id, limit=10)
                st.error(str(exc))

            selected_month = year_month.strip()
            monthly_transactions = _filter_transactions_by_month(recent, selected_month)

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                with st.container(border=True):
                    st.subheader("Settled spending trend", icon=":material/trending_up:")
                    st.caption(f"Daily settled spend in {selected_month}")
                    trend_rows = _build_spending_trend_rows(recent, year_month=selected_month)
                    if trend_rows:
                        st.line_chart(
                            trend_rows,
                            x="Date",
                            y="Settled Spending ($)",
                            x_label="Date",
                            y_label="USD ($)",
                            color="#16A36A",
                            width="stretch",
                        )
                    else:
                        st.info(f"No settled transactions in {selected_month} to plot.")

            with chart_col2:
                with st.container(border=True):
                    st.subheader("Transaction status distribution", icon=":material/bar_chart:")
                    st.caption(f"All transaction statuses in {selected_month}")
                    status_rows = _build_status_distribution_rows(monthly_transactions)
                    if status_rows:
                        st.bar_chart(
                            status_rows,
                            x="Status",
                            y="Count",
                            x_label="Status",
                            y_label="Count",
                            color="#16A36A",
                            width="stretch",
                        )
                    else:
                        st.info(f"No transactions in {selected_month} for status breakdown.")

            with st.container(border=True):
                st.subheader("Recent transactions", icon=":material/receipt_long:")
                st.caption(
                    "Latest 10 account transactions · Scroll horizontally on narrow screens to view all columns."
                )
                if recent:
                    st.dataframe(
                        _format_tx_rows(recent[:10]),
                        width="stretch",
                        hide_index=True,
                        column_config=_tx_column_config(),
                    )
                else:
                    st.info("No transactions found for this account.")

            with st.container(border=True):
                st.subheader("Failed payments", icon=":material/error_outline:")
                st.caption(
                    "All failed payments for this account · Scroll horizontally on narrow screens for failure reasons."
                )
                if failed:
                    st.dataframe(
                        _format_tx_rows(failed),
                        width="stretch",
                        hide_index=True,
                        column_config=_tx_column_config(),
                    )
                else:
                    st.success("No failed payments for this account.")

        with tab_refunds:
            st.subheader("Check Standard 30-Day Refund Eligibility")
            tx_id = st.text_input("Transaction ID", value="txn_1006")
            if st.button("Check Eligibility"):
                try:
                    result = check_refund_eligibility(conn, account_id, tx_id.strip())
                    if result.eligible:
                        st.success(f"ELIGIBLE ({result.reason_code}): {result.explanation}")
                    else:
                        st.warning(f"NOT ELIGIBLE ({result.reason_code}): {result.explanation}")
                except DatabaseError as exc:
                    logger.warning(
                        "Refund check database failure for account_id=%s (%s)",
                        account_id,
                        type(exc).__name__,
                    )
                    st.error("Refund services are temporarily unavailable. Please try again later.")
                except ValueError as exc:
                    st.warning(str(exc))

        with tab_tickets:
            st.subheader("Create a Support Ticket")
            with st.form("ticket_form"):
                ticket_type = st.selectbox("Ticket Type", options=sorted(VALID_TICKET_TYPES))
                tx_id_input = st.text_input("Related Transaction ID (optional)")
                summary = st.text_area("Short Summary")
                confirmed = st.checkbox(
                    "I confirm I want to create this support ticket for the active account."
                )
                submitted = st.form_submit_button("Create Ticket")

            if submitted:
                try:
                    ticket = create_support_ticket(
                        conn=conn,
                        account_id=account_id,
                        ticket_type=ticket_type,
                        summary=summary,
                        transaction_id=tx_id_input.strip() or None,
                        confirmed=confirmed,
                    )
                    st.success(
                        f"Created ticket `{ticket['ticket_id']}` (status: `{ticket['status']}`)."
                    )
                except (ValueError, LookupError, ConfirmationRequiredError) as exc:
                    st.error(str(exc))
                except DatabaseError as exc:
                    logger.warning(
                        "Support ticket creation database failure for account_id=%s (%s)",
                        account_id,
                        type(exc).__name__,
                    )
                    st.error("Ticket services are temporarily unavailable. Please try again later.")

            st.subheader("Your Support Tickets")
            try:
                tickets = get_support_tickets(conn, account_id, limit=20)
                if tickets:
                    st.dataframe(tickets, width="stretch", hide_index=True)
                else:
                    st.info("No support tickets yet.")
            except DatabaseError as exc:
                logger.warning(
                    "Support ticket list database failure for account_id=%s (%s)",
                    account_id,
                    type(exc).__name__,
                )
                st.error("Ticket services are temporarily unavailable. Please try again later.")

        with tab_policies:
            st.subheader("Search Payment Support Policies")
            query = st.text_input("Search query", value="refund window")
            if query.strip():
                try:
                    matches = search_policies(query.strip(), top_k=3)
                    if not matches:
                        st.info("No matching policy sections found.")
                    for match in matches:
                        with st.expander(f"{match.source} — {match.section} (score: {match.score})"):
                            st.markdown(match.content)
                except ValueError as exc:
                    st.warning(str(exc))
                except OSError as exc:
                    logger.error("Policy search I/O failure (%s)", type(exc).__name__)
                    st.error("Support policies are temporarily unavailable. Please try again later.")

        with tab_chat:
            st.subheader("Chat with PayAssist (Google Gemini)")
            api_key = _resolve_gemini_api_key()
            if not api_key:
                st.info(
                    "No server Gemini API key is configured. Enter your own Google Gemini API key "
                    "below to use AI Chat for this browser session only (never saved to disk or "
                    "the database). All other tabs work offline."
                )
                col_key, col_clear = st.columns([4, 1])
                entered_key = col_key.text_input(
                    "Google Gemini API Key (session only)",
                    type="password",
                    key="byok_gemini_api_key",
                    placeholder="AIza...",
                )
                if col_clear.button("Clear key", key="clear_byok_gemini_api_key"):
                    st.session_state.pop("byok_gemini_api_key", None)
                    st.rerun()
                stripped_key = entered_key.strip() if isinstance(entered_key, str) else ""
                if isinstance(entered_key, str) and entered_key and not stripped_key:
                    st.warning("API key cannot be blank or whitespace only.")
                api_key = stripped_key or None

            if api_key:
                history_key = f"chat_history_{account_id}"
                llm_messages_key = f"llm_messages_{account_id}"
                pending_key = f"pending_ticket_{account_id}"
                history: list[dict[str, object]] = st.session_state.setdefault(history_key, [])
                llm_messages: list[dict[str, object]] = st.session_state.setdefault(
                    llm_messages_key, []
                )

                if st.button("New conversation", key=f"clear_chat_{account_id}"):
                    st.session_state[history_key] = []
                    st.session_state[llm_messages_key] = []
                    st.session_state.pop(pending_key, None)
                    history = st.session_state[history_key]
                    llm_messages = st.session_state[llm_messages_key]

                for msg in history:
                    with st.chat_message(str(msg["role"])):
                        st.markdown(str(msg["text"]))
                        events = msg.get("tool_events")
                        if events:
                            with st.expander("Tool calls used"):
                                st.json(list(events))

                pending_ticket = st.session_state.get(pending_key)
                if isinstance(pending_ticket, dict):
                    with st.container(border=True):
                        st.warning(
                            f"Confirm creating support ticket for account `{account_id}`:\n"
                            f"- **Type:** `{pending_ticket.get('ticket_type', '')}`\n"
                            f"- **Transaction:** `{pending_ticket.get('transaction_id') or 'None'}`\n"
                            f"- **Summary:** {pending_ticket.get('summary', '')}"
                        )
                        col_confirm, col_cancel = st.columns(2)
                        if col_confirm.button(
                            "Confirm Ticket",
                            key=f"confirm_ticket_{account_id}",
                            type="primary",
                        ):
                            confirmed_args = st.session_state.pop(pending_key, None)
                            if isinstance(confirmed_args, dict):
                                result = execute_tool(
                                    conn=conn,
                                    account_id=account_id,
                                    tool_name="create_support_ticket",
                                    args=confirmed_args,
                                    allow_write_confirmed=True,
                                )
                                if result.get("status") == "ok":
                                    ticket = result["ticket"]
                                    confirm_text = (
                                        f"Created support ticket `{ticket['ticket_id']}` "
                                        f"(status: `{ticket['status']}`)."
                                    )
                                    history.append({"role": "assistant", "text": confirm_text})
                                    llm_messages.append({"role": "model", "text": confirm_text})
                                    st.rerun()
                                else:
                                    st.error(str(result.get("error", "Could not create ticket.")))
                        if col_cancel.button("Cancel", key=f"cancel_ticket_{account_id}"):
                            st.session_state.pop(pending_key, None)
                            cancel_text = "Support ticket creation was cancelled. No ticket was created."
                            history.append({"role": "assistant", "text": cancel_text})
                            llm_messages.append({"role": "model", "text": cancel_text})
                            st.rerun()

                prompt = st.chat_input("Ask about your transactions, spending, or policies...")
                if prompt:
                    flag = detect_suspicious_prompt(prompt)
                    if flag:
                        st.warning(f"Message blocked by safety check (`{flag}`).")
                    else:
                        try:
                            safe_prompt = validate_user_message(prompt)
                            generate_fn = build_gemini_generate_fn(api_key=api_key)
                            assistant = GeminiAssistant(
                                conn,
                                account_id,
                                generate_fn,
                                initial_messages=llm_messages,
                            )
                            reply = assistant.ask(safe_prompt)
                            st.session_state[llm_messages_key] = trim_chat_history(
                                assistant.messages
                            )
                            history.append({"role": "user", "text": safe_prompt})
                            history.append(
                                {
                                    "role": "assistant",
                                    "text": reply.text,
                                    "tool_events": list(reply.tool_events),
                                }
                            )
                            if len(history) > MAX_HISTORY_MESSAGES:
                                del history[:-MAX_HISTORY_MESSAGES]
                            pending = extract_pending_ticket(reply.tool_events)
                            if pending is not None:
                                st.session_state[pending_key] = pending
                                st.rerun()
                            with st.chat_message("user"):
                                st.markdown(safe_prompt)
                            with st.chat_message("assistant"):
                                st.markdown(reply.text)
                                if reply.tool_events:
                                    with st.expander("Tool calls used"):
                                        st.json(list(reply.tool_events))
                        except (ProviderError, ValueError) as exc:
                            st.error(str(exc))
                        except Exception as exc:
                            logger.error(
                                "Unexpected AI Chat failure for account_id=%s (%s)",
                                account_id,
                                type(exc).__name__,
                            )
                            st.error("An unexpected error occurred. Please try again.")

        with tab_reconcile:
            with st.container(border=True):
                st.subheader("Payment reconciliation", icon=":material/balance:")
                st.caption(
                    "Compare active account transactions against an external CSV or JSON "
                    "settlement report. Uploaded files stay in session memory only."
                )

                recon_source_key = f"recon_source_{account_id}"
                recon_report_key = f"recon_report_{account_id}"
                recon_report_scope_key = f"recon_report_scope_{account_id}"
                recon_upload_sig_key = f"recon_upload_sig_{account_id}"

                in_col1, in_col2 = st.columns([3, 1.4], vertical_alignment="bottom")
                uploaded_file = in_col1.file_uploader(
                    "Upload settlement report (CSV or JSON)",
                    type=["csv", "json"],
                    key=f"recon_upload_{account_id}",
                )
                if uploaded_file is not None:
                    raw_bytes = uploaded_file.getvalue()
                    upload_sig = (
                        uploaded_file.name,
                        hashlib.sha256(raw_bytes).hexdigest(),
                    )
                    if upload_sig != st.session_state.get(recon_upload_sig_key):
                        st.session_state[recon_upload_sig_key] = upload_sig
                        st.session_state.pop(recon_report_key, None)
                        st.session_state.pop(recon_report_scope_key, None)
                        try:
                            parsed_records = _parse_uploaded_settlement_bytes(
                                uploaded_file.name, raw_bytes
                            )
                            st.session_state[recon_source_key] = {
                                "filename": uploaded_file.name,
                                "records": parsed_records,
                            }
                        except ReconciliationInputError as exc:
                            st.session_state.pop(recon_source_key, None)
                            st.error(str(exc))
                else:
                    st.session_state.pop(recon_upload_sig_key, None)

                if in_col2.button(
                    "Load sample settlement report",
                    key=f"recon_sample_btn_{account_id}",
                    icon=":material/dataset:",
                    width="stretch",
                ):
                    sample_csv = _build_synthetic_settlement_csv(account_id)
                    sample_records = parse_settlement_csv(sample_csv)
                    st.session_state[recon_source_key] = {
                        "filename": f"sample_settlement_acct_{account_id}.csv",
                        "records": sample_records,
                    }
                    st.session_state.pop(recon_report_key, None)
                    st.session_state.pop(recon_report_scope_key, None)

                loaded_source = st.session_state.get(recon_source_key)
                loaded_records: list[SettlementRecord] = (
                    list(loaded_source["records"])
                    if isinstance(loaded_source, dict)
                    else []
                )
                if isinstance(loaded_source, dict):
                    st.info(
                        f"Loaded `{loaded_source['filename']}` "
                        f"({len(loaded_records)} record(s))."
                    )

                run_col1, run_col2 = st.columns([2.5, 1], vertical_alignment="bottom")
                scope_to_month = run_col1.checkbox(
                    f"Scope internal transactions to {year_month.strip() or 'selected month'}",
                    value=True,
                    key=f"recon_scope_month_{account_id}",
                )
                target_month = year_month.strip() if scope_to_month else None
                if (
                    recon_report_key in st.session_state
                    and st.session_state.get(recon_report_scope_key) != target_month
                ):
                    st.session_state.pop(recon_report_key, None)
                    st.session_state.pop(recon_report_scope_key, None)
                    st.info("Month scope changed. Click **Reconcile** to refresh results.")

                if run_col2.button(
                    "Reconcile",
                    type="primary",
                    key=f"recon_run_{account_id}",
                    icon=":material/play_arrow:",
                    disabled=not isinstance(loaded_source, dict),
                    width="stretch",
                ):
                    try:
                        with st.spinner("Reconciling transactions..."):
                            report = reconcile_transactions(
                                conn=conn,
                                account_id=account_id,
                                external_records=loaded_records,
                                year_month=target_month,
                            )
                        st.session_state[recon_report_key] = report
                        st.session_state[recon_report_scope_key] = target_month
                    except (ValueError, DatabaseError) as exc:
                        st.error(str(exc))

            report_obj = st.session_state.get(recon_report_key)
            if isinstance(report_obj, ReconciliationReport):
                summary = report_obj.summary
                counts = summary.counts_by_category

                r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
                r1_c1.metric("Matched", str(summary.matched_count), border=True)
                r1_c2.metric("Total Discrepancies", str(summary.discrepancy_count), border=True)
                r1_c3.metric("Missing in External", str(counts["missing_in_external"]), border=True)
                r1_c4.metric("Missing in Internal", str(counts["missing_in_internal"]), border=True)

                r2_c1, r2_c2, r2_c3 = st.columns(3)
                r2_c1.metric("Amount Mismatches", str(counts["amount_mismatch"]), border=True)
                r2_c2.metric("Status Mismatches", str(counts["status_mismatch"]), border=True)
                r2_c3.metric("Duplicate External", str(counts["duplicate_external"]), border=True)

                with st.container(border=True):
                    st.subheader("Settled totals by currency", icon=":material/payments:")
                    if summary.mixed_currencies:
                        st.warning(
                            "Mixed currencies detected across settled records. Totals are shown "
                            "separately by currency without an aggregate cross-currency variance."
                        )
                    if summary.totals_by_currency:
                        for ccy, vals in summary.totals_by_currency.items():
                            c_col1, c_col2, c_col3 = st.columns(3)
                            c_col1.metric(
                                f"{ccy} Internal Settled",
                                format_amount(vals["internal_settled_cents"], ccy),
                                border=True,
                            )
                            c_col2.metric(
                                f"{ccy} External Settled",
                                format_amount(vals["external_settled_cents"], ccy),
                                border=True,
                            )
                            c_col3.metric(
                                f"{ccy} Net Variance",
                                format_amount(vals["net_variance_cents"], ccy),
                                border=True,
                            )
                    else:
                        st.info("No settled totals to summarize.")

                with st.container(border=True):
                    st.subheader("Reconciliation results", icon=":material/table_chart:")
                    category_filter = st.selectbox(
                        "Filter by category",
                        options=["all", "discrepancies_only", *RECONCILIATION_CATEGORIES],
                        key=f"recon_filter_{account_id}",
                    )
                    table_rows = _format_reconciliation_rows(report_obj, category_filter)
                    if table_rows:
                        st.dataframe(table_rows, width="stretch", hide_index=True)
                    elif category_filter == "discrepancies_only":
                        st.success("No discrepancies found for this reconciliation run.")
                    else:
                        st.info("No records match the selected category.")

                    exp_c1, exp_c2 = st.columns(2)
                    exp_c1.download_button(
                        "Download CSV Report",
                        data=_export_reconciliation_csv(report_obj),
                        file_name=f"reconciliation_report_acct_{account_id}.csv",
                        mime="text/csv",
                        key=f"recon_dl_csv_{account_id}",
                        width="stretch",
                    )
                    exp_c2.download_button(
                        "Download JSON Report",
                        data=_export_reconciliation_json(report_obj),
                        file_name=f"reconciliation_report_acct_{account_id}.json",
                        mime="application/json",
                        key=f"recon_dl_json_{account_id}",
                        width="stretch",
                    )
            else:
                st.info(
                    "Upload a CSV/JSON settlement report or load the sample report, then click "
                    "**Reconcile** to view summary metrics and discrepancies."
                )
    except DatabaseError as exc:
        st.error(str(exc))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
