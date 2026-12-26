"""Streamlit web interface for PayAssist.

This module is strictly a presentation layer: all data access, business rules,
policy retrieval, guardrails, and Gemini tool calling live in their own modules.

Run locally with:
    streamlit run src/payassist/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

# Ensure ``src`` is importable when launched via ``streamlit run src/payassist/app.py``.
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.assistant import (  # noqa: E402
    GeminiAssistant,
    ProviderError,
    build_gemini_generate_fn,
    execute_tool,
    extract_pending_ticket,
)
from payassist.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    DatabaseError,
    get_failed_payments,
    get_monthly_spending,
    get_recent_transactions,
    get_support_tickets,
    setup_database,
)
from payassist.guardrails import detect_suspicious_prompt, validate_user_message  # noqa: E402
from payassist.policies import search_policies  # noqa: E402
from payassist.tools import (  # noqa: E402
    VALID_TICKET_TYPES,
    ConfirmationRequiredError,
    check_refund_eligibility,
    create_support_ticket,
    format_amount,
)

load_dotenv()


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


def main() -> None:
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
                st.session_state["active_account_id"] = account_id
                year_month = st.text_input("Spending month (YYYY-MM)", value="2026-12")
            st.caption("All queries and actions are strictly scoped to the selected account.")

        tab_overview, tab_refunds, tab_tickets, tab_policies, tab_chat = st.tabs(
            [
                ":material/dashboard: Overview",
                ":material/verified_user: Refund Check",
                ":material/confirmation_number: Support Tickets",
                ":material/policy: Policy Search",
                ":material/smart_toy: AI Chat (Gemini)",
            ]
        )

        with tab_overview:
            recent = get_recent_transactions(conn, account_id, limit=50)
            failed = get_failed_payments(conn, account_id, limit=10)

            try:
                spending = get_monthly_spending(conn, account_id, year_month.strip())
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
                result = check_refund_eligibility(conn, account_id, tx_id.strip())
                if result.eligible:
                    st.success(f"ELIGIBLE ({result.reason_code}): {result.explanation}")
                else:
                    st.warning(f"NOT ELIGIBLE ({result.reason_code}): {result.explanation}")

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

            st.subheader("Your Support Tickets")
            tickets = get_support_tickets(conn, account_id, limit=20)
            if tickets:
                st.dataframe(tickets, width="stretch", hide_index=True)
            else:
                st.info("No support tickets yet.")

        with tab_policies:
            st.subheader("Search Payment Support Policies")
            query = st.text_input("Search query", value="refund window")
            if query.strip():
                matches = search_policies(query.strip(), top_k=3)
                if not matches:
                    st.info("No matching policy sections found.")
                for match in matches:
                    with st.expander(f"{match.source} — {match.section} (score: {match.score})"):
                        st.markdown(match.content)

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
                            st.session_state[llm_messages_key] = assistant.messages
                            history.append({"role": "user", "text": safe_prompt})
                            history.append(
                                {
                                    "role": "assistant",
                                    "text": reply.text,
                                    "tool_events": list(reply.tool_events),
                                }
                            )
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
                        except Exception:
                            st.error("An unexpected error occurred. Please try again.")
    except DatabaseError as exc:
        st.error(str(exc))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
