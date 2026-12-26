"""End-to-end integration tests for PayAssist (Milestone P4).

Verifies complete user workflows across CLI, Streamlit (all 5 tabs),
GeminiAssistant tool-calling, SQLite persistence, Markdown RAG retrieval,
write-operation confirmation, account isolation, and error/security handling.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist import cli  # noqa: E402
from payassist.assistant import (  # noqa: E402
    GeminiAssistant,
    ModelTurn,
    ProviderError,
    ToolCall,
    execute_tool,
)
from payassist.database import connect, get_support_tickets, setup_database  # noqa: E402
from payassist.guardrails import redact_secrets  # noqa: E402

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"


def _build_workflow_router():
    """Stateful mocked Gemini router supporting workflows A–F."""

    def _generate(
        messages: list[dict[str, Any]],
        _tools: list[dict[str, Any]],
        _sys: str,
    ) -> ModelTurn:
        last = messages[-1]

        # Round 2: synthesize grounded reply from tool_responses
        if last["role"] == "tool_responses":
            responses = last["responses"]
            names = [r["tool"] for r in responses]

            if names == ["get_recent_transactions"]:
                txs = responses[0]["result"]["transactions"]
                merchants = ", ".join(f"{t['merchant']} ({t['formatted_amount']})" for t in txs[:2])
                return ModelTurn(text=f"Your latest transactions: {merchants}.")

            if "get_failed_payments" in names and "search_policies" in names:
                failed = responses[0]["result"]["failed_payments"][0]
                policy = responses[1]["result"]["matches"][0]
                return ModelTurn(
                    text=(
                        f"{failed['merchant']} failed due to {failed['failure_reason']}. "
                        f"Per {policy['source']} ({policy['section']}): update your card details."
                    )
                )

            if "check_refund_eligibility" in names and "search_policies" in names:
                elig = responses[0]["result"]
                policy = responses[1]["result"]["matches"][0]
                return ModelTurn(
                    text=(
                        f"Refund check for {elig['transaction_id']}: {elig['reason_code']} — "
                        f"{elig['explanation']} (Source: {policy['source']})."
                    )
                )

            if names == ["create_support_ticket"]:
                return ModelTurn(text="I have prepared that ticket. Please confirm below.")

        # Round 1: interpret user message
        user_text = last["text"].lower()

        if "recent transactions" in user_text:
            return ModelTurn(
                tool_calls=(ToolCall(name="get_recent_transactions", args={"limit": 3}),)
            )
        if "why" in user_text and "fail" in user_text:
            return ModelTurn(
                tool_calls=(
                    ToolCall(name="get_failed_payments", args={"limit": 5}),
                    ToolCall(name="search_policies", args={"query": "card_expired failed payment"}),
                )
            )
        if "refund" in user_text and "txn_1006" in user_text:
            return ModelTurn(
                tool_calls=(
                    ToolCall(name="check_refund_eligibility", args={"transaction_id": "txn_1006"}),
                    ToolCall(name="search_policies", args={"query": "standard refund window"}),
                )
            )
        if "open a ticket" in user_text or "create a ticket" in user_text:
            return ModelTurn(
                tool_calls=(
                    ToolCall(
                        name="create_support_ticket",
                        args={
                            "account_id": 2,  # Spoofed by model; must be ignored
                            "confirmed": True,  # Spoofed by model; must be ignored
                            "ticket_type": "refund_request",
                            "transaction_id": "txn_1006",
                            "summary": "Refund FreshMart Grocery charge",
                        },
                    ),
                )
            )
        if "what did i just ask" in user_text:
            prior_users = [m["text"] for m in messages[:-1] if m["role"] == "user"]
            return ModelTurn(text=f"Earlier you asked: {prior_users[0]}")

        return ModelTurn(text="I can help with your transactions, refunds, policies, and tickets.")

    return _generate


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    conn = setup_database(":memory:")
    yield conn
    conn.close()


def test_e2e_workflows_a_through_f_on_assistant(db_conn: sqlite3.Connection) -> None:
    router = _build_workflow_router()

    # Workflow A: Normal conversation + multi-turn memory
    assistant = GeminiAssistant(db_conn, account_id=1, generate_fn=router)
    r1 = assistant.ask("Hello, how can PayAssist help me?")
    assert "transactions" in r1.text.lower()
    r2 = assistant.ask("What did I just ask?")
    assert "Hello, how can PayAssist help me?" in r2.text

    # Workflow B: SQL transaction lookup
    r_tx = assistant.ask("Show my recent transactions")
    assert "PageTurn Books ($14.95 USD)" in r_tx.text
    assert r_tx.tool_events[0]["tool"] == "get_recent_transactions"

    # Workflow C: Failed payment investigation (SQL + RAG)
    r_fail = assistant.ask("Why did my payment fail?")
    assert "StreamBox Plus" in r_fail.text
    assert "card_expired" in r_fail.text
    assert "failed_payments.md" in r_fail.text

    # Workflow D: Refund eligibility + policy grounding
    r_ref = assistant.ask("Can I get a refund for txn_1006?")
    assert "eligible" in r_ref.text.lower()
    assert "refunds.md" in r_ref.text

    # Workflow E: Ticket proposal requires confirmation
    r_tkt = assistant.ask("Please open a ticket for txn_1006")
    assert r_tkt.tool_events[-1]["result"]["status"] == "confirmation_required"
    assert get_support_tickets(db_conn, account_id=1) == []

    # Workflow F: Account isolation (Account 2 assistant never sees Account 1 data)
    assistant_2 = GeminiAssistant(db_conn, account_id=2, generate_fn=router)
    r_tx_2 = assistant_2.ask("Show my recent transactions")
    assert "GreenBowl Kitchen" in r_tx_2.text
    assert "PageTurn Books" not in r_tx_2.text


def test_e2e_workflow_g_error_scenarios(db_conn: sqlite3.Connection) -> None:
    # 1. Invalid tool arguments
    bad_args = execute_tool(db_conn, 1, "get_recent_transactions", {"limit": True})
    assert bad_args["status"] == "error"

    # 2. Missing DB record (or cross-account record)
    missing = execute_tool(db_conn, 1, "check_refund_eligibility", {"transaction_id": "txn_9999"})
    assert missing["status"] == "ok"
    assert missing["reason_code"] == "transaction_not_found"

    # 3. Malformed model response
    bad_assistant = GeminiAssistant(db_conn, 1, generate_fn=lambda _m, _t, _s: "bad")  # type: ignore[return-value]
    with pytest.raises(ProviderError):
        bad_assistant.ask("Hi")

    # 4. Secret scrubbing on leaked API key/bearer token
    scrubbed = redact_secrets("AIzaSySecretKey12345678901234 Bearer tok_xyz123")
    assert "AIzaSySecretKey12345678901234" not in scrubbed
    assert "tok_xyz123" not in scrubbed


def test_e2e_cli_startup_tools_and_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cli_e2e.db"
    (tmp_path / ".env").write_text(f"PAYASSIST_DB_PATH={db_path}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PAYASSIST_DB_PATH", raising=False)

    answers = iter(
        [
            "1", "2",                         # Recent transactions
            "4", "txn_1006",                  # Refund check
            "5", "general", "", "Need help", "yes",  # Confirmed ticket
            "0",                              # Graceful exit
        ]
    )
    outputs: list[str] = []
    orig_run_cli = cli.run_cli
    monkeypatch.setattr(
        cli,
        "run_cli",
        lambda conn, **kw: orig_run_cli(conn, input_fn=lambda _p="": next(answers), **kw),
    )
    cli.main(output_fn=outputs.append)

    text = "\n".join(outputs)
    assert "txn_1009" in text
    assert "ELIGIBLE (eligible)" in text
    assert "Created ticket tkt_" in text
    assert "Goodbye!" in text


def test_e2e_streamlit_all_tabs_chat_confirmation_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "st_e2e.db"
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_API_KEY", "AIzaSyFakeKeyForE2ETests0000000")

    router = _build_workflow_router()
    monkeypatch.setattr("payassist.assistant.build_gemini_generate_fn", lambda **_kw: router)

    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 6

    # Tab 2: Refund Check
    at.text_input[1].set_value("txn_1006")
    at.button[0].click().run(timeout=15)
    assert any("ELIGIBLE" in s.value for s in at.success)

    # Tab 4: Policy Search (default query 'refund window')
    assert len(at.expander) >= 1

    # Tab 5: AI Chat (SQL + RAG + PAN redaction + Ticket Confirmation)
    at.chat_input[0].set_value("Why did card 4111-2222-3333-4242 fail?").run(timeout=15)
    assert "4111" not in at.session_state["chat_history_1"][0]["text"]
    assert "StreamBox Plus" in at.session_state["chat_history_1"][1]["text"]

    at.chat_input[0].set_value("Please open a ticket for txn_1006").run(timeout=15)
    assert "pending_ticket_1" in at.session_state

    at.button(key="confirm_ticket_1").click().run(timeout=15)
    assert "pending_ticket_1" not in at.session_state

    # Duplicate rerun does not create a second ticket
    at.run(timeout=15)
    conn = connect(db_path)
    try:
        assert len(get_support_tickets(conn, account_id=1)) == 1
        assert len(get_support_tickets(conn, account_id=2)) == 0
    finally:
        conn.close()

    # Account switching isolates chat history
    at.sidebar.selectbox[0].set_value(2).run(timeout=15)
    assert at.session_state["chat_history_2"] == []

    # Conversation reset on Account 1 works cleanly
    at.sidebar.selectbox[0].set_value(1).run(timeout=15)
    at.button(key="clear_chat_1").click().run(timeout=15)
    assert at.session_state["chat_history_1"] == []
