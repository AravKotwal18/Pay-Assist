"""Unit tests for the PayAssist Gemini assistant tool-calling layer.

Uses a fake ``generate_fn`` so tests run fast, offline, and without an API key.
"""

from __future__ import annotations

import sqlite3
import sys
import types
from pathlib import Path
from typing import Any

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.assistant import (  # noqa: E402
    GeminiAssistant,
    ModelTurn,
    ProviderError,
    ToolCall,
    build_gemini_generate_fn,
    execute_tool,
)
from payassist.database import setup_database  # noqa: E402


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    conn = setup_database(":memory:")
    yield conn
    conn.close()


def test_execute_tool_ignores_spoofed_account_id(db_conn: sqlite3.Connection) -> None:
    result = execute_tool(
        db_conn,
        account_id=1,
        tool_name="get_recent_transactions",
        args={"account_id": 2, "limit": 2},
    )
    assert result["status"] == "ok"
    assert all(tx["account_id"] == 1 for tx in result["transactions"])


def test_execute_tool_blocks_unconfirmed_ticket_creation(db_conn: sqlite3.Connection) -> None:
    result = execute_tool(
        db_conn,
        account_id=1,
        tool_name="create_support_ticket",
        args={
            "ticket_type": "refund_request",
            "summary": "Refund FreshMart",
            "transaction_id": "txn_1006",
            "confirmed": True, # LLM tries to self-confirm; must be ignored
        },
        allow_write_confirmed=False,
    )
    assert result["status"] == "confirmation_required"
    assert db_conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0] == 0


def test_execute_tool_creates_ticket_when_host_confirms(db_conn: sqlite3.Connection) -> None:
    result = execute_tool(
        db_conn,
        account_id=1,
        tool_name="create_support_ticket",
        args={
            "ticket_type": "refund_request",
            "summary": "Refund FreshMart",
            "transaction_id": "txn_1006",
        },
        allow_write_confirmed=True,
    )
    assert result["status"] == "ok"
    assert result["ticket"]["ticket_id"].startswith("tkt_")


def test_execute_tool_rejects_unknown_tool(db_conn: sqlite3.Connection) -> None:
    result = execute_tool(db_conn, account_id=1, tool_name="drop_all_tables")
    assert result["status"] == "error"
    assert "Unknown tool" in result["error"]


def test_assistant_executes_tool_call_and_returns_grounded_reply(
    db_conn: sqlite3.Connection,
) -> None:
    turns = iter(
        [
            ModelTurn(
                tool_calls=(ToolCall(name="get_monthly_spending", args={"year_month": "2026-12"}),)
            ),
            ModelTurn(text="Your settled spending in 2026-12 is $129.19 USD across 3 transactions."),
        ]
    )

    def fake_generate(
        messages: list[dict[str, Any]],
        tool_declarations: list[dict[str, Any]],
        system_instruction: str,
    ) -> ModelTurn:
        assert "PayAssist" in system_instruction
        assert any(t["name"] == "get_monthly_spending" for t in tool_declarations)
        return next(turns)

    assistant = GeminiAssistant(db_conn, account_id=1, generate_fn=fake_generate)
    reply = assistant.ask("How much did I spend in December 2026?")

    assert "$129.19 USD" in reply.text
    assert len(reply.tool_events) == 1
    assert reply.tool_events[0]["result"]["formatted_total"] == "$129.19 USD"


def test_assistant_stops_after_max_tool_rounds(db_conn: sqlite3.Connection) -> None:
    def looping_generate(
        messages: list[dict[str, Any]],
        tool_declarations: list[dict[str, Any]],
        system_instruction: str,
    ) -> ModelTurn:
        return ModelTurn(tool_calls=(ToolCall(name="get_failed_payments", args={"limit": 1}),))

    assistant = GeminiAssistant(db_conn, account_id=1, generate_fn=looping_generate, max_tool_rounds=2)
    reply = assistant.ask("Loop forever")

    assert "maximum number of tool lookups" in reply.text
    assert len(reply.tool_events) == 2


def test_assistant_preserves_model_function_call_turn_before_tool_responses(
    db_conn: sqlite3.Connection,
) -> None:
    observed_roles_round_2: list[str] = []
    sentinel_raw_content = {"role": "model", "parts": [{"function_call": "sentinel"}]}
    turns = iter(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall(name="get_monthly_spending", args={"year_month": "2026-12"}),
                    ToolCall(name="get_failed_payments", args={"limit": 2}),
                ),
                raw_content=sentinel_raw_content,
            ),
            ModelTurn(text="Checked both spending and failed payments."),
        ]
    )

    def fake_generate(
        messages: list[dict[str, Any]],
        tool_declarations: list[dict[str, Any]],
        system_instruction: str,
    ) -> ModelTurn:
        if len(messages) > 1:
            observed_roles_round_2.extend(m["role"] for m in messages)
        return next(turns)

    assistant = GeminiAssistant(db_conn, account_id=1, generate_fn=fake_generate)
    reply = assistant.ask("Check my December spending and failed payments")

    assert observed_roles_round_2 == ["user", "model_tool_calls", "tool_responses"]
    assert [m["role"] for m in assistant.messages] == [
        "user",
        "model_tool_calls",
        "tool_responses",
        "model",
    ]
    assert assistant.messages[1]["raw_content"] is sentinel_raw_content
    assert [c["name"] for c in assistant.messages[1]["tool_calls"]] == [
        "get_monthly_spending",
        "get_failed_payments",
    ]
    assert [r["tool"] for r in assistant.messages[2]["responses"]] == [
        "get_monthly_spending",
        "get_failed_payments",
    ]
    assert len(reply.tool_events) == 2


def test_gemini_sdk_roundtrip_sends_user_model_function_call_and_response_in_order(
    db_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_contents: list[list[Any]] = []
    sdk_model_content = {"role": "model", "sdk_candidate": True}

    class _FakePart:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

        @staticmethod
        def from_function_call(**kw: Any) -> dict[str, Any]:
            return {"kind": "function_call", **kw}

        @staticmethod
        def from_function_response(**kw: Any) -> dict[str, Any]:
            return {"kind": "function_response", **kw}

    class _FakeModels:
        def __init__(self) -> None:
            self.call_num = 0

        def generate_content(self, **kwargs: Any) -> Any:
            captured_contents.append(list(kwargs["contents"]))
            self.call_num += 1
            if self.call_num == 1:
                return types.SimpleNamespace(
                    function_calls=[
                        types.SimpleNamespace(
                            name="get_monthly_spending",
                            args={"year_month": "2026-12"},
                        )
                    ],
                    candidates=[types.SimpleNamespace(content=sdk_model_content)],
                    text=None,
                )
            return types.SimpleNamespace(
                function_calls=None,
                candidates=[],
                text="You spent $129.19 USD in December 2026.",
            )

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = _FakeModels()

    fake_genai_mod = types.ModuleType("google.genai")
    fake_genai_mod.Client = _FakeClient  # type: ignore[attr-defined]
    fake_genai_mod.types = types.SimpleNamespace(  # type: ignore[attr-defined]
        Content=lambda **kw: kw,
        Part=_FakePart,
        Tool=lambda **kw: kw,
        GenerateContentConfig=lambda **kw: kw,
        HttpOptions=lambda **kw: kw,
    )
    fake_google_mod = types.ModuleType("google")
    fake_google_mod.genai = fake_genai_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)

    gen_fn = build_gemini_generate_fn(api_key="AIzaSyFakeKeyForMockTests000000")
    assistant = GeminiAssistant(db_conn, account_id=1, generate_fn=gen_fn)
    reply = assistant.ask("How much did I spend in December 2026?")

    assert "$129.19 USD" in reply.text
    assert len(captured_contents) == 2

    round_2 = captured_contents[1]
    assert len(round_2) == 3
    assert round_2[0]["role"] == "user"
    assert round_2[1] is sdk_model_content
    assert round_2[2]["role"] == "user"
    assert round_2[2]["parts"][0]["kind"] == "function_response"
    assert round_2[2]["parts"][0]["name"] == "get_monthly_spending"
    assert round_2[2]["parts"][0]["response"]["formatted_total"] == "$129.19 USD"


def test_gemini_sdk_reconstructs_function_call_when_raw_content_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_contents: list[list[Any]] = []

    class _FakePart:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

        @staticmethod
        def from_function_call(**kw: Any) -> dict[str, Any]:
            return {"kind": "function_call", **kw}

        @staticmethod
        def from_function_response(**kw: Any) -> dict[str, Any]:
            return {"kind": "function_response", **kw}

    class _FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            captured_contents.append(list(kwargs["contents"]))
            return types.SimpleNamespace(function_calls=None, candidates=[], text="Done.")

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = _FakeModels()

    fake_genai_mod = types.ModuleType("google.genai")
    fake_genai_mod.Client = _FakeClient  # type: ignore[attr-defined]
    fake_genai_mod.types = types.SimpleNamespace(  # type: ignore[attr-defined]
        Content=lambda **kw: kw,
        Part=_FakePart,
        Tool=lambda **kw: kw,
        GenerateContentConfig=lambda **kw: kw,
        HttpOptions=lambda **kw: kw,
    )
    fake_google_mod = types.ModuleType("google")
    fake_google_mod.genai = fake_genai_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)

    gen_fn = build_gemini_generate_fn(api_key="AIzaSyFakeKeyForMockTests000000")
    messages = [
        {"role": "user", "text": "Hi"},
        {
            "role": "model_tool_calls",
            "tool_calls": [
                {"name": "get_recent_transactions", "args": {"limit": 2}},
                {"name": "get_failed_payments", "args": {"limit": 1}},
            ],
            "raw_content": None,
        },
        {
            "role": "tool_responses",
            "responses": [
                {"tool": "get_recent_transactions", "result": {"status": "ok"}},
                {"tool": "get_failed_payments", "result": {"status": "ok"}},
            ],
        },
    ]
    turn = gen_fn(messages, [], "sys")
    assert turn.text == "Done."
    sent = captured_contents[0]
    assert sent[1]["role"] == "model"
    assert [p["name"] for p in sent[1]["parts"]] == [
        "get_recent_transactions",
        "get_failed_payments",
    ]
    assert sent[2]["role"] == "user"
    assert [p["name"] for p in sent[2]["parts"]] == [
        "get_recent_transactions",
        "get_failed_payments",
    ]


def test_assistant_rejects_blank_tool_name_before_recording_turns(
    db_conn: sqlite3.Connection,
) -> None:
    bad_turn = ModelTurn(tool_calls=(ToolCall(name="   ", args={}),))
    assistant = GeminiAssistant(db_conn, account_id=1, generate_fn=lambda _m, _t, _s: bad_turn)
    with pytest.raises(ProviderError, match="malformed tool call"):
        assistant.ask("Hi")
    assert [m["role"] for m in assistant.messages] == ["user"]
