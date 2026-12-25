"""Unit tests for the PayAssist Markdown policy knowledge base (RAG)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.assistant import execute_tool  # noqa: E402
from payassist.database import setup_database  # noqa: E402
from payassist.policies import load_policy_chunks, search_policies  # noqa: E402


def test_load_policy_chunks_reads_all_docs() -> None:
    chunks = load_policy_chunks()
    sources = {chunk.source for chunk in chunks}
    assert {"refunds.md", "disputes.md", "failed_payments.md"}.issubset(sources)
    assert len(chunks) >= 6


def test_search_policies_finds_refund_window() -> None:
    matches = search_policies("How many days do I have for a refund window?", top_k=2)
    assert len(matches) >= 1
    assert matches[0].source == "refunds.md"
    assert "30 days" in matches[0].content


def test_search_policies_finds_failed_payment_reason() -> None:
    matches = search_policies("card_expired failed payment", top_k=2)
    assert len(matches) >= 1
    assert matches[0].source == "failed_payments.md"
    assert "card_expired" in matches[0].content


def test_search_policies_returns_empty_for_unrelated_query() -> None:
    assert search_policies("quantum astrophysics bananas") == []


def test_search_policies_validates_inputs() -> None:
    with pytest.raises(ValueError):
        search_policies("   ")
    with pytest.raises(ValueError):
        search_policies("refund", top_k=0)


def test_execute_tool_runs_search_policies() -> None:
    conn = setup_database(":memory:")
    try:
        result = execute_tool(
            conn,
            account_id=1,
            tool_name="search_policies",
            args={"query": "dispute chargeback", "top_k": 2},
        )
        assert result["status"] == "ok"
        assert len(result["matches"]) >= 1
        assert result["matches"][0]["source"] == "disputes.md"
    finally:
        conn.close()
