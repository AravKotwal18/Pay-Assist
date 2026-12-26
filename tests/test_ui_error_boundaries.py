"""Tests for PayAssist P1-B Streamlit UI error boundaries."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.database import DatabaseError  # noqa: E402
from payassist.policies import MAX_QUERY_LENGTH  # noqa: E402


def test_policy_search_oversized_query_and_missing_dir_are_isolated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "p1b_policy.db"))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    # 1. Oversized query (> MAX_QUERY_LENGTH) shows controlled warning; other tabs remain intact.
    oversized = "refund " * (MAX_QUERY_LENGTH // 5)
    at.text_input[2].set_value(oversized).run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 6
    assert any("500" in w.value for w in at.warning)

    # 2. Missing policy directory shows generic error without exposing filesystem paths.
    secret_path = str(tmp_path / "missing_secret_policies_dir")

    def _raise_missing(*_args, **_kwargs):
        raise FileNotFoundError(f"Policies directory not found: {secret_path}")

    monkeypatch.setattr("payassist.policies.search_policies", _raise_missing)
    at.text_input[2].set_value("refund window").run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 6
    assert any("temporarily unavailable" in e.value.lower() for e in at.error)
    assert all(secret_path not in e.value for e in at.error)


def test_ticket_creation_and_refund_database_errors_are_isolated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "p1b_db_err.db"))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    raw_db_secret = "SQLite internal path /var/lib/payassist/secret.db locked"

    # 1. Refund check DatabaseError is caught inside Refund Check tab with generic message.
    def _raise_refund_db(*_args, **_kwargs):
        raise DatabaseError(raw_db_secret)

    monkeypatch.setattr("payassist.tools.check_refund_eligibility", _raise_refund_db)
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 6
    assert any(
        "Refund services are temporarily unavailable. Please try again later." in e.value
        for e in at.error
    )
    assert all(raw_db_secret not in e.value for e in at.error)

    # 2. Ticket creation DatabaseError is caught inside Support Tickets tab with generic message.
    def _raise_ticket_db(*_args, **_kwargs):
        raise DatabaseError(raw_db_secret)

    monkeypatch.setattr("payassist.tools.create_support_ticket", _raise_ticket_db)
    at.text_area[0].set_value("Need help with failed payment")
    at.checkbox[0].check()
    at.button[1].click().run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 6
    assert any(
        "Ticket services are temporarily unavailable. Please try again later." in e.value
        for e in at.error
    )
    assert all(raw_db_secret not in e.value for e in at.error)
    assert not any("Created ticket" in s.value for s in at.success)

    # 3. Ticket listing DatabaseError is caught inside Support Tickets tab with generic message.
    monkeypatch.setattr("payassist.database.get_support_tickets", _raise_ticket_db)
    at.run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 6
    assert any(
        "Ticket services are temporarily unavailable. Please try again later." in e.value
        for e in at.error
    )
    assert all(raw_db_secret not in e.value for e in at.error)
