"""Regression tests for PayAssist Milestone P2 (CLI .env, SQLite errors, UI safety)."""

from __future__ import annotations

import logging
import sqlite3
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist import cli  # noqa: E402
from payassist.database import (  # noqa: E402
    DatabaseError,
    get_recent_transactions,
    insert_support_ticket,
    setup_database,
)

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"


def test_cli_main_loads_dotenv_and_uses_custom_db_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    custom_db = tmp_path / "custom_cli.db"
    env_file = tmp_path / ".env"
    env_file.write_text(f"PAYASSIST_DB_PATH={custom_db}\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PAYASSIST_DB_PATH", raising=False)

    called_with: list[str] = []

    def fake_run_cli(conn: sqlite3.Connection, **_kwargs: object) -> None:
        called_with.append(str(conn.execute("PRAGMA database_list").fetchone()[2]))

    monkeypatch.setattr(cli, "run_cli", fake_run_cli)
    cli.main()

    assert custom_db.exists()
    assert len(called_with) == 1
    assert Path(called_with[0]).resolve() == custom_db.resolve()


def test_corrupt_database_raises_safe_database_error_and_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    corrupt_path = tmp_path / "corrupt_secret_path.db"
    corrupt_path.write_bytes(b"not a valid sqlite database file at all")

    with caplog.at_level(logging.ERROR, logger="payassist.database"):
        with pytest.raises(DatabaseError) as exc_info:
            setup_database(corrupt_path)

    msg = str(exc_info.value)
    assert "corrupted or unreadable" in msg.lower()
    # Internal file path must not be leaked in user-facing exception message.
    assert str(corrupt_path) not in msg
    assert "corrupt_secret_path" not in msg
    # Developer diagnostics are still logged.
    assert any(
        "Failed to connect to SQLite database" in r.message
        or "Failed to initialize SQLite schema" in r.message
        for r in caplog.records
    )


def test_locked_database_raises_database_error_instead_of_empty_result(tmp_path: Path) -> None:
    db_path = tmp_path / "locked.db"
    conn_setup = setup_database(db_path)
    conn_setup.close()

    holder = sqlite3.connect(str(db_path))
    holder.execute("BEGIN EXCLUSIVE")

    contender = sqlite3.connect(str(db_path), timeout=0.05)
    contender.row_factory = sqlite3.Row
    try:
        with pytest.raises(DatabaseError) as exc_info:
            insert_support_ticket(
                contender,
                ticket_id="tkt_lock_1",
                account_id=1,
                transaction_id=None,
                ticket_type="general",
                summary="Locked DB test",
                created_at="2026-12-25T00:00:00Z",
            )
        assert "locked" in str(exc_info.value).lower()
    finally:
        contender.close()
        holder.rollback()
        holder.close()


def test_database_init_failure_on_directory_path_raises_database_error(tmp_path: Path) -> None:
    dir_as_db = tmp_path / "not_a_file"
    dir_as_db.mkdir()

    with pytest.raises(DatabaseError) as exc_info:
        setup_database(dir_as_db)
    assert str(dir_as_db) not in str(exc_info.value)


def test_query_on_closed_connection_raises_database_error_not_empty_list() -> None:
    conn = setup_database(":memory:")
    conn.close()
    with pytest.raises(DatabaseError):
        get_recent_transactions(conn, account_id=1, limit=5)


def test_streamlit_displays_friendly_error_on_corrupt_database(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    corrupt_path = tmp_path / "private_corrupt.db"
    corrupt_path.write_bytes(b"corrupted bytes")
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(corrupt_path))

    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=15)

    assert not at.exception
    assert len(at.error) == 1
    error_text = at.error[0].value
    assert "corrupted or unreadable" in error_text.lower()
    assert str(corrupt_path) not in error_text
    assert "Traceback" not in error_text
