"""Tests for read-only startup health and diagnostics checks."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from payassist.database import setup_database
from payassist.health import check_system_health
from payassist.logging_config import configure_logging


def test_check_system_health_all_healthy(tmp_path: Path) -> None:
    db_file = tmp_path / "healthy.db"
    conn = setup_database(db_file)
    try:
        policies_dir = tmp_path / "policies"
        policies_dir.mkdir()
        (policies_dir / "refunds.md").write_text("# Refunds\nPolicy text.\n", encoding="utf-8")
        configure_logging()

        report = check_system_health(
            conn=conn,
            policies_dir=policies_dir,
            gemini_key_configured=True,
        )

        assert report.overall_status == "healthy"
        assert [c.name for c in report.components] == [
            "database",
            "policies",
            "gemini",
            "logging",
        ]
        assert all(c.status == "healthy" for c in report.components)
    finally:
        conn.close()


def test_check_system_health_database_unavailable_is_unhealthy(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    (policies_dir / "refunds.md").write_text("# Refunds\n", encoding="utf-8")
    configure_logging()

    closed_conn = sqlite3.connect(":memory:")
    closed_conn.close()

    report = check_system_health(
        conn=closed_conn,
        policies_dir=policies_dir,
        gemini_key_configured=True,
    )

    assert report.overall_status == "unhealthy"
    db_comp = next(c for c in report.components if c.name == "database")
    assert db_comp.status == "unhealthy"
    assert "closed" not in db_comp.message.lower()


def test_check_system_health_policies_unavailable_is_degraded(tmp_path: Path) -> None:
    conn = setup_database(tmp_path / "db.sqlite")
    try:
        configure_logging()
        missing_dir = tmp_path / "nonexistent_policies"

        report = check_system_health(
            conn=conn,
            policies_dir=missing_dir,
            gemini_key_configured=True,
        )

        assert report.overall_status == "degraded"
        pol_comp = next(c for c in report.components if c.name == "policies")
        assert pol_comp.status == "degraded"
        assert str(missing_dir) not in pol_comp.message
    finally:
        conn.close()


def test_check_system_health_gemini_missing_is_degraded(tmp_path: Path, monkeypatch) -> None:
    conn = setup_database(tmp_path / "db.sqlite")
    try:
        policies_dir = tmp_path / "policies"
        policies_dir.mkdir()
        (policies_dir / "refunds.md").write_text("# Refunds\n", encoding="utf-8")
        configure_logging()
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        report = check_system_health(conn=conn, policies_dir=policies_dir)

        assert report.overall_status == "degraded"
        gemini_comp = next(c for c in report.components if c.name == "gemini")
        assert gemini_comp.status == "degraded"
    finally:
        conn.close()


def test_check_system_health_logging_uninitialized_is_degraded(tmp_path: Path) -> None:
    conn = setup_database(tmp_path / "db.sqlite")
    app_logger = logging.getLogger("payassist")
    saved_handlers = list(app_logger.handlers)
    try:
        app_logger.handlers.clear()
        policies_dir = tmp_path / "policies"
        policies_dir.mkdir()
        (policies_dir / "refunds.md").write_text("# Refunds\n", encoding="utf-8")

        report = check_system_health(
            conn=conn,
            policies_dir=policies_dir,
            gemini_key_configured=True,
        )

        assert report.overall_status == "degraded"
        log_comp = next(c for c in report.components if c.name == "logging")
        assert log_comp.status == "degraded"
    finally:
        app_logger.handlers[:] = saved_handlers
        conn.close()


def test_check_system_health_unhealthy_overrides_degraded(tmp_path: Path) -> None:
    closed_conn = sqlite3.connect(":memory:")
    closed_conn.close()

    report = check_system_health(
        conn=closed_conn,
        policies_dir=tmp_path / "missing",
        gemini_key_configured=False,
    )

    assert report.overall_status == "unhealthy"


def test_check_system_health_does_not_leak_secrets_or_write_db(
    tmp_path: Path, monkeypatch
) -> None:
    secret_key = "AIzaSySyntheticHealthSecret123456789"
    monkeypatch.setenv("LLM_API_KEY", secret_key)
    conn = setup_database(tmp_path / "db.sqlite")
    try:
        policies_dir = tmp_path / "policies"
        policies_dir.mkdir()
        (policies_dir / "refunds.md").write_text("# Refunds\n", encoding="utf-8")
        configure_logging()

        changes_before = conn.total_changes
        report = check_system_health(conn=conn, policies_dir=policies_dir)
        changes_after = conn.total_changes

        assert changes_after == changes_before
        rendered = " ".join(f"{c.name} {c.status} {c.message}" for c in report.components)
        assert secret_key not in rendered
    finally:
        conn.close()
