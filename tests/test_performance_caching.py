"""Tests for P2-C Streamlit caching, isolation, and invalidation."""

from __future__ import annotations

from pathlib import Path

from payassist import app as payassist_app
from payassist.database import setup_database


def test_cached_dashboard_data_isolates_accounts_and_months(tmp_path: Path) -> None:
    db_file = tmp_path / "cache_isolation.db"
    conn = setup_database(db_file)
    conn.close()
    payassist_app._cached_dashboard_data.clear()

    acct1_dec = payassist_app._cached_dashboard_data(str(db_file), 1, "2026-12")
    acct2_dec = payassist_app._cached_dashboard_data(str(db_file), 2, "2026-12")
    acct1_nov = payassist_app._cached_dashboard_data(str(db_file), 1, "2026-11")

    assert all(tx["account_id"] == 1 for tx in acct1_dec["recent"])
    assert all(tx["account_id"] == 2 for tx in acct2_dec["recent"])
    assert acct1_dec["spending"] != acct1_nov["spending"] or acct1_nov["spending"]["transaction_count"] == 0


def test_cached_dashboard_data_reflects_mutation_after_invalidation(tmp_path: Path) -> None:
    db_file = tmp_path / "cache_mutation.db"
    conn = setup_database(db_file)
    payassist_app._cached_dashboard_data.clear()

    before = payassist_app._cached_dashboard_data(str(db_file), 1, "2026-12")
    before_total = int(before["spending"]["total_cents"])

    conn.execute(
        """
        INSERT INTO transactions (
            transaction_id, account_id, merchant, amount_cents, currency, status, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ("TXN-CACHE-999", 1, "CacheTestMerchant", 2500, "USD", "settled", "2026-12-20T10:00:00Z"),
    )
    conn.commit()
    conn.close()

    payassist_app._cached_dashboard_data.clear()
    after = payassist_app._cached_dashboard_data(str(db_file), 1, "2026-12")
    assert int(after["spending"]["total_cents"]) == before_total + 2500


def test_cached_system_health_reuses_and_keys_on_gemini_ready(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "health_cache.db"
    conn = setup_database(db_file)
    conn.close()

    calls = 0

    def fake_health(*, db_path=None, gemini_key_configured=None):
        nonlocal calls
        calls += 1
        from payassist.health import ComponentHealth, SystemHealth

        return SystemHealth(
            overall_status="healthy" if gemini_key_configured else "degraded",
            components=(
                ComponentHealth("database", "healthy", "ok"),
                ComponentHealth("policies", "healthy", "ok"),
                ComponentHealth(
                    "gemini",
                    "healthy" if gemini_key_configured else "degraded",
                    "ok",
                ),
                ComponentHealth("logging", "healthy", "ok"),
            ),
        )

    monkeypatch.setattr(payassist_app, "check_system_health", fake_health)
    payassist_app._cached_system_health.clear()

    r1 = payassist_app._cached_system_health(str(db_file), True)
    r2 = payassist_app._cached_system_health(str(db_file), True)
    r3 = payassist_app._cached_system_health(str(db_file), False)

    assert calls == 2
    assert r1["overall_status"] == "healthy"
    assert r2 == r1
    assert r3["overall_status"] == "degraded"
