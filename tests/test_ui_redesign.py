"""Focused UI regression tests for PayAssist Milestone U1 redesign."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.app import (  # noqa: E402
    _build_spending_trend_rows,
    _build_status_distribution_rows,
)


def test_streamlit_config_uses_dark_fintech_palette() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    assert cfg_path.is_file()
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    theme = cfg["theme"]
    assert theme["base"] == "dark"
    assert theme["backgroundColor"] == "#101820"
    assert theme["secondaryBackgroundColor"] == "#1C2933"
    assert theme["primaryColor"] == "#16A36A"
    assert theme["textColor"] == "#F5F7FA"


def test_chart_aggregations_use_only_real_transactions() -> None:
    sample = [
        {"status": "settled", "timestamp": "2026-12-07T10:00:00Z", "amount_cents": 6425},
        {"status": "settled", "timestamp": "2026-12-03T10:00:00Z", "amount_cents": 4999},
        {"status": "settled", "timestamp": "2026-12-07T12:00:00Z", "amount_cents": 1000},
        {"status": "failed", "timestamp": "2026-12-10T10:00:00Z", "amount_cents": 2199},
        {"status": "pending", "timestamp": "2026-12-19T10:00:00Z", "amount_cents": 3200},
    ]

    trend = _build_spending_trend_rows(sample)
    assert trend == [
        {"Date": "2026-12-03", "Settled Spending ($)": 49.99},
        {"Date": "2026-12-07", "Settled Spending ($)": 74.25},
    ]

    dist = _build_status_distribution_rows(sample)
    assert dist == [
        {"Status": "settled", "Count": 3},
        {"Status": "failed", "Count": 1},
        {"Status": "pending", "Count": 1},
    ]

    assert _build_spending_trend_rows([]) == []
    assert _build_status_distribution_rows([]) == []

    # Month-scoped trend formats short MM-DD labels and excludes other months.
    mixed = [
        {"status": "settled", "timestamp": "2026-11-08T10:00:00Z", "amount_cents": 1850},
        {"status": "settled", "timestamp": "2026-12-03T10:00:00Z", "amount_cents": 4999},
    ]
    assert _build_spending_trend_rows(mixed, year_month="2026-12") == [
        {"Date": "12-03", "Settled Spending ($)": 49.99},
    ]


def test_overview_dashboard_renders_kpis_charts_and_tables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "u1_overview.db"))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    # Three KPI cards on Overview.
    assert [m.label for m in at.metric] == [
        "Settled Spending (2026-12)",
        "Settled Transactions",
        "Failed Payments",
    ]
    assert at.metric[0].value == "$129.19 USD"
    assert at.metric[1].value == "3"
    assert at.metric[2].value == "2"

    # Two charts (line_chart + bar_chart) and two dataframes (recent + failed).
    assert len(at.get("vega_lite_chart")) == 2
    assert len(at.dataframe) == 2

    # Switch to David Patel (account 2) and verify KPIs update cleanly.
    at.sidebar.selectbox[0].select("David Patel (david.patel@example.com)").run(timeout=15)
    assert not at.exception
    assert at.metric[0].value == "$27.50 USD"
    assert at.metric[1].value == "1"
    assert at.metric[2].value == "1"
