"""UI tests for PayAssist R2 Payment Reconciliation tab."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.app import (  # noqa: E402
    _export_reconciliation_csv,
    _export_reconciliation_json,
    _format_reconciliation_rows,
)
from payassist.database import get_transactions_for_reconciliation, setup_database  # noqa: E402
from payassist.reconciliation import (  # noqa: E402
    MAX_REPORT_BYTES,
    ReconciliationItem,
    ReconciliationReport,
    ReconciliationSummary,
    parse_settlement_csv,
    parse_settlement_json,
)


class _FakeUploadedFile:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_reconciliation_tab_renders_loads_sample_reconciles_filters_and_isolates_accounts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "recon_ui.db"
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 6
    assert at.button(key="recon_run_1").disabled is True
    assert "recon_report_1" not in at.session_state

    # Load built-in synthetic sample -> still not reconciled until Reconcile is clicked.
    at.button(key="recon_sample_btn_1").click().run(timeout=15)
    assert not at.exception
    assert "recon_source_1" in at.session_state
    assert "recon_report_1" not in at.session_state
    assert at.button(key="recon_run_1").disabled is False

    # Execute reconciliation.
    at.button(key="recon_run_1").click().run(timeout=15)
    assert not at.exception
    report = at.session_state["recon_report_1"]
    assert isinstance(report, ReconciliationReport)
    assert report.summary.account_id == 1
    assert report.summary.matched_count == 1
    assert report.summary.discrepancy_count == 5

    # Filter by category -> matched shows 1 row.
    at.selectbox(key="recon_filter_1").set_value("matched").run(timeout=15)
    assert not at.exception
    assert len(_format_reconciliation_rows(report, "matched")) == 1

    # Switch to Account 2 -> clears Account 1 reconciliation state.
    at.sidebar.selectbox[0].set_value(2).run(timeout=15)
    assert not at.exception
    assert "recon_source_1" not in at.session_state
    assert "recon_report_1" not in at.session_state

    # Verify internal DB transactions were never mutated.
    conn = setup_database(db_path)
    try:
        acct1_txs = get_transactions_for_reconciliation(conn, account_id=1, year_month="2026-12")
        assert len(acct1_txs) == 5
    finally:
        conn.close()


def test_reconciliation_ui_displays_mixed_currency_warning_and_separate_totals(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "recon_mixed.db"
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)

    # Inject a parsed mixed-currency (USD + EUR) settlement source into session_state.
    eur_json = json.dumps(
        [
            {
                "transaction_id": "txn_1006",
                "amount": "64.25",
                "currency": "EUR",
                "status": "settled",
                "settled_at": "2026-12-07T18:10:00Z",
            }
        ]
    )
    records = parse_settlement_json(eur_json)
    at.session_state["recon_source_1"] = {"filename": "eur_report.json", "records": records}
    at.run(timeout=15)
    at.button(key="recon_run_1").click().run(timeout=15)
    assert not at.exception
    assert any("Mixed currencies detected" in w.value for w in at.warning)
    metric_labels = [m.label for m in at.metric]
    assert "EUR Internal Settled" in metric_labels
    assert "USD Internal Settled" in metric_labels


def test_reconciliation_csv_and_json_exports_neutralize_formulas() -> None:
    summary = ReconciliationSummary(
        account_id=1,
        total_internal=1,
        total_external=1,
        matched_count=0,
        discrepancy_count=1,
        counts_by_category={
            "matched": 0,
            "missing_in_external": 0,
            "missing_in_internal": 1,
            "amount_mismatch": 0,
            "status_mismatch": 0,
            "duplicate_external": 0,
        },
        summary_currency="USD",
        mixed_currencies=False,
        internal_settled_cents=0,
        external_settled_cents=1000,
        net_variance_cents=1000,
        totals_by_currency={
            "USD": {
                "internal_settled_cents": 0,
                "external_settled_cents": 1000,
                "net_variance_cents": 1000,
            }
        },
    )
    item = ReconciliationItem(
        category="missing_in_internal",
        transaction_id="txn_ext_1",
        internal_amount_cents=None,
        external_amount_cents=1000,
        internal_currency=None,
        external_currency="USD",
        internal_status=None,
        external_status="settled",
        detail="=HYPERLINK(\"http://evil.example\")",
    )
    report = ReconciliationReport(summary=summary, items=(item,))

    csv_out = _export_reconciliation_csv(report)
    assert "'=HYPERLINK" in csv_out

    json_out = json.loads(_export_reconciliation_json(report))
    assert json_out["summary"]["account_id"] == 1
    assert json_out["items"][0]["transaction_id"] == "txn_ext_1"

    # Also verify CSV parser helper works identically on UI sample
    csv_parsed = parse_settlement_csv(
        "transaction_id,amount,currency,status,settled_at\n"
        "txn_1005,49.99,USD,settled,2026-12-03T10:15:00Z\n"
    )
    assert len(csv_parsed) == 1


def test_upload_replacement_invalid_upload_and_sample_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "recon_upload_state.db"
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    current_upload: list[_FakeUploadedFile | None] = [
        _FakeUploadedFile(
            "batch_a.csv",
            b"transaction_id,amount,currency,status,settled_at\n"
            b"txn_1005,49.99,USD,settled,2026-12-03T10:15:00Z\n",
        )
    ]
    monkeypatch.setattr(
        "streamlit.delta_generator.DeltaGenerator.file_uploader",
        lambda *_a, **_kw: current_upload[0],
    )

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception
    assert at.session_state["recon_source_1"]["filename"] == "batch_a.csv"

    # Reconcile batch A.
    at.button(key="recon_run_1").click().run(timeout=15)
    assert at.session_state["recon_report_1"].summary.matched_count == 1

    # Changing only the discrepancy filter preserves the report.
    at.selectbox(key="recon_filter_1").set_value("matched").run(timeout=15)
    assert "recon_report_1" in at.session_state
    assert at.session_state["recon_report_1"].summary.matched_count == 1

    # 1. Uploading a different valid file invalidates the previous report immediately.
    current_upload[0] = _FakeUploadedFile(
        "batch_b.json",
        json.dumps(
            [
                {
                    "transaction_id": "txn_1006",
                    "amount": "64.25",
                    "currency": "USD",
                    "status": "settled",
                    "settled_at": "2026-12-07T18:10:00Z",
                }
            ]
        ).encode("utf-8"),
    )
    at.run(timeout=15)
    assert at.session_state["recon_source_1"]["filename"] == "batch_b.json"
    assert "recon_report_1" not in at.session_state

    # Reconcile batch B.
    at.button(key="recon_run_1").click().run(timeout=15)
    assert "recon_report_1" in at.session_state

    # 2. Loading sample while batch_b.json is still attached keeps sample active across Reconcile.
    at.button(key="recon_sample_btn_1").click().run(timeout=15)
    assert at.session_state["recon_source_1"]["filename"] == "sample_settlement_acct_1.csv"
    assert "recon_report_1" not in at.session_state

    at.button(key="recon_run_1").click().run(timeout=15)
    assert at.session_state["recon_source_1"]["filename"] == "sample_settlement_acct_1.csv"
    assert at.session_state["recon_report_1"].summary.discrepancy_count == 5

    # 3. Uploading an invalid CSV invalidates previous report and displays controlled error.
    current_upload[0] = _FakeUploadedFile("bad.csv", b"transaction_id,amount\ntxn_1,10.00\n")
    at.run(timeout=15)
    assert "recon_report_1" not in at.session_state
    assert "recon_source_1" not in at.session_state
    assert any("missing required column" in e.value.lower() for e in at.error)


def test_upload_rejects_non_utf8_and_oversized_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "recon_upload_err.db"))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    current_upload: list[_FakeUploadedFile | None] = [
        _FakeUploadedFile("bad_utf8.csv", b"\xff\xfe\x00\x00invalid")
    ]
    monkeypatch.setattr(
        "streamlit.delta_generator.DeltaGenerator.file_uploader",
        lambda *_a, **_kw: current_upload[0],
    )

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception
    assert any("utf-8" in e.value.lower() for e in at.error)

    current_upload[0] = _FakeUploadedFile("huge.csv", b"a" * (MAX_REPORT_BYTES + 1))
    at.run(timeout=15)
    assert not at.exception
    assert any("maximum allowed size" in e.value.lower() for e in at.error)


def test_month_scope_change_invalidates_stale_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "recon_scope.db"))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)

    at.button(key="recon_sample_btn_1").click().run(timeout=15)
    at.button(key="recon_run_1").click().run(timeout=15)
    assert "recon_report_1" in at.session_state

    # Unchecking month scope invalidates previous report.
    at.checkbox(key="recon_scope_month_1").uncheck().run(timeout=15)
    assert "recon_report_1" not in at.session_state
    assert any("month scope changed" in i.value.lower() for i in at.info)

    # Re-reconcile all months, then change sidebar year_month with scope checked -> invalidates.
    at.checkbox(key="recon_scope_month_1").check().run(timeout=15)
    at.button(key="recon_run_1").click().run(timeout=15)
    assert "recon_report_1" in at.session_state

    at.sidebar.text_input[0].set_value("2026-11").run(timeout=15)
    assert "recon_report_1" not in at.session_state
