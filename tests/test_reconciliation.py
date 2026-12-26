"""Tests for PayAssist R1 & R1.1 core payment reconciliation engine."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.database import (  # noqa: E402
    get_transactions_for_reconciliation,
    setup_database,
)
from payassist.reconciliation import (  # noqa: E402
    MAX_AMOUNT_CENTS,
    MAX_REPORT_BYTES,
    MAX_REPORT_RECORDS,
    ReconciliationInputError,
    SettlementRecord,
    parse_settlement_csv,
    parse_settlement_json,
    reconcile_transactions,
)


@pytest.fixture()
def temp_db(tmp_path: Path) -> sqlite3.Connection:
    conn = setup_database(tmp_path / "recon_test.db")
    yield conn
    conn.close()


def test_parse_valid_csv_and_json_with_decimal_precision_and_formula_neutralization() -> None:
    csv_text = (
        "transaction_id,amount,currency,status,settled_at,merchant,external_ref\n"
        "txn_1006,64.25,usd,SETTLED,2026-12-07T18:10:00Z,=cmd(),ext_1\n"
        "txn-1009,14.95,GBP,settled,2026-12-21T13:10:00+05:30,PageTurn Books,ext_2\n"
    )
    csv_records = parse_settlement_csv(csv_text)
    assert len(csv_records) == 2
    assert csv_records[0].amount_cents == 6425
    assert csv_records[0].currency == "USD"
    assert csv_records[0].status == "settled"
    assert csv_records[0].merchant == "'=cmd()"
    assert csv_records[1].currency == "GBP"

    json_text = json.dumps(
        [
            {
                "transaction_id": "txn_1005",
                "amount": "49.99",
                "amount_cents": 4999,
                "currency": "EUR",
                "status": "settled",
                "settled_at": "2026-12-03T10:15:00Z",
            },
            {
                "transaction_id": "txn_1003",
                "amount_cents": 12900,
                "currency": "USD",
                "status": "refunded",
                "settled_at": "2026-11-12T16:25:00Z",
            },
        ]
    )
    json_records = parse_settlement_json(json_text)
    assert [r.amount_cents for r in json_records] == [4999, 12900]
    assert json_records[0].currency == "EUR"
    assert json_records[1].status == "refunded"


def test_parse_rejects_invalid_amounts_currencies_timestamps_ids_and_csv_errors() -> None:
    base_header = "transaction_id,amount,currency,status,settled_at\n"

    # >2 decimal places
    with pytest.raises(ReconciliationInputError, match="2 decimal"):
        parse_settlement_csv(base_header + "txn_1,12.345,USD,settled,2026-12-01T00:00:00Z\n")

    # Zero, negative, excessive
    for bad_amt in ("0", "-10.00", str(MAX_AMOUNT_CENTS // 100 + 1)):
        with pytest.raises(ReconciliationInputError):
            parse_settlement_csv(
                base_header + f"txn_1,{bad_amt},USD,settled,2026-12-01T00:00:00Z\n"
            )

    # Conflicting amount and amount_cents
    with pytest.raises(ReconciliationInputError, match="Conflicting"):
        parse_settlement_json(
            json.dumps(
                [
                    {
                        "transaction_id": "txn_1",
                        "amount": "10.00",
                        "amount_cents": 9999,
                        "currency": "USD",
                        "status": "settled",
                        "settled_at": "2026-12-01T00:00:00Z",
                    }
                ]
            )
        )

    # Boolean amount_cents in JSON
    with pytest.raises(ReconciliationInputError, match="boolean"):
        parse_settlement_json(
            json.dumps(
                [
                    {
                        "transaction_id": "txn_1",
                        "amount_cents": True,
                        "currency": "USD",
                        "status": "settled",
                        "settled_at": "2026-12-01T00:00:00Z",
                    }
                ]
            )
        )

    # Unsupported ISO 4217 currency & malformed currency
    with pytest.raises(ReconciliationInputError, match="Unsupported currency"):
        parse_settlement_csv(base_header + "txn_1,10.00,XYZ,settled,2026-12-01T00:00:00Z\n")
    with pytest.raises(ReconciliationInputError, match="Unsupported currency"):
        parse_settlement_csv(base_header + "txn_1,10.00,US,settled,2026-12-01T00:00:00Z\n")

    # Invalid status
    with pytest.raises(ReconciliationInputError, match="status"):
        parse_settlement_csv(base_header + "txn_1,10.00,USD,chargeback,2026-12-01T00:00:00Z\n")

    # Timestamps: timezone-naive, invalid, missing
    with pytest.raises(ReconciliationInputError, match="timezone-aware"):
        parse_settlement_csv(base_header + "txn_1,10.00,USD,settled,2026-12-01T00:00:00\n")
    with pytest.raises(ReconciliationInputError, match="ISO 8601"):
        parse_settlement_csv(base_header + "txn_1,10.00,USD,settled,not-a-date\n")
    with pytest.raises(ReconciliationInputError, match="settled_at"):
        parse_settlement_csv(base_header + "txn_1,10.00,USD,settled,\n")

    # Formula-like transaction_id rejected
    for bad_id in ("=cmd()", "+1+1", "-evil", "@sum", "bad id"):
        with pytest.raises(ReconciliationInputError, match="transaction_id"):
            parse_settlement_csv(
                base_header + f"{bad_id},10.00,USD,settled,2026-12-01T00:00:00Z\n"
            )

    # CSV hardening: duplicate headers, missing columns, extra columns, NUL bytes, malformed JSON
    with pytest.raises(ReconciliationInputError, match="duplicate header"):
        parse_settlement_csv("transaction_id,amount,amount,currency,status,settled_at\n")
    with pytest.raises(ReconciliationInputError, match="missing required"):
        parse_settlement_csv("transaction_id,amount\ntxn_1,10.00\n")
    with pytest.raises(ReconciliationInputError, match="extra columns"):
        parse_settlement_csv(base_header + "txn_1,10.00,USD,settled,2026-12-01T00:00:00Z,EXTRA\n")
    with pytest.raises(ReconciliationInputError, match="NUL bytes"):
        parse_settlement_csv(base_header + "txn_1,10.00,USD,settled,2026-12-01T00:00:00Z\x00\n")
    with pytest.raises(ReconciliationInputError, match="Malformed CSV"):
        parse_settlement_csv(base_header + 'txn_1,10.00,USD,settled,"unclosed\n')
    with pytest.raises(ReconciliationInputError, match="Malformed JSON"):
        parse_settlement_json("{bad json")


def test_parse_empty_and_oversized_reports() -> None:
    empty_csv = "transaction_id,amount,currency,status,settled_at\n"
    assert parse_settlement_csv(empty_csv) == []
    assert parse_settlement_json("[]") == []
    assert parse_settlement_json('{"records": []}') == []

    with pytest.raises(ReconciliationInputError, match="empty"):
        parse_settlement_csv("   ")

    oversized = "x" * (MAX_REPORT_BYTES + 1)
    with pytest.raises(ReconciliationInputError, match="maximum size"):
        parse_settlement_json(oversized)

    too_many = [
        {
            "transaction_id": f"txn_{i}",
            "amount_cents": 100,
            "currency": "USD",
            "status": "settled",
            "settled_at": "2026-12-01T00:00:00Z",
        }
        for i in range(MAX_REPORT_RECORDS + 1)
    ]
    with pytest.raises(ReconciliationInputError, match="maximum of"):
        parse_settlement_json(json.dumps(too_many))


def test_reconcile_multi_currency_disables_cross_currency_variance_and_tracks_per_currency(
    temp_db: sqlite3.Connection,
) -> None:
    external = [
        SettlementRecord("txn_1005", 4999, "USD", "settled", "2026-12-03T10:15:00Z"),
        SettlementRecord("txn_1005", 9999, "USD", "settled", "2026-12-03T10:16:00Z"),
        SettlementRecord("txn_1006", 6425, "EUR", "settled", "2026-12-07T18:10:00Z"),
        SettlementRecord("txn_1007", 2199, "USD", "settled", "2026-12-10T02:20:00Z"),
        SettlementRecord("txn_2003", 2750, "USD", "settled", "2026-12-14T19:25:00Z"),
    ]

    report = reconcile_transactions(
        temp_db, account_id=1, external_records=external, year_month="2026-12"
    )
    assert report.summary.counts_by_category == {
        "matched": 1,
        "missing_in_external": 1,
        "missing_in_internal": 1,
        "amount_mismatch": 1,
        "status_mismatch": 1,
        "duplicate_external": 1,
    }
    # Mixed USD + EUR settled records must NOT be summed into a single net_variance_cents.
    assert report.summary.mixed_currencies is True
    assert report.summary.summary_currency is None
    assert report.summary.internal_settled_cents is None
    assert report.summary.external_settled_cents is None
    assert report.summary.net_variance_cents is None
    assert report.summary.totals_by_currency == {
        "EUR": {
            "internal_settled_cents": 0,
            "external_settled_cents": 6425,
            "net_variance_cents": 6425,
        },
        "USD": {
            "internal_settled_cents": 12919,
            "external_settled_cents": 9948,
            "net_variance_cents": -2971,
        },
    }

    by_tx = {(item.transaction_id, item.category): item for item in report.items}
    assert "Currency mismatch" in by_tx[("txn_1006", "amount_mismatch")].detail
    assert ("txn_1008", "missing_in_external") not in by_tx
    assert ("txn_1007", "missing_in_external") not in by_tx


def test_reconcile_same_currency_amount_mismatch_and_all_status_combinations(
    temp_db: sqlite3.Connection,
) -> None:
    # Account 1 in Nov 2026 has:
    # - txn_1001: 4999 USD settled
    # - txn_1002: 1850 USD settled
    # - txn_1003: 12900 USD refunded
    # - txn_1004: 7500 USD failed
    nov_external = [
        # Same-currency numeric amount mismatch (4900 vs 4999)
        SettlementRecord("txn_1001", 4900, "USD", "settled", "2026-11-03T10:15:00Z"),
        # Internal settled vs external refunded -> status_mismatch
        SettlementRecord("txn_1002", 1850, "USD", "refunded", "2026-11-08T08:50:00Z"),
        # Internal refunded omitted -> missing_in_external
    ]
    nov_report = reconcile_transactions(
        temp_db, account_id=1, external_records=nov_external, year_month="2026-11"
    )
    assert nov_report.summary.mixed_currencies is False
    assert nov_report.summary.summary_currency == "USD"
    assert nov_report.summary.counts_by_category["amount_mismatch"] == 1
    assert nov_report.summary.counts_by_category["status_mismatch"] == 1
    assert nov_report.summary.counts_by_category["missing_in_external"] == 1
    assert nov_report.summary.internal_settled_cents == 6849
    assert nov_report.summary.external_settled_cents == 4900
    assert nov_report.summary.net_variance_cents == -1949

    # Test internal refunded vs external settled AND internal pending vs external settled
    dec_nov_external = [
        SettlementRecord("txn_1003", 12900, "USD", "settled", "2026-11-12T16:25:00Z"),
        SettlementRecord("txn_1008", 3200, "USD", "settled", "2026-12-19T21:45:00Z"),
        # Duplicate matched txn_1001 must produce 1 matched + 1 duplicate_external
        SettlementRecord("txn_1001", 4999, "USD", "settled", "2026-11-03T10:15:00Z"),
        SettlementRecord("txn_1001", 4999, "USD", "settled", "2026-11-03T10:16:00Z"),
    ]
    full_report = reconcile_transactions(temp_db, account_id=1, external_records=dec_nov_external)
    assert full_report.summary.counts_by_category["matched"] == 1
    assert full_report.summary.counts_by_category["duplicate_external"] == 1
    assert full_report.summary.counts_by_category["status_mismatch"] == 2


def test_reconciliation_isolates_accounts_and_handles_over_50_transactions(
    temp_db: sqlite3.Connection,
) -> None:
    extra_rows = [
        (
            f"txn_bulk_{i:03d}",
            2,
            1000 + i,
            "USD",
            "settled",
            f"Merchant {i}",
            f"2026-12-{(i % 28) + 1:02d}T12:00:00Z",
            None,
        )
        for i in range(65)
    ]
    with temp_db:
        temp_db.executemany(
            """
            INSERT INTO transactions
                (transaction_id, account_id, amount_cents, currency, status, merchant, timestamp, failure_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            extra_rows,
        )

    acct2_rows = get_transactions_for_reconciliation(temp_db, account_id=2, year_month="2026-12")
    assert len(acct2_rows) == 67

    external = [
        SettlementRecord(
            row["transaction_id"], int(row["amount_cents"]), "USD", "settled", row["timestamp"]
        )
        for row in acct2_rows
        if row["status"] == "settled"
    ]
    external.append(
        SettlementRecord("txn_1005", 4999, "USD", "settled", "2026-12-03T10:15:00Z")
    )

    report = reconcile_transactions(
        temp_db, account_id=2, external_records=external, year_month="2026-12"
    )
    assert report.summary.matched_count == 66
    assert report.summary.counts_by_category["missing_in_internal"] == 1
    assert report.summary.discrepancy_count == 1
    assert report.summary.mixed_currencies is False
    assert report.summary.summary_currency == "USD"
    assert report.summary.net_variance_cents == 4999
