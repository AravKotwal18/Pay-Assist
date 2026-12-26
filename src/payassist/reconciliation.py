"""Deterministic payment reconciliation engine for PayAssist.

Compares internal SQLite transaction records (scoped to a single ``account_id``)
against an untrusted external settlement report (CSV or JSON). All monetary
calculations use ``decimal.Decimal`` for parsing and integer minor units (cents)
for comparisons and totals—never floating-point arithmetic.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from payassist.database import get_transactions_for_reconciliation
from payassist.logging_config import get_logger

MAX_REPORT_BYTES = 1_048_576  # 1 MiB
MAX_REPORT_RECORDS = 5_000
MAX_AMOUNT_CENTS = 100_000_000  # $1,000,000.00 upper bound per transaction
logger = get_logger(__name__)

# Explicit ISO 4217 allowlist of supported currencies (PayAssist uses USD by default).
SUPPORTED_CURRENCIES = frozenset({"USD", "EUR", "GBP", "CAD", "AUD", "INR", "CHF", "SGD"})

VALID_EXTERNAL_STATUSES = frozenset({"settled", "refunded", "pending", "failed"})
RECONCILIATION_CATEGORIES: tuple[str, ...] = (
    "matched",
    "missing_in_external",
    "missing_in_internal",
    "amount_mismatch",
    "status_mismatch",
    "duplicate_external",
)

# Explicit internal -> compatible external status mapping.
STATUS_COMPATIBILITY: dict[str, frozenset[str]] = {
    "settled": frozenset({"settled"}),
    "refunded": frozenset({"refunded"}),
    "pending": frozenset({"pending"}),
    "failed": frozenset({"failed"}),
}

_TX_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class ReconciliationInputError(ValueError):
    """Raised when an external settlement report fails validation or parsing."""


@dataclass(frozen=True)
class SettlementRecord:
    """Validated external settlement record using integer minor units."""

    transaction_id: str
    amount_cents: int
    currency: str
    status: str
    settled_at: str
    external_ref: str | None = None
    merchant: str | None = None


@dataclass(frozen=True)
class ReconciliationItem:
    """Single matched or discrepant record produced by reconciliation."""

    category: str
    transaction_id: str
    internal_amount_cents: int | None
    external_amount_cents: int | None
    internal_currency: str | None
    external_currency: str | None
    internal_status: str | None
    external_status: str | None
    detail: str


@dataclass(frozen=True)
class ReconciliationSummary:
    """Aggregate counts and integer minor-unit totals for a reconciliation run.

    When multiple currencies are present among settled records, ``mixed_currencies``
    is ``True`` and aggregate single-currency fields (``summary_currency``,
    ``internal_settled_cents``, ``external_settled_cents``, ``net_variance_cents``)
    are ``None`` so cross-currency amounts are never summed together. Per-currency
    totals are always provided in ``totals_by_currency``.
    """

    account_id: int
    total_internal: int
    total_external: int
    matched_count: int
    discrepancy_count: int
    counts_by_category: dict[str, int]
    summary_currency: str | None
    mixed_currencies: bool
    internal_settled_cents: int | None
    external_settled_cents: int | None
    net_variance_cents: int | None
    totals_by_currency: dict[str, dict[str, int]]


@dataclass(frozen=True)
class ReconciliationReport:
    """Complete deterministic reconciliation output."""

    summary: ReconciliationSummary
    items: tuple[ReconciliationItem, ...]


def _validate_raw_payload(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        raise ReconciliationInputError("Settlement report payload must be a string.")
    if len(raw_text.encode("utf-8")) > MAX_REPORT_BYTES:
        raise ReconciliationInputError(
            f"Settlement report exceeds maximum size of {MAX_REPORT_BYTES} bytes."
        )
    if not raw_text.strip():
        raise ReconciliationInputError("Settlement report payload must not be empty.")
    if "\x00" in raw_text:
        raise ReconciliationInputError("Settlement report contains invalid NUL bytes.")
    return raw_text


def _sanitize_untrusted_text(value: Any, max_len: int = 120) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    cleaned = value.strip()[:max_len]
    if not cleaned:
        return None
    # Neutralize spreadsheet formula prefixes from untrusted external reports.
    if cleaned[0] in _FORMULA_PREFIXES:
        cleaned = "'" + cleaned
    return cleaned


def _validate_transaction_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ReconciliationInputError("Missing or invalid 'transaction_id' in settlement record.")
    cleaned = raw.strip()
    if cleaned[0] in _FORMULA_PREFIXES:
        raise ReconciliationInputError(
            "transaction_id must not start with spreadsheet formula characters."
        )
    if not _TX_ID_RE.match(cleaned):
        raise ReconciliationInputError(
            "transaction_id must be 1-64 characters using letters, digits, '_' or '-'."
        )
    return cleaned


def _validate_settled_at(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ReconciliationInputError("Missing or invalid 'settled_at' in settlement record.")
    cleaned = raw.strip()
    if len(cleaned) > 64:
        raise ReconciliationInputError("Field 'settled_at' exceeds maximum length of 64.")
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        raise ReconciliationInputError(
            "settled_at must be a valid ISO 8601 timestamp."
        ) from None
    if dt.tzinfo is None:
        raise ReconciliationInputError(
            "settled_at must be timezone-aware (include offset or trailing 'Z')."
        )
    return cleaned


def _parse_int_cents(raw_cents: Any) -> int:
    if isinstance(raw_cents, bool):
        raise ReconciliationInputError("amount_cents must be an integer, not a boolean.")
    if isinstance(raw_cents, int):
        return raw_cents
    if isinstance(raw_cents, str) and re.fullmatch(r"[+-]?\d+", raw_cents.strip()):
        return int(raw_cents.strip())
    raise ReconciliationInputError("amount_cents must be a valid integer.")


def _parse_decimal_cents(raw_amount: Any) -> int:
    if isinstance(raw_amount, bool) or isinstance(raw_amount, float):
        raise ReconciliationInputError("amount must be a decimal string or exact number.")
    try:
        dec = raw_amount if isinstance(raw_amount, Decimal) else Decimal(str(raw_amount).strip())
    except InvalidOperation:
        raise ReconciliationInputError("amount is not a valid decimal value.") from None
    if not dec.is_finite():
        raise ReconciliationInputError("amount must be a finite decimal value.")
    exponent = dec.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -2:
        raise ReconciliationInputError("amount cannot have more than 2 decimal places.")
    return int((dec * 100).to_integral_exact())


def _parse_amount_cents(record: dict[str, Any]) -> int:
    """Parse ``amount_cents`` or decimal ``amount`` into positive integer minor units."""
    has_cents = "amount_cents" in record and record["amount_cents"] not in (None, "")
    has_amount = "amount" in record and record["amount"] not in (None, "")

    if has_cents and has_amount:
        cents = _parse_int_cents(record["amount_cents"])
        dec_cents = _parse_decimal_cents(record["amount"])
        if cents != dec_cents:
            raise ReconciliationInputError(
                "Conflicting 'amount' and 'amount_cents' values in settlement record."
            )
    elif has_cents:
        cents = _parse_int_cents(record["amount_cents"])
    elif has_amount:
        cents = _parse_decimal_cents(record["amount"])
    else:
        raise ReconciliationInputError("Settlement record must include 'amount' or 'amount_cents'.")

    if cents <= 0:
        raise ReconciliationInputError("Settlement amount must be greater than zero.")
    if cents > MAX_AMOUNT_CENTS:
        raise ReconciliationInputError(
            f"Settlement amount exceeds maximum allowed limit ({MAX_AMOUNT_CENTS} cents)."
        )
    return cents


def _normalize_currency(raw_currency: Any) -> str:
    if not isinstance(raw_currency, str):
        raise ReconciliationInputError("currency must be a supported ISO 4217 code.")
    code = raw_currency.strip().upper()
    if code not in SUPPORTED_CURRENCIES:
        raise ReconciliationInputError(f"Unsupported currency code: '{code}'.")
    return code


def _normalize_status(raw_status: Any) -> str:
    if not isinstance(raw_status, str):
        raise ReconciliationInputError("status must be a string.")
    status = raw_status.strip().lower()
    if status not in VALID_EXTERNAL_STATUSES:
        raise ReconciliationInputError(f"Unsupported external settlement status: '{status}'.")
    return status


def _validate_record(raw: Any) -> SettlementRecord:
    if not isinstance(raw, dict):
        raise ReconciliationInputError("Each settlement record must be an object/row.")
    tx_id = _validate_transaction_id(raw.get("transaction_id"))
    amount_cents = _parse_amount_cents(raw)
    currency = _normalize_currency(raw.get("currency"))
    status = _normalize_status(raw.get("status"))
    settled_at = _validate_settled_at(raw.get("settled_at"))
    external_ref = _sanitize_untrusted_text(raw.get("external_ref"), max_len=64)
    merchant = _sanitize_untrusted_text(raw.get("merchant"), max_len=120)
    return SettlementRecord(
        transaction_id=tx_id,
        amount_cents=amount_cents,
        currency=currency,
        status=status,
        settled_at=settled_at,
        external_ref=external_ref,
        merchant=merchant,
    )


def parse_settlement_csv(raw_csv: str) -> list[SettlementRecord]:
    """Parse and validate a CSV external settlement report into ``SettlementRecord`` items."""
    text = _validate_raw_payload(raw_csv)
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        if reader.fieldnames is None:
            raise ReconciliationInputError("CSV settlement report is missing a header row.")

        normalized_headers = [h.strip() if isinstance(h, str) else "" for h in reader.fieldnames]
        if any(not h for h in normalized_headers):
            raise ReconciliationInputError("CSV settlement report contains an empty header name.")
        if len(normalized_headers) != len(set(normalized_headers)):
            raise ReconciliationInputError(
                "CSV settlement report contains duplicate header names."
            )
        reader.fieldnames = normalized_headers

        required = {"transaction_id", "currency", "status", "settled_at"}
        header_set = set(normalized_headers)
        missing = sorted(required - header_set)
        if missing:
            raise ReconciliationInputError(
                f"CSV settlement report is missing required column(s): {', '.join(missing)}."
            )
        if "amount" not in header_set and "amount_cents" not in header_set:
            raise ReconciliationInputError(
                "CSV settlement report must include 'amount' or 'amount_cents'."
            )

        records: list[SettlementRecord] = []
        for row in reader:
            if None in row:
                raise ReconciliationInputError("Malformed CSV row: extra columns detected.")
            if len(records) >= MAX_REPORT_RECORDS:
                raise ReconciliationInputError(
                    f"Settlement report exceeds maximum of {MAX_REPORT_RECORDS} records."
                )
            records.append(_validate_record(row))
    except csv.Error:
        logger.warning("Failed to parse CSV settlement report (reason=csv_error)")
        raise ReconciliationInputError("Malformed CSV in settlement report.") from None
    return records


def parse_settlement_json(raw_json: str) -> list[SettlementRecord]:
    """Parse and validate a JSON external settlement report into ``SettlementRecord`` items."""
    text = _validate_raw_payload(raw_json)
    try:
        parsed = json.loads(text, parse_float=Decimal)
    except json.JSONDecodeError:
        logger.warning("Failed to parse JSON settlement report (reason=json_decode_error)")
        raise ReconciliationInputError("Malformed JSON in settlement report.") from None

    if isinstance(parsed, dict):
        raw_items = parsed.get("records")
        if not isinstance(raw_items, list):
            raise ReconciliationInputError(
                "JSON object settlement report must contain a 'records' list."
            )
    elif isinstance(parsed, list):
        raw_items = parsed
    else:
        raise ReconciliationInputError(
            "JSON settlement report must be a list or object with 'records'."
        )

    if len(raw_items) > MAX_REPORT_RECORDS:
        raise ReconciliationInputError(
            f"Settlement report exceeds maximum of {MAX_REPORT_RECORDS} records."
        )
    return [_validate_record(item) for item in raw_items]


def _compute_currency_totals(
    internal_rows: list[dict[str, Any]],
    seen_external: dict[str, SettlementRecord],
) -> tuple[str | None, bool, int | None, int | None, int | None, dict[str, dict[str, int]]]:
    internal_by_ccy: dict[str, int] = {}
    external_by_ccy: dict[str, int] = {}

    for row in internal_rows:
        if row["status"] == "settled":
            ccy = str(row["currency"])
            internal_by_ccy[ccy] = internal_by_ccy.get(ccy, 0) + int(row["amount_cents"])

    for rec in seen_external.values():
        if rec.status == "settled":
            ccy = rec.currency
            external_by_ccy[ccy] = external_by_ccy.get(ccy, 0) + rec.amount_cents

    all_currencies = sorted(set(internal_by_ccy) | set(external_by_ccy))
    totals_by_currency: dict[str, dict[str, int]] = {}
    for ccy in all_currencies:
        int_cents = internal_by_ccy.get(ccy, 0)
        ext_cents = external_by_ccy.get(ccy, 0)
        totals_by_currency[ccy] = {
            "internal_settled_cents": int_cents,
            "external_settled_cents": ext_cents,
            "net_variance_cents": ext_cents - int_cents,
        }

    if len(all_currencies) > 1:
        return None, True, None, None, None, totals_by_currency
    if len(all_currencies) == 1:
        only_ccy = all_currencies[0]
        entry = totals_by_currency[only_ccy]
        return (
            only_ccy,
            False,
            entry["internal_settled_cents"],
            entry["external_settled_cents"],
            entry["net_variance_cents"],
            totals_by_currency,
        )
    return None, False, 0, 0, 0, totals_by_currency


def reconcile_transactions(
    conn: sqlite3.Connection,
    account_id: int,
    external_records: list[SettlementRecord],
    year_month: str | None = None,
) -> ReconciliationReport:
    """Compare internal account transactions against external settlement records.

    Rules:
    - Strictly scoped to ``account_id``.
    - One-to-one matching by ``transaction_id``; extra external occurrences are
      recorded as ``duplicate_external`` without overwriting the first record.
    - Internal ``settled`` and ``refunded`` transactions absent from the external
      report are flagged as ``missing_in_external``; internal ``failed`` or
      ``pending`` transactions absent from the settlement report are not flagged
      as missing settlements, though if present in the external report with an
      incompatible status they are flagged as ``status_mismatch``.
    """
    internal_rows = get_transactions_for_reconciliation(
        conn, account_id=account_id, year_month=year_month
    )
    internal_by_id: dict[str, dict[str, Any]] = {
        str(row["transaction_id"]): row for row in internal_rows
    }

    items: list[ReconciliationItem] = []
    seen_external: dict[str, SettlementRecord] = {}

    for ext in external_records:
        if ext.transaction_id in seen_external:
            items.append(
                ReconciliationItem(
                    category="duplicate_external",
                    transaction_id=ext.transaction_id,
                    internal_amount_cents=(
                        int(internal_by_id[ext.transaction_id]["amount_cents"])
                        if ext.transaction_id in internal_by_id
                        else None
                    ),
                    external_amount_cents=ext.amount_cents,
                    internal_currency=(
                        str(internal_by_id[ext.transaction_id]["currency"])
                        if ext.transaction_id in internal_by_id
                        else None
                    ),
                    external_currency=ext.currency,
                    internal_status=(
                        str(internal_by_id[ext.transaction_id]["status"])
                        if ext.transaction_id in internal_by_id
                        else None
                    ),
                    external_status=ext.status,
                    detail="Duplicate transaction_id in external settlement report.",
                )
            )
            continue

        seen_external[ext.transaction_id] = ext
        internal_tx = internal_by_id.get(ext.transaction_id)

        if internal_tx is None:
            items.append(
                ReconciliationItem(
                    category="missing_in_internal",
                    transaction_id=ext.transaction_id,
                    internal_amount_cents=None,
                    external_amount_cents=ext.amount_cents,
                    internal_currency=None,
                    external_currency=ext.currency,
                    internal_status=None,
                    external_status=ext.status,
                    detail="External settlement record not found for this account.",
                )
            )
            continue

        int_amount = int(internal_tx["amount_cents"])
        int_currency = str(internal_tx["currency"])
        int_status = str(internal_tx["status"])

        if ext.currency != int_currency or ext.amount_cents != int_amount:
            detail = (
                f"Currency mismatch ({int_currency} vs {ext.currency})."
                if ext.currency != int_currency
                else f"Amount mismatch ({int_amount} vs {ext.amount_cents} cents)."
            )
            items.append(
                ReconciliationItem(
                    category="amount_mismatch",
                    transaction_id=ext.transaction_id,
                    internal_amount_cents=int_amount,
                    external_amount_cents=ext.amount_cents,
                    internal_currency=int_currency,
                    external_currency=ext.currency,
                    internal_status=int_status,
                    external_status=ext.status,
                    detail=detail,
                )
            )
            continue

        compatible_statuses = STATUS_COMPATIBILITY.get(int_status, frozenset())
        if ext.status not in compatible_statuses:
            items.append(
                ReconciliationItem(
                    category="status_mismatch",
                    transaction_id=ext.transaction_id,
                    internal_amount_cents=int_amount,
                    external_amount_cents=ext.amount_cents,
                    internal_currency=int_currency,
                    external_currency=ext.currency,
                    internal_status=int_status,
                    external_status=ext.status,
                    detail=f"Status mismatch (internal '{int_status}' vs external '{ext.status}').",
                )
            )
            continue

        items.append(
            ReconciliationItem(
                category="matched",
                transaction_id=ext.transaction_id,
                internal_amount_cents=int_amount,
                external_amount_cents=ext.amount_cents,
                internal_currency=int_currency,
                external_currency=ext.currency,
                internal_status=int_status,
                external_status=ext.status,
                detail="Matched.",
            )
        )

    for tx_id, internal_tx in internal_by_id.items():
        if tx_id in seen_external:
            continue
        int_status = str(internal_tx["status"])
        if int_status in ("settled", "refunded"):
            items.append(
                ReconciliationItem(
                    category="missing_in_external",
                    transaction_id=tx_id,
                    internal_amount_cents=int(internal_tx["amount_cents"]),
                    external_amount_cents=None,
                    internal_currency=str(internal_tx["currency"]),
                    external_currency=None,
                    internal_status=int_status,
                    external_status=None,
                    detail=f"Internal '{int_status}' transaction missing from external report.",
                )
            )

    counts: dict[str, int] = {cat: 0 for cat in RECONCILIATION_CATEGORIES}
    for item in items:
        counts[item.category] += 1

    (
        summary_currency,
        mixed_currencies,
        internal_settled_cents,
        external_settled_cents,
        net_variance_cents,
        totals_by_currency,
    ) = _compute_currency_totals(internal_rows, seen_external)

    summary = ReconciliationSummary(
        account_id=account_id,
        total_internal=len(internal_rows),
        total_external=len(external_records),
        matched_count=counts["matched"],
        discrepancy_count=len(items) - counts["matched"],
        counts_by_category=counts,
        summary_currency=summary_currency,
        mixed_currencies=mixed_currencies,
        internal_settled_cents=internal_settled_cents,
        external_settled_cents=external_settled_cents,
        net_variance_cents=net_variance_cents,
        totals_by_currency=totals_by_currency,
    )
    return ReconciliationReport(summary=summary, items=tuple(items))
