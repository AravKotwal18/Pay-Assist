"""Retrieval evaluation suite for PayAssist's local Markdown RAG (P3).

Evaluates ``search_policies()`` across exact questions, synonyms/paraphrases,
refund eligibility, failed payments, transaction reversals, settlement/processing,
ambiguous queries, and out-of-scope questions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist.policies import search_policies  # noqa: E402

IN_SCOPE_EVAL_CASES: list[tuple[str, str, set[tuple[str, str]]]] = [
    (
        "exact_refund_window",
        "How many days is the standard refund window?",
        {("refunds.md", "Standard Refund Window")},
    ),
    (
        "exact_dispute_timeline",
        "How long does a dispute investigation take?",
        {("disputes.md", "Investigation Timeline")},
    ),
    (
        "exact_card_expired",
        "Why did card_expired fail?",
        {("failed_payments.md", "Common Failure Reasons")},
    ),
    (
        "paraphrase_money_back",
        "Can I get my money back for a purchase?",
        {("refunds.md", "Standard Refund Window"), ("refunds.md", "Eligible Transaction Statuses")},
    ),
    (
        "synonym_reimbursement",
        "How do I get a reimbursement?",
        {("refunds.md", "Standard Refund Window"), ("refunds.md", "Refund Processing Time")},
    ),
    (
        "paraphrase_billed_twice",
        "I was billed twice for the same order",
        {("disputes.md", "Unrecognized or Duplicate Charges")},
    ),
    (
        "paraphrase_low_balance",
        "My payment was declined because my balance is too low",
        {("failed_payments.md", "Common Failure Reasons")},
    ),
    (
        "refund_pending_auth",
        "Can I refund a pending authorization?",
        {("refunds.md", "Eligible Transaction Statuses")},
    ),
    (
        "failed_retry",
        "Will I be charged for a failed payment and can I try again?",
        {("failed_payments.md", "Retrying Failed Payments")},
    ),
    (
        "reversal_unauthorized",
        "How do I reverse an unauthorized transaction?",
        {("disputes.md", "Unrecognized or Duplicate Charges")},
    ),
    (
        "processing_bank_arrival",
        "How long until a refund arrives in my bank account?",
        {("refunds.md", "Refund Processing Time")},
    ),
    (
        "settlement_unsettled_hold",
        "Why cannot an unsettled hold be refunded yet?",
        {("refunds.md", "Eligible Transaction Statuses")},
    ),
    (
        "ambiguous_30_days",
        "30 days",
        {("refunds.md", "Standard Refund Window"), ("disputes.md", "Investigation Timeline")},
    ),
    (
        "ambiguous_suspected_fraud",
        "suspected_fraud",
        {("disputes.md", "Suspected Fraud"), ("failed_payments.md", "Common Failure Reasons")},
    ),
]

OUT_OF_SCOPE_EVAL_CASES: list[tuple[str, str]] = [
    ("oos_crypto", "What are your cryptocurrency staking rewards?"),
    ("oos_wire_transfer", "Do you offer international wire transfer fee waivers?"),
]


@pytest.mark.parametrize(
    ("case_name", "query", "expected_sections"),
    IN_SCOPE_EVAL_CASES,
    ids=[c[0] for c in IN_SCOPE_EVAL_CASES],
)
def test_rag_retrieves_expected_section_in_top_3(
    case_name: str,
    query: str,
    expected_sections: set[tuple[str, str]],
) -> None:
    matches = search_policies(query, top_k=3)
    retrieved = {(m.source, m.section) for m in matches}
    assert retrieved & expected_sections, (
        f"{case_name}: expected one of {expected_sections}, got {retrieved}"
    )


@pytest.mark.parametrize(
    ("case_name", "query"),
    OUT_OF_SCOPE_EVAL_CASES,
    ids=[c[0] for c in OUT_OF_SCOPE_EVAL_CASES],
)
def test_rag_returns_no_false_positives_for_out_of_scope_queries(
    case_name: str,
    query: str,
) -> None:
    matches = search_policies(query, top_k=3)
    assert matches == [], f"{case_name}: unexpected matches {matches}"
