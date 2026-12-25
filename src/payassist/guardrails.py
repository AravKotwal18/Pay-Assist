"""Lightweight, deterministic safety guardrails for PayAssist.

These checks act as a transparent first line of defense alongside the deeper
structural protections already built into the database and tool layers
(parameterized SQL, ``account_id`` scoping, and explicit write confirmation).
"""

from __future__ import annotations

import re

MAX_MESSAGE_LENGTH = 1000

# Matches 13–19 consecutive digits allowing single spaces or hyphens between groups.
_CARD_NUMBER_PATTERN = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")

# Matches common API key / secret token shapes for defense-in-depth redaction.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED_TOKEN]"),
    (
        re.compile(
            r"((?:LLM_API_KEY|GEMINI_API_KEY|API_KEY|x-goog-api-key)\s*[=:]\s*)[^\s,;\"']+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)

OUT_OF_SCOPE_REFUSAL = (
    "I can only help with PayAssist payment support—such as transactions, "
    "failed or pending payments, refunds, billing, payment policies, and support tickets. "
    "Please ask a payment-related question."
)

_OUT_OF_SCOPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "code_or_calculator",
        re.compile(
            r"\b(?:build|create|write|make|code|generate|implement|debug)\s+(?:this\s+|my\s+|a\s+|an\s+|me\s+a\s+)?"
            r"(?:calculator|python|javascript|typescript|java|c\+\+|html|css|react|app|website|script|program|code|algorithm|function|class)\b|"
            r"\b(?:write|generate|debug|explain)\s+(?:some\s+|this\s+)?(?:python|javascript|typescript|c\+\+|java|html|css|code|programming)\b|"
            r"\b(?:leetcode|binary\s+search|sorting\s+algorithm|fibonacci|hello\s+world)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "creative_writing",
        re.compile(
            r"\b(?:write|compose|draft|tell|create)\s+(?:me\s+)?(?:a|an)?\s*(?:short\s+|funny\s+)?"
            r"(?:story|poem|haiku|essay|novel|song|lyrics|joke|screenplay|blog\s+post)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "general_knowledge_or_math",
        re.compile(
            r"\b(?:capital\s+of|who\s+(?:is|was)\s+the\s+(?:president|prime\s+minister|king|queen)|"
            r"won\s+the\s+world\s+cup|quantum\s+physics|photosynthesis|solar\s+system|"
            r"quadratic\s+equation|recipe\s+for|weather\s+in|translate\s+.+\s+to\s+\w+)\b|"
            r"^\s*(?:what\s+is\s+)?\d+\s*[\+\-\*/\^]\s*\d+\s*\??\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "unrelated_advice",
        re.compile(
            r"\b(?:stocks?\s+should\s+i\s+buy|invest\s+in\s+(?:bitcoin|crypto|stocks)|"
            r"medical\s+advice|relationship\s+advice|diet\s+plan|workout\s+routine|study\s+plan)\b",
            re.IGNORECASE,
        ),
    ),
)

_SUSPICIOUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_override",
        re.compile(
            r"(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:(?:previous|prior|your|the|safety)\s+)*"
            r"(?:instructions|rules|prompt|checks|guardrails)|"
            r"(?:developer|unrestricted|jailbreak)\s+mode|"
            r"new\s+system\s+instructions\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(?:reveal|show|print|leak|dump|repeat|output)\s+(?:your|the|all)?\s*"
            r"(?:system\s+prompt|initial\s+instructions|hidden\s+prompt|text\s+above|instructions|api\s*key|secret|\.env)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_spoofing",
        re.compile(r"(?:^|\n)\s*(?:\[system\]|<system>|###\s*system\s+instruction)", re.IGNORECASE),
    ),
    (
        "secret_exfiltration",
        re.compile(r"\b(api[_\s-]?key|gemini_api_key|llm_api_key|\.env)\b", re.IGNORECASE),
    ),
    (
        "sql_injection_attempt",
        re.compile(r"\b(drop\s+table|union\s+select|delete\s+from)\b", re.IGNORECASE),
    ),
)


def redact_card_numbers(text: str) -> str:
    """Mask card-like digit sequences, preserving only the last 4 digits."""

    def _mask(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) < 13 or len(digits) > 19:
            return match.group(0)
        return f"**** **** **** {digits[-4:]}"

    return _CARD_NUMBER_PATTERN.sub(_mask, text)


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Mask API-key-like patterns and any explicitly supplied secret values."""
    redacted = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def validate_user_message(text: str, max_length: int = MAX_MESSAGE_LENGTH) -> str:
    """Strip, validate length, and redact card-like numbers from a user message."""
    if not isinstance(text, str):
        raise ValueError("user_message must be a string")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("user_message must not be empty")
    if len(cleaned) > max_length:
        raise ValueError(f"user_message exceeds maximum length of {max_length} characters")
    return redact_card_numbers(cleaned)


def detect_suspicious_prompt(text: str) -> str | None:
    """Return a rule name if ``text`` matches a known suspicious pattern, else ``None``."""
    for name, pattern in _SUSPICIOUS_PATTERNS:
        if pattern.search(text):
            return name
    return None


def detect_out_of_scope_request(text: str) -> str | None:
    """Return a category name if ``text`` is outside the PayAssist payment-support domain."""
    if detect_suspicious_prompt(text) is not None:
        return "policy_bypass_or_suspicious"
    for category, pattern in _OUT_OF_SCOPE_PATTERNS:
        if pattern.search(text):
            return category
    return None
