# PayAssist Security Overview

## Payment-Only AI Guardrails
- `src/payassist/guardrails.py` enforces payment-domain scope before Gemini calls and tool execution, rejecting out-of-domain requests (general knowledge, unrelated code generation) and prompt-injection patterns.
- Gemini receives allowlisted tool declarations only and cannot execute raw SQL or self-confirm state-changing writes (`create_support_ticket` requires explicit UI confirmation).

## API-Key Handling & BYOK
- Key resolution priority: `st.secrets["LLM_API_KEY"]` -> `os.getenv("LLM_API_KEY")` -> `os.getenv("GEMINI_API_KEY")` -> session-scoped BYOK password input.
- User-provided BYOK keys are stored only in Streamlit `st.session_state` for that session and are never written to SQLite, disk, or logs.

## Database & Account Isolation
- All SQLite queries in `src/payassist/database.py` use parameterized `?` placeholders and scope customer data to `account_id`.
- Switching accounts in the sidebar clears account-scoped pending tickets and reconciliation state.

## Logging Redaction
- `src/payassist/logging_config.py` attaches `RedactingFilter` (scrubbing `LogRecord.msg` and `LogRecord.args`) and `RedactingFormatter` (scrubbing exception tracebacks) to the `payassist` logger hierarchy.
- Gemini API keys, Bearer tokens, authorization headers, and context-aware 13-19 digit PANs are redacted before reaching log handlers.

## Reconciliation Input & Export Safety
- `src/payassist/reconciliation.py` enforces `MAX_REPORT_BYTES = 1_048_576`, `MAX_REPORT_RECORDS = 5_000`, `MAX_AMOUNT_CENTS = 100_000_000`, `Decimal` integer-cent conversion, and formula-injection sanitization on exported CSV fields.

## Known Limitations
- PayAssist uses **synthetic demo data** and **demo account switching** (not production user authentication).
- Do not connect real customer data or production payment processors without adding full authentication, authorization, and encrypted storage.
