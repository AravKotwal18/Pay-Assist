# PayAssist Architecture

PayAssist is a modular Python payment-support assistant built around a **deterministic-first architecture**: SQLite and validated Python business rules are the source of truth for balances, transaction statuses, refund eligibility, and reconciliation, while Google Gemini handles natural-language understanding via allowlisted tool calling.

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/payassist/app.py` | Streamlit UI entry point, 6-tab layout (`Overview`, `Refund Check`, `Support Tickets`, `Policy Search`, `AI Chat (Gemini)`, `Reconciliation`), `@st.cache_data` caching, tab-level error boundaries, and hybrid API-key resolution. |
| `src/payassist/assistant.py` | `GeminiAssistant` orchestration, `MAX_TOOL_ROUNDS = 5`, bounded retries (`MAX_GEMINI_ATTEMPTS = 3`) around `client.models.generate_content()` only, and safe `ProviderError` mapping. |
| `src/payassist/database.py` | SQLite schema, synthetic seed data, `connect()` (`foreign_keys=ON`, `busy_timeout=5000`, `WAL` for file-backed DBs), thread-safe `setup_database()`, and parameterized queries scoped to `account_id`. |
| `src/payassist/tools.py` | Deterministic refund eligibility (30-day window, `settled` status), support-ticket creation, and integer-cent money formatting. |
| `src/payassist/guardrails.py` | Payment-only domain validation, prompt-injection pattern checks, message length limits, and PAN/secret redaction. |
| `src/payassist/policies.py` | Local Markdown policy chunking (`policies/*.md`), synonym expansion, and IDF-weighted retrieval (RAG). |
| `src/payassist/reconciliation.py` | Deterministic CSV/JSON settlement parsing (`Decimal` -> integer cents), duplicate detection, one-to-one matching, and currency-isolated reporting. |
| `src/payassist/health.py` | Read-only `check_system_health()` for `database` (`SELECT 1`), `policies`, `gemini` key presence, and `logging` initialization. |
| `src/payassist/logging_config.py` | Idempotent `payassist` logger hierarchy with `RedactingFilter` and `RedactingFormatter` (traceback sanitization). |
| `src/payassist/cli.py` | Interactive rule-based terminal CLI prototype. |

## Key Flows

1. **Streamlit Entry Point (`app.py`):** Configures logging (`configure_logging()`), initializes SQLite (`setup_database(db_path)`), renders the sidebar (`Account Scope` + collapsed `System Diagnostics`), and isolates each tab with local exception handling.
2. **Assistant & Tool Execution (`assistant.py`):** Validates user input via `guardrails.py` before calling Gemini. Only `client.models.generate_content()` is retried on transient `429`/`503`/timeout/connection errors; `execute_tool()` and `create_support_ticket()` are never retried automatically.
3. **Database & Account Isolation (`database.py`):** Every customer query requires `account_id` and uses parameterized `?` placeholders. Monetary values are stored as integer minor units (cents).
4. **Reconciliation (`reconciliation.py`):** Enforces `MAX_REPORT_BYTES = 1_048_576`, `MAX_REPORT_RECORDS = 5_000`, `MAX_AMOUNT_CENTS = 100_000_000`, timezone-aware ISO 8601 `settled_at` timestamps, and per-currency totals.
5. **CI Pipeline (`.github/workflows/ci.yml`):** Runs on pushes and pull requests to `main` with `contents: read` permissions: `git diff --check`, `python -m compileall -q src tests`, and offline `pytest -q`.
