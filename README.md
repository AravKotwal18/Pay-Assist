# PayAssist

A modular, Python-based AI payment support assistant built around a **deterministic-first architecture**: SQLite and validated Python business rules are the source of truth for balances, transaction statuses, and refund eligibility, while Google Gemini handles natural-language understanding and grounded explanations via allowlisted tool calling.

> **Important Disclosures:**
> - **Simulated data only:** All accounts, merchants, and transactions are synthetic. PayAssist has **no real PayPal or payment-processor integration** and does not process real payments or refunds.
> - **Demo-only authentication:** Account switching in the sidebar and CLI is a demo selector, not production user authentication.
> - **Not production-ready:** Built as an educational, security-audited portfolio project.

---

## Problem Statement
Naive AI support chatbots often send user questions directly to an LLM, which can hallucinate account balances, invent refund policies, leak data across accounts, or trigger unintended state changes. **PayAssist** solves this by placing deterministic Python and parameterized SQL behind an allowlisted tool-calling boundary, grounding policy answers in local Markdown retrieval, and gating write operations behind explicit user confirmation.

---

## Key Features
- **Account Overview & Spending:** View recent transactions, failed payments with failure reasons (`insufficient_funds`, `card_expired`, `suspected_fraud`), and monthly settled spending (`YYYY-MM`) stored in integer cents.
- **Deterministic Refund Eligibility:** Enforces status (`settled` only), account scoping, and a 30-day standard refund window.
- **Confirmed Support Tickets:** Create refund requests, disputes, failed-payment inquiries, or general tickets from the Support Tickets tab, CLI, or directly inside AI Chat via explicit **Confirm Ticket / Cancel** buttons.
- **Local Policy Knowledge Base (RAG):** Searches `policies/*.md` using heading-based chunking, suffix normalization, domain synonym expansion, and IDF scoring, returning citations (`source`, `section`, `score`).
- **Optional Google Gemini Chat:** Multi-turn natural-language chat backed by `google-genai` function calling, per-account session memory, sanitized error handling, request timeouts, and visible tool-call logs.
- **Dual Interfaces:** Interactive terminal CLI and a multi-tab Streamlit web dashboard (**Overview**, **Refund Check**, **Support Tickets**, **Policy Search**, **AI Chat (Gemini)**, and **Reconciliation**).

---

## Architecture

```mermaid
flowchart TD
    User["User"] --> UI["Interface Layer (CLI / Streamlit)"]
    UI --> Guard["Input Guardrails (Length, Redaction, Pattern Checks)"]
    Guard --> Assistant["Assistant Orchestrator (Gemini Tool Calling)"]
    Assistant --> Tools["Allowlisted Support Tools & Business Rules"]
    Tools --> DB["SQLite Database (Parameterized SQL, Integer Cents)"]
    Tools --> RAG["Local Markdown Policy RAG (Chunking + IDF Scoring)"]
    Tools --> Confirm["Explicit Confirmation Gate (Write Actions)"]
```

- **Deterministic logic is the source of truth.** Currency is stored and formatted as integer minor units (cents), never floats.
- **Zero-trust LLM boundary.** The model receives no raw SQL access, cannot choose or spoof `account_id`, cannot self-confirm writes, and is bounded to `MAX_TOOL_ROUNDS = 5`.
- **Clean layer separation.** Database (`database.py`), business rules (`tools.py`), policy retrieval (`policies.py`), guardrails (`guardrails.py`), LLM orchestration (`assistant.py`), CLI (`cli.py`), and Streamlit UI (`app.py`) live in separate modules.

---

## Technology Stack
- **Language:** Python 3.11+ (tested on Python 3.15.3)
- **Database:** SQLite (`sqlite3`, standard library)
- **LLM SDK:** `google-genai` (Gemini API, optional at runtime)
- **Web UI:** Streamlit
- **Config:** `python-dotenv`
- **Testing:** `pytest` (unit, SQL, RAG eval, UI, e2e, and AI security regression tests)

---

## Project Directory Structure

```text
payassist/
├── .github/workflows/ci.yml  # GitHub Actions CI (whitespace check, compileall, offline pytest)
├── .streamlit/config.toml    # Premium Dark Fintech Streamlit theme
├── data/                     # Local SQLite database directory (*.db gitignored)
├── docs/
│   ├── ARCHITECTURE.md       # System design, module boundaries, and CI overview
│   ├── OPERATIONS.md         # Startup, deployment, diagnostics, and recovery runbook
│   └── SECURITY.md           # Guardrails, BYOK, redaction, and known limitations
├── policies/                 # Markdown policy docs (refunds, disputes, failed payments)
├── src/payassist/
│   ├── app.py                # Streamlit web interface (presentation, caching, error boundaries)
│   ├── assistant.py          # Gemini orchestration, bounded retries, tool dispatcher
│   ├── cli.py                # Interactive rule-based CLI prototype
│   ├── database.py           # SQLite schema, WAL/busy_timeout, parameterized queries
│   ├── guardrails.py         # Payment-domain restrictions, length/pattern checks, redaction
│   ├── health.py             # Read-only startup health diagnostics
│   ├── logging_config.py     # Idempotent sanitized logging and traceback redaction
│   ├── policies.py           # Markdown chunking, synonym expansion, IDF retrieval (RAG)
│   ├── reconciliation.py     # Deterministic CSV/JSON settlement reconciliation
│   └── tools.py              # Refund eligibility, ticket creation, money formatting
├── tests/                    # Offline pytest suite
├── .env.example              # Safe environment template (placeholder values only)
├── .gitignore                # Excludes .env, *.db, .venv, caches, and key files
├── AGENTS.md                 # Engineering guidelines and conventions
├── LICENSE                   # Repository license
└── requirements.txt          # Pinned minimal dependencies
```

---

## Installation

```powershell
git clone https://github.com/AravKotwal18/Pay-Assist.git
cd "Pay Assist"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## `.env` Configuration

Copy the template to `.env` (already ignored by `.gitignore`):

```powershell
Copy-Item .env.example .env
```

Variables:
- `PAYASSIST_ENV` — environment name (default: `development`)
- `PAYASSIST_DB_PATH` — path to local SQLite DB (default: `data/payassist.db`)
- `LLM_PROVIDER` — provider name (`gemini`)
- `LLM_MODEL` — Gemini model (default: `gemini-3.5-flash-lite`)
- `LLM_API_KEY` *(or `GEMINI_API_KEY`)* — required only for live **AI Chat (Gemini)**; all other CLI and Streamlit features work offline without it.

## Running the Application

**Streamlit web UI:**
```powershell
python -m streamlit run src/payassist/app.py
```

**Rule-based CLI:**
```powershell
$env:PYTHONPATH="src"
python -m payassist.cli
```

## Hybrid API Key Architecture & Streamlit Cloud Deployment

PayAssist resolves the Gemini API key in priority order (`_resolve_gemini_api_key` in `src/payassist/app.py`):
1. **Streamlit Cloud Secrets (`st.secrets["LLM_API_KEY"]`)** — checked first for cloud deployments.
2. **Local `.env` / environment (`LLM_API_KEY`)** — checked second for local development (`load_dotenv()`).
3. **Fallback environment variable (`GEMINI_API_KEY`)** — checked third.
4. **Bring Your Own Key (BYOK) fallback** — if no configured key is available, the **AI Chat (Gemini)** tab renders a password-masked `st.text_input` and a **Clear key** button.

### Session-Scoped BYOK & Security Precautions
- User-entered keys are stored **only in `st.session_state`** for that browser session and are cleared on click of **Clear key**.
- Keys are **never** written to SQLite, `.env`, disk, logs, or error messages, and `build_gemini_generate_fn` initializes a fresh per-request `genai.Client` so credentials are never shared across sessions.
- Restrict your Gemini API key in Google Cloud Console to the **Generative Language API**, configure quota/budget alerts, and keep `.env` and `.streamlit/secrets.toml` excluded from Git.

### Deploying to Streamlit Community Cloud
1. Connect `AravKotwal18/Pay-Assist` (branch `main`, main file `src/payassist/app.py`) at `share.streamlit.io`.
2. To run with your own configured key, add under **App Settings → Secrets**:
   ```toml
   LLM_API_KEY = "your-gemini-api-key"
   LLM_MODEL = "gemini-3.5-flash-lite"
   ```
3. To deploy without exposing your own API quota, leave Secrets blank—visitors can still use all offline tabs or enter their own session-only Gemini key in **AI Chat (Gemini)**.

## Running Tests

```powershell
pytest -v
```

Latest verified result: **`147 passed`** (`0 failed`, `0 skipped`, offline with mocked Gemini responses).

---

## Example Use Cases
1. *"Show my recent transactions"* → Gemini calls `get_recent_transactions` scoped to the active `account_id` and returns formatted amounts.
2. *"Why did my StreamBox Plus payment fail?"* → Assistant combines `get_failed_payments` (`card_expired`) with `search_policies` (`failed_payments.md`).
3. *"Can I get a refund for txn_1006?"* → Deterministic 30-day settled-status check (`check_refund_eligibility`) + `refunds.md` policy citation.
4. *"Open a support ticket for txn_1006"* → Assistant proposes a ticket (`confirmation_required`); no row is written until the user clicks **Confirm Ticket**.

---

## Security Controls
- **Parameterized SQL:** All database queries use `?` placeholders; `limit` and `account_id` are validated and bounded (`MAX_LIMIT = 50`).
- **Schema integrity:** Foreign keys (`ON DELETE RESTRICT`) and cross-column `CHECK` constraints enforce valid statuses and failure reasons.
- **Secret & PII redaction:** `.env`, local databases, key files, and `.zip` archives are gitignored. Card-like digit sequences (13–19 digits) are masked in chat inputs, pending confirmations, and ticket summaries; API keys (`AIza...`), `x-goog-api-key`, and `Bearer` tokens are scrubbed from outputs and error messages.
- **Sanitized errors:** Gemini provider failures (`ProviderError`) and SQLite errors (`DatabaseError`) hide internal paths, keys, and raw tracebacks from the UI.
- **Untrusted RAG hygiene:** Policy results are tagged `untrusted_reference_document`, flagged if suspicious text is detected, and cannot authorize or trigger tool execution.
- **Write confirmation:** Ticket creation requires explicit host confirmation (`confirmed=True`) and clears pending state on completion, cancellation, or account switching.

### Application-Level Tests vs. Live-Model Red-Team Evaluation
- **What the automated test suite verifies (147 offline tests):** Deterministic application-level controls using mocked Gemini responses.
- **What is not verified by automated unit tests:** Adaptive prompt-injection resistance of a live deployed LLM (though controlled live smoke tests on `gemini-3.5-flash-lite` have been verified separately).

---

## Current Limitations
- **Simulated data only:** No real PayPal or payment-processor integration.
- **Demo-only authentication:** Account switching is a demo selector, not verified login sessions.
- **Live Gemini verification status:** Controlled live smoke tests using `gemini-3.5-flash-lite` (normal conversation, transaction lookup, multi-turn function calling, policy retrieval, ticket proposal/confirmation, and duplicate ticket prevention) **completed successfully** against simulated data. Running live AI Chat still requires your own `LLM_API_KEY` in `.env`.
- **Lexical + synonym RAG:** Uses IDF-weighted lexical matching with domain synonym expansion rather than FAISS or vector embeddings.
- **In-memory chat history:** Streamlit `st.session_state` preserves conversation turns during a browser session, not across full server restarts.
- **Offline dependency check:** No live PyPI CVE scan (`pip-audit`) was run in the offline environment.

## Release Checklist
- [x] `.env.example` contains placeholders only (no real secrets)
- [x] `.gitignore` excludes `.env`, `.streamlit/secrets.toml`, `*.db`, `.venv/`, caches, and `*.zip`
- [x] All 147 offline `pytest` tests pass (`0 failed`, `0 skipped`)
- [x] CLI and Streamlit (`AppTest` across 5 tabs) verified
- [x] Live Gemini smoke tests completed on `gemini-3.5-flash-lite` (conversation, SQL/RAG tool calling, multi-turn history, ticket confirmation, and duplicate prevention)

## Screenshots

### Account Overview & Failed Payments
![PayAssist Overview](docs/screenshots/overview.png)

### Deterministic 30-Day Refund Check
![PayAssist Refund Check](docs/screenshots/refund_check.png)

### AI Chat (Gemini) — Tool Calling & Grounded Refund Reasoning
![PayAssist AI Chat Refund Check](docs/screenshots/ai_chat_refund.png)

### AI Chat (Gemini) — Multi-Turn Conversation Memory
![PayAssist AI Chat Multi-Turn](docs/screenshots/ai_chat_multiturn.png)
