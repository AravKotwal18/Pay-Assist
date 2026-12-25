# PayAssist

A modular, Python-based AI payment support assistant built around a **deterministic-first architecture**: SQLite and validated Python business rules are the source of truth for balances, transaction statuses, and refund eligibility, while Google Gemini handles natural-language understanding and grounded explanations via allowlisted tool calling.

> **Disclaimer:** PayAssist is a local learning and portfolio project using **entirely simulated transaction and account data**. It has **no real PayPal or payment-processor integration**, is not production-ready, and does not process real payments.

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

### Core Design Principles
- **Deterministic logic is the source of truth.** Currency is stored and formatted as **integer minor units (cents)** — never floats — and refund eligibility is enforced strictly in Python.
- **Zero-trust LLM boundary.** The model receives no raw SQL access, cannot choose or spoof `account_id`, cannot bypass confirmation for write actions, and is bounded to `MAX_TOOL_ROUNDS = 5`.
- **Clean layer separation.** Database (`database.py`), business rules (`tools.py`), policy retrieval (`policies.py`), guardrails (`guardrails.py`), LLM orchestration (`assistant.py`), CLI (`cli.py`), and Streamlit UI (`app.py`) live in separate modules.
- **Offline-testable.** All 142 automated tests run without a network connection or live Gemini API key.

---

## Features
- **Account Overview & Spending:** View recent transactions, failed payments with reasons, and monthly settled spending (`YYYY-MM`).
- **Deterministic Refund Eligibility:** Enforces status (`settled` only), account scoping, and a 30-day standard refund window.
- **Confirmed Support Tickets:** Create refund requests, disputes, failed-payment inquiries, or general tickets from the Support Tickets tab, CLI, or directly inside AI Chat via explicit **Confirm / Cancel** buttons.
- **Local Policy Knowledge Base (RAG):** Searches `policies/*.md` using heading-based chunking, lightweight suffix normalization, domain synonym expansion, and IDF scoring, returning citations (`source`, `section`, `score`).
- **Optional Google Gemini Chat:** Multi-turn natural-language chat backed by `google-genai` function calling, per-account session memory, safe error handling, request timeouts, and visible tool-call logs.
- **Dual Interfaces:** Interactive terminal CLI and 5-tab Streamlit web dashboard.

---

## Technology Stack
- **Language:** Python 3.11+ (tested on Python 3.15.3)
- **Database:** SQLite (`sqlite3`, standard library)
- **LLM SDK:** `google-genai` (Gemini API, optional at runtime)
- **Web UI:** Streamlit
- **Config:** `python-dotenv`
- **Testing:** `pytest` (unit, CLI, RAG, SQL, and AI security regression tests)

---

## Project Structure

```text
payassist/
├── policies/               # Markdown policy docs (refunds, disputes, failed payments)
├── src/payassist/
│   ├── app.py              # Streamlit web interface (presentation layer only)
│   ├── assistant.py        # Gemini orchestration, tool dispatcher, error sanitization
│   ├── cli.py              # Interactive rule-based CLI prototype
│   ├── database.py         # SQLite schema, synthetic seed data, parameterized queries
│   ├── guardrails.py       # Length validation, PAN/secret redaction, pattern checks
│   ├── policies.py         # Markdown chunking and IDF-based retrieval (RAG)
│   └── tools.py            # Refund eligibility, ticket creation, money formatting
├── tests/                  # 142 offline pytest tests (unit, SQL, RAG eval, UI, e2e, security)
├── .env.example            # Safe environment template (placeholder values only)
├── .gitignore              # Excludes .env, *.db, .venv, caches, and key files
├── AGENTS.md               # Engineering guidelines and conventions
├── README.md               # Project documentation
└── requirements.txt        # Pinned minimal dependencies
```

---

## Installation

```powershell
git clone <your-repo-url>
cd "Pay Assist"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Environment Configuration

Copy the template and optionally add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Variables in `.env`:
- `PAYASSIST_ENV` — environment name (default: `development`)
- `PAYASSIST_DB_PATH` — path to local SQLite DB (default: `data/payassist.db`)
- `LLM_PROVIDER` — provider name (`gemini`)
- `LLM_MODEL` — Gemini model (default: `gemini-2.5-flash`)
- `LLM_API_KEY` — optional Google AI Studio key for the **AI Chat (Gemini)** tab (never commit `.env`)

## Running the Application

**Streamlit web UI** (works offline except for the optional AI Chat tab):
```powershell
streamlit run src/payassist/app.py
```

**Rule-based CLI:**
```powershell
$env:PYTHONPATH="src"
python -m payassist.cli
```

## Running Tests

```powershell
pytest -v
```

Latest verified result: **`142 passed`** (0 failed, 0 skipped, offline with mocked Gemini responses), including end-to-end integration tests (`tests/test_e2e_integration.py`) and RAG evaluation (`tests/test_rag_eval.py` at 16/16).

---

## Security Considerations
- **Parameterized SQL:** All database queries use `?` placeholders; `limit` and `account_id` are validated and bounded (`MAX_LIMIT = 50`).
- **Schema constraints:** Foreign keys (`ON DELETE RESTRICT`) and cross-column `CHECK` constraints enforce data integrity (e.g., failed payments require a `failure_reason`).
- **Secret & PII handling:** `.env`, local databases, and key files are gitignored. Card-like digit sequences are masked in chat inputs and ticket summaries. API-key-like patterns (`AIza...`, `Bearer ...`) are scrubbed from model replies and provider errors.
- **Provider error sanitization:** Gemini auth, permission, rate-limit, and timeout errors are mapped to safe `ProviderError` messages without exposing keys or raw stack traces.
- **Indirect prompt injection hygiene:** Policy search results are tagged as `untrusted_reference_document`, scanned for suspicious instructions (`injection_warning`), and protected against symlink escapes outside `policies/`.
- **Write confirmation:** Creating a support ticket requires explicit confirmation (`confirmed=True`) and cannot be self-approved by the LLM.

## Known Limitations
- **No real user authentication:** Account selection in the sidebar and CLI is a demo switcher, not login-based authorization. Queries are scoped by `account_id` at the data layer, not by verified user sessions.
- **Synthetic dataset:** Contains 2 fake accounts and 12 fake transactions for local testing.
- **Lexical + Synonym RAG:** Uses IDF-weighted lexical matching with lightweight domain synonym expansion rather than FAISS or vector embeddings (sufficient for the current 8-section policy corpus; embeddings/FAISS can be added if the knowledge base grows substantially).
- **Mocked LLM security tests:** Automated tests verify deterministic application-level protections, not adaptive jailbreak resistance of a live deployed model.
- **Single-turn Streamlit chat context:** Each message in the AI Chat tab currently initializes a fresh `GeminiAssistant` turn while keeping display history in `st.session_state`.
- **Offline dependency check:** Automated security audit ran offline without live PyPI CVE scanning (`pip-audit`).

### Application-Level Tests vs. Live-Model Red-Team Evaluation
- **What the automated test suite verifies (offline tests):** Deterministic application-level controls — parameterized SQL, strict tool argument types/bounds, trusted `account_id` and `confirmed` injection, card/secret redaction, untrusted RAG tagging, and malformed Gemini SDK response handling using mocks.
- **What requires a separate live-model evaluation:** Measuring how a deployed Gemini model resists adaptive, paraphrased, or multi-turn social-engineering prompt injections. Automated unit tests do not claim complete prompt-injection immunity or production-grade account security.

## Screenshots
*(Add screenshots of the Overview, Refund Check, Policy Search, and AI Chat tabs here before publishing.)*
