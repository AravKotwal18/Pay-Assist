# PayAssist Operations Runbook

## Local Startup (Windows / PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run src/payassist/app.py
```

Run the offline test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Production Deployment (Streamlit Community Cloud)
- Connected to GitHub branch `main` with entry point `src/payassist/app.py`.
- Configure `LLM_API_KEY` in **App Settings -> Secrets** (TOML format: `LLM_API_KEY = "..."`).
- Do **not** commit `.env` or `.streamlit/secrets.toml`.

## Environment Variables
- `PAYASSIST_ENV`: Environment label (default: `development`).
- `PAYASSIST_DB_PATH`: SQLite file path (default: `data/payassist.db`).
- `PAYASSIST_LOG_LEVEL`: Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`; default: `INFO`).
- `LLM_MODEL`: Gemini model name (default: `gemini-3.5-flash-lite`).
- `LLM_API_KEY` / `GEMINI_API_KEY`: Optional locally; required for live AI Chat if not using BYOK.

## Health Diagnostics
The sidebar **System Diagnostics** expander reports:
- **Healthy:** Database (`SELECT 1`), `policies/*.md`, Gemini key presence, and `payassist` logging are all ready.
- **Degraded:** Non-critical component missing (e.g., Gemini key not configured, `policies/` unreadable, or logging uninitialized). Core deterministic tabs remain usable.
- **Unhealthy:** SQLite connectivity failed.

## Troubleshooting & Recovery
- **Gemini `429` / `503` / Timeout:** `assistant.py` automatically retries `generate_content()` up to 3 total attempts with bounded jittered backoff. If exhausted, users see a safe `ProviderError` message; verify API quota in Google AI Studio.
- **SQLite Lock or Corruption (Local):** Stop Streamlit, back up or remove `data/payassist.db` (plus `-wal` / `-shm` files), and restart to re-seed synthetic data.
- **Reconciliation Upload Errors:** Verify UTF-8 encoding, size `<= 1 MiB`, record count `<= 5,000`, valid ISO 8601 timezone-aware `settled_at`, and non-duplicate CSV headers.
- **Incident Reporting:** Collect the timestamp, active tab, `System Diagnostics` status, and sanitized logs from Streamlit Cloud **Manage App -> Logs** (never include API keys or `.env` contents).
