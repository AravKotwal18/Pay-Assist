"""Tests for PayAssist hybrid API key management (Secrets -> env -> BYOK)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payassist import app as payassist_app  # noqa: E402
from payassist.assistant import ModelTurn  # noqa: E402


class _RaisingSecrets:
    def __getitem__(self, _key: str) -> str:
        raise RuntimeError("No secrets.toml configured")


def test_resolve_gemini_api_key_priority_order(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Streamlit Secrets takes priority over environment variables.
    monkeypatch.setattr(payassist_app.st, "secrets", {"LLM_API_KEY": "  secret-key-1  "})
    monkeypatch.setenv("LLM_API_KEY", "env-llm-key-2")
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key-3")
    assert payassist_app._resolve_gemini_api_key() == "secret-key-1"

    # 2. Empty Secrets falls back to LLM_API_KEY env var.
    monkeypatch.setattr(payassist_app.st, "secrets", {"LLM_API_KEY": "   "})
    assert payassist_app._resolve_gemini_api_key() == "env-llm-key-2"

    # 3. Unavailable Secrets + empty LLM_API_KEY falls back to GEMINI_API_KEY.
    monkeypatch.setattr(payassist_app.st, "secrets", _RaisingSecrets())
    monkeypatch.setenv("LLM_API_KEY", "")
    assert payassist_app._resolve_gemini_api_key() == "env-gemini-key-3"

    # 4. All missing/whitespace returns None.
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    assert payassist_app._resolve_gemini_api_key() is None


def test_byok_requested_when_no_key_configured_and_rejects_blank(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "byok_blank.db"))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("streamlit.secrets", _RaisingSecrets())

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    key_inputs = [ti for ti in at.text_input if ti.key == "byok_gemini_api_key"]
    assert len(key_inputs) == 1
    assert key_inputs[0].proto.type == 1  # password input type in Streamlit proto
    assert len(at.chat_input) == 0

    # Entering whitespace-only key is rejected and chat remains disabled.
    key_inputs[0].input("   ").run(timeout=15)
    assert not at.exception
    assert len(at.chat_input) == 0
    assert any("blank" in w.value.lower() for w in at.warning)


def test_byok_session_scoped_clearable_and_never_persisted_or_leaked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "byok_session.db"
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(db_file))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("streamlit.secrets", _RaisingSecrets())

    used_keys: list[str | None] = []

    def fake_build_gemini_generate_fn(*_args: Any, **kwargs: Any):
        used_keys.append(kwargs.get("api_key"))

        def _gen(
            _messages: list[dict[str, Any]],
            _tools: list[dict[str, Any]],
            _sys: str,
        ) -> ModelTurn:
            return ModelTurn(text="Hello from mocked BYOK Gemini!")

        return _gen

    monkeypatch.setattr("payassist.assistant.build_gemini_generate_fn", fake_build_gemini_generate_fn)

    user_secret = "AIzaSyByokTestKeyNotForPersistence999"
    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)

    # Enter BYOK key -> chat input becomes available.
    at.text_input(key="byok_gemini_api_key").input(user_secret).run(timeout=15)
    assert not at.exception
    assert len(at.chat_input) == 1

    # Submit a chat message -> uses session BYOK key and does not leak it.
    at.chat_input[0].set_value("Hi PayAssist").run(timeout=15)
    assert not at.exception
    assert used_keys == [user_secret]

    rendered_texts = [
        *[m.value for m in at.markdown],
        *[i.value for i in at.info],
        *[w.value for w in at.warning],
        *[e.value for e in at.error],
    ]
    assert all(user_secret not in txt for txt in rendered_texts)

    # Verify the key was never written to SQLite.
    conn = sqlite3.connect(db_file)
    try:
        dump = "\n".join(conn.iterdump())
    finally:
        conn.close()
    assert user_secret not in dump

    # A separate session starts clean with no shared BYOK key and independent session state.
    other_session = AppTest.from_file(str(app_path))
    other_session.run(timeout=15)
    assert not other_session.exception
    assert len(other_session.chat_input) == 0
    assert other_session.session_state["byok_gemini_api_key"] == ""
    assert at.session_state["byok_gemini_api_key"] == user_secret

    # Clicking Clear key clears the key in session_state and disables chat.
    at.button(key="clear_byok_gemini_api_key").click().run(timeout=15)
    assert not at.exception
    assert len(at.chat_input) == 0
    assert at.session_state["byok_gemini_api_key"] == ""


def test_configured_secret_hides_byok_and_clear_button(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "configured_secret.db"))
    monkeypatch.setenv("LLM_API_KEY", "env-should-not-win")
    monkeypatch.setattr("streamlit.secrets", {"LLM_API_KEY": "secret-from-streamlit-cloud"})

    used_keys: list[str | None] = []

    def fake_build_gemini_generate_fn(*_args: Any, **kwargs: Any):
        used_keys.append(kwargs.get("api_key"))

        def _gen(
            _messages: list[dict[str, Any]],
            _tools: list[dict[str, Any]],
            _sys: str,
        ) -> ModelTurn:
            return ModelTurn(text="Configured secret worked.")

        return _gen

    monkeypatch.setattr("payassist.assistant.build_gemini_generate_fn", fake_build_gemini_generate_fn)

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    assert [ti for ti in at.text_input if ti.key == "byok_gemini_api_key"] == []
    assert [b for b in at.button if b.key == "clear_byok_gemini_api_key"] == []
    assert len(at.chat_input) == 1

    at.chat_input[0].set_value("Hello").run(timeout=15)
    assert not at.exception
    assert used_keys == ["secret-from-streamlit-cloud"]


def test_byok_provider_error_is_sanitized_in_ui(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PAYASSIST_DB_PATH", str(tmp_path / "byok_err.db"))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("streamlit.secrets", _RaisingSecrets())

    byok_secret = "AIzaSyByokFailureSecretValue123456"

    class _FailingModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            raise RuntimeError(f"401 Unauthorized for API key {byok_secret}")

    class _FailingClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = _FailingModels()

    monkeypatch.setattr("google.genai.Client", _FailingClient)

    app_path = Path(__file__).resolve().parents[1] / "src" / "payassist" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    at.text_input(key="byok_gemini_api_key").input(byok_secret).run(timeout=15)
    assert not at.exception

    at.chat_input[0].set_value("Check my spending").run(timeout=15)
    assert not at.exception
    assert len(at.error) == 1
    error_text = at.error[0].value
    assert byok_secret not in error_text
    assert "authentication failed" in error_text.lower()
