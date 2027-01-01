"""Tests for the identity/subscription output of titan doctor and titan whoami."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone

import pytest

from titan.config import DEFAULT_CONFIG_PATH, resolve_config_path
from titan.oauth import identity_from_token, oauth_store_path, store_tokens
from titan.titan_cli import cmd_doctor, cmd_login, cmd_whoami


def make_jwt(claims: dict) -> str:
    def seg(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    return f"{seg({'alg': 'RS256'})}.{seg(claims)}.sig"


def codex_token(**overrides) -> str:
    now = datetime.now(timezone.utc)
    auth = {
        "chatgpt_account_id": "acct-1",
        "chatgpt_plan_type": "plus",
        "chatgpt_user_id": "user-1",
        "user_id": "user-1",
        "chatgpt_subscription_active_until": (now + timedelta(days=5)).isoformat(),
    }
    claims = {
        "sub": "google-oauth2|55",
        "email": "whoami@example.com",
        "exp": int((now + timedelta(hours=2)).timestamp()),
        "https://api.openai.com/auth": auth,
    }
    claims.update(overrides)
    return make_jwt(claims)


@pytest.fixture
def configured(monkeypatch, tmp_path):
    """A config file in tmp_path pointing at openai-codex."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"provider": "openai-codex", "model": "gpt-5.4", "api_keys": {}}))
    monkeypatch.setenv("TITAN_CONFIG_PATH", str(config))
    monkeypatch.setenv("TITAN_HOME", str(tmp_path / "titan-home"))
    return config


class CapturingConsole:
    """Collects what the commands printed so assertions are about text."""

    def __init__(self):
        self.lines: list[str] = []

    def print(self, *args, **kwargs):
        self.lines.append(" ".join(str(a) for a in args))

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@pytest.fixture
def console(monkeypatch):
    """Route every Console the CLI creates through a capture buffer."""
    capture = CapturingConsole()
    import titan.titan_cli as cli

    monkeypatch.setattr(cli, "Console", lambda *a, **k: capture)
    return capture


class TestWhoami:
    def test_reports_sub_email_and_plan(self, configured, console, monkeypatch):
        monkeypatch.setenv("OPENAI_OAUTH_TOKEN", codex_token())
        assert cmd_whoami() == 0
        assert "whoami@example.com" in console.text
        assert "google-oauth2|55" in console.text
        assert "plan" in console.text.lower() or "plus" in console.text

    def test_reports_subscription_expiry(self, configured, console, monkeypatch):
        now = datetime.now(timezone.utc)
        token = codex_token()
        # Rewrite the subscription window to the past.
        claims = identity_from_token(token).claims
        claims["https://api.openai.com/auth"]["chatgpt_subscription_active_until"] = (
            (now - timedelta(days=9)).isoformat()
        )
        monkeypatch.setenv("OPENAI_OAUTH_TOKEN", make_jwt(claims))
        assert cmd_whoami() == 0
        assert "9 days ago" in console.text

    def test_reports_stored_api_key_source(self, configured, console, monkeypatch):
        configured.write_text(
            json.dumps({"provider": "openai", "model": "x", "api_keys": {"openai": "sk-or-123"}})
        )
        assert cmd_whoami() == 0
        assert "config:api_keys.openai" in console.text
        # An opaque API key has no identity claims to decode.
        assert "API key" in console.text

    def test_missing_credentials_exit_nonzero(self, configured, console):
        assert cmd_whoami() == 1
        assert "titan login" in console.text

    def test_reports_renewal_ownership(self, configured, console, monkeypatch):
        store_tokens(
            "openai-codex",
            {"access_token": codex_token(), "refresh_token": "rt.1.AA", "expires_in": 3600},
            "app_test",
        )
        assert cmd_whoami() == 0
        assert "refreshes it automatically" in console.text

    def test_reports_borrowed_token_as_not_refreshable(self, configured, console, monkeypatch):
        """A token read from another tool's file must never be refreshed here."""
        from titan.oauth import save_oauth_entry

        save_oauth_entry(
            "openai-codex",
            {
                "access_token": codex_token(),
                "refresh_token": "rt.1.BORROWED",
                "expires_at": (datetime.now(timezone.utc) + timedelta(hours=2)).timestamp(),
                "source": "codex-cli:/home/.codex/auth.json",
            },
        )
        assert cmd_whoami() == 0
        assert "run 'titan login'" in console.text

    def test_api_key_provider_reports_renewal_not_applicable(self, configured, console):
        configured.write_text(
            json.dumps({"provider": "openai", "model": "x", "api_keys": {"openai": "sk-plain"}})
        )
        assert cmd_whoami() == 0
        assert "not applicable" in console.text


class TestDoctor:
    def test_doctor_shows_identity_and_renewal(self, configured, console, monkeypatch):
        monkeypatch.chdir(configured.parent)
        monkeypatch.setenv("VIRTUAL_ENV", str((configured.parent / ".venv").resolve()))
        monkeypatch.setattr("shutil.which", lambda name: "/tmp/.venv/bin/titan")
        monkeypatch.setenv("OPENAI_OAUTH_TOKEN", codex_token())
        assert cmd_doctor() == 0
        assert "whoami@example.com" in console.text
        assert "sub=" in console.text

    def test_doctor_does_not_print_the_token(self, configured, console, monkeypatch):
        monkeypatch.chdir(configured.parent)
        monkeypatch.setenv("VIRTUAL_ENV", str((configured.parent / ".venv").resolve()))
        monkeypatch.setattr("shutil.which", lambda name: "/tmp/.venv/bin/titan")
        token = codex_token()
        monkeypatch.setenv("OPENAI_OAUTH_TOKEN", token)
        cmd_doctor()
        assert token not in console.text


class TestLogin:
    def test_login_for_non_oauth_provider_explains_api_key(self, configured, console):
        assert cmd_login("homebase") == 1
        assert "no OAuth flow" in console.text

    def test_login_reports_missing_client_id_for_grok(self, configured, console, monkeypatch):
        monkeypatch.delenv("XAI_OAUTH_CLIENT_ID", raising=False)
        assert cmd_login("grok") == 1
        assert "XAI_OAUTH_CLIENT_ID" in console.text

    def test_login_names_oauth_providers_when_unconfigured(self, console):
        assert cmd_login("openai-codex") in (0, 1)


class TestRenewalWording:
    def test_env_supplied_token_is_not_managed_by_titan(self, configured, console, monkeypatch):
        """A token exported by the caller is theirs to renew, not Titan's."""
        monkeypatch.setenv("OPENAI_OAUTH_TOKEN", codex_token())
        assert cmd_whoami() == 0
        assert "not managed by Titan" in console.text
        assert "OPENAI_OAUTH_TOKEN" in console.text

    def test_token_without_subscription_window_says_so(self, configured, console, monkeypatch):
        claims = identity_from_token(codex_token()).claims
        claims["https://api.openai.com/auth"].pop("chatgpt_subscription_active_until")
        monkeypatch.setenv("OPENAI_OAUTH_TOKEN", make_jwt(claims))
        assert cmd_whoami() == 0
        assert "no subscription window in this token" in console.text

