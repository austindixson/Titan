"""Tests for OAuth identity decoding, subscription checks, and token renewal.

Nothing here touches a real provider: refresh and device-code flows run against
a throwaway HTTP server on localhost, and the token store is redirected with
TITAN_HOME.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from titan.auth import OpenAICredentials, resolve_provider_credentials
from titan.oauth import (
    DeviceLoginError,
    decode_jwt_claims,
    device_code_login,
    ensure_fresh_credentials,
    identity_from_token,
    oauth_entry_for,
    oauth_spec,
    oauth_store_path,
    owned_refresh_token,
    refresh_oauth_token,
    resolve_oauth_credentials,
    save_oauth_entry,
    store_tokens,
    subscription_checks_for,
    validate_subscription,
    worst_level,
)


def make_jwt(claims: dict) -> str:
    def seg(obj: dict) -> str:
        raw = base64.urlsafe_b64encode(json.dumps(obj).encode()).decode()
        return raw.rstrip("=")

    header = seg({"alg": "RS256", "typ": "JWT"})
    payload = seg(claims)
    return f"{header}.{payload}.signature"


def openai_claims(**overrides) -> dict:
    """Claims shaped like a real Codex access token."""
    now = datetime.now(timezone.utc)
    auth = {
        "chatgpt_account_id": "acct-123",
        "chatgpt_plan_type": "plus",
        "chatgpt_subscription_active_start": (now - timedelta(days=30)).isoformat(),
        "chatgpt_subscription_active_until": (now + timedelta(days=8)).isoformat(),
        "chatgpt_user_id": "user-abc",
        "user_id": "user-abc",
    }
    claims = {
        "sub": "google-oauth2|1099",
        "iss": "https://auth.openai.com",
        "aud": ["https://api.openai.com/v1"],
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=1)).timestamp()),
        "scp": ["openid", "offline_access"],
        "https://api.openai.com/auth": auth,
        "https://api.openai.com/profile": {
            "email": "tester@example.com",
            "name": "Tester",
        },
    }
    claims.update(overrides)
    return claims


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    """Keep every test's token store away from the developer's real ~/.titan."""
    home = tmp_path / "titan-home"
    home.mkdir()
    monkeypatch.setenv("TITAN_HOME", str(home))
    # Ignore any ambient credentials on the developer's machine.
    for var in ("OPENAI_OAUTH_TOKEN", "OPENAI_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("TITAN_DISABLE_OAUTH_STORE", raising=False)
    # Never read the developer's real Codex CLI / Hermes / pi sign-ins.
    empty = tmp_path / "empty-auth.json"
    empty.write_text("{}")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("HERMES_AUTH_PATH", str(empty))
    monkeypatch.setenv("PI_AUTH_PATH", str(empty))
    return home


class FakeOAuth(BaseHTTPRequestHandler):
    """Records requests and replays canned responses."""

    responses: list[tuple[int, dict]] = []
    calls: list[dict] = []

    def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode()
        type(self).calls.append(
            {"path": self.path, "body": body, "content_type": self.headers.get("Content-Type")}
        )
        status, payload = type(self).responses.pop(0) if type(self).responses else (200, {})
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):  # silence the test server
        pass


@pytest.fixture
def fake_oauth():
    FakeOAuth.responses = []
    FakeOAuth.calls = []
    server = HTTPServer(("127.0.0.1", 0), FakeOAuth)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % server.server_address[1]
    yield type("Base", (), {"base": base, "calls": FakeOAuth.calls, "server": server})
    server.shutdown()
    server.server_close()


def point_provider_at_fake(monkeypatch, base: str, provider: str = "openai-codex"):
    """Route one provider's OAuth endpoints at the fake server."""
    from titan import oauth

    monkeypatch.setitem(oauth.OAUTH_PROVIDER_SPECS["openai-codex"], "token_url", base + "/token")
    monkeypatch.setitem(
        oauth.OAUTH_PROVIDER_SPECS["openai-codex"], "device_code_url", base + "/device"
    )


# --- reading the sub out of a token ---------------------------------------


class TestIdentityDecoding:
    def test_reads_sub_and_identity_claims(self):
        identity = identity_from_token(make_jwt(openai_claims()))
        assert identity.subject == "google-oauth2|1099"
        assert identity.user_id == "user-abc"
        assert identity.account_id == "acct-123"
        assert identity.email == "tester@example.com"
        assert identity.plan_type == "plus"
        assert "offline_access" in identity.scopes

    def test_prefers_email_then_user_id_then_sub_as_label(self):
        no_email = openai_claims()
        no_email["https://api.openai.com/profile"].pop("email")
        assert identity_from_token(make_jwt(no_email)).identity_label == "user-abc"

        no_email_no_user = openai_claims()
        no_email_no_user["https://api.openai.com/profile"].pop("email")
        auth = no_email_no_user["https://api.openai.com/auth"]
        auth.pop("user_id")
        auth.pop("chatgpt_user_id")
        assert identity_from_token(make_jwt(no_email_no_user)).identity_label == "google-oauth2|1099"

    def test_reads_xai_namespaced_claims(self):
        claims = {
            "sub": "xai-user-77",
            "exp": int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()),
            "https://x.ai/auth": {"plan": "grok-pro", "account_id": "xacct-9"},
            "email": "grok@example.com",
        }
        identity = identity_from_token(make_jwt(claims))
        assert identity.plan_type == "grok-pro"
        assert identity.account_id == "xacct-9"

    def test_non_jwt_returns_none(self):
        assert identity_from_token("xai-not-a-jwt") is None

    def test_decode_rejects_truncated_token(self):
        with pytest.raises(ValueError):
            decode_jwt_claims("abc")

    def test_decode_rejects_non_json_payload(self):
        token = "aHR0cA.!!!notbase64!!.c"
        with pytest.raises(ValueError):
            decode_jwt_claims(token)


class TestSubscriptionValidation:
    def test_active_window_is_ok(self):
        identity = identity_from_token(make_jwt(openai_claims()))
        checks = validate_subscription(identity)
        assert [c.code for c in checks] == ["subscription_active"]
        assert worst_level(checks) == "ok"

    def test_expired_window_is_reported_with_days(self):
        now = datetime.now(timezone.utc)
        claims = openai_claims()
        claims["https://api.openai.com/auth"]["chatgpt_subscription_active_until"] = (
            (now - timedelta(days=17)).isoformat()
        )
        checks = validate_subscription(identity_from_token(make_jwt(claims)), now=now)
        codes = [c.code for c in checks]
        assert "subscription_expired" in codes
        assert "17 days ago" in next(c.message for c in checks if c.code == "subscription_expired")

    def test_subscription_start_in_future_is_not_started(self):
        now = datetime.now(timezone.utc)
        claims = openai_claims()
        auth = claims["https://api.openai.com/auth"]
        auth["chatgpt_subscription_active_start"] = (now + timedelta(days=3)).isoformat()
        auth["chatgpt_subscription_active_until"] = (now + timedelta(days=30)).isoformat()
        checks = validate_subscription(identity_from_token(make_jwt(claims)), now=now)
        assert "subscription_not_started" in [c.code for c in checks]

    def test_plan_without_window_treated_as_active(self):
        claims = openai_claims()
        auth = claims["https://api.openai.com/auth"]
        auth.pop("chatgpt_subscription_active_until")
        auth.pop("chatgpt_subscription_active_start")
        identity = identity_from_token(make_jwt(claims))
        assert identity.subscription_state() == "active"

    def test_expired_access_token_reported_separately(self):
        claims = openai_claims()
        claims["exp"] = int((datetime.now(timezone.utc) - timedelta(hours=2)).timestamp())
        checks = validate_subscription(identity_from_token(make_jwt(claims)))
        assert "token_expired" in [c.code for c in checks]

    def test_api_key_has_no_claims_to_validate(self):
        checks = subscription_checks_for(identity_from_token("sk-not-a-jwt"))
        assert [c.code for c in checks] == ["api_key"]
        assert worst_level(checks) == "ok"

    def test_sub_expiry_does_not_block_inference_by_itself(self):
        """Sub expired but access token fresh: advisory warning, still usable."""
        now = datetime.now(timezone.utc)
        claims = openai_claims()
        claims["https://api.openai.com/auth"]["chatgpt_subscription_active_until"] = (
            (now - timedelta(days=1)).isoformat()
        )
        identity = identity_from_token(make_jwt(claims))
        assert identity.token_expired(now) is False
        assert worst_level(validate_subscription(identity, now=now)) == "warn"


# --- ownership and renewal ------------------------------------------------


class TestOwnership:
    def test_titan_minted_token_is_refreshable(self):
        store_tokens(
            "openai-codex",
            {"access_token": make_jwt(openai_claims()), "refresh_token": "rt.1.AA", "expires_in": 3600},
            client_id="app_test",
        )
        assert owned_refresh_token("openai-codex") == ("rt.1.AA", "app_test")

    def test_codex_cli_token_is_never_refreshable(self):
        """Rotating another tool's refresh token would strand its sign-in."""
        entry = {
            "access_token": make_jwt(openai_claims()),
            "refresh_token": "rt.1.BORROWED",
            "source": "codex-cli",
        }
        save_oauth_entry("openai-codex", entry)
        assert owned_refresh_token("openai-codex") is None

    def test_entry_without_refresh_token_is_not_refreshable(self):
        save_oauth_entry("openai-codex", {"access_token": make_jwt(openai_claims()), "source": "titan:oauth"})
        assert owned_refresh_token("openai-codex") is None

    def test_non_oauth_provider_has_no_spec(self):
        assert oauth_spec("homebase") is None
        assert owned_refresh_token("homebase") is None

    def test_xai_alias_maps_to_grok_spec(self):
        assert oauth_spec("xai")["token_url"] == oauth_spec("grok")["token_url"]


class TestRefresh:
    def test_refresh_stores_new_access_token(self, fake_oauth, monkeypatch):
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        save_oauth_entry(
            "openai-codex",
            {"access_token": "old", "refresh_token": "rt.1.AA", "source": "titan:oauth", "client_id": "app_test"},
        )
        new_token = make_jwt(openai_claims())
        FakeOAuth.responses = [(200, {"access_token": new_token, "refresh_token": "rt.2.BB", "expires_in": 3600})]

        creds = refresh_oauth_token("openai-codex")

        assert creds is not None and creds.token == new_token
        assert len(FakeOAuth.calls) == 1
        body = FakeOAuth.calls[0]["body"]
        assert "grant_type=refresh_token" in body
        assert "refresh_token=rt.1.AA" in body
        assert FakeOAuth.calls[0]["content_type"] == "application/x-www-form-urlencoded"
        # Rotation is persisted, so the next refresh uses the new token.
        assert oauth_entry_for("openai-codex")["refresh_token"] == "rt.2.BB"

    def test_expired_titan_token_refreshes_before_use(self, fake_oauth, monkeypatch):
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        stale = make_jwt(
            {**openai_claims(), "exp": int(time.time()) - 60}
        )
        store_tokens("openai-codex", {"access_token": stale, "refresh_token": "rt.1.AA", "expires_in": -1}, "app_test")
        fresh = make_jwt(openai_claims())
        FakeOAuth.responses = [(200, {"access_token": fresh, "refresh_token": "rt.2.BB", "expires_in": 3600})]

        creds = ensure_fresh_credentials("openai-codex")

        assert creds.token == fresh
        assert "grant_type=refresh_token" in FakeOAuth.calls[0]["body"]

    def test_borrowed_token_is_used_as_is_without_refresh(self, fake_oauth, monkeypatch):
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        stale = make_jwt({**openai_claims(), "exp": int(time.time()) - 60})
        save_oauth_entry("openai-codex", {"access_token": stale, "refresh_token": "rt.1.BORROWED", "source": "codex-cli"})

        creds = ensure_fresh_credentials("openai-codex")

        assert creds is not None and creds.token == stale
        assert FakeOAuth.calls == []

    def test_unexpired_token_is_not_refreshed(self, fake_oauth, monkeypatch):
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        fresh = make_jwt(openai_claims())
        store_tokens("openai-codex", {"access_token": fresh, "refresh_token": "rt.1.AA", "expires_in": 3600}, "app_test")

        creds = ensure_fresh_credentials("openai-codex")

        assert creds.token == fresh
        assert FakeOAuth.calls == []

    def test_refresh_failure_yields_no_credentials(self, fake_oauth, monkeypatch):
        """An expired owned token must not be sent out as-is."""
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        stale = make_jwt({**openai_claims(), "exp": int(time.time()) - 60})
        store_tokens("openai-codex", {"access_token": stale, "refresh_token": "rt.1.AA", "expires_in": -1}, "app_test")
        FakeOAuth.responses = [(401, {"error": {"message": "token_expired"}})]

        assert ensure_fresh_credentials("openai-codex") is None

    def test_refresh_rejects_response_without_access_token(self, fake_oauth, monkeypatch):
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        save_oauth_entry(
            "openai-codex",
            {"access_token": "old", "refresh_token": "rt.1.AA", "source": "titan:oauth", "client_id": "app"},
        )
        FakeOAuth.responses = [(200, {"token_type": "bearer"})]
        assert refresh_oauth_token("openai-codex") is None


class TestResolutionOrder:
    def test_env_token_wins(self, monkeypatch):
        monkeypatch.setenv("OPENAI_OAUTH_TOKEN", "env-token")
        store_tokens("openai-codex", {"access_token": "store-token", "expires_in": 3600}, "app")
        creds = resolve_provider_credentials("openai-codex")
        assert creds.token == "env-token"
        assert creds.source == "env:OPENAI_OAUTH_TOKEN"

    def test_titan_store_beats_other_auth_files(self, monkeypatch):
        monkeypatch.setenv("HERMES_AUTH_PATH", "/nonexistent/hermes.json")
        store_tokens("openai-codex", {"access_token": "store-token", "expires_in": 3600}, "app")
        creds = resolve_provider_credentials("openai-codex")
        assert creds.token == "store-token"
        assert creds.source.startswith("titan:auth.json")

    def test_expired_store_entry_falls_through(self):
        store_tokens(
            "openai-codex",
            {"access_token": "store-token", "refresh_token": "rt.1.AA", "expires_in": 1},
            "app",
        )
        # expires_in=1 has already elapsed by the time we look again.
        path = oauth_store_path()
        entry = json.loads(path.read_text())
        entry["openai-codex"]["expires_at"] = time.time() - 5
        path.write_text(json.dumps(entry))
        from titan.oauth import _entry_credentials

        assert _entry_credentials("openai-codex", entry["openai-codex"], None) is None

    def test_store_disable_env_falls_back(self, monkeypatch):
        store_tokens("openai-codex", {"access_token": "store-token", "expires_in": 3600}, "app")
        monkeypatch.setenv("TITAN_DISABLE_OAUTH_STORE", "1")
        monkeypatch.setenv("OPENAI_OAUTH_TOKEN", "env-token")
        assert resolve_provider_credentials("openai-codex").token == "env-token"

    def test_resolve_oauth_credentials_returns_none_for_local_provider(self):
        assert resolve_oauth_credentials("homebase") is None

    def test_store_written_with_owner_only_permissions(self):
        store_tokens("openai-codex", {"access_token": make_jwt(openai_claims()), "expires_in": 3600}, "app")
        mode = oauth_store_path().stat().st_mode & 0o077
        assert mode == 0, f"token store is readable by others: {oct(mode)}"

    def test_corrupt_store_is_ignored(self):
        oauth_store_path().parent.mkdir(parents=True, exist_ok=True)
        oauth_store_path().write_text("{not json")
        assert resolve_oauth_credentials("openai-codex") is None


class TestDeviceCodeLogin:
    def test_stores_tokens_after_approval(self, fake_oauth, monkeypatch):
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        FakeOAuth.responses = [
            (200, {"device_code": "dc-1", "user_code": "ABCD-1234", "verification_uri": "https://auth.openai.com/device", "expires_in": 300, "interval": 1}),
            (400, {"error": "authorization_pending"}),
            (200, {"access_token": make_jwt(openai_claims()), "refresh_token": "rt.1.NEW", "expires_in": 3600}),
        ]
        prompts, waits = [], []

        creds = device_code_login(
            "openai-codex",
            client_id="app_test",
            on_prompt=prompts.append,
            on_wait=waits.append,
            sleeper=lambda _s: None,
        )

        assert prompts[0].user_code == "ABCD-1234"
        assert creds.token.startswith("eyJ")
        assert oauth_entry_for("openai-codex")["refresh_token"] == "rt.1.NEW"
        assert waits == [1]
        poll = FakeOAuth.calls[-1]["body"]
        assert "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Adevice_code" in poll

    def test_refused_login_raises(self, fake_oauth, monkeypatch):
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        FakeOAuth.responses = [
            (200, {"device_code": "dc-1", "user_code": "ABCD-1234", "verification_uri": "https://x", "expires_in": 300, "interval": 1}),
            (400, {"error": "access_denied", "error_description": "user refused the sign-in"}),
        ]
        with pytest.raises(DeviceLoginError, match="user refused"):
            device_code_login(
                "openai-codex", client_id="app_test", sleeper=lambda _s: None
            )

    def test_expired_device_code_raises(self, fake_oauth, monkeypatch):
        point_provider_at_fake(monkeypatch, fake_oauth.base)
        FakeOAuth.responses = [
            (200, {"device_code": "dc-1", "user_code": "ABCD-1234", "verification_uri": "https://x", "expires_in": 1, "interval": 1}),
            (400, {"error": "expired_token"}),
        ]
        with pytest.raises(DeviceLoginError):
            device_code_login(
                "openai-codex",
                client_id="app_test",
                deadline_s=0,
                sleeper=lambda _s: None,
            )

    def test_provider_without_oauth_flow_raises(self):
        with pytest.raises(DeviceLoginError, match="no OAuth flow"):
            device_code_login("homebase")

    def test_grok_needs_an_explicit_client_id(self, monkeypatch):
        """xAI publishes no public client_id, so login must not guess one."""
        monkeypatch.delenv("XAI_OAUTH_CLIENT_ID", raising=False)
        with pytest.raises(DeviceLoginError, match="XAI_OAUTH_CLIENT_ID"):
            device_code_login("grok")


class TestProviderIntegration:
    def test_build_provider_uses_owned_oauth_token(self, fake_oauth, monkeypatch):
        from titan.config import HarnessConfig
        from titan.provider import build_provider_from_config

        point_provider_at_fake(monkeypatch, fake_oauth.base)
        fresh = make_jwt(openai_claims())
        store_tokens(
            "openai-codex",
            {"access_token": make_jwt({**openai_claims(), "exp": int(time.time()) - 10}), "refresh_token": "rt.1.AA", "expires_in": -1},
            "app_test",
        )
        FakeOAuth.responses = [(200, {"access_token": fresh, "refresh_token": "rt.2.BB", "expires_in": 3600})]

        cfg = HarnessConfig()
        cfg.provider = "openai-codex"
        cfg.api_keys = {}
        provider = build_provider_from_config(cfg)

        assert provider.api_key == fresh
