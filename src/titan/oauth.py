"""OAuth identity, subscription validation, and token storage.

Titan reads OAuth tokens for the Codex and Grok families. This module answers
three questions about a resolved token:

* who signed in (the ``sub`` claim and friends),
* is the subscription behind it currently usable, and
* may Titan refresh it (only true for tokens Titan minted itself).

Tokens minted by other tools (the Codex CLI's ``~/.codex/auth.json``, Hermes,
pi) are read-only for Titan: their refresh tokens rotate on use, and refreshing
one strands the signing-in tool that owns it.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .auth import OpenAICredentials

# OpenAI's OAuth issuer, used as the origin for the device + token endpoints the
# Codex CLI uses. Titan only POSTs a refresh_token here when Titan owns it.
OPENAI_AUTH_ORIGIN = "https://auth.openai.com"

# xAI's OAuth issuer is live at this path and validates client_id as a UUID. It
# publishes no public client_id and no authorization-server metadata, so the
# device-code flow is opt-in via XAI_OAUTH_CLIENT_ID rather than guessed at.
XAI_AUTH_ORIGIN = "https://auth.x.ai"

# Refresh this many seconds before the access token actually expires, so an
# in-flight request never starts on a token that dies mid-flight.
REFRESH_SKEW_SECONDS = 120

# Providers whose tokens come from an OAuth flow rather than a plain API key.
OAUTH_PROVIDER_SPECS: dict[str, dict[str, str]] = {
    "openai-codex": {
        "token_url": f"{OPENAI_AUTH_ORIGIN}/oauth/token",
        "device_code_url": f"{OPENAI_AUTH_ORIGIN}/oauth/device/authorize",
        "client_id_env": "OPENAI_OAUTH_CLIENT_ID",
        "default_client_id": "app_EMoamEEZ73f0CkXaXp7hrann",
        "scope": "openid profile email offline_access",
        "audience": "https://api.openai.com/v1",
    },
    "grok": {
        "token_url": f"{XAI_AUTH_ORIGIN}/oauth2/token",
        "device_code_url": f"{XAI_AUTH_ORIGIN}/oauth2/device/code",
        "client_id_env": "XAI_OAUTH_CLIENT_ID",
        "default_client_id": "",
        "scope": "openid profile email offline_access",
        "audience": "",
    },
}

# Provider name -> OAuth spec family. "xai" and "xai-oauth" are the historical
# names for the same OAuth-backed Grok endpoint.
OAUTH_FAMILY_ALIASES: dict[str, str] = {
    "openai-codex": "openai-codex",
    "codex": "openai-codex",
    "grok": "grok",
    "xai": "grok",
    "xai-oauth": "grok",
}

# Subscription is expired/absent, but plans such as plus/pro are billed on a
# window that the token does not always track, so the warning is advisory.
_PLAN_WITHOUT_WINDOW = {"plus", "pro", "team", "business", "enterprise", "chatgptpro"}


def _home() -> Path:
    return Path(os.environ.get("TITAN_HOME") or (Path.home() / ".titan"))


def oauth_store_path() -> Path:
    """Where Titan keeps the OAuth tokens Titan itself minted."""
    return _home() / "auth.json"


def oauth_home_override() -> Optional[Path]:
    """Set when a test redirected credential discovery away from the real home."""
    home = os.environ.get("TITAN_HOME", "").strip()
    return Path(home) if home else None


def oauth_spec(provider: str) -> Optional[dict[str, str]]:
    """Return the OAuth spec for an OAuth-backed provider, else None."""
    family = OAUTH_FAMILY_ALIASES.get((provider or "").strip().lower())
    return OAUTH_PROVIDER_SPECS.get(family) if family else None


def oauth_family(provider: str) -> Optional[str]:
    return OAUTH_FAMILY_ALIASES.get((provider or "").strip().lower())


# ---------------------------------------------------------------------------
# JWT decoding
# ---------------------------------------------------------------------------


def decode_jwt_claims(token: str) -> dict[str, Any]:
    """Decode a JWT payload without verifying its signature.

    Used only to display identity and subscription claims that the provider
    already sent us. Never treats the payload as authenticated.
    """
    parts = (token or "").strip().split(".")
    if len(parts) < 2:
        raise ValueError("not a JWT: expected 3 dot-separated segments")
    payload = parts[1]
    payload += "=" * (-len(payload) % 4)
    try:
        raw = base64.urlsafe_b64decode(payload.encode("ascii"))
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"malformed JWT payload: {exc}") from exc
    try:
        claims = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"JWT payload is not JSON: {exc}") from exc
    if not isinstance(claims, dict):
        raise ValueError("JWT payload is not an object")
    return claims


def _epoch_to_iso(value: Any) -> Optional[str]:
    try:
        seconds = int(value)
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _parse_time(value: Any) -> Optional[datetime]:
    """Accept either an epoch value or an ISO-8601 string."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return datetime.fromtimestamp(int(text), timezone.utc)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


@dataclass
class TokenIdentity:
    """Who a token belongs to and what subscription stands behind it."""

    subject: str = ""
    user_id: str = ""
    account_id: str = ""
    email: str = ""
    name: str = ""
    plan_type: str = ""
    subscription_active_start: Optional[datetime] = None
    subscription_active_until: Optional[datetime] = None
    issuer: str = ""
    audience: Any = None
    scopes: list[str] = field(default_factory=list)
    issued_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    claims: dict[str, Any] = field(default_factory=dict)

    @property
    def identity_label(self) -> str:
        """Shortest human-unique handle: email, else user id, else subject."""
        return self.email or self.user_id or self.subject

    @property
    def plan_label(self) -> str:
        return self.plan_type or "unknown"

    def subscription_state(self, now: Optional[datetime] = None) -> str:
        """active | expired | not_started | unknown."""
        now = now or datetime.now(timezone.utc)
        start, until = self.subscription_active_start, self.subscription_active_until
        if start and now < start:
            return "not_started"
        if until and now >= until:
            return "expired"
        if until or self.plan_type in _PLAN_WITHOUT_WINDOW:
            return "active"
        return "unknown"

    def token_expired(self, now: Optional[datetime] = None, skew_s: int = 0) -> bool:
        now = now or datetime.now(timezone.utc)
        if self.expires_at is None:
            return False
        return now.timestamp() >= (self.expires_at.timestamp() - skew_s)


def _first_str(*values: Any) -> str:
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return ""


def identity_from_claims(claims: dict[str, Any]) -> TokenIdentity:
    """Read identity out of the namespaces each issuer uses.

    OpenAI nests account, plan and subscription fields under a
    ``https://api.openai.com/auth`` claim; xAI-style issuers put them at the
    top level. Both are read so a Grok token and a Codex token yield the same
    shape.
    """
    openai_ns: dict[str, Any] = {}
    xai_ns: dict[str, Any] = {}
    for key, value in claims.items():
        if isinstance(value, dict) and "api.openai.com/auth" in key:
            openai_ns = value
        elif isinstance(value, dict) and ("x.ai/auth" in key or "xai/auth" in key):
            xai_ns = value
    profile = claims.get("https://api.openai.com/profile")
    profile = profile if isinstance(profile, dict) else {}

    account_ns = openai_ns or xai_ns
    expires_at_raw = claims.get("exp")
    issued_at_raw = claims.get("iat")

    scopes = claims.get("scp") or claims.get("scope") or []
    if isinstance(scopes, str):
        scopes = scopes.split()
    if not isinstance(scopes, list):
        scopes = []

    return TokenIdentity(
        subject=_first_str(claims.get("sub")),
        user_id=_first_str(
            account_ns.get("user_id"),
            account_ns.get("chatgpt_user_id"),
            claims.get("user_id"),
        ),
        account_id=_first_str(
            account_ns.get("chatgpt_account_id"),
            account_ns.get("account_id"),
            claims.get("account_id"),
        ),
        email=_first_str(profile.get("email"), claims.get("email")),
        name=_first_str(profile.get("name"), claims.get("name")),
        plan_type=_first_str(
            account_ns.get("chatgpt_plan_type"),
            account_ns.get("plan"),
            claims.get("plan_type"),
        ).lower(),
        subscription_active_start=_parse_time(
            account_ns.get("chatgpt_subscription_active_start")
        ),
        subscription_active_until=_parse_time(
            account_ns.get("chatgpt_subscription_active_until")
        ),
        issuer=_first_str(claims.get("iss")),
        audience=claims.get("aud"),
        scopes=[str(s) for s in scopes],
        issued_at=(
            _parse_time(issued_at_raw) if issued_at_raw is not None else None
        ),
        expires_at=_parse_time(expires_at_raw) if expires_at_raw is not None else None,
        claims=claims,
    )


def identity_from_token(token: str) -> Optional[TokenIdentity]:
    try:
        return identity_from_claims(decode_jwt_claims(token))
    except ValueError:
        # opaque / api-key tokens carry no claims; subscription checks skip them.
        return None


# ---------------------------------------------------------------------------
# Subscription validation
# ---------------------------------------------------------------------------


@dataclass
class SubscriptionCheck:
    level: str  # "ok" | "warn" | "error"
    code: str
    message: str

    @property
    def ok(self) -> bool:
        return self.level in {"ok", "warn"}


def validate_subscription(
    identity: Optional[TokenIdentity], now: Optional[datetime] = None
) -> list[SubscriptionCheck]:
    """Report on the subscription standing behind a token.

    Advisory: an expired subscription window does not by itself mean inference
    is blocked, so this only hard-fails on a missing or expired token.
    """
    if identity is None:
        return []
    now = now or datetime.now(timezone.utc)
    checks: list[SubscriptionCheck] = []

    state = identity.subscription_state(now)
    has_window = identity.subscription_active_start or identity.subscription_active_until
    if state == "expired" and identity.subscription_active_until:
        until = identity.subscription_active_until.astimezone(timezone.utc)
        days = (now - until).days
        checks.append(
            SubscriptionCheck(
                "warn",
                "subscription_expired",
                f"subscription '{identity.plan_label}' active until "
                f"{until.date()} ({days} day{'s' if days != 1 else ''} ago)",
            )
        )
    elif state == "not_started" and identity.subscription_active_start:
        checks.append(
            SubscriptionCheck(
                "warn",
                "subscription_not_started",
                f"subscription '{identity.plan_label}' starts "
                f"{identity.subscription_active_start.date()}",
            )
        )
    elif state == "active":
        detail = "" if has_window else " (no subscription window in this token)"
        checks.append(
            SubscriptionCheck(
                "ok",
                "subscription_active",
                f"subscription '{identity.plan_label}' active{detail}",
            )
        )
    else:
        checks.append(
            SubscriptionCheck(
                "warn",
                "subscription_unknown",
                "token carries no subscription claims",
            )
        )

    if identity.token_expired(now):
        assert identity.expires_at is not None
        checks.append(
            SubscriptionCheck(
                "warn",
                "token_expired",
                f"access token expired {identity.expires_at.astimezone(timezone.utc).isoformat()}",
            )
        )
    return checks


def worst_level(checks: list[SubscriptionCheck]) -> str:
    levels = [c.level for c in checks]
    for level in ("error", "warn"):
        if level in levels:
            return level
    return "ok" if checks else "unknown"


def subscription_checks_for(
    identity: Optional[TokenIdentity], now: Optional[datetime] = None
) -> list[SubscriptionCheck]:
    """Subscription checks for an identity, with a note when it is an API key."""
    checks = validate_subscription(identity, now=now)
    if checks:
        return checks
    return [
        SubscriptionCheck(
            "ok", "api_key", "static API key; no subscription claims to validate"
        )
    ]


# ---------------------------------------------------------------------------
# Titan-owned token store
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def load_oauth_store(path: Optional[Path] = None) -> dict[str, Any]:
    """Read Titan's own OAuth token store, or an empty dict if absent/invalid."""
    path = path or oauth_store_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_oauth_entry(
    provider: str, entry: dict[str, Any], path: Optional[Path] = None
) -> Path:
    """Persist a Titan-minted token so a later run can refresh it."""
    path = path or oauth_store_path()
    data = load_oauth_store(path)
    data[provider] = entry
    _atomic_write_json(path, data)
    return path


def oauth_entry_for(provider: str, path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    entry = load_oauth_store(path).get(provider)
    return entry if isinstance(entry, dict) else None


def _entry_from_response(
    provider: str, tokens: dict[str, Any], client_id: str
) -> dict[str, Any]:
    access = str(tokens.get("access_token", ""))
    identity = identity_from_token(access)
    expires_in = tokens.get("expires_in")
    issued_at = time.time()
    entry: dict[str, Any] = {
        "access_token": access,
        "refresh_token": tokens.get("refresh_token") or "",
        "id_token": tokens.get("id_token") or "",
        "client_id": client_id,
        "scope": tokens.get("scope") or "",
        "obtained_at": issued_at,
        "source": "titan:oauth",
    }
    try:
        entry["expires_at"] = issued_at + float(expires_in)
    except (TypeError, ValueError):
        entry["expires_at"] = None
    if identity:
        entry["sub"] = identity.subject
        entry["email"] = identity.email
        entry["account_id"] = identity.account_id or identity.user_id
        entry["plan_type"] = identity.plan_type
    return entry


def store_tokens(provider: str, tokens: dict[str, Any], client_id: str = "") -> Path:
    """Store a provider token response in Titan's own store."""
    return save_oauth_entry(provider, _entry_from_response(provider, tokens, client_id))


# ---------------------------------------------------------------------------
# Resolution (env -> Titan store -> other tools' auth files)
# ---------------------------------------------------------------------------


def _expiring_soon(token: str, skew_s: int = REFRESH_SKEW_SECONDS) -> bool:
    identity = identity_from_token(token)
    return bool(identity and identity.token_expired(skew_s=skew_s))


def _entry_credentials(
    provider: str, entry: dict[str, Any], base_url: Optional[str]
) -> Optional[OpenAICredentials]:
    """Turn a stored store-entry into credentials, honoring expires_at.

    ``expires_at`` is what Titan recorded at mint time; it is checked in addition
    to the JWT's own ``exp`` so an entry can be retired even when the token has
    no decodeable expiry.
    """
    token = str(entry.get("access_token", "")).strip()
    if not token:
        return None
    try:
        exp_float = float(entry["expires_at"]) if entry.get("expires_at") is not None else None
    except (TypeError, ValueError):
        exp_float = None
    if exp_float is not None and time.time() >= exp_float:
        return None
    return _store_credentials(provider, token, base_url, oauth_spec(provider) or {})


def resolve_oauth_credentials(
    provider: str, base_url: str | None = None
) -> Optional[OpenAICredentials]:
    """Resolve a token from Titan's own store, refreshing it if it is expiring.

    Only Titan's store is consulted here. Sign-ins left behind by other tools are
    discovered by ``auth.resolve_provider_credentials``, which the caller falls
    through to when this returns None.
    """
    family = oauth_family(provider)
    spec = oauth_spec(provider)
    if not family or not spec:
        return None

    entry = oauth_entry_for(family) or oauth_entry_for(provider)
    if not entry:
        return None

    creds = _entry_credentials(provider, entry, base_url)
    token = str(entry.get("access_token", "")).strip()
    if not token:
        return None
    if creds is not None and not _expiring_soon(token):
        return creds

    # Titan minted this token, so renewal is Titan's job. If the refresh fails,
    # return None so the caller reports "no credentials" rather than silently
    # sending an expired token.
    if not owned_refresh_token(provider):
        return creds
    return refresh_oauth_token(provider)


def _store_credentials(
    provider: str, token: str, base_url: str | None, spec: dict[str, str]
) -> OpenAICredentials:
    return OpenAICredentials(
        token=token,
        base_url=(base_url or spec.get("audience") or "").strip() or None,
        source=f"titan:{oauth_store_path()}",
    )


def _source_is_titan_minted(entry: dict[str, Any]) -> bool:
    """True when the entry's refresh_token belongs to Titan.

    Ownership is tracked on the refresh token, because that is the credential a
    refresh consumes. ``refresh_source`` records who obtained the current
    refresh_token, which a later ``source`` write (for example, recording that
    the accompanying access token was read from another tool's auth file) must
    not overwrite. Entries predating that field fall back to ``source``.
    """
    source = str(entry.get("refresh_source") or entry.get("source") or "")
    return source.startswith("titan")


def owned_refresh_token(provider: str) -> Optional[tuple[str, str]]:
    """Return ``(refresh_token, client_id)`` if Titan minted this provider's token.

    Returns None for tokens Titan borrowed from another tool: refreshing those
    rotates the token out from under the tool that owns the sign-in.
    """
    family = oauth_family(provider)
    if not family:
        return None
    entry = oauth_entry_for(family) or oauth_entry_for(provider)
    if not entry:
        return None
    if not _source_is_titan_minted(entry):
        return None
    refresh = str(entry.get("refresh_token", "")).strip()
    if not refresh:
        return None
    client_id = str(entry.get("client_id", "")).strip()
    return refresh, client_id


def refresh_access_token(
    refresh_token: str, client_id: str, token_url: str, timeout: float = 20.0
) -> dict[str, Any]:
    """Exchange a refresh_token for a fresh access token.

    Synchronous and error-raising; ``refresh_oauth_token`` is the
    fire-and-forget wrapper callers use.
    """
    body = urllib.parse.urlencode(
        {
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": refresh_token,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        token_url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        raise RuntimeError(f"refresh failed with HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"refresh request failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"refresh response was not JSON: {exc}") from exc

    if not isinstance(payload, dict) or not str(payload.get("access_token", "")).strip():
        raise RuntimeError("refresh response carried no access_token")
    return payload


def refresh_oauth_token(provider: str) -> Optional[OpenAICredentials]:
    """Refresh and persist a Titan-minted token; None if not refreshable."""
    spec = oauth_spec(provider)
    if not spec:
        return None
    owned = owned_refresh_token(provider)
    if not owned:
        return None
    refresh, client_id = owned
    client_id = client_id or os.getenv(spec["client_id_env"], spec["default_client_id"])
    try:
        tokens = refresh_access_token(refresh, client_id, spec["token_url"])
    except RuntimeError:
        return None
    save_oauth_entry(
        oauth_family(provider) or provider,
        _entry_from_response(provider, tokens, client_id),
    )
    return OpenAICredentials(
        token=str(tokens["access_token"]),
        base_url=spec.get("audience") or None,
        source=f"titan:{oauth_store_path()}",
    )


def ensure_fresh_credentials(
    provider: str, base_url: str | None = None
) -> Optional[OpenAICredentials]:
    """Credential resolution with automatic renewal for Titan-owned tokens."""
    creds = resolve_oauth_credentials(provider, base_url=base_url)
    if creds is not None:
        return creds
    # Nothing usable in Titan's store. If an owned token exists but its access
    # token is gone, renew it; otherwise the caller resolves elsewhere.
    return refresh_oauth_token(provider)


# ---------------------------------------------------------------------------
# Device-code login
# ---------------------------------------------------------------------------


@dataclass
class DeviceCode:
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int = 1800
    interval: int = 5
    verification_uri_complete: str = ""


class DeviceLoginError(RuntimeError):
    """Login could not be started or completed; message is user-facing."""


def request_device_code(
    provider: str, client_id: Optional[str] = None, timeout: float = 20.0
) -> DeviceCode:
    """Start a device-code login. Raises DeviceLoginError if it cannot start."""
    spec = oauth_spec(provider)
    if not spec:
        raise DeviceLoginError(
            f"provider '{provider}' has no OAuth flow; configure an API key instead"
        )
    resolved_client = (client_id or os.getenv(spec["client_id_env"], spec["default_client_id"])).strip()
    if not resolved_client:
        raise DeviceLoginError(
            f"no OAuth client id for {provider}: set {spec['client_id_env']} to the "
            f"client id your OAuth app issues"
        )

    body = urllib.parse.urlencode(
        {
            "client_id": resolved_client,
            "scope": spec["scope"],
        }
    ).encode("utf-8")
    if spec.get("audience"):
        body += ("&" + urllib.parse.urlencode({"audience": spec["audience"]})).encode()

    req = urllib.request.Request(
        spec["device_code_url"],
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raise DeviceLoginError(f"device code request rejected: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise DeviceLoginError(f"device code request failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DeviceLoginError("device code response was not JSON") from exc

    if not isinstance(payload, dict) or not payload.get("device_code"):
        raise DeviceLoginError(f"device code response had no device_code: {str(payload)[:160]}")

    return DeviceCode(
        device_code=str(payload["device_code"]),
        user_code=str(payload.get("user_code", "")),
        verification_uri=str(payload.get("verification_uri", "")),
        expires_in=int(payload.get("expires_in") or 1800),
        interval=int(payload.get("interval") or 5),
        verification_uri_complete=str(payload.get("verification_uri_complete", "")),
    )


def _poll_device_code(
    provider: str, device: DeviceCode, client_id: str, timeout: float = 20.0
) -> Optional[dict[str, Any]]:
    """One poll of the token endpoint. Returns tokens, or None while pending."""
    spec = oauth_spec(provider) or {}
    body = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "device_code": device.device_code,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        spec["token_url"],
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8", errors="replace"))
        except Exception:
            detail = {}
        error = str((detail or {}).get("error", "")).strip()
        if error in {"authorization_pending", "slow_down", "authorization_pending_slow_down"}:
            return None
        raise DeviceLoginError(
            (detail or {}).get("error_description") or f"device login failed: {error or exc.code}"
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise DeviceLoginError(f"device login poll failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DeviceLoginError("device login poll returned non-JSON") from exc

    if isinstance(payload, dict) and payload.get("access_token"):
        return payload
    return None


def device_code_login(
    provider: str,
    client_id: Optional[str] = None,
    on_prompt: Any = None,
    on_wait: Any = None,
    deadline_s: Optional[float] = None,
    sleeper: Any = None,
    clock: Any = None,
) -> OpenAICredentials:
    """Run a device-code login to completion and store the resulting tokens.

    ``on_prompt(device)`` renders the user code; ``on_wait(seconds)`` is called
    before each poll. Returns the credentials, raising DeviceLoginError on
    denial or expiry.
    """
    import time as _time

    sleeper = sleeper or _time.sleep
    clock = clock or _time.monotonic

    spec = oauth_spec(provider) or {}
    resolved_client = (client_id or os.getenv(spec.get("client_id_env", ""), spec.get("default_client_id", ""))).strip()
    device = request_device_code(provider, resolved_client)

    if on_prompt:
        on_prompt(device)

    limit = deadline_s if deadline_s is not None else float(device.expires_in)
    interval = max(1, device.interval)
    started = clock()
    while True:
        if sleeper is not None and clock() - started > limit:
            raise DeviceLoginError("device code expired before it was approved")
        tokens = _poll_device_code(provider, device, resolved_client)
        if tokens is not None:
            family = oauth_family(provider) or provider
            save_oauth_entry(family, _entry_from_response(provider, tokens, resolved_client))
            return OpenAICredentials(
                token=str(tokens["access_token"]),
                base_url=spec.get("audience") or None,
                source=f"titan:{oauth_store_path()}",
            )
        if on_wait:
            on_wait(interval)
        sleeper(interval)


# ---------------------------------------------------------------------------
# Re-authentication triggers
# ---------------------------------------------------------------------------


@dataclass
class AuthStatus:
    """Whether the current credentials work, and how to fix them if not."""

    provider: str
    state: str  # ok | stale | expired | missing
    message: str
    reauth_required: bool
    command: str
    identity: Optional[TokenIdentity] = None
    source: str = ""

    @property
    def needs_attention(self) -> bool:
        return self.state != "ok"


def credential_source(provider: str, cfg: Any = None, base_url: str | None = None) -> str:
    """Where the token the provider is actually using came from."""
    cfg = cfg if cfg is not None else load_harness_config()
    stored = (cfg.api_keys.get(provider) or "").strip()
    if stored:
        return f"api_keys.{provider}"
    resolved = resolve_provider_credentials(
        provider,
        api_key_env=oauth_token_env_for(provider, cfg),
        base_url=base_url,
    )
    return resolved.source if resolved else ""


def oauth_token_env_for(provider: str, cfg: Any = None) -> Optional[str]:
    if provider in ("openai", "openai-codex") and cfg is not None:
        return cfg.oauth_token_env
    return None


def auth_status(
    provider: str, cfg: Any = None, skew_s: int = REFRESH_SKEW_SECONDS
) -> AuthStatus:
    """Classify the credentials a run would use, and how to re-authenticate.

    Titan can renew tokens it minted itself; anything else belongs to another
    tool and needs the user to sign in again.
    """
    from .config import load_harness_config as _load
    from .provider import build_provider_from_config

    cfg = cfg if cfg is not None else _load()
    reauth = f"titan login --provider {provider}"
    name = (provider or "").strip()
    if not name or name == "mock":
        return AuthStatus(name, "ok", "no credentials needed", False, "")

    # A token Titan minted is Titan's to renew, so the user is never asked to
    # re-authenticate while a usable refresh_token is on disk.
    if owned_refresh_token(name):
        return AuthStatus(name, "ok", "Titan can renew this token", False, "")

    resolved = build_provider_from_config(cfg)
    token = resolved.api_key
    if not token:
        return AuthStatus(
            name, "missing", "No credentials found.", True, reauth
        )

    identity = identity_from_token(token)
    source = credential_source(name, cfg, resolved.api_base)

    # Managed elsewhere means an API key or an env token: neither expires in a
    # way Titan can fix, so a decodeable expiry is the only signal available.
    if identity and identity.token_expired(skew_s=0):
        return AuthStatus(
            name, "expired",
            f"Access token expired {identity.token_expires_at or 'earlier'} ({source}).",
            True, reauth, identity, source,
        )
    if identity and identity.token_expired(skew_s=skew_s):
        return AuthStatus(
            name, "stale",
            f"Access token expires within {skew_s // 60} minutes ({source}).",
            True, reauth, identity, source,
        )
    if not source.startswith("titan:"):
        return AuthStatus(
            name, "stale",
            f"Titan cannot renew this token ({source}); sign in to enable automatic renewal.",
            True, reauth, identity, source,
        )
    return AuthStatus(name, "ok", "", False, "", identity, source)
