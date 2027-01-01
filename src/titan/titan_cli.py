from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from rich.console import Console

from .config import (
    get_config_key,
    load_harness_config,
    resolve_config_path,
    unset_config_key,
    update_config_key,
    write_default_config,
)
from .titan import TitanHarness
from .provider import build_provider_from_config
from .auth import resolve_provider_credentials
from .oauth import (
    DeviceLoginError,
    OAUTH_PROVIDER_SPECS,
    device_code_login,
    identity_from_token,
    oauth_spec,
    oauth_store_path,
    owned_refresh_token,
    subscription_checks_for,
    worst_level,
)
from .session import SessionStore
from .tools import default_registry
from .types import Message, Role
from .skills import (
    build_skill_system_context,
    create_local_skill,
    delete_local_skill,
    discover_skills,
    get_active_skills,
    load_skill_text,
    unuse_skill,
    use_skill,
)
from .evals import run_accuracy_eval
from .git_checkpoint import (
    GitCheckpointError,
    format_checkpoint_list,
    list_checkpoints,
    restore_checkpoint,
)
from .tools import _todo_path as tool_todo_path


PARITY_REPORT_PATH = Path(".titan/parity-report.json")


def _build_harness(provider: str | None = None, model: str | None = None) -> TitanHarness:
    cfg = load_harness_config(provider_override=provider, model_override=model)
    provider_client = build_provider_from_config(cfg)
    tools = default_registry()
    return TitanHarness(
        provider=provider_client,
        tools=tools,
        config=cfg,
        session_store=SessionStore(str(tools.cwd / ".titan" / "session.jsonl")),
    )


def cmd_run(task: str, provider: str | None = None, model: str | None = None) -> int:
    c = Console()
    harness = _build_harness(provider=provider, model=model)
    skill_ctx = build_skill_system_context()
    sys_prompt = "You are Titan. Be resilient and tool-first."
    if skill_ctx:
        sys_prompt += "\n\nUse these loaded skills as guidance:\n" + skill_ctx
    history = [Message(role=Role.SYSTEM, content=sys_prompt)]
    out = harness.run_with_callback(task, history)
    c.print(out.text)
    c.print(f"trace_id={harness.session_store.trace_id} stop={out.stop.reason.value} iter={out.stop.iterations} tools={out.stop.tool_calls_total}")
    return 0


def cmd_replay(trace_id: str) -> int:
    c = Console()
    p = Path(".titan/trajectories") / f"{trace_id}.json"
    if not p.exists():
        c.print(f"trace not found: {trace_id}")
        return 1
    data = json.loads(p.read_text())
    c.print_json(data=json.dumps(data))
    return 0


def cmd_setup(force: bool = False) -> int:
    c = Console()
    path = resolve_config_path()
    created = write_default_config(path, force=force)
    if created:
        c.print(f"created config: {path}")
        return 0
    c.print(f"config already exists: {path} (use --force to overwrite)")
    return 0


def cmd_config_show(verbose: bool = False) -> int:
    c = Console()
    path = resolve_config_path()
    if not path.exists():
        c.print(f"config not found: {path}")
        c.print("run: titan setup")
        return 1
    try:
        data = json.loads(path.read_text())
    except Exception:
        c.print(path.read_text().strip())
        return 0
    if isinstance(data, dict) and isinstance(data.get("api_keys"), dict):
        data["api_keys"] = {k: "********" for k in data["api_keys"]}

    if verbose:
        # Show config keys with descriptions.
        key_descriptions: dict[str, str] = {
            "provider": "LLM provider to use (openai, openai-codex, xai, groq, cerebras, deepseek, mistral, zai, moonshotai, litert, homebase, mlx-moe, openrouter)",
            "model": "Model name (provider-specific; e.g. gpt-5.4, grok-4)",
            "api_base": "Custom API base URL (empty = provider default)",
            "api_keys": "Provider API keys, redacted in output",
            "auth_mode": "Authentication mode (oauth or api_key)",
            "oauth_token_env": "Environment variable name for OAuth token",
            "api_key_env": "Environment variable name for API key",
            "max_iterations": "Maximum loop iterations (default 75 for resilient mode)",
            "max_wall_clock_ms": "Maximum wall-clock time in milliseconds (default 600000 = 10 minutes)",
            "max_tool_calls_per_iteration": "Max tool calls allowed per iteration (default 8)",
            "max_tool_calls_total": "Total tool call budget for the entire run (default 256)",
            "max_consecutive_empty_turns": "Consecutive empty assistant turns before error (default 3)",
            "chat_recaps_enabled": "Show periodic progress updates in chat (default false)",
            "learning_enabled": "Auto-distill skills from successful trajectories (default false)",
            "permission_mode": "Tool permission mode: allow (no checks) or deny (prompt for dangerous ops)",
            "retry": "Retry configuration (nested: max_retries, base_delay_ms, max_delay_ms)",
        }
        c.print(f"Config file: {path}\n")
        for key_path, desc in key_descriptions.items():
            value = _deep_get(data, key_path, None) if isinstance(data, dict) else None
            display_value = _redact_if_keys(value)
            c.print(f"  {key_path} = {display_value!r}")
            c.print(f"    # {desc}")
            c.print()
        return 0

    c.print(json.dumps(data, indent=2))
    return 0


def _deep_get(obj, key, default=None):
    """Get a nested dict value by dotted key path."""
    cur = obj
    for part in str(key).split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _redact_if_keys(value):
    """Redact API keys in displayed values."""
    if isinstance(value, dict):
        return {k: "********" if k == "api_keys" or k.startswith("api_keys.") else _redact_if_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_if_keys(v) for v in value]
    return value


def cmd_config_set(key: str, value: str) -> int:
    c = Console()
    path = resolve_config_path()
    update_config_key(path, key, value)
    c.print(f"updated {key} in {path}")
    return 0


def cmd_config_get(key: str) -> int:
    c = Console()
    path = resolve_config_path()
    value = get_config_key(path, key)
    if value is None:
        c.print(f"key not found: {key}")
        return 1
    if key == "api_keys" or key.startswith("api_keys."):
        c.print("********" if value else "")
        return 0
    c.print(json.dumps(value) if isinstance(value, (dict, list, bool, int)) else str(value))
    return 0


def cmd_config_unset(key: str) -> int:
    c = Console()
    path = resolve_config_path()
    ok = unset_config_key(path, key)
    if not ok:
        c.print(f"key not found: {key}")
        return 1
    c.print(f"removed {key} from {path}")
    return 0


def cmd_capability() -> int:
    c = Console()
    cfg = load_harness_config()
    tool_names = ", ".join(t["function"]["name"] for t in default_registry().definitions())
    active = get_active_skills()
    c.print("Titan capability")
    c.print(f"provider={cfg.provider}")
    c.print(f"model={cfg.model}")
    c.print(f"tools={tool_names}")
    c.print(f"skills_active={','.join(active) if active else '(none)'}")
    c.print("interfaces=cli,tui")
    return 0


def cmd_skills_list() -> int:
    c = Console()
    skills = discover_skills()
    if not skills:
        c.print("no skills discovered")
        return 0
    for s in skills:
        c.print(f"{s.slug}\t{s.path}")
    return 0


def cmd_skills_active() -> int:
    c = Console()
    active = get_active_skills()
    if not active:
        c.print("(none)")
        return 0
    for s in active:
        c.print(s)
    return 0


def cmd_skills_use(slug: str) -> int:
    c = Console()
    ok = use_skill(slug)
    if not ok:
        c.print(f"skill not found: {slug}")
        return 1
    c.print(f"enabled skill: {slug}")
    return 0


def cmd_skills_unuse(slug: str) -> int:
    c = Console()
    ok = unuse_skill(slug)
    if not ok:
        c.print(f"skill not active: {slug}")
        return 1
    c.print(f"disabled skill: {slug}")
    return 0


def cmd_skills_view(slug: str) -> int:
    c = Console()
    txt = load_skill_text(slug)
    if txt is None:
        c.print(f"skill not found: {slug}")
        return 1
    c.print(txt)
    return 0


def cmd_skills_create(slug: str, content: str) -> int:
    c = Console()
    try:
        entry = create_local_skill(slug, content)
    except Exception as e:
        c.print(f"failed to create skill: {e}")
        return 1
    c.print(f"created skill: {entry.slug}\t{entry.path}")
    return 0


def cmd_skills_delete(slug: str) -> int:
    c = Console()
    ok = delete_local_skill(slug)
    if not ok:
        c.print(f"skill not found: {slug}")
        return 1
    c.print(f"deleted skill: {slug}")
    return 0


def _read_session_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def cmd_sessions_recent(limit: int = 5) -> int:
    c = Console()
    rows = _read_session_rows(Path(".titan/session.jsonl"))
    if not rows:
        c.print("no sessions yet")
        return 0

    by_trace: dict[str, dict] = {}
    for r in rows:
        tid = str(r.get("trace_id", "")).strip()
        if not tid:
            continue
        ts = int(r.get("ts", 0) or 0)
        role = str(r.get("role", ""))
        content = str(r.get("content", "")).strip()
        entry = by_trace.setdefault(tid, {"trace_id": tid, "ts": ts, "preview": ""})
        if ts >= entry["ts"]:
            entry["ts"] = ts
        if role == "user" and content and not entry["preview"]:
            entry["preview"] = content[:120]

    recent = sorted(by_trace.values(), key=lambda x: x["ts"], reverse=True)[: max(1, limit)]
    for item in recent:
        c.print(f"{item['trace_id']}\t{item['ts']}\t{item['preview']}")
    return 0


def cmd_sessions_search(query: str, limit: int = 5) -> int:
    c = Console()
    q = query.strip().lower()
    if not q:
        c.print("query cannot be empty")
        return 1

    rows = _read_session_rows(Path(".titan/session.jsonl"))
    if not rows:
        c.print("no sessions yet")
        return 0

    scores: dict[str, int] = defaultdict(int)
    previews: dict[str, str] = {}
    ts_by_trace: dict[str, int] = {}

    for r in rows:
        tid = str(r.get("trace_id", "")).strip()
        if not tid:
            continue
        content = str(r.get("content", ""))
        role = str(r.get("role", ""))
        ts = int(r.get("ts", 0) or 0)
        ts_by_trace[tid] = max(ts_by_trace.get(tid, 0), ts)
        if q in content.lower():
            scores[tid] += 1
            if tid not in previews and role == "user":
                previews[tid] = content.strip()[:120]

    ranked = sorted(scores.items(), key=lambda kv: (kv[1], ts_by_trace.get(kv[0], 0)), reverse=True)[: max(1, limit)]
    if not ranked:
        c.print("no matches")
        return 0

    for tid, score in ranked:
        c.print(f"{tid}\tscore={score}\tts={ts_by_trace.get(tid, 0)}\t{previews.get(tid, '')}")
    return 0


def cmd_eval_accuracy() -> int:
    c = Console()
    results = run_accuracy_eval()
    passed = 0
    for r in results:
        ok = "PASS" if r.passed else "FAIL"
        c.print(f"{ok}\t{r.name}\texpected={r.expected.value}\tactual={r.actual.value}")
        if r.passed:
            passed += 1
    c.print(f"summary\t{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


def cmd_parity_report(write_path: Path = PARITY_REPORT_PATH) -> int:
    c = Console()
    cfg = load_harness_config()
    tools = [t["function"]["name"] for t in default_registry().definitions()]
    skills_total = len(discover_skills())
    skills_active = get_active_skills()
    evals = run_accuracy_eval()
    eval_passed = sum(1 for e in evals if e.passed)

    report = {
        "provider": cfg.provider,
        "model": cfg.model,
        "tools": tools,
        "skills": {
            "total": skills_total,
            "active": skills_active,
        },
        "accuracy_eval": {
            "passed": eval_passed,
            "total": len(evals),
            "cases": [
                {
                    "name": e.name,
                    "expected": e.expected.value,
                    "actual": e.actual.value,
                    "passed": e.passed,
                }
                for e in evals
            ],
        },
        "commands": {
            "setup": True,
            "config": True,
            "skills": True,
            "sessions": True,
            "todo": True,
            "memory": True,
            "eval": True,
            "doctor": True,
            "undo": True,
            "checkpoints": True,
        },
    }

    write_path.parent.mkdir(parents=True, exist_ok=True)
    write_path.write_text(json.dumps(report, indent=2) + "\n")

    c.print(f"wrote parity report: {write_path}")
    c.print(f"accuracy_eval: {eval_passed}/{len(evals)} passed")
    return 0 if eval_passed == len(evals) else 1


def _read_json_obj(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def cmd_todo_get() -> int:
    c = Console()
    p = tool_todo_path(default_registry())
    data = _read_json_obj(p)
    c.print(json.dumps({"todos": data.get("todos", [])}, indent=2))
    return 0


def cmd_todo_set(todos_json: str) -> int:
    c = Console()
    try:
        raw = json.loads(todos_json)
    except Exception as e:
        c.print(f"invalid todos json: {e}")
        return 1
    if not isinstance(raw, list):
        c.print("todos json must be a list")
        return 1
    reg = default_registry()
    tr = reg.execute("todo_cli", "todo_set", {"todos": raw})
    if tr.is_error:
        c.print(tr.content)
        return 1
    c.print(tr.content)
    return 0


def cmd_memory_get(query: str | None = None) -> int:
    c = Console()
    reg = default_registry()
    args = {"query": query} if query else {}
    tr = reg.execute("mem_get", "memory_get", args)
    if tr.is_error:
        c.print(tr.content)
        return 1
    c.print(tr.content)
    return 0


def cmd_memory_add(content: str) -> int:
    c = Console()
    reg = default_registry()
    tr = reg.execute("mem_add", "memory_add", {"content": content})
    if tr.is_error:
        c.print(tr.content)
        return 1
    c.print(tr.content)
    return 0


def cmd_memory_remove(contains: str) -> int:
    c = Console()
    reg = default_registry()
    tr = reg.execute("mem_rm", "memory_remove", {"contains": contains})
    if tr.is_error:
        c.print(tr.content)
        return 1
    c.print(tr.content)
    return 0


def cmd_doctor() -> int:
    c = Console()
    problems: list[str] = []

    expected_venv = str((Path.cwd() / ".venv").resolve())
    active_venv = os.environ.get("VIRTUAL_ENV")

    c.print("Titan doctor")
    c.print(f"cwd={Path.cwd()}")
    c.print(f"python={sys.executable}")
    c.print(f"active_venv={active_venv or '(none)'}")

    if active_venv:
        active_resolved = str(Path(active_venv).resolve())
        if active_resolved != expected_venv:
            problems.append(
                f"VIRTUAL_ENV mismatch: expected {expected_venv}, got {active_resolved}"
            )

    titan_bin = shutil.which("titan")
    titan_tui_bin = shutil.which("titan-tui")
    c.print(f"which titan={titan_bin or '(not found)'}")
    c.print(f"which titan-tui={titan_tui_bin or '(optional; not found)'}")

    if not titan_bin:
        problems.append("titan not found in PATH")

    # --- Provider and configuration checks ---
    config_path = resolve_config_path()
    c.print(f"config={config_path}")

    if config_path.exists():
        try:
            config_data = json.loads(config_path.read_text())
            provider = config_data.get("provider", "(not set)")
            model = config_data.get("model", "(not set)")
            api_keys = config_data.get("api_keys", {})

            c.print(f"provider={provider}")
            c.print(f"model={model}")

            if provider and provider != "(not set)":
                if provider not in api_keys:
                    # Check if there's an env var for this provider
                    from titan.auth import resolve_provider_credentials
                    try:
                        creds = resolve_provider_credentials(provider, api_key_env=getattr(cfg, 'oauth_token_env', None) if (cfg := load_harness_config()) else None, base_url=config_data.get("api_base") or None)
                        if creds is None:
                            problems.append(f"No API key configured for provider '{provider}'")
                    except Exception:
                        pass  # Some providers may not be available
                else:
                    c.print(f"api_keys.{provider}=******** (configured)")
            else:
                problems.append("No provider configured")

        except Exception as exc:
            problems.append(f"Could not parse config file: {exc}")
    else:
        problems.append(f"Config file not found: {config_path}")

    _doctor_identity(c, problems)

    if problems:
        c.print("\nDoctor status: FAIL")
        for p in problems:
            c.print(f"- {p}")
        c.print("\nSuggested fix:")
        c.print("1) deactivate")
        c.print("2) cd /Users/ghost/Desktop/Titan")
        c.print("3) source .venv/bin/activate")
        c.print("4) hash -r")
        return 1

    c.print("\nDoctor status: OK")
    return 0


def _doctor_identity(c: Console, problems: list[str]) -> None:
    """Print who the configured provider is signed in as, and the sub behind it."""
    cfg = load_harness_config()
    provider = (cfg.provider or "").strip()
    if not provider or provider == "mock":
        return
    resolved = build_provider_from_config(cfg)
    token = resolved.api_key
    if not token:
        return
    source = _credential_source(cfg, provider, token)
    c.print(f"credential={_short_path(source)}")
    _print_identity(c, provider, token)
    _print_renewal(c, provider, source)


def _credential_source(cfg, provider: str, token: str) -> str:
    """Where the token the provider is actually using came from."""
    stored = (cfg.api_keys.get(provider) or "").strip()
    if stored == token:
        return f"config:api_keys.{provider}"
    creds = resolve_provider_credentials(provider, base_url=cfg.api_base or None)
    return creds.source if creds and creds.token == token else "unknown"


def _print_identity(c: Console, provider: str, token: str) -> None:
    identity = identity_from_token(token)
    if identity is None:
        c.print(f"identity={provider} uses an API key (no OAuth identity)")
        return
    c.print(f"identity={identity.identity_label or '(no identity claims)'}")
    c.print(f"  sub={identity.subject or '(none)'}")
    if identity.account_id:
        c.print(f"  account={identity.account_id}")
    checks = subscription_checks_for(identity)
    level = worst_level(checks)
    symbol = {"ok": "OK", "warn": "WARN", "error": "FAIL", "unknown": "?"}[level]
    c.print(f"  subscription[{symbol}]: " + "; ".join(ch.message for ch in checks))


def cmd_whoami() -> int:
    c = Console()
    cfg = load_harness_config()
    provider = (cfg.provider or "").strip()
    if not provider:
        c.print("No provider configured. Run: titan setup")
        return 1
    # Resolve exactly as an inference request would, so whoami reports the token
    # and endpoint a run really uses rather than a second-rate guess.
    resolved = build_provider_from_config(cfg)
    if not resolved.api_key:
        c.print(f"provider={provider}: no credentials resolved")
        c.print(f"Run: titan login --provider {provider}")
        return 1
    c.print(f"provider={provider}")
    c.print(f"model={cfg.model}")
    c.print(f"api_base={resolved.api_base}")
    source = _credential_source(cfg, provider, resolved.api_key)
    c.print(f"source={_short_path(source)}")
    _print_identity(c, provider, resolved.api_key)
    _print_renewal(c, provider, source)
    return 0


def _print_renewal(c: Console, provider: str, source: str) -> None:
    """Say whether Titan can renew this provider's token by itself."""
    if source.startswith("env:"):
        # A token supplied through the environment is the caller's to renew;
        # writing it to disk and refreshing it would surprise the exporter.
        c.print(f"renewal: not managed by Titan (token came from {source.split(':', 1)[1]})")
    elif owned_refresh_token(provider):
        c.print("renewal: Titan owns this token and refreshes it automatically")
    elif oauth_spec(provider):
        c.print("renewal: no Titan-owned token; run 'titan login' to enable automatic renewal")
    else:
        c.print("renewal: not applicable (this provider uses an API key)")


def cmd_login(provider: str | None = None) -> int:
    """Sign in with OAuth for the Codex or Grok providers."""
    c = Console()
    name = (provider or load_harness_config().provider or "").strip()
    if not name:
        c.print("Specify a provider: titan login --provider grok")
        return 1
    if oauth_spec(name) is None:
        c.print(f"'{name}' has no OAuth flow; set an API key with `titan config set`.")
        c.print(f"OAuth providers: {', '.join(sorted(OAUTH_PROVIDER_SPECS))}")
        return 1

    def prompt(device) -> None:
        url = device.verification_uri_complete or device.verification_uri
        c.print(f"\nOpen {url}")
        c.print(f"and enter code: [bold]{device.user_code}[/bold]")
        c.print("Waiting for approval...")

    waits: list[int] = []
    try:
        creds = device_code_login(name, on_prompt=prompt, on_wait=waits.append)
    except DeviceLoginError as exc:
        c.print(f"Login failed: {exc}")
        return 1

    identity = identity_from_token(creds.token)
    c.print("\nSigned in.")
    if identity:
        c.print(f"  identity={identity.identity_label}")
        c.print(f"  plan={identity.plan_label}")
    c.print(f"  stored in {_short_path(oauth_store_path())}")
    c.print("  Titan renews this token automatically from now on.")
    return 0


def _short_path(text: str) -> str:
    home = str(Path.home())
    return str(text).replace(home, "~", 1) if home and home in str(text) else str(text)


def cmd_undo(checkpoint_id: str | None = None) -> int:
    c = Console()
    try:
        result = restore_checkpoint(checkpoint_id=checkpoint_id)
    except GitCheckpointError as exc:
        c.print(str(exc))
        return 1
    c.print(result.message)
    if result.missing_untracked:
        c.print("missing untracked: " + ", ".join(result.missing_untracked))
    return 0 if result.ok else 1


def cmd_checkpoints() -> int:
    c = Console()
    c.print(format_checkpoint_list(list_checkpoints()))
    return 0


def _dispatch_config(args: argparse.Namespace) -> int:
    if args.config_cmd == "path":
        Console().print(str(resolve_config_path()))
        return 0
    handlers = {
        "show": lambda: cmd_config_show(verbose=getattr(args, 'verbose', False)),
        "set": lambda: cmd_config_set(args.key, args.value),
        "get": lambda: cmd_config_get(args.key),
        "unset": lambda: cmd_config_unset(args.key),
    }
    handler = handlers.get(args.config_cmd)
    return handler() if handler else 1


def _dispatch_skills(args: argparse.Namespace) -> int:
    handlers = {
        "list": cmd_skills_list,
        "active": cmd_skills_active,
        "use": lambda: cmd_skills_use(args.slug),
        "unuse": lambda: cmd_skills_unuse(args.slug),
        "view": lambda: cmd_skills_view(args.slug),
        "create": lambda: cmd_skills_create(args.slug, args.content),
        "delete": lambda: cmd_skills_delete(args.slug),
    }
    handler = handlers.get(args.skills_cmd)
    return handler() if handler else 1


def _dispatch_sessions(args: argparse.Namespace) -> int:
    if args.sessions_cmd == "recent":
        return cmd_sessions_recent(limit=args.limit)
    if args.sessions_cmd == "search":
        return cmd_sessions_search(args.query, limit=args.limit)
    return 1


def _dispatch_eval(args: argparse.Namespace) -> int:
    return cmd_eval_accuracy() if args.eval_cmd == "accuracy" else 1


def _dispatch_report(args: argparse.Namespace) -> int:
    if args.report_cmd != "parity":
        return 1
    return cmd_parity_report(Path(args.out).expanduser().resolve())


def _dispatch_todo(args: argparse.Namespace) -> int:
    if args.todo_cmd == "get":
        return cmd_todo_get()
    if args.todo_cmd == "set":
        return cmd_todo_set(args.todos_json)
    return 1


def _dispatch_simple(args: argparse.Namespace) -> int:
    handlers = {
        "run": lambda: cmd_run(args.task, provider=args.provider, model=args.model),
        "replay": lambda: cmd_replay(args.trace_id),
        "setup": lambda: cmd_setup(force=bool(args.force)),
        "eval": lambda: _dispatch_eval(args),
        "report": lambda: _dispatch_report(args),
        "todo": lambda: _dispatch_todo(args),
        "memory": lambda: _dispatch_memory(args),
        "undo": lambda: cmd_undo(args.checkpoint_id),
        "checkpoints": cmd_checkpoints,
        "capability": cmd_capability,
        "doctor": cmd_doctor,
        "whoami": cmd_whoami,
        "login": lambda: cmd_login(args.provider),
    }
    handler = handlers.get(args.cmd)
    return handler() if handler else 1


def _dispatch_memory(args: argparse.Namespace) -> int:
    if args.memory_cmd == "get":
        return cmd_memory_get(args.query)
    if args.memory_cmd == "add":
        return cmd_memory_add(args.content)
    if args.memory_cmd == "remove":
        return cmd_memory_remove(args.contains)
    return 1


def _dispatch(args: argparse.Namespace) -> int:
    if args.cmd == "config":
        return _dispatch_config(args)
    if args.cmd == "skills":
        return _dispatch_skills(args)
    if args.cmd == "sessions":
        return _dispatch_sessions(args)
    return _dispatch_simple(args)


def _add_parser_tree(sub: argparse._SubParsersAction) -> None:
    run_p = sub.add_parser("run")
    run_p.add_argument("task")
    run_p.add_argument("--provider", default=None)
    run_p.add_argument("--model", default=None)

    replay_p = sub.add_parser("replay")
    replay_p.add_argument("trace_id")

    setup_p = sub.add_parser("setup")
    setup_p.add_argument("--force", action="store_true")

    config_p = sub.add_parser("config")
    config_sub = config_p.add_subparsers(dest="config_cmd", required=True)
    config_sub.add_parser("path")
    show_p = config_sub.add_parser("show")
    show_p.add_argument("--verbose", action="store_true")
    set_p = config_sub.add_parser("set")
    set_p.add_argument("key")
    set_p.add_argument("value")
    get_p = config_sub.add_parser("get")
    get_p.add_argument("key")
    unset_p = config_sub.add_parser("unset")
    unset_p.add_argument("key")

    skills_p = sub.add_parser("skills")
    skills_sub = skills_p.add_subparsers(dest="skills_cmd", required=True)
    skills_sub.add_parser("list")
    skills_sub.add_parser("active")
    use_p = skills_sub.add_parser("use")
    use_p.add_argument("slug")
    unuse_p = skills_sub.add_parser("unuse")
    unuse_p.add_argument("slug")
    view_p = skills_sub.add_parser("view")
    view_p.add_argument("slug")
    create_p = skills_sub.add_parser("create")
    create_p.add_argument("slug")
    create_p.add_argument("content")
    delete_p = skills_sub.add_parser("delete")
    delete_p.add_argument("slug")

    sessions_p = sub.add_parser("sessions")
    sessions_sub = sessions_p.add_subparsers(dest="sessions_cmd", required=True)
    recent_p = sessions_sub.add_parser("recent")
    recent_p.add_argument("--limit", type=int, default=5)
    search_p = sessions_sub.add_parser("search")
    search_p.add_argument("query")
    search_p.add_argument("--limit", type=int, default=5)

    eval_p = sub.add_parser("eval")
    eval_sub = eval_p.add_subparsers(dest="eval_cmd", required=True)
    eval_sub.add_parser("accuracy")

    report_p = sub.add_parser("report")
    report_sub = report_p.add_subparsers(dest="report_cmd", required=True)
    parity_p = report_sub.add_parser("parity")
    parity_p.add_argument("--out", default=str(PARITY_REPORT_PATH))

    todo_p = sub.add_parser("todo")
    todo_sub = todo_p.add_subparsers(dest="todo_cmd", required=True)
    todo_sub.add_parser("get")
    todo_set_p = todo_sub.add_parser("set")
    todo_set_p.add_argument("todos_json")

    memory_p = sub.add_parser("memory")
    memory_sub = memory_p.add_subparsers(dest="memory_cmd", required=True)
    memory_get_p = memory_sub.add_parser("get")
    memory_get_p.add_argument("--query", default=None)
    memory_add_p = memory_sub.add_parser("add")
    memory_add_p.add_argument("content")
    memory_rm_p = memory_sub.add_parser("remove")
    memory_rm_p.add_argument("contains")

    undo_p = sub.add_parser("undo")
    undo_p.add_argument("checkpoint_id", nargs="?", default=None)
    sub.add_parser("checkpoints")
    sub.add_parser("capability")
    sub.add_parser("doctor")
    sub.add_parser("whoami")
    login_p = sub.add_parser("login")
    login_p.add_argument("--provider", default=None)


def main() -> None:
    # Handle --version and -V before arg parsing.
    if len(sys.argv) > 1 and sys.argv[1] in {"--version", "-V"}:
        from importlib import metadata
        version = metadata.version("titan")
        print(f"titan {version}")
        raise SystemExit(0)

    if len(sys.argv) == 1:
        from .titan_tui import run as run_tui

        run_tui()
        return

    parser = argparse.ArgumentParser(prog="titan")
    _add_parser_tree(parser.add_subparsers(dest="cmd", required=True))
    raise SystemExit(_dispatch(parser.parse_args()))


if __name__ == "__main__":
    main()
