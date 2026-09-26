from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import get_config_key, resolve_config_path, unset_config_key, update_config_key
from .git_checkpoint import GitCheckpointError, format_checkpoint_list, list_checkpoints, restore_checkpoint
from .skills import discover_skills, get_active_skills, unuse_skill, use_skill
from .tools import default_registry


@dataclass
class SlashResult:
    handled: bool
    message: str
    is_error: bool = False


def _slash_help(_args: list[str], **_kwargs: object) -> SlashResult:
    return SlashResult(
        handled=True,
        message=(
            "Commands:\n"
            "/help          Show this help\n"
            "/skills        List skills\n"
            "/active        Show active skills\n"
            "/use <slug>    Enable a skill\n"
            "/unuse <slug>  Disable a skill\n"
            "/todo          Show todo list\n"
            "/memory [q]    Search memory notes\n"
            "/config        Show all config keys and values\n"
            "/compact [instructions]  Compact conversation history\n"
            "/trace         Toggle trace verbosity (compact/normal/full)\n"
            "/cd [path]     Change working directory\n"
            "/pwd           Show current directory\n"
            "/undo [id]     Restore a git checkpoint\n"
            "/checkpoints   List available checkpoints\n"
            "\nKeyboard shortcuts:\n"
            "Ctrl+T  Copy trace to clipboard\n"
            "Ctrl+D  Toggle trace/diff tabs (expand/collapse)\n"
            "Ctrl+Y  Copy chat to clipboard\n"
            "Ctrl+F  Focus input composer\n"
            "Ctrl+R  Toggle trace verbosity\n"
            "Ctrl+P  Cycle providers\n"
            "Ctrl+L  Cycle models\n"
            "Ctrl+N  Cycle theme (ocean/sunset/ember/violet)\n"
            "Ctrl+G  Stop current run\n"
            "Ctrl+C  Cancel run (first press) / Quit (second press)\n"
            "Ctrl+Q  Quit Titan\n"
            "Ctrl+End Follow latest (scroll to bottom)\n"
            "Enter   Send prompt\n"
            "Alt+Enter  Newline in composer\n"
            "Up/Down  Previous/next prompt history\n"
            "Escape  Dismiss menus / Stop run / Back\n"
            "\nTrace levels: compact (tools + results only), normal (adds reasoning), "
            "full (adds provider requests, state transitions, recoveries)."
        ),
    )


def _slash_skills(_args: list[str], **_kwargs: object) -> SlashResult:
    skills = discover_skills()
    if not skills:
        return SlashResult(handled=True, message="no skills discovered")
    preview = ", ".join(s.slug for s in skills[:20])
    extra = "" if len(skills) <= 20 else f" (+{len(skills)-20} more)"
    return SlashResult(handled=True, message=f"skills: {preview}{extra}")


def _slash_active(_args: list[str], **_kwargs: object) -> SlashResult:
    active = get_active_skills()
    return SlashResult(handled=True, message=(", ".join(active) if active else "(none)"))


def _slash_use(args: list[str], **_kwargs: object) -> SlashResult:
    if not args:
        return SlashResult(handled=True, message="usage: /use <slug>", is_error=True)
    slug = args[0]
    ok = use_skill(slug)
    if not ok:
        return SlashResult(handled=True, message=f"skill not found: {slug}", is_error=True)
    return SlashResult(handled=True, message=f"enabled skill: {slug}")


def _slash_unuse(args: list[str], **_kwargs: object) -> SlashResult:
    if not args:
        return SlashResult(handled=True, message="usage: /unuse <slug>", is_error=True)
    slug = args[0]
    ok = unuse_skill(slug)
    if not ok:
        return SlashResult(handled=True, message=f"skill not active: {slug}", is_error=True)
    return SlashResult(handled=True, message=f"disabled skill: {slug}")


def _slash_todo(_args: list[str], **_kwargs: object) -> SlashResult:
    reg = default_registry()
    tr = reg.execute("slash_todo", "todo_get", {})
    if tr.is_error:
        return SlashResult(handled=True, message=tr.content, is_error=True)
    data = json.loads(tr.content)
    todos = data.get("todos", []) if isinstance(data, dict) else []
    if not todos:
        return SlashResult(handled=True, message="todos: (none)")
    lines = [f"- [{t.get('status','pending')}] {t.get('id','?')}: {t.get('content','')}" for t in todos[:10]]
    if len(todos) > 10:
        lines.append(f"... +{len(todos)-10} more")
    return SlashResult(handled=True, message="todos:\n" + "\n".join(lines))


def _slash_memory(args: list[str], **_kwargs: object) -> SlashResult:
    q = " ".join(args).strip()
    reg = default_registry()
    tr = reg.execute("slash_mem", "memory_get", ({"query": q} if q else {}))
    if tr.is_error:
        return SlashResult(handled=True, message=tr.content, is_error=True)
    data = json.loads(tr.content)
    entries = data.get("entries", []) if isinstance(data, dict) else []
    if not entries:
        return SlashResult(handled=True, message="memory: (none)")
    lines = [f"- {e}" for e in entries[:10]]
    if len(entries) > 10:
        lines.append(f"... +{len(entries)-10} more")
    return SlashResult(handled=True, message="memory:\n" + "\n".join(lines))


def _slash_config_show() -> SlashResult:
    path = resolve_config_path()
    recap = get_config_key(path, "chat_recaps_enabled")
    if recap is None:
        recap = False
    learning = get_config_key(path, "learning_enabled")
    if learning is None:
        learning = False
    return SlashResult(
        handled=True,
        message=(
            f"config: {path}\n"
            f"chat_recaps_enabled={str(recap).lower()}\n"
            f"learning_enabled={str(learning).lower()}"
        ),
    )


def _slash_config(args: list[str], **_kwargs: object) -> SlashResult:
    path = resolve_config_path()
    subcmd = (args[0].lower() if args else "show")
    if subcmd == "show":
        return _slash_config_show()
    if subcmd == "get":
        if len(args) < 2:
            return SlashResult(handled=True, message="usage: /config get <key>", is_error=True)
        value = get_config_key(path, args[1])
        return SlashResult(handled=True, message=("null" if value is None else str(value)))
    if subcmd == "set":
        if len(args) < 3:
            return SlashResult(handled=True, message="usage: /config set <key> <value>", is_error=True)
        update_config_key(path, args[1], " ".join(args[2:]))
        return SlashResult(handled=True, message=f"config set: {args[1]}")
    if subcmd == "unset":
        if len(args) < 2:
            return SlashResult(handled=True, message="usage: /config unset <key>", is_error=True)
        ok = unset_config_key(path, args[1])
        if not ok:
            return SlashResult(handled=True, message=f"config key not found: {args[1]}", is_error=True)
        return SlashResult(handled=True, message=f"config unset: {args[1]}")
    return SlashResult(handled=True, message="usage: /config [show|get|set|unset] [key] [value]", is_error=True)


def _slash_trace(_args: list[str], **_kwargs: object) -> SlashResult:
    return SlashResult(handled=True, message="trace-toggle")


def _slash_pwd(_args: list[str], **kwargs: object) -> SlashResult:
    from .tools import ToolRegistry

    harness = kwargs.get("harness")
    registry = kwargs.get("registry")
    if harness is not None:
        ws = getattr(harness, "workspace", None)
        cwd = ws.cwd if ws is not None else harness.tools.cwd
        suffix = " (git worktree)" if ws is not None and ws.is_worktree else ""
        return SlashResult(handled=True, message=f"cwd={cwd}{suffix}")
    cwd = registry.cwd if isinstance(registry, ToolRegistry) else Path.cwd()
    return SlashResult(handled=True, message=f"cwd={cwd}")


def _slash_cd(args: list[str], **kwargs: object) -> SlashResult:
    from .tools import ToolRegistry, default_registry

    harness = kwargs.get("harness")
    registry = kwargs.get("registry")
    if not args:
        return _slash_pwd([], **kwargs)
    target = " ".join(args)
    try:
        if harness is not None:
            ws = harness.set_workspace(target)
            suffix = " (git worktree)" if ws.is_worktree else ""
            return SlashResult(handled=True, message=f"cwd changed to {ws.cwd}{suffix}")
        if not isinstance(registry, ToolRegistry):
            registry = default_registry()
        changed = registry.set_cwd(target)
    except Exception as exc:
        return SlashResult(handled=True, message=str(exc), is_error=True)
    return SlashResult(handled=True, message=f"cwd changed to {changed}")


def _slash_compact(args: list[str], **_kwargs: object) -> SlashResult:
    joined = " ".join(args).strip()
    if joined.lower() == "--why":
        return SlashResult(
            handled=True,
            message=(
                "Context compaction (token budget management)\n\n"
                "Why Titan compacts: when the conversation grows long enough that "
                "the token budget (context window) is at risk, Titan summarizes "
                "the earlier parts of the conversation, discards old messages, "
                "and inserts a summary so the session can continue without hitting "
                "the context window limit.\n\n"
                "When it triggers:\n"
                "- At the reserved finalization turn (when iterations are nearly exhausted)\n"
                "- When configured compaction is enabled and the context approaches the window limit\n"
                "- During emergency compaction (context overflow from a provider error)\n\n"
                "What it does:\n"
                "Titan asks the provider to summarize the conversation, keeps the N most recent "
                "tokens, discards the rest, and rewrites the context. This reduces token usage "
                "while preserving the conversation's state and progress.\n\n"
                "You can run '/compact' manually to force compaction, or provide custom "
                "instructions like '/compact focus on keeping code changes'."
            ),
        )
    return SlashResult(handled=True, message=f"compact:{joined}")


def _slash_undo(args: list[str], *, run_pending: bool = False, **_kwargs: object) -> SlashResult:
    if run_pending:
        return SlashResult(
            handled=True,
            message="undo refused while a run is pending",
            is_error=True,
        )
    checkpoint_id = args[0] if args else None
    try:
        result = restore_checkpoint(checkpoint_id=checkpoint_id)
    except GitCheckpointError as exc:
        return SlashResult(handled=True, message=str(exc), is_error=True)
    return SlashResult(handled=True, message=result.message, is_error=not result.ok)


def _slash_checkpoints(_args: list[str], **_kwargs: object) -> SlashResult:
    return SlashResult(handled=True, message=format_checkpoint_list(list_checkpoints()))


_SLASH_HANDLERS: dict[str, Callable[..., SlashResult]] = {
    "help": _slash_help,
    "h": _slash_help,
    "skills": _slash_skills,
    "active": _slash_active,
    "use": _slash_use,
    "unuse": _slash_unuse,
    "todo": _slash_todo,
    "memory": _slash_memory,
    "config": _slash_config,
    "trace": _slash_trace,
    "undo": _slash_undo,
    "checkpoints": _slash_checkpoints,
    "compact": _slash_compact,
    "cd": _slash_cd,
    "pwd": _slash_pwd,
}


def _parse_slash(text: str) -> tuple[str, list[str]] | None:
    raw = text.strip()
    if not raw.startswith("/"):
        return None
    parts = raw[1:].split()
    cmd = (parts[0] if parts else "").lower()
    return cmd, parts[1:]


def execute_slash_command(text: str, *, run_pending: bool = False, registry=None, harness=None) -> SlashResult:
    parsed = _parse_slash(text)
    if parsed is None:
        return SlashResult(handled=False, message="")
    cmd, args = parsed
    handler = _SLASH_HANDLERS.get(cmd)
    if handler is None:
        return SlashResult(handled=True, message=f"unknown command: /{cmd}", is_error=True)
    return handler(args, run_pending=run_pending, registry=registry, harness=harness)
