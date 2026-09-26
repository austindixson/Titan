# Titan — UX, Workflow & End-to-End Audit Report

**Date:** 2026-09-24
**Scope:** Full codebase audit (titan_tui.py, titan.py, cli.py, tools.py, provider.py, config.py, loop.py, session.py, slash_commands.py, auth.py, all tests, all docs)

---

## Executive Summary

Titan is a **resilient local-first TUI agent harness** with strong engineering fundamentals (deterministic stop contracts, retry policies, JSONL session persistence, 11+ providers, 16 tools). The product is mature in its *agent loop* and *reliability* dimensions, but has significant gaps in **onboarding UX**, **error communication**, **discoverability**, and **end-to-end workflow completeness**.

---

## 1. Architecture Quality Score: 8.5/10

### Strengths
- **Deterministic stop contracts** — every failure mode has a machine-readable `RunStopReason` enum value (11 distinct reasons).
- **Resilient loop** — empty-turn recovery, iteration/wall-clock/tool-call budgets, reserved finalization turn.
- **Multi-provider support** — 11 providers (openai, openai-codex, xai, groq, cerebras, deepseek, mistral, zai, moonshotai, litert, openrouter) with proper OAuth and API key flows.
- **Session persistence** — append-only JSONL with compaction, checkpoints, and replay.
- **Shell denylist** — `rm -rf /`, `mkfs.`, fork bombs are blocked.
- **Extensive test suite** — 45+ test files covering loop, TUI, CLI, parity, and reliability.

### Weaknesses
- **Dead code / stale files** — `leftover.py`, `leftover.cpython-314.pyc` exists; `cli.py` duplicates `titan_cli.py`; `tui.py`/`tui_chat.py` are not referenced by entry points.
- **`/web_search` / `/browser_navigate` / `/delegate_task` / `/cronjob`** are tool *schemas* in `default_registry()` but never exposed as slash commands in the TUI or CLI help text — they are discoverability dead weight.
- **`/todo_set` CLI** requires raw JSON input (`'[{"id":"t1"...}]'`). No interactive or natural-language interface.

---

## 2. UX Audit (TUI)

### 2.1. Onboarding Flow: 4/10

**Problem: 7-step setup with no guided experience.**

| Step | Issue | Severity |
|------|-------|------------|
| 1. Install | OK — curl install script | Low |
| 2. `titan doctor` | OK — validates environment | Low |
| 3. `titan setup` | Creates empty config | Low |
| 4. `titan config set provider X` | Manual CLI, no provider list shown | Medium |
| 5. `titan config set model Y` | Manual CLI, no model list shown | Medium |
| 6. Provider has no API key | Hidden prompt appears (not obvious) | **High** |
| 7. First run | No confirmation the provider works | Medium |

**Issues:**
1. **No provider onboarding wizard** — The TUI has a "Provider ▾" button and a "New key" button, but first-time users won't discover them. The `compose()` shows buttons but they're hidden until the first explicit interaction.
2. **API key prompt is hidden by default** — `#api_key_prompt` and `#api_key_input` are `display = False` on mount. Users see "Titan. Ctrl+C to exit. auth=..." with no indication that a key is needed.
3. **No "getting started" hint** — The welcome screen says "What are we building? Describe a change. Drop a file. Start with an idea." but doesn't tell users they need a provider configured first.
4. **`titan doctor` only checks PATH/VENV** — Doesn't check for configured provider, API keys, or network connectivity.

**Recommendations:**
- Add a `/setup provider` slash command that walks through provider/model selection
- Make `#api_key_prompt` visible when the current provider has no key (show a warning banner, not just a hidden input)
- Show a "Getting Started" hint on the welcome screen: "Configure a provider: `/config set provider openai` then `/config set model gpt-5.4`"
- Add a `titan doctor --full` that checks provider connectivity

### 2.2. Screen Layout: 7/10

**Strengths:**
- Clean dark theme with 4 color themes (ocean, sunset, ember, violet)
- Responsive layout for narrow terminals (< 80 chars)
- Trace/Diff tabs with smart visibility (diff only loads on tab switch)
- Streaming markdown replaces itself (single final message)

**Issues:**
1. **Welcome screen is too generic** — "What are we building?" is motivational but uninformative. First-time users need context about *how* Titan works.
2. **No keyboard shortcut reference** — 11 bindings exist (`ctrl+t`, `ctrl+d`, `ctrl+y`, `ctrl+f`, `ctrl+r`, `ctrl+p`, `ctrl+l`, `ctrl+n`, `ctrl+g`, `ctrl+c`, `ctrl+q`, `ctrl+end`) but are only hinted at in the welcome screen ("↑ prompt history"). Users will miss most shortcuts.
3. **Status line is information-poor** — Shows context percentage and tool count, but no clear "what am I waiting for?" or "how much time is left?"
4. **No error state visualization** — When a run fails, the status line just says "× Run failed · you can retry". No explainer or recovery guidance.

**Recommendations:**
- Add a `/help` slash command that shows all keyboard shortcuts in a readable table
- Add a "config missing" warning banner when cycling to an unconfigured provider
- Enrich the status line with: remaining wall-clock time, provider name, current phase (PLAN/ACT/REFLECT/FINALIZE)
- Show recovery guidance on error states (e.g., "The provider returned an empty response. Titan tried 2 recovery turns. You can try: /compact, change provider, or increase max_iterations")

### 2.3. Provider Switching UX: 6/10

**Strengths:**
- `Ctrl+P` cycles providers smoothly
- API key validation before saving (HTTP health check to `/models`)
- Config persistence across provider/model switches
- Default model is set per provider

**Issues:**
1. **Provider cycle hides unconfigured keys** — When cycling to a provider without a key, a hidden prompt appears and the user must discover they need to paste a key. The "New key" button only appears for 6 seconds then disappears.
2. **No provider status indicator** — After switching, there's no visual confirmation that the provider is working (or whether the key validation passed).
3. **Model picker can show cross-provider models** — If a user selects `openai-codex` then switches to `xai`, stale model options remain until the menu is reopened.
4. **No error feedback on invalid key** — The validation can fail with an obscure HTTP error that's not explained in user terms.

**Recommendations:**
- Show a persistent (non-blocking) provider status badge: "✓ Connected", "⏳ Validating...", "✗ No key configured"
- Keep the "New key" button visible (not auto-hidden) until a key is configured
- Validate the model against the current provider when the model menu opens (not just on selection)
- Translate HTTP validation errors to user-friendly messages (e.g., "401: Invalid key" → "This key doesn't work with this provider. Check your dashboard for a valid key.")

### 2.4. Run/Feedback UX: 6/10

**Strengths:**
- Streaming text appears in real-time
- Activity dots (◐◓◑◒) show Titan is working
- Trace/Diff tabs with 3 verbosity levels (compact/normal/full)
- Tool calls show icons (📖 read, 🔎 grep, 🔧 patch, 📝 write, 💻 bash)
- Progress updates with throttled chat recaps

**Issues:**
1. **No "how long will this take?"** — Default 75 iterations / 600 seconds. Users have no idea how long their task might take.
2. **Progress is invisible until recaps are enabled** — `chat_recaps_enabled` defaults to `False`. Users see activity dots but no progress information for 15+ seconds.
3. **No intermediate checkpoints visible** — Git checkpoints are created but never surfaced to users during a running session.
4. **Error responses are opaque** — "Provider error: boom" or "Titan stopped after reaching the iteration budget" don't suggest recovery actions.

**Recommendations:**
- Show estimated remaining time in the status line: "4m 32s remaining"
- Enable `chat_recaps_enabled` by default (or make it clearly opt-out with a good reason)
- Surface "Checkpoint saved: ckpt-abc123" as a non-intrusive notification
- Add recovery suggestions to every error stop: "Try: /compact, /config set model another-model, or increase max_iterations"

### 2.5. Slash Commands: 5/10

**Current slash commands:** `/help`, `/skills`, `/active`, `/use`, `/unuse`, `/todo`, `/memory`, `/config`, `/trace`, `/cd`, `/pwd`, `/undo`, `/checkpoints`, `/compact`

**Issues:**
1. **No `/help` command implementation** — `_slash_help` returns a text description of commands, but it's not documented anywhere in the UI.
2. **`/todo` shows only first 10 todos** — No pagination, no ability to mark individual items complete.
3. **`/memory` shows only first 10 entries** — No search beyond keyword substring.
4. **No `/compact` explanation** — Users won't understand when or why to compact context.
5. **`/config get/set/unset` are power-user commands** — No guidance on what config keys exist or what they mean.

**Recommendations:**
- Add `/config` (no subcommand) to show all available config keys and their current values with descriptions
- Add `/compact --why` explaining when compaction triggers (token budget, conversation length)
- Add `/help commands` as a table: command, description, keyboard shortcut (if any)
- Add pagination to `/todo` and `/memory` (e.g., `/todo --page 2 --size 20`)
- Add `/status` showing current provider, model, context usage, active run state

---

## 3. CLI Workflow Audit

### 3.1. Command Surface: 6/10

**Commands:** `run`, `replay`, `setup`, `config` (path/show/set/get/unset), `skills` (list/active/use/unuse/view/create/delete), `sessions` (recent/search), `eval` (accuracy), `report` (parity), `todo` (get/set), `memory` (get/add/remove), `undo`, `checkpoints`, `capability`, `doctor`

**Issues:**
1. **No `--help` on subcommands** — `argparse` is used but no help text is provided for subcommands (e.g., `titan config set --help` just shows raw positional args).
2. **`/todo set` requires raw JSON** — `titan todo set '[{"id":"t1","content":"ship","status":"pending"}]'` is not ergonomic. No natural-language alternative.
3. **`titan run` has no progress** — Silent until completion. For a 10-minute run, users have no feedback.
4. **`titan doctor` is minimal** — Only checks PATH and virtualenv. Doesn't check: config file, provider, API key, network connectivity.
5. **No version command** — `titan --version` doesn't exist.

**Recommendations:**
- Add `titan --version` from `__init__.py` metadata
- Add `titan run --watch` for streaming output during CLI runs
- Add `titan doctor --full` that validates: PATH, VENV, config file, provider, model, API key, network connectivity
- Add `titan config show --verbose` showing all config keys with descriptions
- Add natural-language wrapper for `titan todo set` (e.g., `titan todo add "Implement login" --status pending`)

---

## 4. End-to-End Workflow Gaps

### 4.1. Missing User Journeys

| Journey | Status | Gap |
|---------|--------|-----|
| **First-time setup → first run** | Partial | No guided provider setup, hidden API key prompt |
| **Provider switch mid-session** | Partial | No status indicator, key expires silently |
| **Error → recovery** | Poor | No recovery suggestions, opaque error messages |
| **Task completion → next task** | Partial | "Next best step" is text only, no one-click action |
| **Multi-file project** | Partial | `/cd` works but no project overview |
| **Session recovery** | Partial | Sessions persist but no recovery UI |

### 4.2. Critical Gaps

1. **No "what can Titan do?" onboarding** — First-time users don't know the difference between a direct reply (PLAN_KEYWORDS) and a tool-using run (ACTION_KEYWORDS). The `IntentRouter`'s keyword lists are not documented.

2. **No exit/abort UX** — `Ctrl+C` stops a run but the first press is "cancel task", the second is "quit Titan". This is non-obvious. The "first press cancels the task, second quits" is a trap for new users.

3. **No "did it work?" confirmation** — After a run completes with `AssistantFinal`, users see "Completed · Xs" but have no quick way to verify the result (e.g., "show me the diff", "run tests", "check file Y").

4. **No project context awareness** — The workspace label shows the path but not: number of sessions, active skills, configured provider, current model.

5. **No session export/share** — Users can copy trace or chat to clipboard, but there's no "export this session as markdown" or "share this session" feature.

---

## 5. Code Quality Issues

### 5.1. Stale/Dead Code

| File | Status | Issue |
|------|--------|-------|
| `src/titan/cli.py` | **Used by CLI** | But `titan_cli.py` is the actual entry point. `cli.py` is the CLI facade. |
| `src/titan/tui.py` | **Not referenced** | Appears to be an older TUI implementation. |
| `src/titan/tui_chat.py` | **Not referenced** | No import path found. |
| `src/titan/leftover.py` | **Referenced by loop.py** | `CONTINUE_LOOP`, `INTERNAL_NOTE_PREFIX`, `leftover_block_note` — unclear naming. |
| `build/` | **Build artifact** | Should be in `.gitignore`. |
| `*.egg-info/` | **Build artifact** | Should be in `.gitignore`. |
| `__pycache__/` | **Build artifact** | In source tree — should be in `.gitignore`. |

### 5.2. Inconsistencies

1. **`cli.py` vs `titan_cli.py` naming** — The CLI module is named `cli.py` (imported by nothing visible) and `titan_cli.py` (the actual entry point). This is confusing for contributors.
2. **`leftover.py` naming** — `CONTINUE_LOOP` could be `CONTINUE_ITERATION`. `leftover_block_note` could be `budget_block_note`.
3. **Default provider is `openai-codex`** but default model is `gpt-5.4` — this mismatch means users who don't configure anything get a provider that requires OAuth but a model that may not exist on that provider.
4. **`max_iterations` defaults vary** — "Resilient" defaults (75) vs "Legacy low" (16) — the migration logic is correct but the existence of "legacy low" defaults suggests configs from early development are polluting user settings.

### 5.3. Bug Candidates

1. **`_dispatch_simple` references `_dispatch_todo` and `_dispatch_memory`** — These are defined separately but the dispatch chain is deep and error-prone. If a new subcommand is added, it's easy to forget the dispatch chain.
2. **`default_registry()` tool descriptions are all just the tool name** — Every tool's LLM schema has `"description": k` where `k` is the tool name (e.g., `"read_file"`). This gives the LLM zero context about what each tool does. This is a **significant quality issue** for tool discovery by the model itself.
3. **`_brief_chat_text` returns full text** — The function has `max_chars` and `max_lines` parameters but always returns the full text after a `return text.strip()` guard at the top. The truncation logic is dead code.
4. **`_compact` returns `f"… {compact[:limit-1]}…"`** — If `len(compact) <= limit`, it returns compact unchanged. This is correct but the function name "compact" doesn't match its behavior (it only truncates, doesn't compress).

---

## 6. Test Coverage Analysis

### 6.1. Covered Areas (Excellent)
- Agent loop: all stop reasons, recovery, budgets, interrupts
- TUI: all widgets, keyboard bindings, layout, provider switching, streaming, copy, history
- CLI: setup, config CRUD, skills CRUD, sessions, todo, memory, eval, parity report
- Integration: mock provider + loop, error paths

### 6.2. Gaps

| Gap | Risk | Priority |
|-----|------|------------|
| **No provider integration tests** | Mock-only. No tests with real API keys against a real provider | **High** |
| **No end-to-end TUI + loop tests** | TUI tests mock the provider; loop tests don't test the TUI rendering | Medium |
| **No security tests** | Shell denylist works but no tests for edge cases (case variations, whitespace bypasses) | **High** |
| **No concurrent/run tests** | Multiple concurrent sessions, session file corruption recovery | Medium |
| **No CLI error-path tests** | Invalid subcommands, missing args, bad JSON for `todo set` | Medium |
| **No config validation tests** | Missing/invalid config files, corrupted JSON, permission errors | Medium |

---

## 7. Improvement Plan (Prioritized)

### Phase 1: Quick Wins (Week 1)
| # | Item | Effort | Impact |
|---|------|--------|--------|
| 1.1 | Add `titan --version` | Low | Medium |
| 1.2 | Enrich `default_registry()` tool descriptions with meaningful docs | Low | **High** |
| 1.3 | Show "Getting Started" on welcome screen (provider + model instructions) | Low | **High** |
| 1.4 | Make `chat_recaps_enabled` default `True` | Low | Medium |
| 1.5 | Add `/help` slash command with keyboard shortcuts table | Low | High |
| 1.6 | Enrich `titan doctor` with provider/key/network checks | Low | High |
| 1.7 | Add `titan config show --verbose` with key descriptions | Low | Medium |

### Phase 2: UX Improvements (Week 2-3)
| # | Item | Effort | Impact |
|---|------|--------|--------|
| 2.1 | Provider status indicator (✓ Connected / ⏳ Validating / ✗ No key) | Medium | **High** |
| 2.2 | Keep "New key" button visible until configured (don't auto-hide) | Medium | **High** |
| 2.3 | Add recovery suggestions to every error stop | Medium | **High** |
| 2.4 | Add remaining time to status line | Medium | Medium |
| 2.5 | Add `/config` (no subcommand) to show all available keys | Medium | Medium |
| 2.6 | Add `/compact --why` explaining compaction | Medium | Medium |

### Phase 3: Workflow Completeness (Week 4-6)
| # | Item | Effort | Impact |
|---|------|--------|--------|
| 3.1 | Guided provider setup wizard (`/setup provider`) | High | **High** |
| 3.2 | "Did it work?" post-run verification (show diff, run tests) | High | **High** |
| 3.3 | Session export/share (markdown, JSON) | Medium | Medium |
| 3.4 | `/todo` pagination and individual item completion | Medium | Medium |
| 3.5 | Natural-language `titan todo add "task"` CLI wrapper | Medium | Medium |

### Phase 4: Robustness (Week 7-8)
| # | Item | Effort | Impact |
|---|------|--------|--------|
| 4.1 | Security tests for shell denylist edge cases | Medium | **High** |
| 4.2 | Real provider integration tests | High | **High** |
| 4.3 | Config validation and corruption recovery | Medium | High |
| 4.4 | Cleanup stale files (`tui.py`, `tui_chat.py`, `build/`, `__pycache__/`) | Low | Medium |
| 4.5 | Fix dead code (`_brief_chat_text` truncation) | Low | Low |

---

## 8. Architecture Recommendations

### 8.1. Mental Model Improvements

1. **`/help` is a slash command but also a keyword** — The `IntentRouter.DIRECT_KEYWORDS` includes "help" and "what can you do", which routes to `ACT` (direct reply). The `/help` slash command handles it differently. This is a **semantic conflict** — users typing "help" will get a direct reply, not the slash command output.

2. **IntentRouter keyword lists are undocumented** — `DIRECT_KEYWORDS` (8 words), `PLAN_KEYWORDS` (20 words), `DELEGATE_KEYWORDS` (10 words). Users have no way to know what triggers which mode.

3. **"Titan routing decision" is injected into the system prompt** — This is opaque to users. A routing section in the trace (with "compact" verbosity) is hidden by default.

### 8.2. Schema Quality

**Critical:** Every tool in `default_registry()` has `"description": k` where `k` is the tool name. This means the LLM gets:

```json
{
  "function": {
    "name": "read_file",
    "description": "read_file",
    "parameters": { ... }
  }
}
```

The LLM has **zero context** about what `read_file` does, what `offset` and `limit` mean, or when to use it. This is the single biggest quality issue in the codebase from an AI-UX perspective.

### 8.3. Provider Routing

The provider routing (`build_provider_from_config`) is well-structured but:
- No **provider health check** before first use
- No **provider fallback** (if openai-codex fails, try openai, etc.)
- No **provider cost display** (some providers are expensive — users should know)

---

## 9. Summary Scorecard

| Area | Score | Notes |
|------|-------|-------|
| **Agent Loop Reliability** | 9/10 | Excellent stop contracts, recovery, budgets |
| **Provider Support** | 8/10 | 11 providers, good OAuth flow |
| **Session Management** | 8/10 | JSONL persistence, compaction, checkpoints |
| **TUI Layout** | 7/10 | Clean design, responsive, good themes |
| **Onboarding UX** | 4/10 | 7-step setup, hidden prompts, no guidance |
| **Error Communication** | 4/10 | Opaque messages, no recovery suggestions |
| **Discoverability** | 5/10 | Slash commands exist but no help, shortcuts hidden |
| **CLI Workflow** | 6/10 | Functional but no progress, no help, raw JSON |
| **Documentation** | 7/10 | Good README, PRD, architecture doc |
| **Test Coverage** | 8/10 | Excellent unit/TUI tests, missing integration/security |
| **Code Quality** | 6/10 | Good architecture, dead code, poor tool descriptions |

**Overall: 6.4/10** — Strong agent engine, weak productization layer.

---

## 10. Top 5 Priorities (What to Fix First)

1. **Enrich all 16 tool descriptions** in `default_registry()` — This has the highest ROI. Better descriptions → better tool usage → better results.
2. **Add a provider status indicator** to the TUI — Users need to know "is my provider working?" at a glance.
3. **Add `/help` command** with keyboard shortcuts and slash command reference — Low effort, high discoverability impact.
4. **Make the "Getting Started" screen actionable** — Show provider setup instructions on the welcome screen instead of just motivational text.
5. **Add recovery suggestions to every error stop** — "The provider returned an error. Try: /compact, change provider, or increase max_iterations"
