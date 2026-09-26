# Titan Audit v2 — Workspace Scoping & Cross-Project Bleed

**Date:** 2026-09-25
**Trigger:** User reported Titan "struggles with knowing which workspace it's supposed to be in" — it listed a folder at the top of the page, was asked to analyze the project, then read folders all over the place.

---

## 1. Root Cause: Three Independent Defects Compounding

### 1.1 The `cd` tool is unrestricted — the core defect

`ToolRegistry.set_cwd()` in `src/titan/tools.py` will move to **any** existing directory. `shell_tool` even intercepts a bare `cd X` in a shell command and changes Titan's cwd (`if cmd.strip() == "cd"` branch). There is no notion of an *anchor* workspace and no guard preventing escape.

Once the LLM calls `cd ~/Desktop` (which the user explicitly asked for — "lets work on /Users/ghost64/Desktop/orca-coder-main" was in the session), Titan's cwd becomes the user's Desktop, and from there:
- `read_file` resolves any relative path against Desktop → can read every project there
- `shell` with `ls -la` / `du` / `find` enumerates everything under it
- `set_cwd` can hop into any sibling project at any time

**Session evidence** (`.titan/session.jsonl`): after the "hi" / "clear the kv on home base" exchange, Titan fired 15+ consecutive `du -sh ...orca-coder-main/.build/...` commands while the *user was already stopping it*. It kept firing new calls after the interrupt flag was set, because `loop._execute_tool_call` only checks `interrupt_flag` **after** a tool returns — a 10-second `du` on a 1GB+ build tree means the agent keeps hammering for as long as each command takes.

### 1.2 The workspace label shows a *name*, not a path

```python
# workspace.py
@property
def label(self) -> str:
    name = self.cwd.name            # ← "Desktop", not "/Users/ghost64/Desktop"
    ...
```

The masthead widget (`#workspace` in `titan_tui.py`) displays `ws.label`. When cwd is `~/Desktop`, the label reads **"Desktop"** — a bare folder name at the top of the page with no path context. The user sees a folder, not a location. The tooltip has the full path but tooltips are low-signal. **Fix: show the full cwd in the masthead (or `~/Desktop`-style short home), and show the label with a `⚠ not the launched workspace` marker when cwd ≠ launch cwd.**

### 1.3 All state is cwd-relative, so every cd forks the world

`session.jsonl`, `checkpoints/`, `todo.json`, `memory.json`, `skills/`, `trajectories/`, `eval-*.jsonl`, `pastel/pastes/` all resolve against `Path.cwd()`. Consequences observed:

| Artifact | Location | Meaning |
|---|---|---|
| `~/Desktop/.titan/` | session.jsonl ("hi"), checkpoints.jsonl | Titan was launched *in the home dir* at some point and created stray state there |
| `~/.titan/` (home) | venv (3.14), config.json, 252B checkpoint | `titan doctor` / `setup` ran from home; the venv Titan installs into lives here |
| `~/Desktop/Titan/.titan/` | 113KB session.jsonl, 5 checkpoints, 5 eval jsonls | real Titan session + eval runs |

`set_workspace()` (`titan.py:328`) swaps `SessionStore` to the new directory and **silently drops the old conversation** from persistence (it reuses the trace_id, so the same trace_id now points at two different session files). A `cd` into a different project therefore:
1. Makes the user lose the current conversation on next write,
2. Makes Titan's memory/todo/skills suddenly read from the *other* project,
3. Leaves orphan `.titan/` dirs behind (the Desktop one is live evidence).

### 1.4 The system prompt says "cd to work elsewhere" but never says "stay"

`prompt.py` tells Titan the workspace is the launch dir and to `cd` if the user asks for another folder — but there is no *anchoring* instruction (no "your workspace is X; do not explore outside it; ask before leaving it"), no cwd line in the per-request system prompt, and the workspace fact is **lost at compaction** (it's a static string, not re-asserted). After compaction or a long session, the model's only memory of where it is is whatever the last tool output said — and every `du`/`ls` output re-anchors it on *other* directories.

---

## 2. Secondary Findings (from today's audit)

| # | Finding | Severity |
|---|---|---|
| A | **13 uncommitted files + 3 untracked** in the Titan repo (workspace.py is untracked; audit-report-v1 is untracked; 10 modified sources). A checkpoint-based undo cannot save an agent that never commits. | High |
| B | **Live e2e test is red**: `test_live_provider_run_smoke` fails — config has `xai`/`grok-4.6` but the test hardcodes `openai-codex` + `gpt-5.4` and the provider rejects it (`gpt-5.4 model is not supported with Codex + ChatGPT`). The test reads live creds and picks `openai-codex` because `OPENAI_OAUTH_TOKEN` is set, ignoring the user's configured provider. | High |
| C | **`/cd` (slash) bypasses the TUI's workspace refresh** in the registry-only path, and the TUI only re-inspects workspace on the `cd` *tool* event — a `/cd` executed in the harness path updates `harness.workspace` but the slash path with only a registry does not refresh the label. Inconsistent. | Medium |
| D | **Interrupt is per-call, not per-batch.** `AgentLoop` checks `interrupt_flag` after each tool returns, but a 60s+ `du`/`find` runs to completion. 15 sequential `du`s on a build tree = minutes of runaway after Stop. | High |
| E | `PermissionPolicy` has an "allow" mode that is the default and a "strict-ish" mode that whitelists *memory/todo* — but the two modes are never wired into the TUI/CLI UX (`titan doctor` doesn't mention it). Dead feature. | Medium |
| F | Docs duplication: `feature-spec.md` vs `FEATURE_SPEC.md`, `PRODUCT_SPEC.md` vs `PRD.md` all diverged. Audit v1 (09-24) already listed dead code (`leftover.py`, `tui.py`, `tui_chat.py`, `cli.py` vs `titan_cli.py`) — none of it was cleaned up in the 591-line uncommitted diff that landed afterward. | Medium |
| G | `pyproject.toml` requires `>=3.9` but the codebase uses `X | None` annotations in tests; suite only passes on 3.10+ (collected-fine on 3.14.7, fails on 3.9). Either raise `requires-python` or add `from __future__ import annotations` — the mismatch means `python3` (3.9) users get a broken install. | Medium |
| H | `titan doctor` prints `cwd=` but does not print the workspace label the user sees, does not detect "you are inside a giant dir with many sibling projects", and does not check whether the venv it installed is the one on PATH. | Medium |
| I | `shell` tool has no *timeout default enforcement visible to the model* — the schema says default 60s but the runaway `du` sequence suggests unbounded or very long defaults were in play. Also no output-size cap on shell output (a `cat` of a 2MB file blows context). | Medium |

---

## 3. Improvement Plan

### Phase 1 — Make the workspace a *contract* (the reported bug)

1. **Anchor the workspace at launch.**
   - New `WorkspaceAnchor` in `workspace.py`: `launch_cwd`, plus the git root discovered at launch (if any).
   - `inspect_workspace()` returns the anchor; the system prompt gains a **dynamic** line (re-injected every request, so it survives compaction): `Workspace: /Users/ghost64/Desktop/Titan (git: Titan). Stay inside it. Do not read, list, or write outside it unless the user names an absolute path or explicitly asks to switch.`
2. **Show the full path in the masthead.** `ws.label` → `~/Desktop/Titan` style (home-shortened) + full path in tooltip; when `cwd != launch_cwd`, append `⚠ switched` and re-derive the label from launch dir on each mount. One-line TUI change in `titan_tui.py:364/441`.
3. **Guard `set_cwd` and `cd` (both tool and slash).**
   - `cd`/`set_cwd` into a directory *outside* `launch_cwd` and *outside* any user-confirmed directory is refused with a clear message: "You are in X. To switch workspaces use /cd <path> (which starts a new session), or tell me an absolute path."
   - Relative `cd ..` style escape from launch cwd is refused the same way (no accidental drift).
   - This single change kills 90% of the "reads everything under the sun" behavior, because the model is both *forbidden* (prompt) and *blocked* (tool) from wandering.
4. **Scope `read_file` / `write_file` to the workspace** (same guard): paths resolving outside the workspace need an absolute path explicitly given by the user in the current turn, else error. `shell` gets a lighter touch — the model can still `ls` outside via shell, so add a *deny-pattern* for directory enumeration (`ls`, `du`, `find`, `tree` with a target outside the workspace) mirroring the existing `rm -rf` denylist in `shell_tool`.
5. **Fix interrupt latency.** In `AgentLoop._execute_tool_call`, check `interrupt_flag` *before* dispatch as well, and make `shell_tool`'s subprocess run in a process group with `killpg` on interrupt so a 60s `du` dies in <1s. (The user stopped Titan mid-`du` sequence today; it kept going for 15+ calls.)

### Phase 2 — Stop the state forking

6. **Session state follows the *launch* workspace, not cwd.** `SessionStore`, checkpoints, todo, memory, skills, trajectories all pin to `launch_cwd / .titan` at startup. `/cd` switches *working* directory (tools operate there) but **not** the persistence root, unless the user runs an explicit `/workspace <path>` command — which *does* re-point persistence **and** says so in the chat ("Workspace switched to X — new session. Use `/cd <old>` to go back.").
7. **`set_workspace` must warn and snapshot**, not silently swap the SessionStore: write the current tail to the old session file, log `workspace_switch` in the trace, and (with the Phase-1 anchor) require the target to be git-clean or checkpointed first.
8. **Clean up stray state:** delete `~/Desktop/.titan` (it contains only a "hi" message + one checkpoint — safe to remove once confirmed) and add `titan doctor` to report orphaned `.titan` dirs found outside the launch workspace.
9. **`titan doctor --full`** should print: launch cwd, workspace label, git root, venv path + python version, provider + model + key presence, and a "workspace sanity" line (e.g., `⚠ workspace dir contains 40+ sibling project dirs — consider a dedicated projects folder`).

### Phase 3 — Hygiene (unblocks everything else)

10. **Commit or reconcile the 13 modified + 3 untracked files.** `workspace.py` is literally the file that solves the reported bug and it's untracked. Suggested split: (a) workspace anchoring + tests, (b) uncommitted test/doc updates, (c) the v2 audit doc.
11. **Fix the live e2e test** to read the *configured* provider/model from `~/.titan/config.json` (or skip cleanly when the configured model is unknown to the provider), instead of hardcoding `openai-codex` + `gpt-5.4`.
12. **Align `pyproject` with reality:** `requires-python = ">=3.10"` (code uses `X | None` at class scope in tests) or add `from __future__ import annotations` across the board.
13. **Resolve doc duplication** (feature-spec vs FEATURE_SPEC, PRD vs PRODUCT_SPEC) and remove dead modules (`leftover.py`, `cli.py`, `tui.py`, `tui_chat.py`) per audit v1 item 4.4 — or rename them and update the entry points; they currently mislead both humans and agents reading the tree.

### Phase 4 — Product polish (from audit v1, still open)

14. Wire `PermissionPolicy` into UX (`/permissions` mode in the status line; strict mode as the default *new* behavior, `allow` opt-in).
15. Cap shell output size in the tool result (e.g., 16KB, with a `…truncated N lines` note) so a single `cat`/`grep` can't eat the context budget.
16. Provider status indicator in the masthead (✓ / ⏳ / ✗) — the v1 Phase-2 item that would have shown today's `gpt-5.4`/codex mismatch at a glance.

---

## 4. What *not* to do

- Don't move `~/.titan/venv` or the config — that's the installed runtime, fine where it is.
- Don't remove `cd` capability: multi-project work is a real use case; the fix is *anchoring + explicit escape hatches*, not prohibition.
- Don't gate the whole repo behind the uncommitted diff — commit the existing work first (item 10), *then* layer Phase 1 on top.

## 5. Suggested order

```
10 → 11 → 12  (commit, fix red test, fix python floor)   [~1h, unblocks clean work]
 1 → 2        (anchor + label)                            [the reported bug, ~2h]
 3 → 4        (guards)                                    [the reported bug, part 2]
 5            (interrupt latency)                         [the runaway you saw]
 6 → 7 → 8    (state pinning + strays + doctor)          [~3h]
 9 → 13 → 14 → 15 → 16                                   [polish, incremental]
```
