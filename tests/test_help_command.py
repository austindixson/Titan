"""Tests for the /help slash command with keyboard shortcuts table.

After: slash commands had no discoverable reference.  /help returns
a text description but is never surfaced to users.
"""
from titan.slash_commands import execute_slash_command, SlashResult


class TestHelpCommand:
    """Verify /help and /h return keyboard shortcuts and slash commands."""

    def test_help_returns_shortcut_list(self):
        res = execute_slash_command("/help")
        assert res.handled
        text = res.message.lower()
        # Must mention all keyboard shortcuts
        shortcuts = [
            "ctrl+t", "ctrl+d", "ctrl+y", "ctrl+f", "ctrl+r",
            "ctrl+p", "ctrl+l", "ctrl+n", "ctrl+g", "ctrl+q", "ctrl+end",
            "ctrl+c", "up", "alt+enter", "enter",
        ]
        for sc in shortcuts:
            assert sc in text, f"/help should mention {sc}"

    def test_help_returns_all_slash_commands(self):
        res = execute_slash_command("/help")
        assert res.handled
        text = res.message.lower()
        commands = [
            "/help", "/skills", "/active", "/use", "/unuse",
            "/todo", "/memory", "/config", "/trace", "/cd",
            "/pwd", "/undo", "/checkpoints", "/compact",
        ]
        for cmd in commands:
            assert cmd in text, f"/help should mention {cmd}"

    def test_help_returns_compact_normal_full(self):
        res = execute_slash_command("/help")
        text = res.message.lower()
        for level in ("compact", "normal", "full"):
            assert level in text, f"/help should mention verbosity level '{level}'"

    def test_h_shortcut(self):
        res = execute_slash_command("/h")
        assert res.handled
        assert "ctrl+t" in res.message.lower() or "ctrl" in res.message.lower()

    def test_help_does_not_block_on_running_task(self):
        """Even when a task is running, /help returns immediately."""
        res = execute_slash_command("/help", run_pending=True)
        assert res.handled
        assert "ctrl+t" in res.message.lower()
