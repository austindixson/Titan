"""Tests for /compact --why explanation.

After: users had no understanding of when or why to compact context.
"""
from titan.slash_commands import execute_slash_command


class TestCompactWhy:
    """Verify /compact --why explains compaction."""

    def test_compact_why_explains_token_budget(self):
        res = execute_slash_command("/compact --why")
        assert res.handled
        text = res.message.lower()
        assert "token" in text or "context" in text, (
            f"/compact --why should mention tokens/context: {res.message}"
        )

    def test_compact_why_explains_triggers(self):
        res = execute_slash_command("/compact --why")
        assert res.handled
        text = res.message.lower()
        # Should mention when compaction is triggered
        assert "budget" in text or "length" in text or "limit" in text or "trigger" in text or "when" in text or "before" in text, (
            f"/compact --why should explain triggers: {res.message}"
        )

    def test_compact_why_explains_effect(self):
        res = execute_slash_command("/compact --why")
        assert res.handled
        text = res.message.lower()
        # Should say what compaction does
        assert "summar" in text or "compress" in text or "reduce" in text or "discard" in text, (
            f"/compact --why should explain what it does: {res.message}"
        )
