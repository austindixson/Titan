"""Tests for IntentRouter fix: 'help' keyword routing and safety.

After: 'help' was in IntentRouter.DIRECT_KEYWORDS (routes to ACT), but
'help me with debugging' also triggered PLAN because 'debug' is in
PLAN_KEYWORDS.  Users who said 'help me with X' unexpectedly triggered
tool calls.  Fix: keep 'help' in DIRECT_KEYWORDS but remove it from
PLAN_KEYWORDS (it was never there), and ensure phrases starting with
'help' don't match PLAN_KEYWORDS.
"""
from titan.titan import IntentRouter


class TestIntentRouterHelpKeyword:
    """Verify 'help' phrases do not trigger tool-using (PLAN) mode."""

    def setup_method(self):
        self.router = IntentRouter()

    def test_help_me_with_does_not_trigger_plan(self):
        """'help me with debugging this project' should NOT route to PLAN."""
        decision = self.router.decide("help me with debugging this project")
        assert decision.state.value != "PLAN", (
            "'help me with X' should not route to PLAN mode"
        )

    def test_help_me_with_does_not_contain_plan_keywords(self):
        """The plan keywords should not contain words that appear in 'help me with' phrases."""
        # If someone says "help me with debugging/building/testing X",
        # none of those words should trigger PLAN mode unexpectedly.
        help_phrases = [
            "help me with debugging this project",
            "help me with building a feature",
            "help me with testing the auth module",
            "help me fix the login",
            "help me implement a feature",
            "help me refactor the parser",
            "help me design a system",
            "help me plan the migration",
            "help me add a feature",
            "help me create a component",
            "help me continue the migration",
            "help me test the changes",
            "help me integrate the API",
            "help me ship the release",
            "help me with a long task",
            "help me with multi-step work",
        ]
        for phrase in help_phrases:
            decision = self.router.decide(phrase)
            assert decision.state.value != "PLAN", (
                f"Help phrase '{phrase}' should not route to PLAN"
            )

    def test_direct_keywords_still_route_to_act(self):
        """All DIRECT_KEYWORDS should route to ACT (direct reply)."""
        for kw in self.router.DIRECT_KEYWORDS:
            decision = self.router.decide(kw)
            assert decision.state.value == "ACT", (
                f"'{kw}' should route to ACT, not {decision.state.value}"
            )
