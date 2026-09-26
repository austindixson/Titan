"""Tests for TUI improvements: welcome screen, status line, provider indicator.

After:
- Welcome screen showed motivational text with no setup instructions
- No provider status indicator
- Status line showed no remaining time or provider info
- New key button auto-hid after 6 seconds
"""
import asyncio

from textual.widgets import Button

from titan.config import HarnessConfig
from titan.mock_provider import MockProvider
from titan.titan_tui import TitanTui
import titan.titan_tui as titan_tui_module


def _patch_tui_deps(monkeypatch):
    monkeypatch.setattr("titan.titan_tui.load_harness_config", lambda: HarnessConfig(provider="openai", model="mock"))
    monkeypatch.setattr("titan.titan_tui.build_provider_from_config", lambda cfg: MockProvider(script=[]))
    monkeypatch.setattr("titan.titan_tui.supported_openai_compat_providers", lambda: ["openai"])


class TestWelcomeScreen:
    """Verify welcome screen shows provider setup instructions."""

    def test_welcome_has_provider_info_when_configured(self, monkeypatch, tmp_path):
        """When a provider has a key, welcome should show it."""
        _patch_tui_deps(monkeypatch)

        async def _run():
            app = TitanTui()
            async with app.run_test(size=(100, 32)):
                subtitle = app.query_one("#welcome-subtitle")
                subtitle_text = subtitle.content
                # Since we patched with "openai" which has a key via MockProvider,
                # the subtitle should be instructional about starting tasks
                title = app.query_one("#welcome-title")
                assert title.content == "What are we building?"
                # When configured, subtitle should reference starting tasks
                assert "task" in subtitle_text.lower() or "type" in subtitle_text.lower() or "press" in subtitle_text.lower(), (
                    f"Welcome subtitle should mention starting tasks: {subtitle_text!r}"
                )

        asyncio.run(_run())

    def test_welcome_mentions_config_when_no_key(self, monkeypatch, tmp_path):
        """When no key is configured, welcome should show setup instructions."""
        monkeypatch.setattr("titan.titan_tui.load_harness_config", lambda: HarnessConfig(provider="xai", model="grok-4"))
        monkeypatch.setattr("titan.titan_tui.build_provider_from_config", lambda cfg: MockProvider(script=[]))
        monkeypatch.setattr("titan.titan_tui.supported_openai_compat_providers", lambda: ["xai", "openai"])

        async def _run():
            app = TitanTui()
            async with app.run_test(size=(100, 32)):
                subtitle = app.query_one("#welcome-subtitle")
                subtitle_text = subtitle.content
                # The subtitle should mention the provider name since it's unconfigured
                assert "xai" in subtitle_text.lower() or "provider" in subtitle_text.lower(), (
                    f"Welcome subtitle should mention provider when unconfigured: {subtitle_text!r}"
                )

        asyncio.run(_run())


class TestStatusLine:
    """Verify status line shows provider status and remaining time."""

    def test_idle_status_shows_provider_indicator(self, monkeypatch, tmp_path):
        """When idle, status should show provider status, not 'turn X'."""
        _patch_tui_deps(monkeypatch)

        async def _run():
            app = TitanTui()
            async with app.run_test(size=(100, 32)):
                await app.workers.wait_for_complete()
                status = app.query_one("#status_line")
                status_text = status.content
                # When idle, should NOT contain "turn" (that's for pending runs)
                assert "turn" not in status_text.lower() or "turn" in "/help", (
                    f"Idle status should not show 'turn': {status_text!r}"
                )

        asyncio.run(_run())

    def test_pending_status_shows_remaining_time(self, monkeypatch, tmp_path):
        """When a run is active, status should show remaining time."""
        _patch_tui_deps(monkeypatch)

        async def _run():
            app = TitanTui()
            async with app.run_test(size=(100, 32)):
                app.ui.pending = True
                app.ui.started_at = 100.0
                app.ui.state = "PLAN"
                app.ui.turn = 1
                app.ui.tool_calls = 0
                app._refresh_status()
                status = app.query_one("#status_line")
                status_text = status.content
                # Should contain time-related info
                assert "remaining" in status_text.lower() or "time" in status_text.lower() or "left" in status_text.lower(), (
                    f"Pending status should show remaining time: {status_text!r}"
                )

        asyncio.run(_run())


class TestNewKeyButton:
    """Verify 'New key' button stays visible until configured."""

    def test_new_key_button_stays_visible_on_provider_switch(self, monkeypatch, tmp_path):
        """After switching to an unconfigured provider, 'New key' should remain visible."""
        _patch_tui_deps(monkeypatch)
        monkeypatch.setattr("titan.titan_tui.resolve_provider_credentials", lambda *args, **kwargs: None)

        async def _run():
            app = TitanTui()
            app.provider_options = ["openai", "xai"]
            async with app.run_test(size=(100, 32)) as pilot:
                # Simulate cycling to a provider without a key
                app.harness.config.provider = "xai"
                app._apply_provider_selection("xai")
                await pilot.pause()
                # The 'New key' button should be visible (display != 'none')
                new_key = app.query_one("#btn-new-key", Button)
                display = str(new_key.styles.display)
                assert display != "none", (
                    f"'New key' button should stay visible after provider switch: {display!r}"
                )

        asyncio.run(_run())
