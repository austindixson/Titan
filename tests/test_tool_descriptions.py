"""Tests for enriched tool descriptions in default_registry().

Audit finding: every tool had "description": k (just the name),
giving the LLM zero context about what each tool does.

These tests verify that each tool now has a meaningful, human-readable
description that explains purpose, parameters, and when to use it.
"""
from titan.tools import default_registry


class TestToolDescriptions:
    """Verify every registered tool has a non-trivial description."""

    @classmethod
    def setup_class(cls):
        cls.registry = default_registry()

    def _get_tool(self, name: str) -> dict | None:
        """Return the tool definition dict for *name*, or None."""
        for tool in self.registry.definitions([name]):
            if tool.get("function", {}).get("name") == name:
                return tool
        return None

    # -- read_file --

    def test_read_file_has_description(self):
        tool = self._get_tool("read_file")
        assert tool is not None, "read_file must be registered"
        desc = tool["function"]["description"]
        assert len(desc) > 50, "read_file description must be meaningful"
        assert "read" in desc.lower() or "file" in desc.lower()
        assert "path" in desc.lower() or "line" in desc.lower()

    def test_read_file_mentions_offset_and_limit(self):
        tool = self._get_tool("read_file")
        desc = tool["function"]["description"]
        lower = desc.lower()
        # Should mention the offset/limit concepts even if not by name
        has_position_info = any(kw in lower for kw in ("line", "range", "part", "chunk", "offset", "limit"))
        assert has_position_info, (
            f"read_file description should mention partial reading: {desc}"
        )

    # -- write_file --

    def test_write_file_has_description(self):
        tool = self._get_tool("write_file")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 30
        lower = desc.lower()
        assert "write" in lower or "create" in lower or "save" in lower
        assert "content" in lower or "text" in lower or "file" in lower

    # -- shell --

    def test_shell_has_description(self):
        tool = self._get_tool("shell")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 40
        lower = desc.lower()
        assert "command" in lower or "run" in lower or "execute" in lower

    def test_shell_mentions_dangerous_commands_blocked(self):
        """The description should warn users (and the LLM) that dangerous commands are blocked."""
        tool = self._get_tool("shell")
        desc = tool["function"]["description"]
        lower = desc.lower()
        # Should mention safety/restrictions
        assert "block" in lower or "denied" in lower or "safe" in lower or "restricted" in lower or "dangerous" in lower or "cannot" in lower, (
            f"shell description should mention safety restrictions: {desc}"
        )

    # -- cd --

    def test_cd_has_description(self):
        tool = self._get_tool("cd")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 20
        lower = desc.lower()
        assert "change" in lower or "directory" in lower or "path" in lower

    # -- todo_get --

    def test_todo_get_has_description(self):
        tool = self._get_tool("todo_get")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 20
        lower = desc.lower()
        assert "todo" in lower or "task" in lower or "list" in lower

    # -- todo_set --

    def test_todo_set_has_description(self):
        tool = self._get_tool("todo_set")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 30
        lower = desc.lower()
        assert "todo" in lower or "task" in lower or "save" in lower or "update" in lower

    # -- memory_get --

    def test_memory_get_has_description(self):
        tool = self._get_tool("memory_get")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 20
        lower = desc.lower()
        assert "memory" in lower or "note" in lower or "search" in lower

    # -- memory_add --

    def test_memory_add_has_description(self):
        tool = self._get_tool("memory_add")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 30
        lower = desc.lower()
        assert "memory" in lower or "save" in lower or "store" in lower

    # -- memory_remove --

    def test_memory_remove_has_description(self):
        tool = self._get_tool("memory_remove")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 20
        lower = desc.lower()
        assert "remove" in lower or "delete" in lower or "memory" in lower

    # -- session_recent --

    def test_session_recent_has_description(self):
        tool = self._get_tool("session_recent")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 20
        lower = desc.lower()
        assert "session" in lower or "recent" in lower or "history" in lower

    # -- session_search --

    def test_session_search_has_description(self):
        tool = self._get_tool("session_search")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 30
        lower = desc.lower()
        assert "search" in lower or "session" in lower or "query" in lower

    # -- web_search --

    def test_web_search_has_description(self):
        tool = self._get_tool("web_search")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 30
        lower = desc.lower()
        assert "search" in lower or "web" in lower or "internet" in lower

    # -- browser_navigate --

    def test_browser_navigate_has_description(self):
        tool = self._get_tool("browser_navigate")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 30
        lower = desc.lower()
        assert "url" in lower or "page" in lower or "web" in lower

    # -- delegate_task --

    def test_delegate_task_has_description(self):
        tool = self._get_tool("delegate_task")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 40
        lower = desc.lower()
        assert "subprocess" in lower or "sub-agent" in lower or "background" in lower or "delegate" in lower

    # -- cronjob --

    def test_cronjob_has_description(self):
        tool = self._get_tool("cronjob")
        assert tool is not None
        desc = tool["function"]["description"]
        assert len(desc) > 40
        lower = desc.lower()
        assert "scheduled" in lower or "periodic" in lower or "cron" in lower or "recurring" in lower

    # -- no description is just the tool name --

    def test_no_description_equals_tool_name(self):
        """Regression: no description should ever be just the tool name."""
        for tool in self.registry.definitions():
            name = tool["function"]["name"]
            desc = tool["function"]["description"]
            assert desc != name, (
                f"Tool {name} has a trivial description equal to its name. "
                f"Descriptions must be human-readable sentences."
            )

    # -- all 16 tools are present --

    def test_all_expected_tools_registered(self):
        names = {t["function"]["name"] for t in self.registry.definitions()}
        expected = {
            "read_file", "write_file", "shell", "cd",
            "todo_get", "todo_set",
            "memory_get", "memory_add", "memory_remove",
            "session_recent", "session_search",
            "web_search", "browser_navigate",
            "delegate_task", "cronjob",
        }
        assert names == expected, f"Missing: {expected - names}; Extra: {names - expected}"

    # -- minimum description length enforcement --

    def test_every_description_exceeds_minimum_length(self):
        """Every tool description must be at least 30 characters (a real sentence)."""
        for tool in self.registry.definitions():
            name = tool["function"]["name"]
            desc = tool["function"]["description"]
            assert len(desc) >= 30, (
                f"Tool {name} description is too short ({len(desc)} chars): {desc!r}"
            )
