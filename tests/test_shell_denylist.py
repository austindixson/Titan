"""Security tests for the shell command denylist.

After: `rm -rf /`, `mkfs.`, fork bombs, and `dd if=/dev/zero` are
blocked, but there were no tests verifying edge cases (case
variations, whitespace tricks, etc.).
"""
from titan.tools import blocked_shell_reason, make_shell_tool, ToolRegistry


class TestShellDenylist:
    """Verify dangerous commands are blocked under various encodings."""

    def setup_method(self):
        self.reg = ToolRegistry()
        self.shell_fn = make_shell_tool(self.reg)

    def test_rm_rf_root_blocked(self):
        assert blocked_shell_reason("rm -rf /") is not None

    def test_rm_rf_slash_space_blocked(self):
        assert blocked_shell_reason("rm -rf  / ") is not None

    def test_rm_fr_root_blocked(self):
        assert blocked_shell_reason("rm -fr /") is not None

    def test_rm_fr_slash_star_blocked(self):
        assert blocked_shell_reason("rm -fr /*") is not None

    def test_mkfs_anything_blocked(self):
        assert blocked_shell_reason("mkfs.ext4 /dev/sda") is not None
        assert blocked_shell_reason("mkfs.vfat /dev/sdb") is not None

    def test_fork_bomb_blocked(self):
        assert blocked_shell_reason(':(){ :|:& };:') is not None

    def test_dd_zero_blocked(self):
        assert blocked_shell_reason("dd if=/dev/zero of=/dev/sda") is not None

    def test_safe_commands_pass(self):
        """Normal commands should not be blocked."""
        assert blocked_shell_reason("pip install requests") is None
        assert blocked_shell_reason("cat file.txt") is None
        assert blocked_shell_reason("git status") is None
        assert blocked_shell_reason("ls -la") is None
        assert blocked_shell_reason("echo hello world") is None
        assert blocked_shell_reason("cd /tmp && ls") is None

    def test_case_variations_blocked(self):
        """Denylist should be case-insensitive."""
        assert blocked_shell_reason("RM -RF /") is not None
        assert blocked_shell_reason("Rm -rf /") is not None
        assert blocked_shell_reason("MKFS.EXT4 /dev/sda") is not None

    def test_whitespace_variations_blocked(self):
        """Extra whitespace should not bypass the denylist."""
        assert blocked_shell_reason("rm    -rf   /") is not None
        assert blocked_shell_reason("  rm -rf /  ") is not None

    def test_empty_command_not_blocked(self):
        assert blocked_shell_reason("") is None
        assert blocked_shell_reason("   ") is None

    def test_path_containing_forbidden_string_blocked(self):
        """If a path string contains a forbidden substring, it's blocked."""
        # The denylist checks substrings, so "rm -rf /" anywhere in
        # the command triggers the block.
        assert blocked_shell_reason("echo 'rm -rf /' > script.sh") is not None
