"""Tests for --version support.

After: 'titan --version' did not exist.
"""
import subprocess
import sys
from pathlib import Path


class TestVersion:
    """Verify 'titan --version' returns version string."""

    def test_version_flag_prints_version(self, tmp_path):
        """titan --version should print 'titan X.Y.Z'."""
        result = subprocess.run(
            [sys.executable, "-m", "titan.titan_cli", "--version"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should succeed (return code 0) and print a version string
        assert result.returncode == 0, f"stdout: {result.stdout!r}, stderr: {result.stderr!r}"
        output = result.stdout.strip()
        # Must contain 'titan' and a version number
        assert "titan" in output.lower(), f"Output should mention 'titan': {output!r}"
        # Must contain at least one digit (version number)
        assert any(c.isdigit() for c in output), (
            f"Output should contain a version number: {output!r}"
        )

    def test_version_flag_short(self, tmp_path):
        """titan -V should also print version."""
        result = subprocess.run(
            [sys.executable, "-m", "titan.titan_cli", "-V"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert any(c.isdigit() for c in result.stdout.strip())
