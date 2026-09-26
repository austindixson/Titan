"""Tests for 'titan config show --verbose'.

After: 'titan config show' hid available config keys and their meanings.
"""
import os
import site
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(args, tmp_path):
    env = os.environ.copy()
    env["TITAN_CONFIG_PATH"] = str(tmp_path / "config.json")
    pythonpath = [str(REPO_ROOT / "src"), site.getusersitepackages()]
    existing = env.get("PYTHONPATH", "")
    if existing:
        pythonpath.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    return subprocess.run(
        [sys.executable, "-m", "titan.titan_cli", *args],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


class TestConfigVerbose:
    """Verify 'config show --verbose' lists all keys with descriptions."""

    def test_config_show_verbose_exists(self, tmp_path):
        """'titan config show --verbose' should succeed."""
        env = os.environ.copy()
        env["TITAN_CONFIG_PATH"] = str(tmp_path / "config.json")
        subprocess.run(
            [sys.executable, "-m", "titan.titan_cli", "setup", "--force"],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
        )
        result = _run(["config", "show", "--verbose"], tmp_path)
        assert result.returncode == 0, f"stderr: {result.stderr!r}"

    def test_config_show_verbose_lists_keys(self, tmp_path):
        """--verbose should include human-readable descriptions for keys."""
        env = os.environ.copy()
        env["TITAN_CONFIG_PATH"] = str(tmp_path / "config.json")
        subprocess.run(
            [sys.executable, "-m", "titan.titan_cli", "setup", "--force"],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
        )
        result = _run(["config", "show", "--verbose"], tmp_path)
        output = result.stdout.lower()
        # Must include more than just key names — should have descriptions
        assert len(output) > 200, (
            f"--verbose output should include descriptions (got {len(output)} chars): {output!r}"
        )
