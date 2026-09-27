from __future__ import annotations

import os
import site
import subprocess
import sys
from pathlib import Path

import pytest
from titan.config import load_harness_config
from titan.provider import resolve_provider_credentials


REPO_ROOT = Path(__file__).resolve().parents[1]


def run_cli(args: list[str], cwd: Path, env: dict[str, str], timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    subprocess_env = env.copy()
    pythonpath = [str(REPO_ROOT / "src"), site.getusersitepackages()]
    existing_pythonpath = subprocess_env.get("PYTHONPATH", "")
    if existing_pythonpath:
        pythonpath.append(existing_pythonpath)
    subprocess_env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    return subprocess.run(
        [sys.executable, "-m", "titan.titan_cli", *args],
        cwd=str(cwd),
        env=subprocess_env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def _usable_live_provider() -> str | None:
    """Pick the provider Titan is actually configured for, and confirm credentials exist.

    The previous version forced openai-codex + gpt-5.4 whenever any OAuth-ish
    credential existed, which breaks when the user's configured provider (e.g.
    xai) is different and works fine. Respect the user's real config instead.

    Credential presence must be resolved the same way build_provider_from_config
    does: a key stored under api_keys.<provider>, then the provider's own env var
    and auth files. HarnessConfig.api_key() only ever reads OPENAI_API_KEY, so
    using it here skipped runs whose provider was xai.
    """
    cfg = load_harness_config()
    provider = (cfg.provider or "").strip().lower()
    if not provider or provider == "mock":
        return None
    if (cfg.api_keys.get(provider) or "").strip():
        return provider
    creds = resolve_provider_credentials(provider, base_url=cfg.api_base or None)
    return provider if creds is not None else None


def _usable_skip_reason() -> str:
    cfg = load_harness_config()
    provider = (cfg.provider or "").strip().lower() or "<unset>"
    return f"provider '{provider}' (no api_keys.{provider}, no provider env var or auth file)"


def test_live_provider_run_smoke(tmp_path: Path):
    provider_name = _usable_live_provider()
    if provider_name is None:
        pytest.skip(f"No usable credentials for configured provider: {_usable_skip_reason()}")

    env = os.environ.copy()
    env["TITAN_CONFIG_PATH"] = str(tmp_path / "live-config.json")

    # Keep this minimal to avoid long or expensive runs.
    setup = run_cli(["setup", "--force"], cwd=tmp_path, env=env)
    assert setup.returncode == 0, setup.stderr

    # setup --force writes the openai-codex/gpt-5.4 defaults, so the configured
    # provider and model both have to be re-applied before the run.
    run_cli(["config", "set", "provider", provider_name], cwd=tmp_path, env=env)
    run_cli(["config", "set", "model", load_harness_config().model], cwd=tmp_path, env=env)

    run = run_cli(["run", "Reply with exactly: LIVE_SMOKE_OK"], cwd=tmp_path, env=env, timeout=180)

    assert run.returncode == 0, run.stderr
    assert "stop=AssistantFinal" in run.stdout
    assert "LIVE_SMOKE_OK" in run.stdout
