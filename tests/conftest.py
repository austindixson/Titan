"""Keep the developer's real credentials out of the deterministic test suite.

Without this, a test that resolves credentials can silently pick up a token from
the environment or from a sign-in file another tool left behind. That makes
results machine-dependent and can send real provider requests from a unit test.

Credential env vars are already unset under ``pytest`` because ``titan`` reads
them via ``HarnessConfig`` fields that tests overwrite; the sign-in files are
the part that leaks in from outside, so they are redirected here.
"""

from __future__ import annotations

import os

import pytest

# Opt-in marker: a test named ``live`` is responsible for its own credentials and
# gets the ambient environment untouched.
LIVE_MARKER = "live"


def pytest_configure(config):
    config.addinivalue_line("markers", f"{LIVE_MARKER}: test that uses real provider credentials")


@pytest.fixture(autouse=True)
def isolate_credential_files(tmp_path_factory, request):
    """Point Codex/Hermes/pi auth-file discovery at an empty file.

    Skipped for ``live`` tests, which need the machine's real sign-ins.
    """
    if LIVE_MARKER in [mark.name for mark in request.node.iter_markers()]:
        yield
        return

    empty = tmp_path_factory.mktemp("no-creds") / "auth.json"
    empty.write_text("{}")
    overrides = {
        "CODEX_HOME": str(tmp_path_factory.mktemp("codex-home")),
        "HERMES_AUTH_PATH": str(empty),
        "PI_AUTH_PATH": str(empty),
        "GROK_AUTH_PATH": str(empty),
        "CODEX_AUTH_PATH": str(empty),
        # Blank the well-known credential env vars too. Some suites delete a
        # provider's api_keys to exercise the "needs a key" path, and a token
        # picked up from the environment would then be written to that test's
        # config file.
        "OPENAI_OAUTH_TOKEN": "",
        "OPENAI_OAUTH_REFRESH_TOKEN": "",
        "OPENAI_API_KEY": "",
        "XAI_API_KEY": "",
        # Titan's own token store, so a developer's signed-in ~/.titan/auth.json
        # cannot satisfy a test's credential lookup.
        "TITAN_HOME": str(tmp_path_factory.mktemp("titan-home")),
    }
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
