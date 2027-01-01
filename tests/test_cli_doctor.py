from titan.titan_cli import cmd_doctor


def _isolated_config(monkeypatch, tmp_path):
    """Point doctor at a config file in tmp_path.

    Without this, doctor reads whatever the developer's ~/.titan/config.json
    happens to say, so the result depends on the machine instead of the test.
    """
    config = tmp_path / "config.json"
    config.write_text('{"provider": "mock", "model": "mock"}')
    monkeypatch.setenv("TITAN_CONFIG_PATH", str(config))
    return config


def test_doctor_ok_when_titan_present_and_venv_matches(monkeypatch, tmp_path):
    _isolated_config(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VIRTUAL_ENV", str((tmp_path / ".venv").resolve()))

    def _which(name: str):
        if name == "titan":
            return "/tmp/.venv/bin/titan"
        if name == "titan-tui":
            return "/tmp/.venv/bin/titan-tui"
        return None

    monkeypatch.setattr("shutil.which", _which)
    assert cmd_doctor() == 0


def test_doctor_ok_when_titan_tui_missing(monkeypatch, tmp_path):
    _isolated_config(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VIRTUAL_ENV", str((tmp_path / ".venv").resolve()))

    def _which(name: str):
        if name == "titan":
            return "/tmp/.venv/bin/titan"
        return None

    monkeypatch.setattr("shutil.which", _which)
    assert cmd_doctor() == 0
