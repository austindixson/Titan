from pathlib import Path

from titan.slash_commands import execute_slash_command
from titan.tools import default_registry
from titan.workspace import inspect_workspace


def test_inspect_workspace_non_git(tmp_path: Path):
    ws = inspect_workspace(tmp_path)
    assert ws.cwd == tmp_path.resolve()
    assert ws.git_root is None
    assert ws.is_worktree is False
    assert ws.label == tmp_path.name


def test_inspect_workspace_detects_git_root(tmp_path: Path):
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "f.txt").write_text("x\n")
    subprocess.run(["git", "add", "f.txt"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "i"], cwd=tmp_path, check=True, capture_output=True)
    ws = inspect_workspace(tmp_path)
    assert ws.git_root == tmp_path.resolve()
    assert ws.is_worktree is False


def test_cd_tool_and_slash_change_cwd(monkeypatch, tmp_path: Path):
    nested = tmp_path / "proj"
    nested.mkdir()
    monkeypatch.chdir(tmp_path)
    reg = default_registry()
    assert reg.cwd == tmp_path.resolve()
    out = reg.execute("c1", "cd", {"path": "proj"})
    assert out.is_error is False
    assert reg.cwd == nested.resolve()
    assert Path.cwd() == nested.resolve()
    pwd = execute_slash_command("/pwd", registry=reg)
    assert str(nested) in pwd.message
    back = execute_slash_command("/cd ..", registry=reg)
    assert back.handled and not back.is_error
    assert reg.cwd == tmp_path.resolve()


def test_linked_worktree_is_flagged(tmp_path: Path):
    import subprocess

    main = tmp_path / "main"
    tree = tmp_path / "tree"
    main.mkdir()
    subprocess.run(["git", "init"], cwd=main, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=main, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=main, check=True, capture_output=True)
    (main / "f.txt").write_text("x\n")
    subprocess.run(["git", "add", "f.txt"], cwd=main, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "i"], cwd=main, check=True, capture_output=True)
    subprocess.run(["git", "branch", "feature"], cwd=main, check=True, capture_output=True)
    subprocess.run(["git", "worktree", "add", str(tree), "feature"], cwd=main, check=True, capture_output=True)
    ws = inspect_workspace(tree)
    assert ws.is_worktree is True
    assert ws.git_root == tree.resolve()
    assert "worktree" in ws.label
