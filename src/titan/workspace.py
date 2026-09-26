"""Launch cwd + git worktree facts, matching Pi/OpenCode/Grok.

cwd is the directory Titan was launched from (or the last /cd).
If that directory is a git worktree, tools and checkpoints use the worktree
checkout, while git metadata may live in the main repo's common dir.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Workspace:
    cwd: Path
    git_root: Path | None
    git_common_dir: Path | None
    is_worktree: bool

    @property
    def label(self) -> str:
        name = self.cwd.name
        if self.is_worktree and name:
            return f"{name} (worktree)"
        return name or str(self.cwd)


def _git(cwd: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    text = (proc.stdout or "").strip()
    return text or None


def inspect_workspace(cwd: Path | None = None) -> Workspace:
    root = (Path(cwd) if cwd is not None else Path.cwd()).expanduser().resolve()
    inside = _git(root, "rev-parse", "--is-inside-work-tree")
    if inside != "true":
        return Workspace(cwd=root, git_root=None, git_common_dir=None, is_worktree=False)
    git_root_raw = _git(root, "rev-parse", "--show-toplevel")
    git_root = Path(git_root_raw).resolve() if git_root_raw else root
    common_raw = _git(root, "rev-parse", "--git-common-dir")
    if common_raw:
        common = Path(common_raw)
        git_common = common.resolve() if common.is_absolute() else (root / common).resolve()
    else:
        git_common = git_root / ".git"
    git_file = git_root / ".git"
    is_worktree = git_file.is_file() or git_common != (git_root / ".git")
    return Workspace(cwd=root, git_root=git_root, git_common_dir=git_common, is_worktree=is_worktree)
