"""Unit tests for script-level git sync automation (scripts/git_sync.sh & scripts/ops.py)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
GIT_SYNC = REPO_ROOT / "scripts" / "git_sync.sh"
OPS_PY = REPO_ROOT / "scripts" / "ops.py"


def _init_repo_with_remote(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, capture_output=True)
    work = tmp_path / "work"
    subprocess.run(["git", "clone", str(bare), str(work)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.name", "Tester"], check=True)
    (work / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(work), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "push", "-u", "origin", "main"], check=True, capture_output=True)
    return work, bare


def _run_sync(work: Path, tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_SYNC_REPO"] = str(work)
    env["GIT_SYNC_LOCK"] = str(tmp_path / "sync.lock")
    return subprocess.run(
        ["bash", str(GIT_SYNC), *args],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_git_sync_up_to_date_and_clean_push(tmp_path: Path) -> None:
    work, bare = _init_repo_with_remote(tmp_path)

    r0 = _run_sync(work, tmp_path)
    assert r0.returncode == 0
    assert "up to date" in r0.stdout

    (work / "note.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(work), "add", "note.txt"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-m", "add note"], check=True, capture_output=True)

    r_dry = _run_sync(work, tmp_path, "--dry-run")
    assert r_dry.returncode == 0
    assert "would push 1 commit(s)" in r_dry.stdout

    r_push = _run_sync(work, tmp_path)
    assert r_push.returncode == 0
    assert "push complete" in r_push.stdout

    # Verify bare remote now matches local HEAD
    local_sha = subprocess.check_output(["git", "-C", str(work), "rev-parse", "HEAD"], text=True).strip()
    remote_sha = subprocess.check_output(["git", "-C", str(bare), "rev-parse", "main"], text=True).strip()
    assert local_sha == remote_sha


def test_git_sync_blocks_banned_binary_extension(tmp_path: Path) -> None:
    work, _ = _init_repo_with_remote(tmp_path)
    (work / "bad.pse").write_bytes(b"PSE_BINARY")
    subprocess.run(["git", "-C", str(work), "add", "bad.pse"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-m", "oops pse"], check=True, capture_output=True)

    r = _run_sync(work, tmp_path)
    assert r.returncode == 2
    assert "BLOCKED" in r.stderr
    assert "bad.pse" in r.stderr


def test_git_sync_blocks_oversized_file(tmp_path: Path) -> None:
    work, _ = _init_repo_with_remote(tmp_path)
    (work / "big.txt").write_bytes(b"A" * (6 * 1024 * 1024))
    subprocess.run(["git", "-C", str(work), "add", "big.txt"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-m", "oops 6mb"], check=True, capture_output=True)

    r = _run_sync(work, tmp_path)
    assert r.returncode == 2
    assert "BLOCKED" in r.stderr
    assert "big.txt" in r.stderr


def test_ops_sync_git_dry_run() -> None:
    r = subprocess.run(
        ["python3", str(OPS_PY), "--dry-run", "sync-git"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert r.returncode == 0
    assert "git_sync" in r.stdout
