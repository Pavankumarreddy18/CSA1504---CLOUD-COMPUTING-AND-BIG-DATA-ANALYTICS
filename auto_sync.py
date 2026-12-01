"""
TrafficIQ Auto-Sync Watcher -> GitHub
Watches project files using `watchfiles` and automatically commits & pushes
changes to the configured GitHub remote (`origin`).
"""

from __future__ import annotations

import subprocess
import time
from datetime import datetime
from pathlib import Path

from watchfiles import watch

REPO_DIR = Path(__file__).resolve().parent
IGNORE_PARTS = {
    ".git",
    "__pycache__",
    "hdfs_store",
    "models",
    "data",
}
IGNORE_SUFFIXES = {".db", ".joblib", ".jsonl", ".log", ".pyc", ".tmp"}


def _run_git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(REPO_DIR),
        capture_output=True,
        text=True,
    )


def _should_ignore(path_str: str) -> bool:
    p = Path(path_str)
    if p.suffix.lower() in IGNORE_SUFFIXES:
        return True
    return any(part in IGNORE_PARTS for part in p.parts)


def sync_changes(changed_files: list[str]) -> None:
    status = _run_git("status", "--porcelain")
    if not status.stdout.strip():
        return

    names = sorted({Path(f).name for f in changed_files})[:3]
    summary = ", ".join(names) if names else "workspace files"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    msg = f"Auto-update: {summary} ({ts})"

    _run_git("add", "-A")
    commit = _run_git("commit", "-m", msg)
    if commit.returncode != 0:
        print(f"[AutoSync] Commit skipped: {commit.stdout or commit.stderr}")
        return

    push = _run_git("push", "origin", "HEAD")
    if push.returncode != 0:
        # Sync remote changes if GitHub has newer commits, then retry push
        _run_git("pull", "--rebase", "--autostash", "origin", "main")
        push = _run_git("push", "origin", "HEAD")

    if push.returncode == 0:
        print(f"[AutoSync {ts}] Pushed: {msg}")
    else:
        print(f"[AutoSync {ts}] Push failed:\n{push.stderr}")


def main() -> None:
    remote = _run_git("remote", "get-url", "origin")
    if remote.returncode != 0:
        print("Error: No 'origin' GitHub remote configured yet.")
        print("Run: git remote add origin <YOUR_GITHUB_REPO_URL>")
        return

    print(f"TrafficIQ Auto-Sync active!")
    print(f"Watching : {REPO_DIR}")
    print(f"Remote   : {remote.stdout.strip()}")
    print("Press Ctrl+C to stop.\n")

    # Push any pending changes at startup
    sync_changes(["initial sync"])

    for changes in watch(REPO_DIR, debounce=2500):
        relevant = [path for _, path in changes if not _should_ignore(path)]
        if relevant:
            time.sleep(0.5)
            sync_changes(relevant)


if __name__ == "__main__":
    main()
