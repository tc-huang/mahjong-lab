"""The commit of the code a job runs, for its results to name: GIT_COMMIT,
which vast.py and cloud/skypilot/launch.sh set on a host that gets the
commit's files without .git, or else HEAD of the checkout the job runs in,
whose working tree has to be clean. A job with neither exits with
NO_COMMIT before it starts. Standard library only: the jobs import it from
Isaac Lab's environment.
"""

import os
import subprocess
import sys
from pathlib import Path

NO_COMMIT = 8


def _git(root: Path, *args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return None


def commit(root: Path) -> str:
    """The commit the code under root is; exits with NO_COMMIT if unknown."""
    if sha := os.environ.get("GIT_COMMIT"):
        return sha
    head = _git(root, "rev-parse", "HEAD")
    if head is None or head.returncode:
        print(
            "[commit] no GIT_COMMIT and no git checkout: launch with vast.py or"
            " cloud/skypilot/launch.sh, or set GIT_COMMIT",
            flush=True,
        )
        sys.exit(NO_COMMIT)
    status = _git(root, "status", "--porcelain", "--", ".")
    if status is None or status.returncode or status.stdout:
        print(f"[commit] uncommitted changes in {root}: commit them first", flush=True)
        sys.exit(NO_COMMIT)
    return head.stdout.strip()
