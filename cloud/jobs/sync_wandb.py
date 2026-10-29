"""Sync a training's offline W&B run to W&B from this machine, the only one
that holds a W&B key: the training jobs log offline and push the run's
files beside each checkpoint to the model repo's wandb/
(hub_checkpoints.py --logs), so no host needs the key.

    uv run python cloud/jobs/sync_wandb.py tc-huang-mahjong/<model> [--revision main]

downloads REVISION's wandb/ with HF_TOKEN_JOBS (hub_repos.py) into
outputs/wandb_sync/<model>/<revision>/ and runs wandb sync on each offline
run there, with this machine's W&B login (wandb login). main holds the
whole run once the training has ended; a step-<step> branch, the run up
to that checkpoint, for a training that never ended. Sync a run once,
from main when it has ended.
"""

import argparse
import subprocess
import sys
from pathlib import Path

JOBS = Path(__file__).resolve().parent
REPO = JOBS.parents[1]
sys.path.insert(0, str(JOBS))


def offline_runs(root: Path) -> list[Path]:
    """The offline W&B runs under root."""
    return sorted(p for p in root.rglob("offline-run-*") if p.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync a training's offline W&B run from its model repo."
    )
    parser.add_argument("repo", help="the model repo, <owner>/<model>")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    from hub_checkpoints import LOGS
    from hub_repos import token
    from huggingface_hub import snapshot_download

    out = REPO / "outputs/wandb_sync" / args.repo.split("/")[-1] / args.revision
    snapshot_download(
        args.repo,
        revision=args.revision,
        allow_patterns=[f"{LOGS}/**"],
        local_dir=out,
        token=token(),
    )
    runs = offline_runs(out / LOGS)
    if not runs:
        sys.exit(f"no offline W&B run in {args.repo}@{args.revision}'s {LOGS}/")
    for run in runs:
        print(f"[sync] {run}", flush=True)
        subprocess.run(["wandb", "sync", str(run)], check=True)


if __name__ == "__main__":
    main()
