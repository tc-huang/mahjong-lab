"""outputs/eval/<name>/run.json, what an evaluation or a DAgger
collection ran: the code's commit, the model, the seed its episodes drew
from, whether the model trained on episodes of that seed, the dataset it
makes and the whole command, for the run to be told apart from a
recording's seeds and run again. A run from a seed the model trained on
lays scenes out it was shown, so the jobs stop with SEED_OVERLAP before
it. Standard library only: the jobs import it from Isaac Lab's
environment.
"""

import json
import time
from pathlib import Path

SEED_OVERLAP = 10
TRAINING_SEEDS = "training_seeds.json"
"""What a checkpoint carries of the seeds it trained on
(src/data/training_seeds.py)."""


def run_seed(cmd: list[str]) -> int | None:
    """The --seed of cmd, python -m <module> and its arguments."""
    args = cmd[3:]
    return int(args[args.index("--seed") + 1]) if "--seed" in args[:-1] else None


def seed_overlap(ckpt: Path, seed: int | None) -> bool | None:
    """Whether the checkpoint at ckpt trained on episodes drawn from seed;
    None if it cannot tell, without TRAINING_SEEDS or its seeds."""
    path = ckpt / TRAINING_SEEDS
    if seed is None or not path.exists():
        return None
    seeds = json.loads(path.read_text()).get("seeds")
    return None if seeds is None else seed in seeds


def write_run(
    out: Path,
    commit: str,
    repo: str,
    revision: str,
    cmd: list[str],
    dataset: str | None = None,
    overlap: bool | None = None,
) -> None:
    """Write out/run.json of the run of cmd, python -m <module> and its
    arguments, with repo's checkpoint at revision; dataset names the
    dataset it makes, if it does (dataset_names.run_name), and overlap
    seed_overlap's answer."""
    out.mkdir(parents=True, exist_ok=True)
    run = {
        "commit": commit,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo": repo,
        "revision": revision,
        "seed": run_seed(cmd),
        "seed_overlap": overlap,
        "dataset": dataset,
        "module": cmd[2],
        "args": cmd[3:],
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")


def stop_on_overlap(
    overlap: bool | None, seed: int | None, repo: str, tag: str
) -> None:
    """Exit with SEED_OVERLAP if overlap, after saying so; say when it
    cannot tell."""
    if overlap:
        print(
            f"[{tag}] {repo} trained on episodes of seed {seed}: give another --seed",
            flush=True,
        )
        raise SystemExit(SEED_OVERLAP)
    if overlap is None:
        print(
            f"[{tag}] {repo} has no {TRAINING_SEEDS}: cannot tell whether it"
            f" trained on seed {seed}",
            flush=True,
        )
