"""outputs/eval/<name>/run.json, what an evaluation or a DAgger
collection ran: the code's commit, the model, the seed its episodes drew
from, whether the model trained on episodes of that seed, the dataset it
makes and the whole command, for the run to be told apart from a
recording's seeds and run again. A run from a seed the model trained on
lays scenes out it was shown, so the jobs stop with SEED_OVERLAP before
it. publish_run makes a run's recorded episodes a dataset and pushes it.
Standard library only: the jobs import it from Isaac Lab's environment.
"""

import json
import shutil
import subprocess
import time
from pathlib import Path

SEED_OVERLAP = 10
NOT_PUBLISHED = 11
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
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


def uv_python(*args: str) -> int:
    """python args in the repository's uv environment, where LeRobot is."""
    root = Path(__file__).resolve().parents[2]
    cmd = [UV, "run", "--project", str(root), "--frozen", "--no-dev", "python"]
    return subprocess.run([*cmd, *args], cwd=root, check=False).returncode


def publish_run(out: Path, dataset: str, owner: str, private: bool = False) -> int:
    """Make the episodes a run recorded under out/episodes the LeRobot
    dataset out/<dataset>, failed ones too, how each ended in its
    meta/outcomes.jsonl, with out's run.json and episodes.jsonl in its
    meta/, and, with owner, push it to the Hub repo <owner>/<dataset>,
    public unless private, whose card says how it ran (recording_card.py).
    0, or NOT_PUBLISHED if a step fails or the repo holds a dataset
    already."""
    files = sorted(str(p) for p in (out / "episodes").glob("*.hdf5"))
    root = out / dataset
    if not files:
        print(f"[run] no recorded episodes in {out / 'episodes'}", flush=True)
        return NOT_PUBLISHED
    if root.exists():
        # The conversion appends to a dataset there, which would then hold
        # another run's episodes as well.
        print(f"[run] {root} is there already: not converted", flush=True)
        return NOT_PUBLISHED
    convert = ["-m", "data.isaaclab_to_lerobot", *files, "--include-failed"]
    if (out / "episodes.jsonl").exists():
        convert += ["--outcomes", str(out / "episodes.jsonl")]
    if uv_python(*convert, "--repo-id", f"local/{dataset}", "--root", str(root)):
        return NOT_PUBLISHED
    if (out / "episodes.jsonl").exists():
        shutil.copy(out / "episodes.jsonl", root / "meta" / "eval_episodes.jsonl")
    return push_run(out, dataset, owner, private)


def push_run(out: Path, dataset: str, owner: str, private: bool = False) -> int:
    """Put out's run.json in the dataset out/<dataset>'s meta/ and, with
    owner, push it to the Hub repo <owner>/<dataset>, public unless
    private, whose card says how it ran (recording_card.py). 0, or
    NOT_PUBLISHED if the push fails or the repo holds a dataset already."""
    root = out / dataset
    shutil.copy(out / "run.json", root / "meta" / "run.json")
    if not owner:
        return 0
    repo = f"{owner}/{dataset}"
    # A run's dataset is pushed once: another of the same name would
    # replace its files. The launcher opens the repo empty
    # (hub_repos.py), so one holding a dataset is another run's.
    held = (
        "import sys; from huggingface_hub import HfApi; api = HfApi();"
        " sys.exit(api.repo_exists(sys.argv[1], repo_type='dataset') and"
        " 'meta/info.json' in api.list_repo_files(sys.argv[1], repo_type='dataset'))"
    )
    if uv_python("-c", held, repo):
        print(f"[run] {repo} holds a dataset already: not pushed", flush=True)
        return NOT_PUBLISHED
    private_flag = ["--private"] if private else []
    if uv_python("src/data/push_to_hub.py", str(root), repo, *private_flag):
        return NOT_PUBLISHED
    print(f"[run] pushed {root} to {repo}", flush=True)
    return 0
