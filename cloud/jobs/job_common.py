# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""What the jobs of cloud/jobs share. Standard library only: they import it
from Isaac Lab's environment, and the tests from the repository's.

- commit: the commit of the code a job runs, for its results to name.
- checkpoint, evict, policy_type, policy_args: a policy checkpoint from the
  Hub, and how lerobot-eval is to run it.
- runs: the evaluations the eval job's envs ask for.
- begin_run, write_run, seed_overlap, stop_on_overlap, publish_run, push_run:
  what an evaluation or a DAgger collection ran, and the dataset it made.
- progress: a line vast.py's follow repeats on the machine that launched it.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
QUIET = "Failed to find rigid body at"
"""PhysX tensors warns of every prim that is no rigid body, thousands of
lines at each start, which bury the output."""
NO_COMMIT = 8
SEED_OVERLAP = 10
NOT_PUBLISHED = 11
TRAINING_SEEDS = "training_seeds.json"
"""What a checkpoint carries of the seeds it trained on
(src/data/training_seeds.py)."""
DOWNLOAD = (
    "import sys; from huggingface_hub import snapshot_download; "
    "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
)


def progress(line: str) -> None:
    print(f"[progress] {line}", flush=True)


def uv_python(*args: str) -> int:
    """python args in the repository's uv environment, where LeRobot is; its
    exit code."""
    cmd = [UV, "run", "--project", str(ROOT), "--frozen", "--no-dev", "python"]
    return subprocess.run([*cmd, *args], cwd=ROOT, check=False).returncode


def _git(root: Path, *args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return None


def commit(root: Path) -> str:
    """The commit the code under root is: GIT_COMMIT, which vast.py sets on a
    host that gets the commit's files without .git, or else HEAD of the
    checkout the job runs in, whose working tree has to be clean. Exits with
    NO_COMMIT if unknown."""
    if sha := os.environ.get("GIT_COMMIT"):
        return sha
    head = _git(root, "rev-parse", "HEAD")
    if head is None or head.returncode:
        print(
            "[commit] no GIT_COMMIT and no git checkout: launch with vast.py,"
            " or set GIT_COMMIT",
            flush=True,
        )
        sys.exit(NO_COMMIT)
    status = _git(root, "status", "--porcelain", "--", ".")
    if status is None or status.returncode or status.stdout:
        print(f"[commit] uncommitted changes in {root}: commit them first", flush=True)
        sys.exit(NO_COMMIT)
    return head.stdout.strip()


def checkpoint(repo: str, revision: str) -> Path:
    """repo's checkpoint at revision, downloaded with the repository's uv
    environment into outputs/hub/<repo name>/<revision> unless it is there."""
    path = ROOT / "outputs/hub" / repo.split("/")[1] / revision
    if not (path / "config.json").exists():
        subprocess.run(
            [UV, "run", "--frozen", "--no-dev", "python", "-c", DOWNLOAD,
             repo, revision, str(path)],
            cwd=ROOT, env=os.environ, check=True,
        )  # fmt: skip
    return path


def evict(path: Path) -> threading.Event:
    """Drop path's weights from the page cache, which Ray's memory monitor
    counts against the host, every 5 s until the event returned is set."""
    stop = threading.Event()

    def run() -> None:
        while not stop.is_set():
            for weights in path.glob("*.safetensors"):
                try:
                    fd = os.open(weights, os.O_RDONLY)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # type: ignore[attr-defined]
                    os.close(fd)
                except OSError:
                    pass
            stop.wait(5)

    threading.Thread(target=run, daemon=True).start()
    return stop


def policy_type(path: Path) -> str:
    """The checkpoint's policy, e.g. pi05 or act."""
    return json.loads((path / "config.json").read_text())["type"]


def rename_map(path: Path) -> dict[str, str]:
    """The camera renames the checkpoint at path trained with, from its
    preprocessor; empty if it has none."""
    pre = path / "policy_preprocessor.json"
    if not pre.is_file():
        return {}
    for step in json.loads(pre.read_text())["steps"]:
        if step.get("registry_name") == "rename_observations_processor":
            return step.get("config", {}).get("rename_map") or {}
    return {}


def policy_args(ckpt: Path, steps: str) -> list[str]:
    """serve.py's and dagger.py's arguments for lerobot-eval to run ckpt,
    steps steps of each chunk. ACT's config has no compile_model, and
    lerobot-eval rejects a field it does not know. A checkpoint trained
    with --rename_map, as SmolVLA's are, gets it again: lerobot-eval
    replaces the preprocessor's map with its own, empty by default."""
    args = [f"--eval-arg=--policy.n_action_steps={steps}"]
    if policy_type(ckpt) != "act":
        args.append("--eval-arg=--policy.compile_model=false")
    renames = rename_map(ckpt)
    if renames:
        args.append(f"--eval-arg=--rename_map={json.dumps(renames)}")
    return args


def runs(env) -> list[tuple[str, str, str, str]]:
    """(repo, revision, steps, name) of each evaluation env asks for."""
    models = [m.split("@") if "@" in m else (m, env.get("REV") or "main")
              for m in env["REPO"].split(",")]  # fmt: skip
    steps = (env.get("N_ACTION_STEPS") or "10").split(",")
    out = []
    for repo, rev in models:
        for n in steps:
            parts = [env["NAME"]]
            if len(models) > 1:
                parts.append(f"{repo.split('/')[-1]}_{rev}")
            if len(steps) > 1:
                parts.append(f"n{n}")
            out.append((repo, rev, n, "/".join(parts)))
    return out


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
    sha: str,
    repo: str,
    revision: str,
    cmd: list[str],
    dataset: str | None = None,
    overlap: bool | None = None,
) -> None:
    """Write out/run.json of the run of cmd, python -m <module> and its
    arguments, with repo's checkpoint at revision, for the run to be told
    apart from a recording's seeds and run again; dataset names the dataset
    it makes, if it does (dataset_names.run_name), and overlap seed_overlap's
    answer."""
    out.mkdir(parents=True, exist_ok=True)
    run = {
        "commit": sha,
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
    """Exit with SEED_OVERLAP if overlap, as such a run lays scenes out the
    model was shown, after saying so; say when it cannot tell."""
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


def begin_run(
    out: Path,
    ckpt: Path,
    sha: str,
    repo: str,
    revision: str,
    cmd: list[str],
    dataset: str | None,
    tag: str,
) -> None:
    """Write the run's run.json, then exit if the checkpoint trained on its
    seed (stop_on_overlap)."""
    seed = run_seed(cmd)
    overlap = seed_overlap(ckpt, seed)
    write_run(out, sha, repo, revision, cmd, dataset, overlap)
    stop_on_overlap(overlap, seed, f"{repo}@{revision}", tag)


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
