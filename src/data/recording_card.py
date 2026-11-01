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

"""The Hub card's recording section of a dataset that
mahjong_lab.scripts.record recorded, written from its meta/recording.json
(mahjong_lab.recording_meta) and meta/info.json: what it holds, the
arguments and code it was recorded with, the commands that record it again,
each stretch recorded and what it ran on; or, for a dataset a model's
evaluation or DAgger collection made, the run (run_card). push_to_hub.py
puts it before the attribution.
"""

import json
import shlex
from datetime import datetime
from pathlib import Path

from mahjong_lab.dataset_names import FAILED
from mahjong_lab.engines import RENDERER

REPO_URL = "https://github.com/tc-huang/mahjong-lab"
LAUNCHED = ("--physics", "--device")
"""record.py's flags the record job adds to RECORD_ARGS, from PHYSICS and
DEVICE."""
ENVIRONMENT = (
    ("OS", "os"),
    ("CPU", "cpu"),
    ("RAM [GB]", "ram_gb"),
    ("GPU", "gpu"),
    ("Image", "image"),
    ("Price [$/h]", "hourly_usd"),
    ("Python", "python"),
    ("Isaac Sim", "isaacsim"),
    ("Isaac Lab", "isaaclab"),
    ("PyTorch", "torch"),
    ("LeRobot", "lerobot"),
)


def seed_ranges(seeds: list[int] | None) -> str:
    """seeds as runs, e.g. 0-3, 5; unknown if None."""
    if seeds is None:
        return "unknown"
    runs: list[list[int]] = []
    for seed in sorted(seeds):
        if runs and seed == runs[-1][1] + 1:
            runs[-1][1] = seed
        else:
            runs.append([seed, seed])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs) or "none"


def flag_value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv[:-1] else None


def without(argv: list[str], flags: tuple[str, ...]) -> list[str]:
    """argv without flags and their values."""
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
        elif arg in flags:
            skip = True
        else:
            out.append(arg)
    return out


def with_episodes(argv: list[str], episodes: int) -> list[str]:
    out = list(argv)
    if "--episodes" in out[:-1]:
        out[out.index("--episodes") + 1] = str(episodes)
    return out


def portable(argv: list[str]) -> list[str]:
    """argv without the recording machine's own paths: --out, whose default
    serves, and an absolute --root, made the repository's dataset/."""
    out = without(argv, ("--out",))
    if (root := flag_value(out, "--root")) and Path(root).is_absolute():
        out[out.index("--root") + 1] = "dataset"
    return out


def plural(count, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def speed(stretch: dict) -> dict | None:
    """How fast the stretch recorded, from its timing, if it has one: its
    --workers, successful episodes an hour of recording, of planning,
    stepping and waiting, a worker's, and of its whole wall time, and, with
    the host's price, the dollars each 1000 of them cost over that wall
    time."""
    timing = stretch.get("timing")
    if not timing or not timing.get("chunks"):
        return None
    chunks = timing["chunks"]
    episodes = sum(c["succeeded"] for c in chunks)
    recording_s = sum(
        c["planning_s"] + c["stepping_s"] + c["waiting_s"] for c in chunks
    )
    wall_s = (
        datetime.fromisoformat(stretch["ended"])
        - datetime.fromisoformat(stretch["started"])
    ).total_seconds()
    per_hour = episodes * 3600 / wall_s if wall_s > 0 else None
    hourly = (stretch.get("environment") or {}).get("hourly_usd")
    argv = stretch.get("argv") or []
    workers = flag_value(argv, "--workers") or next(
        (a.split("=", 1)[1] for a in argv if a.startswith("--workers=")), "1"
    )
    return {
        "workers": int(workers),
        "episodes": episodes,
        "build_s": timing.get("build_s"),
        "recording_per_hour": episodes * 3600 / recording_s if recording_s else None,
        "wall_per_hour": per_hour,
        "usd_per_1000": hourly * 1000 / per_hour if hourly and per_hour else None,
    }


def all_workers(rate: dict) -> float | None:
    """A speed's episodes an hour of all its workers' recording at once."""
    each = rate["recording_per_hour"]
    return None if each is None else each * rate["workers"]


def number(value, digits: int = 0) -> str:
    return "unknown" if value is None else f"{value:.{digits}f}"


def same_again(physics: str, renderer: str | None) -> str:
    """What the same seeds give again, on physics with renderer."""
    text = (
        "Each chunk draws its episodes from its seed, so the same seeds lay the"
        " same scenes out"
    )
    if physics == "newton_mjwarp":
        return text + ", and Newton steps them the same bit for bit."
    engine = "OvPhysX's" if physics == "ovphysx" else "PhysX's"
    text += f"; {engine} motions may still differ slightly on another GPU"
    drawn = RENDERER.get(physics) if renderer in (None, "engine") else renderer
    if drawn in ("isaacsim_rtx", "ovrtx"):
        name = "OVRTX's" if drawn == "ovrtx" else "RTX's"
        text += f", and {name} images differ from run to run"
    return text + "."


TASKS = {
    "reach": "move the gripper to hover over the tile the instruction names",
    "tray": "pick the tile the instruction names off the pad and set it in the tray",
    "stand": "pick the tile the instruction names off the pad and stand it up",
    "stand_rack": (
        "pick the tile the instruction names off the pad, stand it up, and set it"
        " in the rack"
    ),
    "rack": "pick the standing tile the instruction names and set it in the rack",
}
"""What the SO-101 arm does in each --task's episodes."""


def instructions(dataset_dir: Path) -> list[str]:
    """The dataset's instructions, LeRobot's tasks, in task_index order."""
    path = dataset_dir / "meta" / "tasks.parquet"
    if not path.exists():
        return []
    import pandas as pd

    tasks = pd.read_parquet(path)
    return [str(t) for t in tasks.sort_values("task_index").index]


def task_section(dataset_dir: Path, args: dict, info: dict) -> list[str]:
    """What the episodes show: the task, its instructions, the cameras and
    the scene.* columns."""
    cameras = [
        k.removeprefix("observation.images.")
        for k in info.get("features", {})
        if k.startswith("observation.images.")
    ]
    told = instructions(dataset_dir)
    lines = [
        "Simulated demonstrations by a scripted policy: an SO-101 arm, given"
        + (f" one of {plural(len(told), 'instruction')}" if told else " an instruction")
        + ", must"
        f" {TASKS.get(args['task'], 'do the task')}"
        + (
            f" among {plural(args['num_tiles'], 'tile')} on the pad."
            if args.get("num_tiles")
            else "."
        ),
        (
            "An episode is kept when the task's success term ends it; the policy"
            " reads `observation.state` (the joints, in the SO-101 datasets' units)"
            f" and the cameras ({', '.join(f'`{c}`' for c in cameras) or 'none'}),"
            " and `action` holds the servo targets the demonstration meant."
        ),
    ]
    if told:
        lines += ["", "Instructions (`task_index`: task):", ""]
        lines += [f"- {i}: {t}" for i, t in enumerate(told)]
    if any(k.startswith("scene.") for k in info.get("features", {})):
        lines += [
            "",
            (
                "The `scene.*` columns hold what each frame shows, not inputs for a"
                " policy: the joints in radians (`scene.joint_pos`), the arm's base"
                " (`scene.root_pose`), each laid tile's position and quaternion"
                " relative to its environment's origin, in Isaac Lab's x, y, z, w"
                " order (`scene.tile_pose`), its index and face"
                " (`scene.tile_index`, `scene.tile_face`), the episode's seed,"
                " environment and number (`scene.episode`), and what the scripted"
                " policy drew (`scene.plan.*`). `mahjong_lab.scripts.rerender`"
                " renders an episode again from them."
            ),
        ]
    return lines


def shown_args(args: dict) -> dict:
    """args as the card lists them: the renderer as the one that drew the
    frames, engine's by the physics', and the mirabilis quality only when
    mirabilis drew them."""
    shown = dict(args)
    if shown.get("renderer") in (None, "engine") and args.get("physics") in RENDERER:
        shown["renderer"] = RENDERER[args["physics"]]
    if args.get("renderer") != "mirabilis":
        shown.pop("mirabilis_quality", None)
    return shown


def cpu_text(env: dict) -> str:
    """The CPU and its cores on the host, and those its quota allowed."""
    if not env.get("cpu"):
        return "none"
    text = f"{env['cpu']} on the host"
    if env.get("cpu_quota") is not None:
        text += f", {env['cpu_quota']} allowed"
    return text


def gpu_text(gpu: dict | None) -> str:
    if not gpu:
        return "none"
    parts = [gpu.get("name") or "unknown"]
    if gpu.get("memory_gb"):
        parts.append(f"{gpu['memory_gb']} GB")
    if gpu.get("driver"):
        parts.append(f"driver {gpu['driver']}")
    if gpu.get("cuda"):
        parts.append(f"CUDA {gpu['cuda']}")
    return ", ".join(parts)


def cell(value) -> str:
    return "" if value is None else str(value).replace("|", "\\|")


def commit_link(sha: str | None) -> str:
    if not sha:
        return "unknown"
    if sha.endswith("-dirty"):
        return f"`{sha}` (uncommitted changes)"
    return f"[`{sha[:12]}`]({REPO_URL}/tree/{sha})"


def dataset_link(repo_id: str) -> str:
    return f"[{repo_id}](https://huggingface.co/datasets/{repo_id})"


def failed_note(repo_id: str, episodes: int, stretches: list[dict]) -> str:
    """What the dataset is of its recording's failed episodes: those of
    another dataset, for a <name>_failed one, else how many failed and
    where they are."""
    if repo_id.endswith(FAILED):
        return (
            "These are the episodes that failed in the recording of"
            f" {dataset_link(repo_id.removesuffix(FAILED))}, each kept as it"
            " ended, for seeing what went wrong; they are not demonstrations to"
            " train on. `meta/outcomes.jsonl` lists them by `episode_index`."
        )
    if any(s.get("failed") is None for s in stretches):
        return "How many episodes failed was not recorded for every stretch."
    failed = sum(int(s["failed"]) for s in stretches)
    if not failed:
        return "No episode failed."
    rate = 100 * episodes / (episodes + failed)
    return (
        f"{failed} more episodes failed, {rate:.1f} % succeeding; they are in"
        f" {dataset_link(repo_id + FAILED)}."
    )


def recording_card(
    dataset_dir: Path, repo_id: str, target: int | None = None
) -> str | None:
    """The recording section of the dataset at dataset_dir, to go to the
    Hub as repo_id, after what its episodes show; one short of target
    episodes says the recording is not done. None without
    meta/recording.json."""
    path = dataset_dir / "meta" / "recording.json"
    if not path.exists():
        return None
    kept = json.loads(path.read_text())
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    identity, stretches = kept["identity"], kept["stretches"]
    args = identity["args"]
    episodes = info["total_episodes"]
    last = stretches[-1]
    argv = portable(with_episodes(last["argv"], episodes))
    lines = []
    if not repo_id.endswith(FAILED):
        lines += [*task_section(dataset_dir, args, info), ""]
    lines += [
        "## Recording",
        "",
        *(
            [
                (
                    f"**Not done:** {episodes} of {target} episodes so far; the"
                    " recording goes on and pushes the rest here."
                ),
                "",
            ]
            if target and episodes < target
            else []
        ),
        f"{episodes} episodes, {info['total_frames']} frames at {info['fps']} fps,"
        f" of the {args['task']} task with {plural(args['num_tiles'], 'tile')}"
        + (f" of the {args['faces']} faces" if args.get("faces") else "")
        + f", recorded with `mahjong_lab.scripts.record` of [{REPO_URL}]({REPO_URL})"
        " and converted with `src/data/isaaclab_to_lerobot.py`.",
        "",
        failed_note(repo_id, episodes, stretches),
        "",
        "### Arguments",
        "",
        "| Argument | Value |",
        "| --- | --- |",
        *(
            f"| `--{key.replace('_', '-')}` | `{cell(value)}` |"
            for key, value in sorted(shown_args(args).items())
        ),
        "",
        f"The code and assets the episodes depend on hash to `{identity['data_code']}`"
        " (sha256, `mahjong_lab.recording_meta.DATA_CODE`)"
        + (
            f"; Isaac Lab at `{identity['isaaclab_ref']}`."
            if identity.get("isaaclab_ref")
            else "."
        ),
        "",
        "### Recording it again",
        "",
        f"At commit {commit_link(last['commit'])}, record.py's command line:",
        "",
        "```sh",
        f"python -m mahjong_lab.scripts.record {shlex.join(argv)}",
        "```",
    ]
    if any((s.get("environment") or {}).get("image") for s in stretches):
        record_args = shlex.join(without(argv, LAUNCHED))
        lines += [
            "",
            (
                "or the record job on a rented GPU, which checks the dataset and pushes"
                " it here:"
            ),
            "",
            "```sh",
            f"uv run python cloud/vast/vast.py launch --commit {last['commit']} \\",
            "  --gpus <GPU> --max-hours <hours> \\",
            "  --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y \\",
            f"  --env RECORD_ARGS={shlex.quote(record_args)} \\",
            (
                f"  --env PHYSICS={flag_value(argv, '--physics') or args['physics']}"
                f" --env HUB_DATASET={repo_id}"
            ),
            "```",
        ]
    lines += [
        "",
        same_again(args["physics"], args.get("renderer")),
        "",
        "### Stretches recorded",
        "",
        "| # | Commit | Started (UTC) | Ended (UTC) | Episodes | Seeds |",
        "| --- | --- | --- | --- | --- | --- |",
        *(
            f"| {n} | {commit_link(s['commit'])} | {s['started']} | {s['ended']}"
            f" | {s['episodes'][0]} to {s['episodes'][1]} | {seed_ranges(s['seeds'])} |"
            for n, s in enumerate(stretches, 1)
        ),
    ]
    speeds = [(n, s, speed(s)) for n, s in enumerate(stretches, 1)]
    if any(v for _, _, v in speeds):
        lines += [
            "",
            "### Speed",
            "",
            (
                f"With `--envs {args.get('envs')}`: successful episodes an hour of"
                " a worker's recording (planning, stepping and waiting on the"
                " conversion), of all its workers', and of the stretch's wall time,"
                " which counts building the envs and converting the last chunk, and"
                " what 1000 of them cost at the host's price over that wall time."
            ),
            "",
            (
                "| # | GPU | Workers | Build [s] | Episodes/h a worker"
                " | Episodes/h all workers | Episodes/h wall | $ per 1000 |"
            ),
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
            *(
                f"| {n} | {gpu_text((s.get('environment') or {}).get('gpu'))}"
                f" | {v['workers']} | {number(v['build_s'])}"
                f" | {number(v['recording_per_hour'])}"
                f" | {number(all_workers(v))}"
                f" | {number(v['wall_per_hour'])} | {number(v['usd_per_1000'], 2)} |"
                for n, s, v in speeds
                if v
            ),
        ]
    lines += [
        "",
        "### Environment",
        "",
        "| | "
        + " | ".join(f"Stretch {n}" for n in range(1, len(stretches) + 1))
        + " |",
        "| --- | " + " | ".join("---" for _ in stretches) + " |",
    ]
    for label, key in ENVIRONMENT:
        values = [(s.get("environment") or {}).get(key) for s in stretches]
        if key == "gpu":
            texts = [gpu_text(v) for v in values]
        elif key == "cpu":
            texts = [cpu_text(s.get("environment") or {}) for s in stretches]
        else:
            texts = [cell(v) if v is not None else "none" for v in values]
        lines.append(f"| {label} | " + " | ".join(texts) + " |")
    return "\n".join(lines)


def run_card(dataset_dir: Path) -> str | None:
    """The card section of a dataset a model's run made, from its
    meta/run.json (cloud/jobs/job_common.py) and meta/info.json; None
    without run.json."""
    path = dataset_dir / "meta" / "run.json"
    if not path.exists():
        return None
    run = json.loads(path.read_text())
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    model = run["repo"]
    kind = (
        "an evaluation" if run["module"].endswith(".serve") else "a DAgger collection"
    )
    lines = [
        "## Run",
        "",
        f"{info['total_episodes']} episodes, {info['total_frames']} frames at"
        f" {info['fps']} fps, failed ones too, recorded in {kind} of"
        f" [{model}](https://huggingface.co/{model}) at `{run['revision']}`,"
        f" from seed {run['seed']}"
        + (
            ", which the model did not train on."
            if run.get("seed_overlap") is False
            else ", the model not saying which seeds it trained on."
        ),
        "",
        f"At commit {commit_link(run['commit'])}, started {run['started']}:",
        "",
        "```sh",
        f"python -m {run['module']} {shlex.join(run['args'])}",
        "```",
    ]
    outcomes = dataset_dir / "meta" / "outcomes.jsonl"
    if outcomes.exists():
        counts: dict[str, int] = {}
        for line in outcomes.read_text().splitlines():
            row = json.loads(line)
            key = row["outcome"] or ("success" if row["success"] else "unknown")
            counts[key] = counts.get(key, 0) + 1
        lines += [
            "",
            "| Outcome | Episodes |",
            "| --- | --- |",
            *(f"| {k} | {n} |" for k, n in sorted(counts.items())),
        ]
    lines += [
        "",
        (
            "`meta/outcomes.jsonl` says how each episode ended, by"
            " `episode_index`: `success`, `outcome` and `scene_episode`, the"
            " (seed, environment, episode) its scene was drawn from."
            " `meta/run.json` keeps the run; `meta/eval_episodes.jsonl`, if"
            " there, is the evaluation's log of each episode, in the order they"
            " ended."
        ),
    ]
    return "\n".join(lines)
