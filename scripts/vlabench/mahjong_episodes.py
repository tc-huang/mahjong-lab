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

# /// script
# requires-python = ">=3.13"
# dependencies = ["huggingface_hub", "pandas", "pillow==12.0.0", "pyarrow"]
# ///
"""List the mahjong episodes of VLABench's LeRobot fine-tuning dataset.

Downloads the dataset's metadata and frame tables (about 65 MB, no images) at
a pinned revision, finds the episodes whose instruction is about mahjong, and
writes experiments/vlabench/mahjong_episodes.md: each instruction with its
episodes, each linked to the online LeRobot dataset visualizer, and their
total. The dataset's episode table carries no task, so the frame tables are
read for it.

--episodes also downloads those episodes' camera videos next to the tables,
so that LeRobot's lerobot-dataset-viz can open them from --root: the dataset
has no codebase-version tag on the Hub, which LeRobot needs to load it from
there.

--webp renders episode SHOWN, which the list shows at its top, as a looping
animated WebP: its three cameras side by side under a band naming the episode
and its instruction. It downloads that episode's videos and needs ffmpeg.

Usage:
    uv run scripts/vlabench/mahjong_episodes.py
    uv run scripts/vlabench/mahjong_episodes.py --episodes 0 7
    uv run scripts/vlabench/mahjong_episodes.py --webp
"""

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image, ImageDraw, ImageFont

REPO = "VLABench/vlabench_primitive_ft_lerobot_video"
REVISION = "9846a2f6bead3873251dc4fe3079359d57326b7c"
CAMERAS = ("image", "second_image", "wrist_image")
VIEWER = "https://lerobot-visualize-dataset.hf.space/{repo}/episode_{index}"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/vlabench/mahjong_episodes.md"
SHOWN = 0
WEBP = OUT.parent / f"media/mahjong_episode_{SHOWN}.webp"
LICENSE = "https://github.com/OpenMOSS/VLABench/blob/main/LICENSE.txt"
# Each camera's height in the WebP, its speed-up, and the band's height.
HEIGHT = 240
SPEED = 2
BAND = 28


def fetch_tables(root: Path) -> None:
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=root,
        allow_patterns=["meta/**", "data/**"],
        max_workers=16,
    )


def episode_table(root: Path) -> pd.DataFrame:
    return pd.concat(
        pd.read_parquet(f) for f in sorted((root / "meta/episodes").glob("*/*.parquet"))
    ).set_index("episode_index")


def video_path(row: pd.Series, camera: str) -> str:
    chunk = int(row[f"videos/{camera}/chunk_index"])
    file = int(row[f"videos/{camera}/file_index"])
    return f"videos/{camera}/chunk-{chunk:03d}/file-{file:03d}.mp4"


def fetch_videos(root: Path, episodes: list[int]) -> None:
    table = episode_table(root)
    for index in episodes:
        row = table.loc[index]
        for camera in CAMERAS:
            hf_hub_download(
                REPO,
                video_path(row, camera),
                repo_type="dataset",
                revision=REVISION,
                local_dir=root,
            )


def mahjong_episodes(root: Path) -> pd.DataFrame:
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    names = dict(zip(tasks["task_index"], tasks.index))
    frames = pd.concat(
        pd.read_parquet(f, columns=["episode_index", "task_index", "frame_index"])
        for f in sorted((root / "data").glob("*/*.parquet"))
    )
    episodes = frames.groupby("episode_index").agg(
        task_index=("task_index", "first"), frames=("frame_index", "size")
    )
    episodes["task"] = episodes["task_index"].map(names)
    return episodes[episodes["task"].str.contains("mahjong", case=False)]


def clip_size(path: Path) -> tuple[int, int]:
    """The (width, height) of the clip's video stream."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    width, height = (int(v) for v in out.strip().split(","))
    return width, height


def render_webp(root: Path, episodes: pd.DataFrame) -> None:
    """Episode SHOWN's cameras side by side, cut from the video files the
    episode shares with others by its timestamps in the episode table."""
    fetch_videos(root, [SHOWN])
    row = episode_table(root).loc[SHOWN]
    inputs, scales, width = [], [], 0
    for i, camera in enumerate(CAMERAS):
        path = root / video_path(row, camera)
        start = float(row[f"videos/{camera}/from_timestamp"])
        end = float(row[f"videos/{camera}/to_timestamp"])
        inputs += ["-ss", str(start), "-to", str(end), "-i", str(path)]
        src_width, src_height = clip_size(path)
        # Even widths, as ffmpeg's scale=-2 rounds them.
        width += round(src_width * HEIGHT / src_height / 2) * 2
        scales.append(f"[{i}:v]scale=-2:{HEIGHT}:flags=lanczos[v{i}]")
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    graph = (
        ";".join(scales)
        + ";"
        + "".join(f"[v{i}]" for i in range(len(CAMERAS)))
        + f"hstack=inputs={len(CAMERAS)},setpts=PTS/{SPEED},fps={fps}"
    )
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", *inputs, "-filter_complex", graph]
        + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    size = width * HEIGHT * 3
    task = episodes.loc[SHOWN, "task"]
    font = ImageFont.load_default(size=BAND * 0.6)
    frames = []
    for i in range(0, len(raw), size):
        frame = Image.new("RGB", (width, HEIGHT + BAND), "black")
        frame.paste(
            Image.frombytes("RGB", (width, HEIGHT), raw[i : i + size]), (0, BAND)
        )
        ImageDraw.Draw(frame).text(
            (8, BAND / 2),
            f"episode {SHOWN}: {task}",
            fill="white",
            font=font,
            anchor="lm",
        )
        frames.append(frame)
    WEBP.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        WEBP,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        quality=70,
        method=6,
    )
    print(
        f"{WEBP.relative_to(ROOT)}: {len(frames)} frames, {WEBP.stat().st_size // 1024} KB"
    )


def write_markdown(episodes: pd.DataFrame) -> None:
    groups = sorted(episodes.groupby("task"), key=lambda kv: kv[0])
    shown = episodes.loc[SHOWN]
    lines = [
        "<!-- Generated by scripts/vlabench/mahjong_episodes.py; do not edit. -->",
        "",
        "# VLABench mahjong episodes",
        "",
        (
            f"The {len(episodes)} episodes of [`{REPO}`](https://huggingface.co/datasets/{REPO})"
            f" (revision `{REVISION[:7]}`) whose instruction is about mahjong,"
            f" grouped by their {len(groups)} instructions. Each number opens that"
            " episode in the LeRobot dataset visualizer."
        ),
        "",
        (
            f"![Episode {SHOWN}, {shown['task']}: the cameras image, second_image and"
            f" wrist_image side by side]({WEBP.relative_to(OUT.parent)})"
        ),
        "",
        (
            f'Episode {SHOWN}, "{shown["task"]}": its {shown["frames"]} frames at'
            f" {SPEED}x speed, with the cameras `{'`, `'.join(CAMERAS)}` from left to"
            " right. The frames are the dataset's, under the MIT License that its card"
            f" and VLABench's [LICENSE.txt]({LICENSE}) give."
        ),
        "",
        "| Instruction | Episodes | Episode indices |",
        "| --- | --- | --- |",
    ]
    for task, group in groups:
        links = ", ".join(
            f"[{i}]({VIEWER.format(repo=REPO, index=i)})" for i in group.index
        )
        lines.append(f"| {task} | {len(group)} | {links} |")
    lines.append(f"| **Total** | **{len(episodes)}** | |")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="List VLABench's mahjong episodes.")
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "outputs/vlabench/dataset",
        help="where the dataset's files are downloaded",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="*",
        default=[],
        help="episodes whose videos to download for lerobot-dataset-viz",
    )
    parser.add_argument(
        "--webp",
        action="store_true",
        help=f"render episode {SHOWN} as {WEBP.relative_to(ROOT)}",
    )
    args = parser.parse_args()
    fetch_tables(args.root)
    episodes = mahjong_episodes(args.root)
    write_markdown(episodes)
    print(f"{len(episodes)} mahjong episodes written to {OUT.relative_to(ROOT)}")
    if args.episodes:
        fetch_videos(args.root, args.episodes)
        print(f"Videos of episodes {args.episodes} are in {args.root}")
    if args.webp:
        render_webp(args.root, episodes)


if __name__ == "__main__":
    main()
