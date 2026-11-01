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

"""Convert HDF5 files of Isaac Lab's recorders, those mahjong_lab.scripts.record
writes and mahjong_lab.recorder lays out, into a LeRobot dataset with
lerobot_format's features and units.

A file holds every control step; the dataset takes those at its env_args'
fps while each environment's policy acted (policy_active). The action is the policy's intended action
where the file has it (intended_actions), else the one taken. The task is the
file's, or in a reach file the instruction naming the episode's target. An existing
dataset at --root is appended to, so batches can be added as they are
recorded; --max-episodes stops once the dataset holds that many.
--include-failed takes the failed episodes too, and writes how each episode
ended to meta/outcomes.jsonl (OUTCOMES), --outcomes giving a served
evaluation's outcomes.
--skip-frames drops each episode's first frames: under RTX, those after a
reset still show faint remnants of the last episode's scene, fading over
about 10 frames, which neither rerendering on reset nor non-temporal
antialiasing (FXAA, noisy every frame) removed. Run it in
the repository's uv environment, as LeRobot does not install into Isaac
Lab's. The dataset is only written to disk; nothing is pushed to the Hub.

Files that record the tiles' poses (mahjong_lab.recorder's tile_pose, from
2026-10-29) also give each frame the scene it shows, for analysis and
rendering it again, as scene.* features, which LeRobot's policies do not
take as input: scene.joint_pos, the joints in radians in SO101_JOINTS'
order; scene.root_pose, the arm's base from the environment's origin;
scene.tile_pose (tiles, 7), each laid-out tile's position from the origin
and its quaternion, the target first, scene.tile_index its index in the
collection and scene.tile_face its face, an index into faces(); scene.tray_pose where the tray moves; scene.episode,
the episode's (seed, environment, episode); and scene.plan.<name>, what its
policy drew. The first file's env_args go to meta/isaaclab_env_args.json.
A dataset begun without them is appended to without them.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset

from data.lerobot_format import ROBOT_TYPE, lerobot_features, to_lerobot_units

OUTCOMES = "outcomes.jsonl"
"""The file in a dataset's meta/ that says, with --include-failed, how each
episode ended: a row of its episode_index, success, outcome and
scene_episode, (seed, environment, episode)."""
ENV_ARGS = "isaaclab_env_args.json"
"""The file in a dataset's meta/ keeping the recordings' env_args, which
src/data/export_scene.py needs to lay the scene out again."""
ROOT = Path(__file__).resolve().parents[2]
"""The repository root; datasets go in its dataset/ by default."""
NVENC = frozenset({"h264_nvenc", "hevc_nvenc"})
"""LeRobot's NVIDIA hardware encoders, which encode on the GPU."""
STREAM_QUEUE = 2000
"""Frames a camera's streaming encoder buffers, more than any episode
holds: a tray episode is about 250 frames, a StandRack one up to about
1,020 steps, so a full queue, which drops a frame, never comes."""


def frame_steps(demo: h5py.Group, stride: int, skip: int = 0) -> np.ndarray:
    """The control steps the dataset takes: every stride-th, while the
    policy acted, but the first skip."""
    steps = np.arange(len(demo["actions"]))
    keep = steps % stride == 0
    if "policy_active" in demo:
        keep &= demo["policy_active"][:].reshape(-1).astype(bool)
    return steps[keep][skip:]


def labels(demo: h5py.Group) -> h5py.Dataset:
    """The actions to train on: the ones the policy intended where the runner
    recorded them apart from those taken, as it does when it perturbs them."""
    return demo["intended_actions" if "intended_actions" in demo else "actions"]


def task_of(demo: h5py.Group, meta: dict) -> str:
    """The episode's task string: in a reach file, where each episode draws
    its own target, the instruction naming it; else the file's."""
    if "target" in demo:
        return meta["instructions"][int(demo["target"][:].ravel()[0])]
    return meta["task"]


def frames(images: h5py.Dataset, steps: np.ndarray):
    """images[t] for each t of steps, in order. Reads a run of frames at a
    time: Isaac Lab's files chunk them dozens of frames deep, so reading one
    frame decompresses its whole chunk."""
    block = (images.chunks or (32,))[0] * 8
    for start in range(0, len(images), block):
        chosen = steps[(steps >= start) & (steps < start + block)]
        if len(chosen):
            yield from images[start : start + block][chosen - start]


def aligned(initial: np.ndarray, after: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """What held at each of steps' frames: a step's frame is taken before its
    action, so after the step before it, or at the start for the first."""
    return np.concatenate([initial[:1], after[:-1]])[steps]


def scene_of(demo: h5py.Group, meta: dict, steps: np.ndarray) -> dict | None:
    """The scene.* features of steps' frames, or None for a file that records
    no tile poses."""
    if "tile_pose" not in demo:
        return None
    laid = demo["laid_tiles"][0]
    n = len(steps)
    arm = "articulation/robot/root_pose"
    out = {
        "scene.joint_pos": demo["obs/joint_pos"][:][steps],
        "scene.root_pose": aligned(
            demo[f"initial_state/{arm}"][:], demo[f"states/{arm}"][:], steps
        ),
        "scene.tile_pose": aligned(
            demo["initial_tile_pose"][:], demo["tile_pose"][:], steps
        )[:, laid],
        "scene.tile_index": np.broadcast_to(laid, (n, len(laid))),
        "scene.tile_face": np.broadcast_to(
            np.asarray(meta["tile_faces"])[laid], (n, len(laid))
        ),
        "scene.episode": np.broadcast_to(demo["episode"][0], (n, 3)),
    }
    tray = "rigid_object/tray/root_pose"
    if f"states/{tray}" in demo:
        out["scene.tray_pose"] = aligned(
            demo[f"initial_state/{tray}"][:], demo[f"states/{tray}"][:], steps
        )
    for name, value in demo["plan"].items() if "plan" in demo else ():
        out[f"scene.plan.{name}"] = np.broadcast_to(value[0], (n, *value.shape[1:]))
    return {
        key: np.asarray(v, dtype=np.int64 if v.dtype.kind in "iu" else np.float32)
        for key, v in out.items()
    }


def scene_features(scene: dict) -> dict:
    """The dataset features of scene_of's arrays."""
    return {
        key: {
            "dtype": str(value.dtype),
            "shape": value.shape[1:],
            "names": ["seed", "env", "episode"] if key == "scene.episode" else None,
        }
        for key, value in scene.items()
    }


def rgb_encoder(vcodec: str | None) -> RGBEncoderConfig | None:
    """The cameras' encoder for vcodec, LeRobot's default if None. NVENC
    encodes without B-frames: with them it refuses LeRobot's GOP of 2."""
    if not vcodec:
        return None
    extra = {"bf": 0} if vcodec in NVENC else {}
    return RGBEncoderConfig(vcodec=vcodec, extra_options=extra)


def parallel_encoding(vcodec: str | None) -> bool:
    """Whether LeRobot encodes an episode's cameras in a process pool of its
    own. Not on macOS, which spawns the pool anew for each episode: 6.7 s
    of an 8 s save. Not on NVENC: the pool's forked workers failed to open
    it on an RTX 4090 host (2026-10-30), where this process opened it, and
    it encodes a camera in a few seconds anyway."""
    return sys.platform != "darwin" and vcodec not in NVENC


def open_dataset(
    repo_id: str,
    root: Path,
    meta: dict,
    obs: h5py.Group,
    scene: dict | None = None,
    vcodec: str | None = None,
    streaming: bool = False,
):
    """The dataset at root to append to, or a new one for episodes like the
    file's whose env_args are `meta`. Its PNG frames are written by threads,
    as lerobot-record does, unless streaming: then each frame goes straight
    to its camera's encoder, 2.4 times as fast. LeRobot's streaming encoder
    drops a frame whenever its queue is full, as a live camera cannot wait,
    and with its default queue on a busy pod it dropped 1 to 4 frames from
    about 2 % of the episodes, shifting their later frames against the
    actions; a queue of STREAM_QUEUE holds a whole episode instead. Its
    videos are encoded with vcodec, LeRobot's default if None: LeRobot
    resumes a dataset with its default encoder whatever the dataset's, so a
    dataset appended to takes vcodec too, the one it was made with, which
    record.py's resume check holds to."""
    encoder = rgb_encoder(vcodec)
    stream = (
        {"streaming_encoding": True, "encoder_queue_maxsize": STREAM_QUEUE}
        if streaming
        else {}
    )
    if (root / "meta" / "info.json").exists():
        return LeRobotDataset.resume(
            repo_id, root=root, image_writer_threads=8, rgb_encoder=encoder, **stream
        )
    cameras = meta["cameras"]
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=meta["fps"],
        features=lerobot_features(
            meta["joint_names"], {c: obs[c].shape[1:] for c in cameras}
        )
        | (scene_features(scene) if scene else {}),
        root=root,
        robot_type=ROBOT_TYPE,
        image_writer_threads=8,
        rgb_encoder=encoder,
        **stream,
    )


def convert(
    hdf5_files: list[Path],
    repo_id: str,
    root: Path,
    include_failed: bool = False,
    max_episodes: int | None = None,
    skip_frames: int = 0,
    outcomes: dict[tuple[int, ...], str] | None = None,
    vcodec: str | None = None,
    streaming: bool = False,
) -> int:
    """Append the files' episodes to the dataset at root, made if need be,
    until it holds max_episodes, streaming the frames to the encoders if
    streaming (open_dataset); returns how many were added. With
    include_failed, each one's row goes to meta/OUTCOMES: its success, and
    its outcome, the demo's own (recorder.py's) or the one outcomes gives its
    (seed, environment, episode), as serve.py's episodes.jsonl does."""
    dataset = None
    saved = 0
    rows: list[dict] = []
    try:
        for path in hdf5_files:
            with h5py.File(path, "r") as file:
                data = file["data"]
                names = sorted(data, key=lambda name: int(name.removeprefix("demo_")))
                if not names:
                    print(f"skip {path}: no episodes")
                    continue
                meta = json.loads(data.attrs["env_args"])
                step_dt = meta["sim_args"]["dt"] * meta["sim_args"]["decimation"]
                stride = max(1, round(1 / (meta["fps"] * step_dt)))
                gripper_range = np.array(meta["joint_range"])[5]
                if dataset is None:
                    first = data[names[0]]
                    scene = scene_of(
                        first, meta, frame_steps(first, stride, skip_frames)
                    )
                    dataset = open_dataset(
                        repo_id, root, meta, first["obs"], scene, vcodec, streaming
                    )
                    with_scene = "scene.tile_pose" in dataset.meta.features
                    described = root / "meta" / ENV_ARGS
                    if with_scene and not described.exists():
                        described.write_text(json.dumps(meta, indent=2) + "\n")
                for name in names:
                    if max_episodes and dataset.meta.total_episodes >= max_episodes:
                        return saved
                    demo = data[name]
                    if not (demo.attrs.get("success", False) or include_failed):
                        print(f"skip {path}:{name}: failed")
                        continue
                    steps = frame_steps(demo, stride, skip_frames)
                    state = to_lerobot_units(
                        demo["obs/joint_pos"][:][steps], gripper_range
                    )
                    action = to_lerobot_units(labels(demo)[:][steps], gripper_range)
                    images = {c: frames(demo["obs"][c], steps) for c in meta["cameras"]}
                    task = task_of(demo, meta)
                    scene = scene_of(demo, meta, steps) if with_scene else None
                    if with_scene and scene is None:
                        raise ValueError(f"{path}:{name} records no tile poses")
                    for i in range(len(steps)):
                        dataset.add_frame(
                            {
                                "observation.state": state[i],
                                "action": action[i],
                                **{
                                    f"observation.images.{c}": next(camera)
                                    for c, camera in images.items()
                                },
                                "task": task,
                                **{k: v[i] for k, v in (scene or {}).items()},
                            }
                        )
                    dataset.save_episode(parallel_encoding=parallel_encoding(vcodec))
                    saved += 1
                    if include_failed:
                        rows.append(outcome_row(demo, meta, dataset, outcomes or {}))
                    print(f"saved {path}:{name}: {len(steps)} frames")
    finally:
        if dataset is not None:
            dataset.finalize()
        if rows:
            with (root / "meta" / OUTCOMES).open("a") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
    if dataset is not None:
        check_videos(root, dataset.fps)
    return saved


def outcome_row(demo: h5py.Group, meta: dict, dataset, outcomes: dict) -> dict:
    """The meta/OUTCOMES row of demo, the dataset's last episode, its file's
    env_args meta."""
    triple = tuple(int(x) for x in demo["episode"][0]) if "episode" in demo else None
    code = int(demo["outcome"][:].ravel()[0]) if "outcome" in demo else -1
    outcome = meta["outcomes"][code] if code >= 0 else None
    if outcome is None and triple is not None:
        outcome = outcomes.get(triple)
    return {
        "episode_index": dataset.meta.total_episodes - 1,
        "success": bool(demo.attrs.get("success", False)),
        "outcome": None if outcome is None else str(outcome),
        "scene_episode": None if triple is None else list(triple),
    }


def read_outcomes(path: Path) -> dict[tuple[int, ...], str]:
    """serve.py's episodes.jsonl at path as (seed, environment, episode) to
    outcome."""
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("episode") is not None and "outcome" in row:
                out[tuple(row["episode"])] = row["outcome"]
    return out


def check_videos(root: Path, fps: int) -> None:
    """Raise if a camera's video of an episode is not as long as its data:
    its later frames would then be shifted against the actions; or if a
    camera's video file is not in the codec meta/info.json names."""
    check_codecs(root)
    episodes = pd.concat(
        # Without use_threads=False, pyarrow hung the process at exit on
        # macOS (training_seeds.held_seeds).
        pd.read_parquet(p, use_threads=False)
        for p in sorted((root / "meta" / "episodes").rglob("*.parquet"))
    )
    for key in [c for c in episodes.columns if c.endswith("/from_timestamp")]:
        video = key.removesuffix("/from_timestamp")
        span = episodes[f"{video}/to_timestamp"] - episodes[key]
        short = episodes[
            np.round(span.to_numpy() * fps) != episodes["length"].to_numpy()
        ]
        if len(short):
            raise RuntimeError(
                f"{root}: {video} differs from the data in episodes "
                f"{short['episode_index'].tolist()[:20]}"
            )


def check_codecs(root: Path) -> None:
    """Raise if a camera's video file is not in the codec meta/info.json
    names for it: LeRobot appended AV1 to a dataset of H.264 once."""
    import av

    features = json.loads((root / "meta" / "info.json").read_text())["features"]
    for key, feature in features.items():
        if feature.get("dtype") != "video":
            continue
        codec = (feature.get("info") or {}).get("video.codec")
        for path in sorted((root / "videos" / key).rglob("*.mp4")):
            with av.open(str(path)) as container:
                found = container.streams.video[0].codec_context.codec.canonical_name
            if found != codec:
                raise RuntimeError(f"{path} is {found}, not {codec}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5_files", type=Path, nargs="+")
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--include-failed", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--skip-frames", type=int, default=0)
    parser.add_argument(
        "--outcomes",
        type=Path,
        default=None,
        help="serve.py's episodes.jsonl, for each episode's outcome",
    )
    parser.add_argument(
        "--vcodec", default=None, help="a new dataset's video encoder, e.g. h264"
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="stream the frames to the encoders rather than through PNG files",
    )
    args = parser.parse_args()
    repo_id = args.repo_id or f"local/{args.hdf5_files[0].stem}"
    root = args.root or ROOT / "dataset" / repo_id.split("/")[-1]
    saved = convert(
        args.hdf5_files,
        repo_id,
        root,
        args.include_failed,
        args.max_episodes,
        args.skip_frames,
        read_outcomes(args.outcomes) if args.outcomes else None,
        args.vcodec,
        args.streaming,
    )
    print(f"{saved} episodes added to {root}")


if __name__ == "__main__":
    main()
