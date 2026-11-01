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

import json

import h5py
import numpy as np
import pytest
from lerobot.datasets import LeRobotDataset

import data.isaaclab_to_lerobot as to_lerobot
from data.isaaclab_to_lerobot import OUTCOMES, convert, frames, read_outcomes

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
GRIPPER_RANGE = [-0.174533, 1.7453292]
STEPS = 10
INSTRUCTIONS = ["Reach the first tile.", "Reach the second tile."]


def write_file(
    path,
    successes,
    intended_offset=None,
    targets=None,
    sim_args=None,
    active=True,
    scene=False,
):
    """An HDF5 file laid out as Isaac Lab's recorders write it, at 60 Hz
    control for a 30 fps dataset, its policies acting for the first 7 steps.
    With intended_offset, each episode also has intended_actions, the actions
    taken minus that offset. With targets, one per episode, it is a reach
    file: each episode has its target, an index into INSTRUCTIONS, and the
    file no task of its own. sim_args replaces the control rate; without
    active, the episodes have no policy_active. With scene, the file records
    the arm's base and three tiles as mahjong_lab.recorder does, tiles 2 and
    0 laid out: after step t, x is t + 1 for each, 0 at the start."""
    with h5py.File(path, "w") as file:
        data = file.create_group("data")
        env_args = {
            "env_name": "Mahjong-test",
            "sim_args": sim_args or {"dt": 1 / 240, "decimation": 4, "num_envs": 2},
            "task": "Do the thing.",
            "fps": 30,
            "joint_names": JOINTS,
            "joint_range": [[-1.0, 1.0]] * 5 + [GRIPPER_RANGE],
            "cameras": ["side_cam"],
        }
        if scene:
            env_args |= {
                "tile_faces": [10, 11, 12],
                "physics": "newton_mjwarp",
                "kind": "reach",
                "faces": None,
                "num_tiles": 2,
            }
        if targets is not None:
            env_args |= {"task": None, "instructions": INSTRUCTIONS}
        data.attrs["env_args"] = json.dumps(env_args)
        for e, success in enumerate(successes):
            demo = data.create_group(f"demo_{e}")
            demo.attrs["success"] = success
            if targets is not None:
                demo["target"] = np.array([[targets[e]]], np.int64)
            q = np.zeros((STEPS, 6), np.float32)
            q[:, 0] = np.arange(STEPS)
            demo["actions"] = q
            if intended_offset is not None:
                demo["intended_actions"] = q - intended_offset
            demo["obs/joint_pos"] = q
            demo["obs/side_cam"] = np.zeros((STEPS, 64, 64, 3), np.uint8)
            if active:
                demo["policy_active"] = (np.arange(STEPS) < 7).reshape(-1, 1)
            if scene:
                after = np.zeros((STEPS, 7), np.float32)
                after[:, 0] = np.arange(1, STEPS + 1)
                arm = "articulation/robot/root_pose"
                demo[f"initial_state/{arm}"] = np.zeros((1, 7), np.float32)
                demo[f"states/{arm}"] = after
                demo["initial_tile_pose"] = np.zeros((1, 3, 7), np.float32)
                demo["tile_pose"] = np.repeat(after[:, None], 3, axis=1)
                demo["laid_tiles"] = np.array([[2, 0]], np.int64)
                demo["episode"] = np.array([[3, e, 0]], np.int64)
                demo["plan/hover"] = np.array([[0.5]], np.float32)


def test_takes_every_other_step_while_the_policy_acts(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True, False])

    saved = convert([path], "local/test", tmp_path / "dataset")

    assert saved == 1
    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    assert dataset.num_episodes == 1
    assert dataset.fps == 30
    state = np.stack(
        [dataset[i]["observation.state"].numpy() for i in range(len(dataset))]
    )
    np.testing.assert_allclose(state[:, 0], np.degrees([0, 2, 4, 6]), rtol=1e-6)
    assert dataset[0]["task"] == "Do the thing."


def test_takes_every_step_controlled_at_the_dataset_rate(tmp_path):
    """As mahjong_lab.recorder writes: 30 Hz control, no policy_active."""
    path = tmp_path / "episodes.hdf5"
    write_file(
        path,
        [True],
        sim_args={"dt": 1 / 210, "decimation": 7, "num_envs": 1},
        active=False,
    )

    convert([path], "local/test", tmp_path / "dataset")

    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    state = np.stack(
        [dataset[i]["observation.state"].numpy() for i in range(len(dataset))]
    )
    np.testing.assert_allclose(state[:, 0], np.degrees(np.arange(STEPS)), rtol=1e-6)


def test_skips_each_episodes_first_frames(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(
        path,
        [True],
        sim_args={"dt": 1 / 210, "decimation": 7, "num_envs": 1},
        active=False,
    )

    convert([path], "local/test", tmp_path / "dataset", skip_frames=3)

    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    state = np.stack(
        [dataset[i]["observation.state"].numpy() for i in range(len(dataset))]
    )
    np.testing.assert_allclose(state[:, 0], np.degrees(np.arange(3, STEPS)), rtol=1e-6)
    assert float(dataset[0]["timestamp"]) == 0.0


def test_names_each_reach_episode_by_its_target(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True, True], targets=[1, 0])

    convert([path], "local/test", tmp_path / "dataset")

    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    tasks = [
        dataset[i]["task"]
        for i in range(len(dataset))
        if dataset[i]["frame_index"] == 0
    ]
    assert tasks == ["Reach the second tile.", "Reach the first tile."]


def test_labels_with_the_intended_actions_when_recorded(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True], intended_offset=0.5)

    convert([path], "local/test", tmp_path / "dataset")

    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    action = np.stack([dataset[i]["action"].numpy() for i in range(len(dataset))])
    np.testing.assert_allclose(
        action[:, 0], np.degrees([-0.5, 1.5, 3.5, 5.5]), rtol=1e-6
    )


def test_labels_with_the_actions_taken_otherwise(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True])

    convert([path], "local/test", tmp_path / "dataset")

    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    action = np.stack([dataset[i]["action"].numpy() for i in range(len(dataset))])
    np.testing.assert_allclose(action[:, 0], np.degrees([0, 2, 4, 6]), rtol=1e-6)


def test_include_failed_keeps_every_episode(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True, False])

    assert convert([path], "local/test", tmp_path / "dataset", include_failed=True) == 2


def test_appends_to_the_dataset_until_max_episodes(tmp_path):
    first, second = tmp_path / "seed0.hdf5", tmp_path / "seed1.hdf5"
    write_file(first, [True, True])
    write_file(second, [True, False, True])
    root = tmp_path / "dataset"

    assert convert([first], "local/test", root, max_episodes=3) == 2
    assert convert([second], "local/test", root, max_episodes=3) == 1

    assert LeRobotDataset("local/test", root=root).num_episodes == 3


def test_frames_reads_the_chosen_steps_across_chunks(tmp_path):
    with h5py.File(tmp_path / "frames.hdf5", "w") as file:
        values = np.arange(100, dtype=np.uint8).reshape(100, 1, 1, 1)
        images = file.create_dataset("images", data=values, chunks=(3, 1, 1, 1))
        steps = np.array([0, 2, 23, 24, 25, 99])

        chosen = [int(frame[0, 0, 0]) for frame in frames(images, steps)]

    assert chosen == [0, 2, 23, 24, 25, 99]


def test_each_frame_has_the_scene_it_shows(tmp_path):
    path = tmp_path / "episodes.hdf5"
    one_step_a_frame = {"dt": 1 / 210, "decimation": 7, "num_envs": 1}
    write_file(path, [True], sim_args=one_step_a_frame, active=False, scene=True)

    convert([path], "local/test", tmp_path / "dataset", skip_frames=2)

    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    first, last = dataset[0], dataset[len(dataset) - 1]
    # A step's frame is taken before its action: after the step before it.
    assert first["scene.tile_pose"].shape == (2, 7)
    assert first["scene.tile_pose"][:, 0].tolist() == [2, 2]
    assert last["scene.tile_pose"][:, 0].tolist() == [STEPS - 1] * 2
    assert last["scene.root_pose"][0] == STEPS - 1
    assert first["scene.tile_index"].tolist() == [2, 0]
    assert first["scene.tile_face"].tolist() == [12, 10]
    described = json.loads(
        (tmp_path / "dataset/meta/isaaclab_env_args.json").read_text()
    )
    assert described["tile_faces"] == [10, 11, 12]
    assert first["scene.episode"].tolist() == [3, 0, 0]
    assert float(first["scene.plan.hover"]) == 0.5
    np.testing.assert_allclose(first["scene.joint_pos"][0], 2)


def test_a_file_without_tile_poses_gives_no_scene(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True])

    convert([path], "local/test", tmp_path / "dataset")

    features = LeRobotDataset("local/test", root=tmp_path / "dataset").meta.features
    assert not [key for key in features if key.startswith("scene.")]


def test_a_dataset_begun_without_a_scene_is_appended_to_without_one(tmp_path):
    plain, with_scene = tmp_path / "plain.hdf5", tmp_path / "scene.hdf5"
    write_file(plain, [True])
    write_file(with_scene, [True], scene=True)

    convert([plain], "local/test", tmp_path / "dataset")
    convert([with_scene], "local/test", tmp_path / "dataset")

    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    assert dataset.meta.total_episodes == 2
    assert "scene.tile_pose" not in dataset.meta.features


def test_a_dataset_with_a_scene_takes_no_file_without_one(tmp_path):
    plain, with_scene = tmp_path / "plain.hdf5", tmp_path / "scene.hdf5"
    write_file(with_scene, [True], scene=True)
    write_file(plain, [True])

    convert([with_scene], "local/test", tmp_path / "dataset")
    with pytest.raises(ValueError, match="no tile poses"):
        convert([plain], "local/test", tmp_path / "dataset")


def test_an_episodes_scene_exports_for_rendering_again(tmp_path):
    from data.export_scene import export

    path = tmp_path / "episodes.hdf5"
    one_step_a_frame = {"dt": 1 / 210, "decimation": 7, "num_envs": 1}
    write_file(path, [True, True], sim_args=one_step_a_frame, active=False, scene=True)
    convert([path], "local/test", tmp_path / "dataset")

    scene = export(tmp_path / "dataset", episode=1, every=2)

    assert scene["side_cam"].shape == (STEPS // 2, 64, 64, 3)
    assert scene["side_cam"].dtype == np.uint8
    assert scene["tile_pose"].shape == (STEPS // 2, 2, 7)
    assert scene["tile_pos"][:, 0, 0].tolist() == list(range(0, STEPS, 2))
    assert scene["tile_index"].tolist() == [2, 0]
    assert float(scene["plan_hover"]) == 0.5
    assert (scene["task"], scene["num_tiles"], scene["seed"]) == ("reach", 2, 3)


def test_each_episode_says_how_it_ended(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True, False], scene=True)
    log = tmp_path / "episodes.jsonl"
    log.write_text(
        json.dumps({"episode": [3, 1, 0], "outcome": "time_out"})
        + "\n"
        + json.dumps({"episode": [3, 0, 0], "outcome": "success"})
        + "\n"
    )

    convert(
        [path], "local/test", tmp_path / "dataset", include_failed=True,
        outcomes=read_outcomes(log),
    )  # fmt: skip

    rows = [
        json.loads(line)
        for line in (tmp_path / "dataset/meta" / OUTCOMES).read_text().splitlines()
    ]
    assert rows == [
        {
            "episode_index": 0,
            "success": True,
            "outcome": "success",
            "scene_episode": [3, 0, 0],
        },
        {
            "episode_index": 1,
            "success": False,
            "outcome": "time_out",
            "scene_episode": [3, 1, 0],
        },
    ]


def test_an_episode_says_the_term_its_recording_ended_by(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True, False, False], scene=True)
    with h5py.File(path, "r+") as file:
        data = file["data"]
        env_args = json.loads(data.attrs["env_args"])
        data.attrs["env_args"] = json.dumps(
            env_args | {"outcomes": ["success", "dropped"]}
        )
        data["demo_0/outcome"] = np.array([[0]], np.int64)
        data["demo_1/outcome"] = np.array([[1]], np.int64)
        data["demo_2/outcome"] = np.array([[-1]], np.int64)

    convert([path], "local/test", tmp_path / "dataset", include_failed=True)

    rows = (tmp_path / "dataset/meta" / OUTCOMES).read_text().splitlines()
    assert [json.loads(row)["outcome"] for row in rows] == ["success", "dropped", None]


def test_a_recording_of_successes_alone_says_nothing_more(tmp_path):
    path = tmp_path / "episodes.hdf5"
    write_file(path, [True, False], scene=True)
    convert([path], "local/test", tmp_path / "dataset")
    assert not (tmp_path / "dataset/meta" / OUTCOMES).exists()


def test_a_dataset_appended_to_keeps_its_video_codec(tmp_path):
    """LeRobot resumes a dataset with its default encoder, AV1, whatever
    the dataset's."""
    import av

    for name in ("first.hdf5", "second.hdf5"):
        write_file(tmp_path / name, [True])
        convert([tmp_path / name], "local/test", tmp_path / "dataset", vcodec="h264")
    videos = sorted((tmp_path / "dataset" / "videos").rglob("*.mp4"))
    codecs = set()
    for path in videos:
        with av.open(str(path)) as container:
            codecs.add(container.streams.video[0].codec_context.codec.canonical_name)
    assert len(videos) == 2 and codecs == {"h264"}


def test_nvenc_encodes_without_b_frames(monkeypatch):
    """With B-frames, NVENC refuses LeRobot's GOP of 2."""
    monkeypatch.setattr(to_lerobot, "RGBEncoderConfig", lambda **kwargs: kwargs)
    assert to_lerobot.rgb_encoder("h264_nvenc")["extra_options"] == {"bf": 0}
    assert to_lerobot.rgb_encoder("h264")["extra_options"] == {}
    assert to_lerobot.rgb_encoder(None) is None


def test_streams_each_frame_to_the_encoders(tmp_path):
    """The conversion fails if a camera's video is short of its frames."""
    write_file(tmp_path / "episodes.hdf5", [True, True])
    saved = convert(
        [tmp_path / "episodes.hdf5"], "local/test", tmp_path / "dataset", streaming=True
    )
    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    assert saved == 2 and dataset.meta.total_episodes == 2
    assert not list((tmp_path / "dataset").rglob("*.png"))


def test_nvenc_encodes_the_cameras_in_this_process(monkeypatch):
    monkeypatch.setattr(to_lerobot.sys, "platform", "linux")
    assert not to_lerobot.parallel_encoding("h264_nvenc")
    assert to_lerobot.parallel_encoding("libsvtav1")
    assert to_lerobot.parallel_encoding(None)
