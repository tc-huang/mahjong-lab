import json

import h5py
import numpy as np
from lerobot.datasets import LeRobotDataset

from data.isaaclab_to_lerobot import convert, frames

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
    path, successes, intended_offset=None, targets=None, sim_args=None, active=True
):
    """An HDF5 file laid out as Isaac Lab's recorders write it, at 60 Hz
    control for a 30 fps dataset, its policies acting for the first 7 steps.
    With intended_offset, each episode also has intended_actions, the actions
    taken minus that offset. With targets, one per episode, it is a reach
    file: each episode has its target, an index into INSTRUCTIONS, and the
    file no task of its own. sim_args replaces the control rate; without
    active, the episodes have no policy_active."""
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
    """As mahjong_lab.recording writes: 30 Hz control, no policy_active."""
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
