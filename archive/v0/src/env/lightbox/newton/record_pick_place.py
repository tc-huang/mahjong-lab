"""Record scripted pick-and-place episodes for a LeRobot dataset.

Runs the policy of pick_place.py at CONTROL_HZ, renders the
scene cameras at every control step, and saves each episode under --out as a
compressed .npz in simulator units (radians). src/data/sim_to_lerobot.py turns
them into a LeRobot dataset on the host, where LeRobot is installed; its torch
pin conflicts with the one in the Isaac Lab image.

Each episode draws the tray and tile poses as run_headless() does. Failed
episodes are saved too, flagged by `success`. Per step, `state` is the six
joint positions acted on, `action` the six joint targets sent, and
`env_state` the tile's and then the tray's Newton transform.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import warp as wp

from env.lightbox.newton.pick_place import (
    JOINTS,
    PickPlaceEpisode,
    PickPlacePolicy,
    with_tray_at,
)
from env.lightbox.newton.scene import FRAME_DT, SCENE, Cameras, Sim, open_scene

# LeRobot's SO-101 datasets, real and simulated, are all recorded at 30 fps.
CONTROL_HZ = 30
SIM_FRAMES = round(1 / (CONTROL_HZ * FRAME_DT))
assert SIM_FRAMES * FRAME_DT * CONTROL_HZ == 1, "CONTROL_HZ must divide 1 / FRAME_DT"
TASK = "Pick up the red dragon tile and place it in the tray."


class RecordEpisode(PickPlaceEpisode):
    """PickPlaceEpisode acting at CONTROL_HZ, holding each target for
    SIM_FRAMES simulator frames."""

    def make_policy(self):
        return PickPlacePolicy(self.kin, self.spec, dt=SIM_FRAMES * FRAME_DT)

    def act(self):
        """Act once; returns the observation acted on and the joint targets."""
        obs = self.observe()
        action = np.array(self.policy.act(obs), dtype=np.float32)
        targets = self.sim.control.joint_target_q.numpy()
        targets[self.q_index] = action
        self.sim.control.joint_target_q.assign(targets)
        self.sim.step(SIM_FRAMES)
        return obs, action


def record_episode(args, rng):
    stage = open_scene(args.tray, SCENE)
    bounds = stage.GetPrimAtPath("/Scene/Tray").GetCustomDataByKey("tray_randomization")
    with_tray_at(
        stage, rng.uniform(*bounds["x_range_m"]), rng.uniform(*bounds["y_range_m"])
    )
    run = RecordEpisode(stage, Sim(stage))
    cameras = Cameras(stage, run.sim)
    run.reset(*run.sample_tile(rng))

    # np.empty only commits the pages a short episode touches.
    max_steps = round(args.max_seconds * CONTROL_HZ)
    state = np.empty((max_steps, len(JOINTS)), np.float32)
    action = np.empty((max_steps, len(JOINTS)), np.float32)
    env_state = np.empty((max_steps, 14), np.float32)
    shape = (max_steps, cameras.height, cameras.width, 3)
    images = {name: np.empty(shape, np.uint8) for name in cameras.names}
    steps = 0
    while not run.policy.done and steps < max_steps:
        frames = cameras.render()
        obs, action[steps] = run.act()
        state[steps] = obs["q"]
        env_state[steps] = np.concatenate([obs["tile"], obs["tray"]])
        for name in cameras.names:
            images[name][steps] = frames[name]["rgb"]
        steps += 1
    run.sim.step(30)
    success, _ = run.result()

    joints = run.kin.model.actuator_trnid[:, 0]
    return (
        steps,
        success,
        {
            "state": state[:steps],
            "action": action[:steps],
            "env_state": env_state[:steps],
            **{f"image_{name}": images[name][:steps] for name in cameras.names},
            "joint_names": np.array(JOINTS),
            "joint_range": run.kin.model.jnt_range[joints].astype(np.float32),
            "fps": CONTROL_HZ,
            "success": success,
            "task": TASK,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--tray", choices=("rect_5x3mm", "round_5mm"), default=None)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    successes = 0
    for episode in range(args.episodes):
        start = time.monotonic()
        steps, success, data = record_episode(args, rng)
        path = args.out / f"seed{args.seed}_ep{episode:03d}.npz"
        np.savez_compressed(path, **data)
        successes += success
        print(
            f"episode {episode:3d}  {steps} steps ({steps / CONTROL_HZ:4.1f} s)  "
            f"success={success!s:5s}  took {time.monotonic() - start:5.1f} s  "
            f"-> {path.name} ({path.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
    print(f"success {successes}/{args.episodes}")


if __name__ == "__main__":
    main()
