"""Record scripted rack episodes for a LeRobot dataset.

The rack-task counterpart of record_pick_place.py, and its output format: runs
rack.py's policy for --task at CONTROL_HZ, renders the scene cameras at every
control step, and saves each episode under --out as a compressed .npz in
simulator units (radians), which src/data/sim_to_lerobot.py turns into a
LeRobot dataset.

Each episode lays the tiles as the rack task's headless run does. Failed
episodes are saved too, flagged by `success`. Per step, `state` is the six
joint positions acted on, `action` the six joint targets sent, and
`env_state` the Newton transforms of the tiles on the pad, in the task's
`tiles` order.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import warp as wp

from env.lightbox.newton.pick_place import JOINTS
from env.lightbox.newton.rack import TASKS, RackEpisode, RackPolicy
from env.lightbox.newton.record_pick_place import CONTROL_HZ, SIM_FRAMES
from env.lightbox.newton.scene import FRAME_DT, Cameras, Sim, open_scene

INSTRUCTIONS = {
    "rack_one": "Set the red dragon in the rack, against the stop.",
    "rack": "Set the red dragon and then the green dragon in the rack, from the left.",
    "pick": "Pick up the 2 of characters and set it in the rack, against the stop.",
    "sequence": (
        "Set the 1, 2 and 3 of characters in the rack, in that order from the left."
    ),
}


class RecordRackEpisode(RackEpisode):
    """RackEpisode acting at CONTROL_HZ, holding each target for SIM_FRAMES
    simulator frames."""

    def make_policy(self):
        return RackPolicy(self.kin, self.spec, self.rack, dt=SIM_FRAMES * FRAME_DT)

    def act(self):
        """Act once; returns the observation acted on and the joint targets."""
        obs = self.observe()
        action = np.array(self.policy.act(obs), dtype=np.float32)
        targets = self.sim.control.joint_target_q.numpy()
        targets[self.q_index] = action
        self.sim.control.joint_target_q.assign(targets)
        self.sim.step(SIM_FRAMES)
        return obs, action


def record_episode(args, stage, key, max_seconds, rng):
    run = RecordRackEpisode(stage, Sim(stage), key)
    cameras = Cameras(stage, run.sim)
    run.reset(run.sample_tiles(rng))

    # np.empty only commits the pages a short episode touches.
    max_steps = round(max_seconds * CONTROL_HZ)
    state = np.empty((max_steps, len(JOINTS)), np.float32)
    action = np.empty((max_steps, len(JOINTS)), np.float32)
    env_state = np.empty((max_steps, 7 * len(run.on_pad)), np.float32)
    shape = (max_steps, cameras.height, cameras.width, 3)
    images = {name: np.empty(shape, np.uint8) for name in cameras.names}
    steps = 0
    try:
        while not run.policy.done and steps < max_steps:
            frames = cameras.render()
            obs, action[steps] = run.act()
            state[steps] = obs["q"]
            env_state[steps] = np.concatenate([run.sim.pose(p) for p in run.on_pad])
            for name in cameras.names:
                images[name][steps] = frames[name]["rgb"]
            steps += 1
    except RuntimeError as error:
        run.policy.phase = f"error: {error}"
    run.sim.step(60)
    success, _ = run.result()

    joints = run.kin.model.actuator_trnid[:, 0]
    return (
        steps,
        success,
        run.policy.phase,
        {
            "state": state[:steps],
            "action": action[:steps],
            "env_state": env_state[:steps],
            **{f"image_{name}": images[name][:steps] for name in cameras.names},
            "joint_names": np.array(JOINTS),
            "joint_range": run.kin.model.jnt_range[joints].astype(np.float32),
            "tiles": np.array(run.on_pad),
            "fps": CONTROL_HZ,
            "success": success,
            "task": INSTRUCTIONS[args.task],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASKS), default="sequence")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    scene, key, max_seconds = TASKS[args.task][:3]
    stage = open_scene(path=scene)

    rng = np.random.default_rng(args.seed)
    successes = 0
    for episode in range(args.episodes):
        start = time.monotonic()
        steps, success, phase, data = record_episode(
            args, stage, key, args.max_seconds or max_seconds, rng
        )
        path = args.out / f"{args.task}_seed{args.seed}_ep{episode:03d}.npz"
        np.savez_compressed(path, **data)
        successes += success
        print(
            f"episode {episode:3d}  {steps} steps ({steps / CONTROL_HZ:5.1f} s)  "
            f"success={success!s:5s}  took {time.monotonic() - start:6.1f} s  "
            f"phase={phase}  -> {path.name} ({path.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
    print(f"success {successes}/{args.episodes}")


if __name__ == "__main__":
    main()
