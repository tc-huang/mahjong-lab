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
# dependencies = ["lerobot[feetech] @ git+https://github.com/huggingface/lerobot@38b975c5bca0db0ce11a65705419cca001c6dafa", "numpy==2.2.6", "pyarrow==25.0.1"]
# ///
"""Hold the real SO follower at the joint state of a frame of a sim dataset.

scripts/real/compare_camera.py overlays a webcam on the frame the simulator
rendered for it; for gripper_cam, and for the arm in a fixed camera such as
front_cam, the real arm must stand where the simulated one did.
The servos have only a P term, so a commanded state leaves the arm short of it
under gravity (assets/robots/so_follower/README.md, "Effects"). This moves the
arm there slowly, then nudges each goal by the measured error, at most
--max-offset from the state, until every joint is within --tolerance. It holds
the pose until Enter, then moves back to where it started and releases torque,
as LeRobot does on disconnect: start with the arm in a rest pose it can drop
into.

    uv run scripts/real/hold_pose.py \\
        --port /dev/tty.usbmodem58760431541 --id so100_sim \\
        --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame 0

States are in the datasets' units, which are LeRobot's: degrees, and the
gripper on 0 to 100.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

RATE_HZ = 30.0


def reference_state(root: Path, episode: int, frame: int) -> tuple[np.ndarray, list]:
    """observation.state at a frame of a LeRobot v3 dataset, with its names."""
    info = json.loads((root / "meta/info.json").read_text())
    states = pq.read_table(
        root / "data",
        columns=["observation.state"],
        filters=[("episode_index", "=", episode), ("frame_index", "=", frame)],
    ).column("observation.state")
    if len(states) != 1:
        raise SystemExit(f"{root} has no frame {frame} in episode {episode}")
    names = info["features"]["observation.state"]["names"]
    return np.asarray(states[0].as_py(), dtype=float), names


def settle_step(goal, measured, target, gain, max_offset) -> np.ndarray:
    """The next goal: moved by gain times the error, within max_offset of the
    target."""
    goal = goal + gain * (target - measured)
    return np.clip(goal, target - max_offset, target + max_offset)


class Arm:
    def __init__(self, robot: SOFollower, names: list[str]):
        self.robot = robot
        self.names = names

    def read(self) -> np.ndarray:
        observation = self.robot.get_observation()
        return np.array([observation[name] for name in self.names])

    def send(self, goal: np.ndarray) -> None:
        self.robot.send_action(dict(zip(self.names, map(float, goal), strict=True)))

    def move(self, target: np.ndarray, speed: float) -> None:
        """Ramp the goal from the present state to target at speed per second."""
        start = self.read()
        steps = max(1, math.ceil(np.abs(target - start).max() / speed * RATE_HZ))
        for i in range(1, steps + 1):
            self.send(start + (target - start) * i / steps)
            time.sleep(1 / RATE_HZ)

    def settle(self, target, gain, max_offset, tolerance, timeout):
        """Close the gap to target; returns the last goal, the state, and
        whether every joint got within tolerance."""
        goal = target.copy()
        deadline = time.monotonic() + timeout
        while True:
            measured = self.read()
            if np.all(np.abs(target - measured) <= tolerance):
                return goal, measured, True
            if time.monotonic() > deadline:
                return goal, measured, False
            goal = settle_step(goal, measured, target, gain, max_offset)
            self.send(goal)
            time.sleep(1 / RATE_HZ)


def print_table(names, target, measured, goal) -> None:
    print(f"{'joint':<18} {'target':>8} {'measured':>9} {'error':>7} {'offset':>7}")
    for name, t, m, g in zip(names, target, measured, goal, strict=True):
        print(f"{name:<18} {t:8.2f} {m:9.2f} {t - m:7.2f} {g - t:7.2f}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", required=True, help="the follower's serial port")
    parser.add_argument("--id", required=True, help="the follower's LeRobot id")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--speed", type=float, default=15.0, help="per second")
    parser.add_argument("--gain", type=float, default=0.1)
    parser.add_argument("--max-offset", type=float, default=5.0)
    parser.add_argument("--tolerance", type=float, default=0.3)
    parser.add_argument("--timeout", type=float, default=5.0, help="seconds")
    args = parser.parse_args()

    target, names = reference_state(args.dataset, args.episode, args.frame)
    config = SOFollowerRobotConfig(
        port=args.port,
        id=args.id,
        use_degrees=True,
        # LeRobot clips each goal to this far from the present state.
        max_relative_target=args.max_offset + 2.0,
    )
    robot = SOFollower(config)
    robot.connect()
    arm = Arm(robot, names)
    start = arm.read()
    try:
        print("moving to the reference state")
        arm.move(target, args.speed)
        goal, measured, settled = arm.settle(
            target, args.gain, args.max_offset, args.tolerance, args.timeout
        )
        print_table(names, target, measured, goal)
        if not settled:
            print(f"not every joint got within {args.tolerance}; holding anyway")
        input("holding; press Enter to move back and release torque ")
    finally:
        print("moving back to the start")
        arm.move(start, args.speed)
        robot.disconnect()


if __name__ == "__main__":
    main()
