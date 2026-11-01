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
# dependencies = ["lerobot[feetech] @ git+https://github.com/huggingface/lerobot@38b975c5bca0db0ce11a65705419cca001c6dafa"]
# ///
"""Print a real SO follower's joint angles without moving it.

Checks scripts/real/so_follower_home.py's calibration: on the zero jig every
joint should read about 0 degrees and the gripper about 0, and turning a joint
the simulator's positive way (scripts/real/so_follower_zero_pose.py) should
make its reading go up. Torque is disabled first and never enabled; nothing
but the calibration and the positions is read, so the arm stays limp and only
moves by hand. The motors' calibration is also compared with LeRobot's file
for --id.

Usage:
    uv run scripts/real/so_follower_read.py --port <port> --id so100_sim
    uv run scripts/real/so_follower_read.py --port <port> --id so100_sim --seconds 3
"""

import argparse
import time

from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig


def calibration_mismatches(bus, saved) -> list[str]:
    """Where the motors' homing offset or range differs from the saved file."""
    out = []
    for name, motor in bus.read_calibration().items():
        for field in ("homing_offset", "range_min", "range_max"):
            have, want = getattr(motor, field), getattr(saved[name], field)
            if have != want:
                out.append(f"{name} {field}: motor {have}, file {want}")
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", required=True, help="the follower's serial port")
    parser.add_argument("--id", required=True, help="the follower's LeRobot id")
    parser.add_argument(
        "--seconds",
        type=float,
        default=0.0,
        help="stop after this long; 0 runs to Ctrl-C",
    )
    parser.add_argument("--hz", type=float, default=5.0, help="lines per second")
    args = parser.parse_args()

    robot = SOFollower(
        SOFollowerRobotConfig(port=args.port, id=args.id, use_degrees=True)
    )
    if not robot.calibration_fpath.exists():
        raise SystemExit(f"{robot.calibration_fpath} does not exist: calibrate first")
    bus = robot.bus
    names = list(bus.motors)
    bus.connect()
    try:
        bus.disable_torque()
        mismatches = calibration_mismatches(bus, robot.calibration)
        for line in mismatches:
            print(f"calibration differs: {line}")
        if not mismatches:
            print(f"the motors hold the calibration in {robot.calibration_fpath}")
        print("degrees; gripper 0 (closed) to 100")
        print("  time " + "".join(f"{name:>15}" for name in names), flush=True)
        start = time.monotonic()
        while not args.seconds or time.monotonic() - start < args.seconds:
            positions = bus.sync_read("Present_Position", names, num_retry=5)
            print(
                f"{time.monotonic() - start:6.1f}"
                + "".join(f"{positions[name]:15.2f}" for name in names),
                flush=True,
            )
            time.sleep(1 / args.hz)
    except KeyboardInterrupt:
        pass
    finally:
        bus.disconnect()


if __name__ == "__main__":
    main()
