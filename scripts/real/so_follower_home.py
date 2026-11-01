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
# dependencies = ["lerobot[feetech] @ git+https://github.com/huggingface/lerobot@38b975c5bca0db0ce11a65705419cca001c6dafa", "usd-core==26.8"]
# ///
"""Calibrate a real SO arm so that LeRobot reads the simulator's angles.

Runs instead of lerobot-calibrate. LeRobot 0.6.1 with use_degrees reads 0
degrees at the middle of each joint's calibrated range. The simulated arm,
assets/robots/so_follower/so_follower_12v_vinmooog.usda, has its zero at the
middle of each arm joint's limits. So:

1. Hold the arm at the simulator's zero pose, on the zero jig, gripper
   closed: each motor's homing offset is set so that this pose reads 2047.
2. Turn each joint the way the simulator turns it for a positive angle.
   Degree mode ignores drive_mode, so an arm joint that reads the other way
   cannot be fixed in the calibration; it is reported, and the script exits
   with 1 after writing. The gripper's way sets its drive_mode.
3. Unless --skip-stops, push every joint to both of its stops. An arm joint
   that stops short of the simulator's limits gets the narrower range, and a
   note to narrow the simulator's to match.
4. Each arm joint's range is centred on 2047, as wide as the simulator's
   limits, and the stops if pushed to, allow. The gripper's spans the
   simulator's 110 degrees from closed, its lower limit, -10 degrees, where
   the jaw tips are about 2 mm apart, so 0 to 100 is the same opening on
   both. The ranges are also the motors' position limits. The calibration
   is written to the motors and to LeRobot's file for --id, which must not
   exist yet.

Usage:
    uv run scripts/real/so_follower_home.py --port <port> --id so100_sim
    uv run scripts/real/so_follower_home.py --leader --port <port> --id so100_leader_sim
"""

import argparse
import math
import time
from pathlib import Path

from lerobot.motors import MotorCalibration
from lerobot.motors.feetech import OperatingMode
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
from so_follower_zero_pose import (
    ARM,
    ARM_USD,
    GRIPPER,
    TURN_DEG,
    jaw_tip,
    load,
    positive_turn,
)

# STS3215: LeRobot maps its 4096 ticks to degrees over 4095, and homing puts
# the pose held at 2047.
MAX_RES = 4095
MID = 2047
SIGN_DEG = 10.0


def ticks(degrees: float) -> int:
    return round(degrees * MAX_RES / 360)


def degrees(n: float) -> float:
    return n * 360 / MAX_RES


def signs(bus, joints: dict, tip) -> dict[str, int]:
    """+1 or -1 per joint: which way its reading goes as it is turned the way
    the simulator turns it for a positive angle."""
    out = {}
    for name in (*ARM, GRIPPER):
        if name == GRIPPER:
            print(f"{GRIPPER}: open it")
        else:
            print(
                f"{name}: turn it {positive_turn(joints[name], tip)} per "
                f"{TURN_DEG:.0f} deg; keep going to {SIGN_DEG:.0f} deg"
            )
        start = bus.read("Present_Position", name, normalize=False)
        while abs(
            delta := bus.read("Present_Position", name, normalize=False) - start
        ) < ticks(SIGN_DEG):
            time.sleep(0.02)
        out[name] = 1 if delta > 0 else -1
        print(f"  reads {'up' if delta > 0 else 'down'}")
    return out


def ranges(
    joints: dict, sign: dict[str, int], stops: tuple[dict, dict] | None
) -> tuple[dict[str, tuple[int, int, int]], list[str]]:
    """(range_min, range_max, drive_mode) per joint, and notes on the stops
    that cut a range short. stops holds the lowest and highest readings at
    the stops, or is None when they were not pushed to."""
    out, notes = {}, []
    for name in ARM:
        joint = joints[name]
        if not math.isclose(-joint.lower, joint.upper, abs_tol=1e-3):
            raise SystemExit(f"{name}: the simulator's limits are not centred on 0")
        half = ticks(joint.upper)
        if stops is not None:
            low, high = stops
            if low[name] <= 0 or high[name] >= MAX_RES:
                raise SystemExit(
                    f"{name}: read {low[name]} to {high[name]}: the encoder wrapped, "
                    "turned over half a turn from the pose held at homing. Run again."
                )
            reached = min(MID - low[name], high[name] - MID)
            if reached <= 0:
                raise SystemExit(
                    f"{name}: it was not pushed both ways from zero. Run again."
                )
            if reached < half:
                notes.append(
                    f"{name}: it stops at {degrees(low[name] - MID):.1f} and "
                    f"{degrees(high[name] - MID):.1f} deg, inside the simulator's "
                    f"+-{joint.upper:.1f}; set its JOINT_LIMITS_DEG in "
                    f"assets/robots/so_follower/build_so_follower.py to "
                    f"+-{math.floor(degrees(reached))} and rebuild"
                )
                half = reached
        out[name] = (MID - half, MID + half, 0)

    grip = joints[GRIPPER]
    span = ticks(grip.upper - grip.lower)
    opens_up = sign[GRIPPER] > 0
    out[GRIPPER] = (MID, MID + span, 0) if opens_up else (MID - span, MID, 1)
    if stops is not None:
        low, high = stops
        reach = high[GRIPPER] - MID if opens_up else MID - low[GRIPPER]
        if reach < span:
            notes.append(
                f"{GRIPPER}: it opens {degrees(reach):.1f} deg from closed, less than the "
                f"simulator's {grip.upper - grip.lower:.1f}; 100 is past its stop"
            )
    return out, notes


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--port", required=True, help="the arm's serial port, from lerobot-find-port"
    )
    parser.add_argument(
        "--id",
        required=True,
        help="the calibration's name, for --robot.id or --teleop.id",
    )
    parser.add_argument(
        "--leader", action="store_true", help="an SO leader instead of a follower"
    )
    parser.add_argument(
        "--skip-stops",
        action="store_true",
        help="for an arm whose stops were checked already",
    )
    parser.add_argument("--arm", type=Path, default=ARM_USD)
    args = parser.parse_args()

    if args.leader:
        device = SOLeader(SOLeaderTeleopConfig(port=args.port, id=args.id))
    else:
        device = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id))
    if device.calibration_fpath.exists():
        raise SystemExit(f"{device.calibration_fpath} exists: pick another --id")
    joints, bodies = load(args.arm.resolve())
    tip = jaw_tip(joints[GRIPPER], bodies)

    bus = device.bus
    bus.connect()
    try:
        bus.disable_torque()
        for motor in bus.motors:
            bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        input(
            "Hold the arm on the zero jig, gripper closed, pressing each part onto its pad "
            "(assets/robots/so_follower/README.md, Zero jig), then press Enter"
        )
        offsets = bus.set_half_turn_homings()
        input(
            "Lift the arm off the jig, take the jig away and hold the arm, then press Enter"
        )
        sign = signs(bus, joints, tip)
        stops = None
        if not args.skip_stops:
            print(
                "Push every joint slowly to both of its stops, stopping where a cable "
                "tightens; turn wrist_roll each way until its cable tightens, or past 150 deg. "
                "Then press Enter"
            )
            stops = bus.record_ranges_of_motion()
        written, notes = ranges(joints, sign, stops)
        calibration = {
            name: MotorCalibration(
                id=motor.id,
                drive_mode=written[name][2],
                homing_offset=offsets[name],
                range_min=written[name][0],
                range_max=written[name][1],
            )
            for name, motor in bus.motors.items()
        }
        bus.write_calibration(calibration)
    finally:
        bus.disconnect()
    device.calibration = calibration
    device._save_calibration()

    print(f"{'joint':14s} {'stops (deg)':>16s} {'written (deg)':>16s}")
    for name in (*ARM, GRIPPER):
        reached = (
            f"{degrees(stops[0][name] - MID):6.1f} to {degrees(stops[1][name] - MID):6.1f}"
            if stops is not None
            else ""
        )
        c = calibration[name]
        print(
            f"{name:14s} {reached:>16s} "
            f"{degrees(c.range_min - MID):6.1f} to {degrees(c.range_max - MID):6.1f}"
            + ("  drive_mode 1" if c.drive_mode else "")
        )
    for note in notes:
        print(f"note: {note}")
    print(f"wrote {device.calibration_fpath}; use it with --id {args.id}")
    reversed_ = [name for name in ARM if sign[name] < 0]
    if reversed_:
        raise SystemExit(
            f"reversed: {', '.join(reversed_)} read down when turned the simulator's "
            "positive way. Degree mode ignores drive_mode, so negate them in code."
        )


if __name__ == "__main__":
    main()
