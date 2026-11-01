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
# dependencies = [
#     "lerobot[feetech] @ git+https://github.com/huggingface/lerobot@38b975c5bca0db0ce11a65705419cca001c6dafa",
#     "pyarrow==25.0.1",
#     "usd-core==26.8",
# ]
# ///
"""Check where the real arm stands against the pad by touching it.

Lay the A4 checkerboard on the pad as for scripts/real/locate_front_cam.py.
With torque off, move the arm by hand until the fixed jaw's tip, the point
the reach task's success is judged by, touches a target inner corner, hold
it there and press Enter. The joint angles are read (nothing is sent to the
motors) and turned into the tip's place by the simulated arm's kinematics,
the arm standing where layout.json puts it; the target's place comes from
the board's margins. After three or more targets, the arm's offset from
where it should stand is fitted, as a turn about the shoulder_pan axis and a
shift, and printed as the move that puts it back.

The kinematics turn the zero pose's points about each joint's axis, from the
wrist out to the base, with the axes and signs of
scripts/real/so_follower_zero_pose.py, which the calibration checked on the
real arm. Targets, numbered as TARGETS lists them by (row, column): row 0
is the row of inner corners nearest the arm, column 0 the one at the image's
left as front_cam sees it, the arm's right. Keys: Enter records the target,
r redoes the last, q stops.

Usage:
    uv run scripts/real/touch_pad.py --port <port> --id so100_sim \\
        --margins-mm 45 40 28 28
"""

import argparse
import json
import math
import time

import numpy as np
from locate_front_cam import SCENE, board_points
from pxr import Usd, UsdGeom
from so_follower_zero_pose import ARM, GRIPPER, load, rotate

# (row, column) of inner corners: the near and far rows' ends, and the middle.
TARGETS = ((0, 0), (0, 9), (6, 0), (6, 9), (3, 4))
SAMPLE_S = 0.5


class TipKinematics:
    """The fixed jaw's tip in the box frame from the arm's joint angles."""

    def __init__(self):
        layout = json.loads((SCENE / "layout.json").read_text())
        arm_usd = SCENE / layout["arm_usd"]
        self.joints, _ = load(arm_usd)
        stage = Usd.Stage.Open(str(arm_usd))
        # The fixed jaw belongs to the body the gripper joint hinges on.
        body = stage.GetPrimAtPath(self.joints[GRIPPER].body0)
        world = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(body))
        tip = np.array(layout["fixed_jaw_tip_in_gripper_m"])
        self.tip0 = (np.append(tip, 1.0) @ world)[:3]
        if layout["arm"]["rot"] != [0.0, 0.0, 0.0, 1.0]:
            raise SystemExit("the arm is turned in layout.json; this assumes it is not")
        self.base = np.array(layout["arm"]["pos"])
        self.pan_axis = np.array(layout["pan_axis_xy_m"])

    def tip(self, q_deg: dict[str, float]) -> np.ndarray:
        point = self.tip0[None]
        for name in reversed(ARM):
            point = rotate(point, self.joints[name], q_deg[name])
        return point[0] + self.base


def fit_offset(tips: np.ndarray, targets: np.ndarray, pivot: np.ndarray):
    """The turn (deg) about pivot and shift (m) taking tips onto targets in
    x and y, by least squares, and the residuals (m)."""
    a, b = tips[:, :2] - pivot, targets[:, :2] - pivot
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    angle = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    shift = cb - r @ ca
    residuals = b - (a @ r.T + shift)
    return math.degrees(angle), shift, residuals


def words(dx: float, dy: float) -> str:
    """A move in the box frame as the arm sees it: +x away from the arm's
    base toward the camera, +y to the arm's left."""
    return (
        f"{abs(dx) * 1000:.1f} mm {'forward' if dx >= 0 else 'back'}, "
        f"{abs(dy) * 1000:.1f} mm {'left' if dy >= 0 else 'right'}"
    )


def read_angles(bus, names) -> dict[str, float]:
    samples = []
    end = time.monotonic() + SAMPLE_S
    while time.monotonic() < end:
        positions = bus.sync_read("Present_Position", names, num_retry=5)
        samples.append([positions[n] for n in names])
        time.sleep(0.02)
    return dict(zip(names, np.mean(samples, axis=0), strict=True))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", required=True, help="the follower's serial port")
    parser.add_argument("--id", required=True, help="the follower's LeRobot id")
    parser.add_argument(
        "--margins-mm",
        type=float,
        nargs=4,
        default=(38.5, 38.5, 25.0, 25.0),
        metavar=("LEFT", "RIGHT", "TOP", "BOTTOM"),
    )
    parser.add_argument("--thickness-mm", type=float, default=0.0)
    args = parser.parse_args()

    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    kinematics = TipKinematics()
    corners, square = board_points(args.margins_mm, args.thickness_mm)
    targets = np.array([corners[row * 10 + col] for row, col in TARGETS])
    print(
        f"squares {square[0]:.2f} x {square[1]:.2f} mm; targets in the box frame (mm):"
    )
    for i, ((row, col), point) in enumerate(zip(TARGETS, targets, strict=True), 1):
        reach = np.linalg.norm(point[:2] - kinematics.pan_axis) * 1000
        print(
            f"  {i}: row {row}, column {col}: {np.round(point * 1000, 1)}, {reach:.0f} mm from the pan axis"
        )

    robot = SOFollower(
        SOFollowerRobotConfig(port=args.port, id=args.id, use_degrees=True)
    )
    if not robot.calibration_fpath.exists():
        raise SystemExit(f"{robot.calibration_fpath} does not exist: calibrate first")
    bus = robot.bus
    names = list(bus.motors)
    tips: list[np.ndarray] = []
    bus.connect()
    try:
        bus.disable_torque()
        while len(tips) < len(targets):
            i = len(tips)
            print(
                f"touch target {i + 1} ({TARGETS[i]}), then Enter (r redo, q stop)",
                flush=True,
            )
            key = input().strip().lower()
            if key == "q":
                break
            if key == "r":
                if tips:
                    tips.pop()
                    print(f"target {len(tips) + 1} cleared")
                continue
            angles = read_angles(bus, names)
            tip = kinematics.tip(angles)
            tips.append(tip)
            error = tip - targets[i]
            print(
                f"target {i + 1}: tip {np.round(tip * 1000, 1)} mm, off by "
                f"{np.round(error * 1000, 1)} mm ({np.linalg.norm(error[:2]) * 1000:.1f} mm "
                f"across); angles {', '.join(f'{angles[n]:.1f}' for n in ARM)}",
                flush=True,
            )
    finally:
        bus.disconnect()

    if len(tips) < 3:
        print("fewer than three targets: no fit")
        return
    tips_array, touched = np.array(tips), targets[: len(tips)]
    angle, shift, residuals = fit_offset(tips_array, touched, kinematics.pan_axis)
    dz = np.mean((tips_array - touched)[:, 2]) * 1000
    print(f"the arm stands turned {angle:+.2f} deg (counterclockwise from above) and")
    print(f"shifted {words(*shift)} from where it should, about the pan axis")
    print(f"to put it back: turn it {-angle:+.2f} deg and move it {words(*-shift)}")
    print(
        f"residuals after the fit: {np.round(np.linalg.norm(residuals, axis=1) * 1000, 1)} mm"
    )
    print(f"the pad's face is {dz:+.1f} mm from where the tip expects it (+ is higher)")


if __name__ == "__main__":
    main()
