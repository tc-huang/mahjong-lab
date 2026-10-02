# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy==2.5.3", "usd-core==26.8"]
# ///
"""Make the real SO follower's LeRobot calibration read the simulator's angles.

LeRobot 0.6.1 with use_degrees reads 0 degrees at the middle of each joint's
calibrated range, and the "move to the middle" step of lerobot-calibrate only
sets the homing offset, so that the pose held then reads 2047. The simulated
arm, assets/robots/so_follower/so_follower_12v_vinmooog.usda, has its zero at
the middle of each arm joint's limits. So: hold the real arm at the
simulator's zero pose in that step, and centre each recorded range on 2047;
0 degrees is then the same pose on both. Degree mode ignores drive_mode, so a
joint that turns the other way cannot be fixed in the calibration.

pose prints the zero pose to hold, between the servo horn centres (on the
joint axes), and which way each joint turns for a positive angle, to check
the real arm against.

recenter reads the file lerobot-calibrate wrote and writes one whose arm
ranges are centred on 2047, as wide as both the simulator's limits and the
recorded range allow. The gripper is held closed in that step instead: the
simulator's lower limit, -10 degrees, leaves its jaw tips about 2 mm apart.
Its range spans the simulator's 110 degrees from there, so 0 to 100 is the
same opening on both. The file read is left as it is.

Usage:
    uv run scripts/real/so_follower_zero.py pose
    uv run scripts/real/so_follower_zero.py recenter \\
        ~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_raw.json \\
        --out ~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_sim.json
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
ARM_USD = ROOT / "assets/robots/so_follower/so_follower_12v_vinmooog.usda"

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER = "gripper"
FULL_TURN = "wrist_roll"
# STS3215: LeRobot maps its 4096 ticks to degrees over 4095, and homing puts
# the pose held in the middle step at 2047.
MAX_RES = 4095
MID = 2047
# The views a joint's turn is described from: (axis index, sign) of the
# direction the viewer looks from, in the base frame (+x forward, +y left).
VIEWS = {(2, 1): "above", (0, -1): "behind", (1, 1): "the left"}
TIP_FRACTION = 0.03
TURN_DEG = 5.0


@dataclass
class Joint:
    name: str
    lower: float
    upper: float
    origin: np.ndarray
    axis: np.ndarray
    body0: str
    body1: str


def ticks(degrees: float) -> int:
    return round(degrees * MAX_RES / 360)


def degrees(n: float) -> float:
    return n * 360 / MAX_RES


def fmt(x: float) -> str:
    """x to 0.1, without printing -0.0."""
    return f"{round(x, 1) + 0.0:.1f}"


def world_points(cache: UsdGeom.XformCache, mesh: Usd.Prim) -> np.ndarray:
    points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), dtype=float)
    m = np.asarray(cache.GetLocalToWorldTransform(mesh))
    return points @ m[:3, :3] + m[3, :3]


def owning_body(prim: Usd.Prim) -> str:
    while not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim = prim.GetParent()
    return str(prim.GetPath())


def load(path: Path):
    """The arm's revolute joints, at its authored pose, which is every joint
    at 0, and each rigid body's mesh points, in the base frame."""
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    joints, bodies = {}, {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            bodies.setdefault(owning_body(prim), []).append(world_points(cache, prim))
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        body0 = str(joint.GetBody0Rel().GetTargets()[0])
        local = Gf.Matrix4d().SetRotate(Gf.Quatd(joint.GetLocalRot0Attr().Get()))
        local.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        frame = np.asarray(
            local * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body0))
        )
        axis = frame["XYZ".index(joint.GetAxisAttr().Get())][:3]
        joints[prim.GetName()] = Joint(
            prim.GetName(),
            joint.GetLowerLimitAttr().Get(),
            joint.GetUpperLimitAttr().Get(),
            frame[3, :3],
            axis / np.linalg.norm(axis),
            body0,
            str(joint.GetBody1Rel().GetTargets()[0]),
        )
    return joints, {body: np.vstack(points) for body, points in bodies.items()}


def rotate(points: np.ndarray, joint: Joint, angle_deg: float) -> np.ndarray:
    """points turned about the joint's axis by angle_deg (Rodrigues)."""
    a = math.radians(angle_deg)
    k = joint.axis
    v = points - joint.origin
    return (
        joint.origin
        + v * math.cos(a)
        + np.cross(k, v) * math.sin(a)
        + np.outer(v @ k, k) * (1 - math.cos(a))
    )


def jaw_tip(gripper: Joint, bodies: dict) -> np.ndarray:
    """The moving jaw's points farthest from its hinge."""
    jaw = bodies[gripper.body1]
    v = jaw - gripper.origin
    radius = np.linalg.norm(v - np.outer(v @ gripper.axis, gripper.axis), axis=1)
    return jaw[radius >= np.quantile(radius, 1 - TIP_FRACTION)]


def jaw_gap(gripper: Joint, bodies: dict, tip: np.ndarray, angle_deg: float) -> float:
    """The closest the moving jaw's tip comes to the gripper's fixed parts, in m."""
    tip = rotate(tip, gripper, angle_deg)
    fixed = bodies[gripper.body0]
    near = fixed[np.linalg.norm(fixed - tip.mean(axis=0), axis=1) < 0.05]
    d2 = (tip**2).sum(1)[:, None] + (near**2).sum(1)[None, :] - 2 * tip @ near.T
    return math.sqrt(max(d2.min(), 0.0))


def turn_words(axis: np.ndarray) -> str:
    i = int(np.argmax(np.abs(axis)))
    for (index, sign), view in VIEWS.items():
        if index == i:
            same = np.sign(axis[i]) == sign
            return f"{'counterclockwise' if same else 'clockwise'} seen from {view}"
    raise AssertionError(axis)


def move_words(delta_m: np.ndarray) -> str:
    names = (("forward", "back"), ("left", "right"), ("up", "down"))
    parts = [
        f"{abs(d) * 1000:.1f} mm {pos if d > 0 else neg}"
        for d, (pos, neg) in zip(delta_m, names, strict=True)
        if abs(d) >= 0.0005
    ]
    return ", ".join(parts)


def pose(path: Path) -> None:
    joints, bodies = load(path)
    pan, lift, elbow, flex, roll, grip = (joints[n] for n in (*ARM, GRIPPER))

    def between(a: Joint, b: Joint) -> str:
        d = b.origin - a.origin
        tilt = math.degrees(math.atan2(d[2], d[0]))
        return (
            f"the {b.name} axis is {fmt(d[0] * 1000)} mm in front of and "
            f"{fmt(d[2] * 1000)} mm above the {a.name} axis ({fmt(tilt)} deg above forward)"
        )

    reach = flex.origin - lift.origin
    yaw = math.degrees(math.atan2(reach[1], reach[0]))
    side = lift.origin[1] - pan.origin[1]
    tip = jaw_tip(grip, bodies)
    left = grip.axis if grip.axis[1] > 0 else -grip.axis
    hinge_tilt = math.degrees(math.asin(left[2]))
    jaw_above = bodies[grip.body1].mean(axis=0)[2] > bodies[grip.body0].mean(axis=0)[2]

    print(f"Zero pose of {path.relative_to(ROOT)} (every joint at 0):")
    print(
        f"  shoulder_pan   the arm points {fmt(yaw)} deg left of straight forward (+x), "
        f"its links {abs(side) * 1000:.1f} mm to the {'left' if side > 0 else 'right'} "
        "of the pan axis"
    )
    print(f"  shoulder_lift  {between(lift, elbow)}")
    print(f"  elbow_flex     {between(elbow, flex)}")
    print(f"  wrist_flex     {between(flex, roll)}")
    print(
        f"  wrist_roll     the gripper hinge runs left to right, its left end "
        f"{fmt(hinge_tilt)} deg above horizontal; the moving jaw is "
        f"{'above' if jaw_above else 'below'} the fixed one"
    )
    print(
        f"  gripper        closed: at {grip.lower:.0f} deg the jaw tips are "
        f"{jaw_gap(grip, bodies, tip, grip.lower) * 1000:.1f} mm apart "
        f"({jaw_gap(grip, bodies, tip, 0.0) * 1000:.1f} mm at 0)"
    )
    print(f"\nPositive angles, turning {TURN_DEG:.0f} deg from the zero pose:")
    for joint in (*(joints[n] for n in ARM), grip):
        moved = rotate(tip, joint, TURN_DEG).mean(axis=0) - tip.mean(axis=0)
        print(
            f"  {joint.name:14s} {turn_words(joint.axis)}; "
            f"the moving jaw's tip moves {move_words(moved)}"
        )
    print("\nLimits (deg):")
    for joint in (*(joints[n] for n in ARM), grip):
        print(f"  {joint.name:14s} {joint.lower:8.2f} to {joint.upper:7.2f}")


def recenter(calibration: dict, joints: dict) -> tuple[dict, list[str]]:
    """calibration with its ranges centred on the pose held at homing; and
    notes on joints the recorded range, or the simulator, cut short."""
    out = {name: dict(motor) for name, motor in calibration.items()}
    notes = []
    for name in ARM:
        low, high = calibration[name]["range_min"], calibration[name]["range_max"]
        joint = joints[name]
        if name != FULL_TURN and low == 0 and high >= MAX_RES - 1:
            raise SystemExit(
                f"{name}: the recorded range is {low} to {high}, a full turn: the encoder "
                "wrapped. Calibrate again, holding the zero pose in the middle step."
            )
        if not low < MID < high:
            raise SystemExit(
                f"{name}: {MID} is outside the recorded range {low} to {high}"
            )
        if not math.isclose(-joint.lower, joint.upper, abs_tol=1e-3):
            raise SystemExit(f"{name}: the simulator's limits are not centred on 0")
        half_sim = ticks(joint.upper)
        half = min(half_sim, MID - low, high - MID)
        if half < half_sim:
            notes.append(
                f"{name}: the recorded range allows +-{degrees(half):.1f} deg "
                f"of the simulator's +-{joint.upper:.1f}"
            )
        out[name].update(range_min=MID - half, range_max=MID + half, drive_mode=0)

    low, high = calibration[GRIPPER]["range_min"], calibration[GRIPPER]["range_max"]
    grip = joints[GRIPPER]
    opens_up = high - MID >= MID - low
    span = ticks(grip.upper - grip.lower)
    reach = high - MID if opens_up else MID - low
    if reach < span:
        notes.append(
            f"gripper: it opened {degrees(reach):.1f} deg past the pose held at homing, "
            f"less than the simulator's {grip.upper - grip.lower:.1f}; 100 is past its stop"
        )
    out[GRIPPER].update(
        range_min=MID if opens_up else MID - span,
        range_max=MID + span if opens_up else MID,
        drive_mode=0 if opens_up else 1,
    )
    return out, notes


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--arm", type=Path, default=ARM_USD)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pose", help="print the zero pose and the positive directions")
    p = sub.add_parser("recenter", help="centre a LeRobot calibration on the zero pose")
    p.add_argument("calibration", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "pose":
        pose(args.arm.resolve())
        return
    if args.out.resolve() == args.calibration.resolve():
        raise SystemExit("--out must differ from the calibration read")
    calibration = json.loads(args.calibration.read_text())
    joints, _ = load(args.arm.resolve())
    out, notes = recenter(calibration, joints)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=4) + "\n")
    print(f"{'joint':14s} {'recorded (deg from homing)':>28s} {'written (deg)':>18s}")
    for name in (*ARM, GRIPPER):
        old, new = calibration[name], out[name]
        print(
            f"{name:14s} {degrees(old['range_min'] - MID):12.1f} to "
            f"{degrees(old['range_max'] - MID):6.1f}    "
            f"{degrees(new['range_min'] - MID):8.1f} to {degrees(new['range_max'] - MID):6.1f}"
            + ("  drive_mode 1" if new["drive_mode"] else "")
        )
    for note in notes:
        print(f"note: {note}")
    print(f"wrote {args.out}; use it with --robot.id={args.out.stem}")


if __name__ == "__main__":
    main()
