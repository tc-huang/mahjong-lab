"""Check that the rack policy plans a standing tile into the rack, and
measure what the rack tasks judge it by.

Runs in Isaac Lab's environment, which has Newton. --write measures and
writes rack.json (read by env.mahjong.layout.read_rack); without it, the
check reads rack.json and exits with 1 if an episode cannot be planned or
a measured value moved:

    python -m env.mahjong.tools.check_rack --write assets/scenes/mahjong/rack.json
    python -m env.mahjong.tools.check_rack

The policy (scripted.rack_policy) plans EPISODES episodes from about rest,
each tile standing at the stand spot off by up to OFFSET_M and turned by up
to TURN_DEG, the ranges a top grasp of a standing tile was checked for on
2026-10-11; plainly, and detouring and varying as the tray policy's best
demonstrations do. The tile is taken to sit in the hand where the grasp
holds it. It measures:

- held_center_in_gripper_m: where the rack grasp holds a tile's center,
  for the env to tell the tile in the hand.
- released_rad: how far the jaws open for a tile held across its
  thickness to count as let go. The tray task's 0.12 rad leaves its
  22 mm-wide tile RELEASE_SPARE on the jaws' gap, by the arm's own
  colliders; the same spare on the 17 mm thickness.
- keep_out_m: where a tile let go in or near the rack is not dropped:
  the rack's footprint grown by a tile's length and the stand task's
  margin, so a tile that topples out of the groove onto the rack's edge
  times out rather than counting as dropped; the pad left out, where the
  room would reach the decoys.

Rerun it when the rack, the stand spot, the arm, the grasp or the policy's
moves change.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon, box

from env.mahjong.layout import read_layout
from env.mahjong.tasks.reach.spec import CONTROL_HZ
from env.mahjong.tasks.stand.spec import StandSpec

EPISODES = 32
"""Episodes planned per mode."""
OFFSET_M = 0.005
"""How far the standing tile's center lies off the spot, along x and y."""
TURN_DEG = 10.0
"""How far its face turns from the pan axis."""
START_DEG = 5.0
"""How far each joint starts off rest, as the recordings start it."""
TRAY_RELEASED_RAD = 0.12
"""The tray task's released_rad (tasks.tray.spec), for a tile 22 mm wide."""
STILL_STEPS = 9
"""The most steps a plan may hold still outside gripper motion: the tray
policy's best demonstrations hold no longer, under the 10 steps a learned
policy runs between replans."""
TOLERANCE = 1e-6
MODES = {"plain": (False, False), "detour": (True, False), "vary": (False, True)}


def jaw_gap(kinematics, gripper_rad: np.ndarray) -> np.ndarray:
    """The jaws' gap at each gripper angle, (n,) [m]: the moving jaw's
    innermost collider point within the fingers' straight part, from the
    fixed jaw's inner face, in the gripper's frame."""
    from env.mahjong.scripted.grasp import JAW_BAND, grasp
    from env.mahjong.scripted.kinematics import body_index, collider_points, in_world

    inner = grasp(read_layout(), kinematics).fixed_jaw_inner_x
    jaw = body_index(kinematics.model, "moving_jaw_so101_v1")
    points, _ = collider_points(kinematics.model, jaw)
    q = np.zeros((len(gripper_rad), len(kinematics.lower)), dtype=np.float32)
    q[:, -1] = gripper_rad
    body_q = kinematics.body_poses(q)
    world = in_world(body_q, jaw, points)
    origin = body_q[:, kinematics.gripper, :3]
    turn = Rotation.from_quat(body_q[:, kinematics.gripper, 3:7])
    gaps = []
    for i in range(len(q)):
        local = turn[i].inv().apply(world[i] - origin[i])
        band = local[local[:, 2] <= kinematics.tip[2] + JAW_BAND]
        gaps.append(band[:, 0].min() - inner)
    return np.array(gaps)


def released_rad(kinematics, layout) -> float:
    """The gripper angle whose gap leaves the tile's thickness the spare the
    tray task's released_rad leaves its width."""
    width, _, thickness = layout.tile_size
    spare = jaw_gap(kinematics, np.array([TRAY_RELEASED_RAD]))[0] - width
    angles = np.linspace(-0.17, 0.35, 105)
    gaps = jaw_gap(kinematics, angles)
    return float(np.interp(thickness + spare, gaps, angles))


def footprint(layout) -> Polygon:
    """The rack's footprint in the scene's frame."""
    rack = layout.rack
    sx, sy, _ = rack.size
    corners = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) / 2
    turn = Rotation.from_quat(rack.pose.rot).as_matrix()[:2, :2]
    return Polygon(corners @ turn.T + np.array(rack.pose.pos[:2]))


def standing(layout, rng: np.random.Generator):
    """A tile standing at the stand spot, off by up to OFFSET_M and turned
    by up to TURN_DEG, in the arm's frame: its center and rotation."""
    pan = np.array(layout.pan_axis_xy)
    spot = pan + np.array(StandSpec(num_tiles=1).spot_from_pan_m)
    to_arm = (pan - spot) / np.linalg.norm(pan - spot)
    face = Rotation.from_euler("z", rng.uniform(-TURN_DEG, TURN_DEG), degrees=True)
    face = face.apply([*to_arm, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    center = np.array(
        [*(spot + rng.uniform(-OFFSET_M, OFFSET_M, 2)), layout.table_top_z]
    )
    center[2] += layout.tile_size[1] / 2
    return center - np.array(layout.arm.pos), np.column_stack(
        [np.cross(up, face), up, face]
    )


def still_steps(moves) -> int:
    """The longest run of steps in moves whose joints and gripper do not
    move."""
    step = np.abs(np.diff(moves.q, axis=0)).max(axis=1)
    longest = run = 0
    for still in step < 1e-4:
        run = run + 1 if still else 0
        longest = max(longest, run)
    return longest


def plan(mode: str) -> tuple[list[float], list[str], int]:
    """Plan EPISODES episodes in mode: their lengths [s], why any failed,
    and the longest still run."""
    from env.mahjong.scripted.rack_policy import RackPolicy, held_center
    from env.mahjong.scripted.stand_policy import State

    layout = read_layout()
    detour, vary = MODES[mode]
    policy = RackPolicy(
        layout,
        StandSpec(num_tiles=1).spot_from_pan_m,
        1,
        coulomb=True,
        standing=True,
        detour=detour,
        vary=vary,
    )
    rest = policy.goal[0].copy()
    seconds, failures, still = [], [], 0
    for episode in range(EPISODES):
        rng = np.random.default_rng(episode)
        center, rot = standing(layout, rng)
        start = rest + np.radians(rng.uniform(-START_DEG, START_DEG, len(rest)))
        start[-1] = rest[-1]
        policy.start(0, np.random.default_rng([episode, 1]), State(start, center, rot))
        pick = policy.moves[0]
        if pick is None:
            failures.append(f"{mode} {episode}: {policy.failures[0]}")
            continue
        lifted = pick.q[-1]
        origin, turn = policy.kinematics.gripper_pose(lifted[None].astype(np.float32))
        held = held_center(layout, policy.kinematics, policy.draws[0].fixed_jaw_gap)
        # The lift is straight up: the tile keeps its turn.
        lifted_state = State(lifted, origin[0] + turn[0].apply(held), rot)
        policy.goal[0] = lifted
        episode_moves = policy.episodes[0]
        assert episode_moves is not None
        try:
            place = episode_moves.send(lifted_state)
        except StopIteration:
            failures.append(f"{mode} {episode}: {policy.failures[0]}")
            continue
        seconds.append((len(pick.q) + len(place.q)) / CONTROL_HZ)
        still = max(still, still_steps(pick), still_steps(place))
    return seconds, failures, still


def measure() -> dict:
    from env.mahjong.scripted.kinematics import SEEDS, ArmKinematics
    from env.mahjong.scripted.rack_policy import FIXED_JAW_GAP, held_center

    layout = read_layout()
    kinematics = ArmKinematics(layout, batch=SEEDS)
    margin = StandSpec(num_tiles=1).keep_out_margin_m
    room = footprint(layout).buffer(layout.tile_size[1] + margin, join_style="mitre")
    (cx, cy), (sx, sy) = layout.pad.center_xy, layout.pad.size_xy
    room = room.difference(box(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    return {
        "held_center_in_gripper_m": held_center(
            layout, kinematics, FIXED_JAW_GAP
        ).tolist(),
        "released_rad": released_rad(kinematics, layout),
        "keep_out_m": [list(p) for p in room.exterior.coords[:-1]],
        "keep_out_margin_m": margin,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--write", type=Path, help="write rack.json here")
    args = parser.parse_args()
    import warp as wp

    wp.config.quiet = True
    ok = True
    episodes = {}
    for mode in MODES:
        seconds, failures, still = plan(mode)
        episodes[mode] = {
            "planned": len(seconds),
            "of": EPISODES,
            "seconds": [min(seconds, default=0.0), max(seconds, default=0.0)],
            "longest_still_steps": still,
        }
        print(
            f"{mode}: planned {len(seconds)}/{EPISODES}, "
            f"{min(seconds, default=0):.1f} to {max(seconds, default=0):.1f} s, "
            f"longest still {still} steps"
        )
        for failure in failures:
            print(f"  failed: {failure}")
        ok &= not failures and still <= STILL_STEPS
    measured = measure()
    print(
        f"held center {np.round(measured['held_center_in_gripper_m'], 4)}, "
        f"released {measured['released_rad']:.3f} rad, "
        f"room {len(measured['keep_out_m'])} corners"
    )
    if args.write:
        args.write.write_text(
            json.dumps({**measured, "episodes": episodes}, indent=2) + "\n"
        )
        print(f"wrote {args.write}")
    else:
        known = json.loads((read_layout().assets_dir / "rack.json").read_text())
        for key in ("held_center_in_gripper_m", "released_rad"):
            if not np.allclose(known[key], measured[key], atol=TOLERANCE):
                print(f"{key} moved: {known[key]} -> {measured[key]}")
                ok = False
        if (
            not Polygon(known["keep_out_m"])
            .buffer(TOLERANCE)
            .contains(Polygon(measured["keep_out_m"]))
        ):
            print("the room grew past rack.json's")
            ok = False
    print("ok" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
