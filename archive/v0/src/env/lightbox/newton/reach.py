"""Scripted policy that hovers the closed jaws over one mahjong tile.

assets/scenes/lightbox/scene_reach.usda has seven tiles on the foam pad and no
rack: the 1, 2 and 3 of characters, the 2 of dots, the 2 of bamboo and both
dragons. Each episode lays all seven out face up at random on the reachable
part of the pad, at least min_tile_spacing_m apart, and draws the target from
the task's `targets`. The policy goes to READY, moves the pointer, a point
between the jaw pads, to HOVER above the target's center and stays there.
Nothing is grasped; reach_result() judges where the pointer ended up.

--task picks the variant, a customLayerData of the scene:

- single: the 2 of dots alone (scene_reach_single.usda), for reaching
  precision.
- fixed: all seven tiles, always the 2 of dots.
- random: all seven tiles, any of them; the instruction names it.

Every variant lays out all seven tiles the same way and draws a target even
when it has one, so a seed puts the target at the same place in each; single
then keeps only the target on the pad.

--headless runs --episodes episodes and asserts the success rate. Without it
the policy loops in the Viser viewer.
"""

import argparse
import collections
import math

import numpy as np
import warp as wp

from env.lightbox.newton.pick_place import (
    GRIPPER_CLOSED,
    READY,
    TRAVEL_SPEED,
    Episode,
    ScriptedPolicy,
    view_episodes,
)
from env.lightbox.newton.scene import FRAME_DT, ROOT, Sim, open_scene, yaw_quat

SCENES = ROOT / "assets/scenes/lightbox"
# Per --task: the scene, its task customLayerData key, the default
# --max-seconds, and the viewer's title and pad note.
TASKS = {
    "single": (
        SCENES / "scene_reach_single.usda",
        "tile_reach_single",
        15.0,
        "SO-101 reach one tile | Newton CPU",
        "A4 黑色泡棉墊 2 mm，二筒每回合隨機擺放，夾爪要停在它正上方",
    ),
    "fixed": (
        SCENES / "scene_reach.usda",
        "tile_reach_fixed",
        15.0,
        "SO-101 reach the 2 of dots | Newton CPU",
        "A4 黑色泡棉墊 2 mm，七張牌每回合隨機擺放，夾爪要停在二筒正上方",
    ),
    "random": (
        SCENES / "scene_reach.usda",
        "tile_reach_random",
        15.0,
        "SO-101 reach the named tile | Newton CPU",
        "A4 黑色泡棉墊 2 mm，七張牌每回合隨機擺放，夾爪要停在指令指定的牌正上方",
    ),
}
# The tiles' names in the instructions, by their prim's name.
TILE_LABELS = {
    "characters_1": "1 of characters",
    "characters_2": "2 of characters",
    "characters_3": "3 of characters",
    "dots_2": "2 of dots",
    "bamboo_2": "2 of bamboo",
    "dragon_red": "red dragon",
    "dragon_green": "green dragon",
}
# The pointer's height above the target tile's center: inside the scenes'
# hover_band_m, with the fingertips, about 6 mm below it, 15 mm above the tile.
HOVER = 0.03
HOVER_TIME = 1.0
# Gripper yaws the hover may take; _plan() picks the one with the wrist camera
# facing out and the least wrist roll.
YAWS = [math.radians(a) for a in range(-180, 180, 30)]
# Laying out the tiles starts over after this many draws in a row that land
# too close to a tile already laid.
MAX_DRAWS = 200


def tile_name(path):
    return path.rsplit("/", 1)[-1]


def instruction(target):
    """The task string naming the target, a tile prim's path."""
    return f"Move the gripper above the {TILE_LABELS[tile_name(target)]} tile."


def reach_result(pointer, tiles, start, target, spec):
    """Whether the pointer is over the target, and the details.

    pointer is its position; tiles and start map each tile on the pad to its
    position now and when it was laid. The pointer is over the tile nearest
    across, if within success_radius_m of its center and hover_band_m above
    it. No tile may have moved more than max_tile_shift_m.
    """
    across = {
        path: float(np.linalg.norm(pointer[:2] - pos[:2]))
        for path, pos in tiles.items()
    }
    nearest = min(across, key=across.__getitem__)
    height = float(pointer[2] - tiles[nearest][2])
    low, high = spec["hover_band_m"]
    over = across[nearest] <= spec["success_radius_m"] and low <= height <= high
    shifted = [
        path
        for path, pos in tiles.items()
        if np.linalg.norm(pos - start[path]) > spec["max_tile_shift_m"]
    ]
    reached = nearest if over else None
    return reached == target and not shifted, {
        "reached": reached,
        "nearest": nearest,
        "across_m": across[target],
        "height_m": float(pointer[2] - tiles[target][2]),
        "shifted": shifted,
    }


class ReachPolicy(ScriptedPolicy):
    """Hover the closed jaws' pointer over the tile of obs["tile"] and stay."""

    def __init__(self, kinematics, spec, dt=FRAME_DT):
        super().__init__(kinematics, dt)
        self.pointer = np.asarray(spec["pointer_in_gripper_m"], dtype=float)

    def _run(self, obs):
        self._begin(obs)
        self.phase = "ready"
        obs = yield from self._joint_move(READY, 1.0, GRIPPER_CLOSED)
        above = self._tile(obs)[:3] + (0.0, 0.0, HOVER)
        yaw, goal = self._plan(self.pointer, above, YAWS)
        self.phase = "reach"
        obs = yield from self._move(self.pointer, above, yaw, TRAVEL_SPEED, goal=goal)
        self.phase = "hover"
        yield from self._hold(HOVER_TIME)
        self.phase = "done"
        self.done = True
        while True:
            yield self._last


class ReachEpisode(Episode):
    """The reach scene in Newton. key is the task's customLayerData."""

    def __init__(self, stage, sim, key):
        super().__init__(stage, sim)
        self.spec = stage.GetRootLayer().customLayerData[key]
        self.layout = list(self.spec["layout"])
        self.on_pad = list(self.spec["tiles"])
        self.targets = list(self.spec["targets"])
        self.tile = self.on_pad[0]
        self.target = self.targets[0]
        self.start = {}

    def sample(self, rng):
        """A (position, yaw in degrees) per tile of the layout, by path, and
        the target. The target is drawn last, and always, so the variants lay
        out a seed's tiles alike."""
        spacing = self.spec["min_tile_spacing_m"]
        placements: list[tuple[np.ndarray, float]] = []
        draws = 0
        while len(placements) < len(self.layout):
            if draws == MAX_DRAWS:
                placements, draws = [], 0
            pos, yaw = self.sample_tile(rng)
            draws += 1
            if all(np.linalg.norm(pos[:2] - p[:2]) >= spacing for p, _ in placements):
                placements.append((pos, yaw))
                draws = 0
        target = self.targets[int(rng.random() * len(self.targets))]
        return dict(zip(self.layout, placements)), target

    def make_policy(self):
        return ReachPolicy(self.kin, self.spec)

    def reset_random(self, rng):
        self.reset(*self.sample(rng))

    def reset(self, placements, target):  # type: ignore[override]
        self.sim.reset()
        self.sim.control.joint_target_q.assign(self.sim.model.joint_q)
        for path in self.on_pad:
            pos, yaw = placements[path]
            self.sim.place(path, pos, yaw_quat(yaw))
        self.sim.step(10)
        self.target = target
        self.start = {path: self.sim.pose(path)[:3] for path in self.on_pad}
        self.policy = self.make_policy()

    def observe(self):
        q = self.sim.state.joint_q.numpy()
        return {"q": q[self.q_index], "tile": self.sim.pose(self.target)}

    def pointer(self):
        q = self.sim.state.joint_q.numpy()[self.q_index]
        pos, rot = self.kin.gripper_pose(q)
        return pos + rot @ np.asarray(self.spec["pointer_in_gripper_m"], dtype=float)

    def result(self):
        tiles = {path: self.sim.pose(path)[:3] for path in self.on_pad}
        return reach_result(self.pointer(), tiles, self.start, self.target, self.spec)


def run_headless(args):
    rng = np.random.default_rng(args.seed)
    scene, key = TASKS[args.task][:2]
    stage = open_scene(path=scene)
    successes, failures = 0, []
    per_target: collections.Counter[str] = collections.Counter()
    hits: collections.Counter[str] = collections.Counter()
    for episode in range(args.episodes):
        # A fresh simulation per episode keeps episodes independent of each
        # other, so one seed replays the same.
        run = ReachEpisode(stage, Sim(stage), key)
        placements, target = run.sample(rng)
        run.reset(placements, target)
        steps = 0
        try:
            while not run.policy.done and steps < args.max_seconds / FRAME_DT:
                run.step()
                steps += 1
        except RuntimeError as error:
            run.policy.phase = f"error: {error}"
        run.sim.step(60)
        ok, details = run.result()
        successes += ok
        per_target[tile_name(target)] += 1
        hits[tile_name(target)] += ok
        if not ok:
            failures.append(episode)
        pos, yaw = placements[target]
        reached = details["reached"] and tile_name(details["reached"])
        shifted = ", ".join(tile_name(path) for path in details["shifted"])
        print(
            f"episode {episode:3d} target {tile_name(target):12s} "
            f"({pos[0]:+.3f}, {pos[1]:+.3f}) {yaw:+6.1f}  "
            f"{steps * FRAME_DT:4.1f} s  ok={ok!s:5s} reached {reached}  "
            f"across {details['across_m'] * 1000:4.1f} mm  "
            f"height {details['height_m'] * 1000:4.1f} mm"
            f"{f'  shifted {shifted}' if shifted else ''}  phase={run.policy.phase}",
            flush=True,
        )
    rate = successes / args.episodes
    targets = ", ".join(f"{name} {hits[name]}/{n}" for name, n in per_target.items())
    print(f"per target: {targets}")
    print(f"success {successes}/{args.episodes} ({rate:.0%}); failed: {failures}")
    assert rate >= args.min_success, (
        f"success rate {rate:.0%} below {args.min_success:.0%}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASKS), default="random")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-success", type=float, default=0.9)
    parser.add_argument(
        "--max-seconds", type=float, default=None, help="default: per --task"
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--duration", type=float, default=900)
    args = parser.parse_args()
    scene, key, max_seconds, title, pad_note = TASKS[args.task]
    if args.max_seconds is None:
        args.max_seconds = max_seconds
    wp.init()
    wp.set_device("cpu")
    if args.headless:
        run_headless(args)
        return
    stage = open_scene(path=scene)
    sim = Sim(stage)
    view_episodes(stage, sim, ReachEpisode(stage, sim, key), args, title, pad_note)


if __name__ == "__main__":
    main()
