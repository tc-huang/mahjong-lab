"""The stand task's scripted policy, adapted from v0's stand_tile
(src/env/lightbox/newton/stand_tile.py) onto the tray policy's tools.

An episode runs in segments, each planned from the env's state as the one
before ends:

1. Pick: the jaws open, close along the tile's +x straight down, its center
   held GRASP_ALONG toward the top of the glyph from where the jaws close
   and FINGERTIPS_ABOVE_BOTTOM deep, v0's grasp; the wrist camera's side,
   the gripper's +y, then lies along the glyph's top. Lifted PICK_HOVER.
2. Lay down: from where the tile actually sits in the hand, carried over
   the stand spot at the highest of CARRY_HEIGHTS the arm reaches and
   lowered straight down until it lies flat SET_DOWN_GAP above the board,
   its near bottom edge where its standing center is to be, the glyph's
   top pointing out from the pan axis.
3. Tip up: about that edge, which stays on the board, from lying flat to
   leaning STAND_TILT away from the arm, over TIP_S. The fingers lean out
   in the arm's own plane, which turns with the pan (solve_tilted).
4. Let go and leave: the jaws open slowly to GRIPPER_RELEASE, and the tile
   rocks back onto its end, glyph facing the arm; the arm turns to the
   zero pose, the fingers sweeping out and up over the tile, then rests.

v0 backed the gripper out sideways off the fixed jaw before rising. Here,
with the jaws parted only GRIPPER_RELEASE, the moving jaw dragged the tile
on the way: on Newton, 16 starts, it turned 1 or 2 tiles past 20 degrees;
turning straight to the zero pose stood all 16. Moves switch on time, as
the tray policy's; the goals carry the servo feedforward. Points are in the
arm's frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from dataclasses import dataclass

import numpy as np

from env.mahjong.assets import SO101_JOINTS, SO101_REST_DEG
from env.mahjong.layout import Layout, Vec2
from env.mahjong.scripted.feedforward import ServoFeedforward
from env.mahjong.scripted.grasp import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PICK_HOVER,
    Clear,
    grasp,
)
from env.mahjong.scripted.kinematics import SEEDS, ArmKinematics, top_down
from env.mahjong.scripted.reach_policy import SPEED_FRACTION
from env.mahjong.scripted.trajectory import held_direction, min_jerk, steps_for
from env.mahjong.scripted.tray_policy import (
    APPROACH_SPEED,
    CLOSE_S,
    GRIP_S,
    LIFTED_S,
    LINE_STEP,
    Moves,
    distinct,
    hold,
)
from env.mahjong.tasks.reach.spec import CONTROL_HZ

GRASP_ALONG = 0.007
"""v0's: how far toward the top of its glyph from the tile's center the
jaws close, so that the gripper holds its upper part and stays clear of
the board as it tips the tile up."""
FINGERTIPS_ABOVE_BOTTOM = 0.0024
"""v0's GRASP_POINT: the fingertips' height above the tile's bottom; the
tray policy's grasp is 5 mm higher, for the pocket's ledges."""
SET_DOWN_GAP = 0.001
"""v0's: the lowest edge's height above the board as the tile is laid
down."""
STAND_TILT = math.radians(20.0)
"""v0's: how far the tile leans away from the arm as it is let go. The arm
cannot hold it upright that low, but let go short of about 30 degrees it
rocks back onto its end."""
LEAN_STEP = math.radians(1.0)
"""The tip-up's path, a pose a degree."""
TIP_S = 2.5
"""v0's TIP_TIME: how long the tip-up takes."""
TIPPED_S = 0.2
"""v0's: how long the tipped-up tile is held still before the jaws open."""
CARRY_HEIGHTS = (0.09, 0.07, 0.05)
"""v0's: the tile's center above the pad as it is carried over the stand
spot, the highest the arm reaches."""
LAID_S = 0.1
"""v0's: how long the laid-down tile is held still before the tip-up."""
GRIPPER_RELEASE = 0.10
"""v0's [rad]: the jaws part about 3 mm from the tile: opened wider or
faster, the moving jaw drags it along and can tip it over."""
RELEASE_S = 0.6
"""v0's: how long the jaws take to part."""
SETTLE_S = 0.5
"""How long the parted jaws hold still while the tile rocks back onto its
end: on Newton it stood within 4 to 10 degrees of upright as the jaws
finished parting."""
BRANCH_JUMP_RAD = 0.3
"""v0's BRANCH_JUMP: a joint turning more than this between neighboring
poses of a path left the arm's branch for another."""
CARRY_TRIES = 16
"""Of the carry's poses over the stand spot, nearest first, how many have
the lay-down's line tried."""
REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])


@dataclass(frozen=True)
class State:
    """What a segment is planned from: the env's state as it starts."""

    q: np.ndarray
    """(joints,): the arm's joint positions, in SO101_JOINTS' order."""
    tile_pos: np.ndarray
    """(3,): the target's center, in the arm's frame."""
    tile_rot: np.ndarray
    """(3, 3): the target's rotation."""


def held_center(layout: Layout, kinematics: ArmKinematics) -> np.ndarray:
    """(3,): where the stand grasp holds a tile's center, in the gripper's
    frame: the tray policy's across the jaws, GRASP_ALONG off it along the
    gripper's y, FINGERTIPS_ABOVE_BOTTOM deep."""
    point = grasp(layout, kinematics).point
    thickness = layout.tile_size[2]
    return np.array(
        [
            point[0],
            -GRASP_ALONG,
            kinematics.tip[2] + thickness / 2 - FINGERTIPS_ABOVE_BOTTOM,
        ]
    )


class BoardClear(Clear):
    """Clear over the box's base board beside the pad: no collider below
    the board, none near the front_cam stand. No tiles lie there, so the
    wrist camera's height above them is not checked."""

    def __init__(self, layout: Layout, kinematics: ArmKinematics):
        super().__init__(layout, kinematics)
        self.pad_top = layout.table_top_z - layout.arm.pos[2]
        self.tiles_top = -math.inf


def segment(a: np.ndarray, b: np.ndarray, step: float = LINE_STEP) -> np.ndarray:
    """Points along the straight line from a, left out, to b, every step or
    nearer, (points, 3)."""
    m = max(1, math.ceil(round(float(np.linalg.norm(b - a)) / step, 6)))
    return a + (b - a) * (np.arange(1, m + 1) / m)[:, None]


class StandPolicy:
    def __init__(
        self, layout: Layout, spot_from_pan: Vec2, num_envs: int, coulomb: bool
    ):
        """spot_from_pan: the standing tile's center from the pan axis [m].
        coulomb: whether the engine running the scene has the servo's
        Coulomb friction, as Newton has and PhysX has not."""
        self.layout = layout
        self.kinematics = k = ArmKinematics(layout, batch=SEEDS)
        self.held = held_center(layout, k)
        self.feedforward = ServoFeedforward(k, coulomb)
        self.peak_speed = SPEED_FRACTION * layout.arm_servo.max_velocity
        arm_z = layout.arm.pos[2]
        self.spot = k.pan + np.array(spot_from_pan)
        self.floor = layout.table_top_z - arm_z
        self.pad_top = layout.pad.top_z - arm_z
        self.pad_clear = Clear(layout, k)
        self.board_clear = BoardClear(layout, k)
        self.episodes: list[Generator[Moves, State, None] | None] = [None] * num_envs
        self.moves: list[Moves | None] = [None] * num_envs
        self.steps = np.zeros(num_envs, dtype=int)
        self.failures: list[str | None] = [None] * num_envs
        """Why each environment's episode stopped short, None while it has
        not."""
        self.goal = np.tile(REST, (num_envs, 1))
        """Each environment's last goal, held when it has no move."""
        self.direction = np.zeros((num_envs, len(REST)))

    def start(self, env_index: int, rng: np.random.Generator, state: State) -> None:
        """Plan env_index's episode's first segment from state."""
        self.failures[env_index] = None
        self.goal[env_index] = state.q
        self.steps[env_index] = 0
        episode = self.episodes[env_index] = self.episode(env_index, rng, state)
        self.moves[env_index] = next(episode, None)

    def phase(self, env_index: int) -> str:
        """The name of the part of the segment env_index is in."""
        moves = self.moves[env_index]
        if moves is None:
            return "done" if self.failures[env_index] is None else "stopped"
        step = int(self.steps[env_index])
        return next((name for name, end in moves.phases if step < end), "-")

    def act(self, observe: Callable[[int], State]) -> np.ndarray:
        """Every environment's servo goals for this control step, (envs,
        joints); a segment that has ended has the next planned from
        observe(env_index) first."""
        n, joints = self.direction.shape
        planned = np.zeros((3, n, joints))
        for e in range(n):
            moves = self.moves[e]
            if moves is not None and self.steps[e] >= len(moves.q):
                episode = self.episodes[e]
                moves = self.moves[e] = None
                if episode is not None:
                    try:
                        moves = self.moves[e] = episode.send(observe(e))
                    except StopIteration:
                        self.episodes[e] = None
                self.steps[e] = 0
            if moves is None:
                planned[0, e] = self.goal[e]
                continue
            i = int(self.steps[e])
            planned[:, e] = moves.q[i], moves.qd[i], moves.qdd[i]
            self.goal[e] = moves.q[i]
            self.steps[e] += 1
        self.direction = held_direction(planned[1], self.direction)
        q, qd, qdd = planned
        return self.feedforward(q, qd, qdd, direction=self.direction)

    def episode(
        self, env_index: int, rng: np.random.Generator, state: State
    ) -> Generator[Moves, State, None]:
        """The episode's segments, each yielded as the one before ends and
        sent the state it is planned from. Each moves on from the goal the
        one before ended at, not from where the servos stopped short of
        it, so the goals run on without a jump."""
        pick = self.pick(rng, state)
        if pick is None:
            self.failures[env_index] = "no straight-down grasp along the tile's +x"
            return
        state = yield pick
        lay = self.lay_down(rng, state, self.goal[env_index].copy())
        if lay is None:
            self.failures[env_index] = "no carry over the stand spot"
            return
        state = yield lay
        tip = self.tip_up(state, self.goal[env_index].copy())
        if tip is None:
            self.failures[env_index] = "no tip-up path"
            return
        yield tip
        yield self.leave(self.goal[env_index].copy())

    def pick(self, rng: np.random.Generator, state: State) -> Moves | None:
        """Approach, grasp along the tile's +x and lift; None if no grasp's
        line holds."""
        x = state.tile_rot[:, 0]
        rotation = top_down(math.atan2(x[1], x[0]))[0]
        start = state.q.copy()
        start[-1] = GRIPPER_OPEN
        up = None
        for q in self.poses(self.held, state.tile_pos, rotation, start, rng):
            top = state.tile_pos + [0.0, 0.0, PICK_HOVER]
            up = self.line(self.held, q, segment(state.tile_pos, top), rotation)
            if up is not None:
                break
        if up is None:
            return None
        down = up[::-1].copy()
        closed = np.r_[down[-1, :-1], GRIPPER_CLOSED]
        return Moves.join(
            [
                ("approach", self.free(state.q, down[0], GRIPPER_OPEN)),
                ("descend", self.straight(down, GRIPPER_OPEN)),
                (
                    "close",
                    hold(np.r_[down[-1, :-1], GRIPPER_OPEN], CLOSE_S, GRIPPER_CLOSED),
                ),
                ("grip", hold(closed, GRIP_S)),
                ("lift", self.straight(up, GRIPPER_CLOSED)),
                ("lifted", hold(np.r_[up[-1, :-1], GRIPPER_CLOSED], LIFTED_S)),
            ]
        )

    def lay_down(
        self, rng: np.random.Generator, state: State, goal: np.ndarray
    ) -> Moves | None:
        """Carry the tile from goal over the stand spot and lay it down
        flat, from where it sits in the hand; None if no carry's lay-down
        holds."""
        held = self.in_hand(state)
        flat, _, across = self.lean_pose(math.pi / 2)
        k = self.kinematics
        for height in CARRY_HEIGHTS:
            over = np.array([flat[0], flat[1], self.pad_top + height])
            starts = k.random_starts(rng, SEEDS)
            starts[0] = goal
            q, rotations, ok = k.solve_tilted(
                held,
                np.tile(over, (SEEDS, 1)),
                np.zeros(SEEDS),
                np.tile(across, (SEEDS, 1)),
                starts,
            )
            ok &= self.board_clear(q)
            index = np.flatnonzero(ok)
            order = index[np.argsort(np.linalg.norm(q[index, :-1] - goal[:-1], axis=1))]
            for i in distinct(q[order, :-1], order)[:CARRY_TRIES]:
                path = self.line(
                    held, q[i], segment(over, flat), rotations[i], self.board_clear
                )
                if path is None:
                    continue
                return Moves.join(
                    [
                        ("carry", self.free(goal, path[0], GRIPPER_CLOSED)),
                        ("lay down", self.straight(path, GRIPPER_CLOSED)),
                        ("laid", hold(np.r_[path[-1, :-1], GRIPPER_CLOSED], LAID_S)),
                    ]
                )
        return None

    def tip_up(self, state: State, goal: np.ndarray) -> Moves | None:
        """Tip the tile up from goal about its near bottom edge to
        STAND_TILT, from where it sits in the hand; None if the path leaves
        the arm's branch or reach."""
        held = self.in_hand(state)
        leans = np.arange(math.pi / 2 - LEAN_STEP, STAND_TILT - 1e-9, -LEAN_STEP)
        path = [np.r_[goal[:-1], GRIPPER_CLOSED].astype(np.float32)]
        k = self.kinematics
        for lean in leans:
            center, tilt, across = self.lean_pose(float(lean))
            q, _, ok = k.solve_tilted(
                held, center[None], np.array([tilt]), across[None], path[-1][None]
            )
            q[0, -1] = GRIPPER_CLOSED
            if not (
                ok[0]
                and self.board_clear(q)[0]
                and np.abs(q[0, :-1] - path[-1][:-1]).max() < BRANCH_JUMP_RAD
            ):
                return None
            path.append(q[0])
        tipped = np.array(path)
        return Moves.join(
            [
                ("tip up", self.timed(tipped, TIP_S)),
                ("tipped", hold(tipped[-1], TIPPED_S)),
            ]
        )

    def leave(self, goal: np.ndarray) -> Moves:
        """From goal, part the jaws, wait for the tile to rock onto its end,
        turn to the zero pose and rest."""
        held = np.r_[goal[:-1], GRIPPER_CLOSED]
        parted = np.r_[goal[:-1], GRIPPER_RELEASE]
        zero = np.r_[goal[0], np.zeros(len(REST) - 2), GRIPPER_RELEASE]
        return Moves.join(
            [
                ("release", hold(held, RELEASE_S, GRIPPER_RELEASE)),
                ("settle", hold(parted, SETTLE_S)),
                ("to zero", self.free(parted, zero, GRIPPER_RELEASE)),
                ("home", self.free(zero, REST, REST[-1])),
            ]
        )

    def lean_pose(self, lean: float) -> tuple[np.ndarray, float, np.ndarray]:
        """The tile's center, (3,), leaning lean [rad] from upright away from
        the pan axis, its near bottom edge on the board where its standing
        center's near face will be; the fingers' tilt from straight down;
        and the tile's x, (3,), across the arm's radial direction."""
        _, length, thickness = self.layout.tile_size
        out = self.spot - self.kinematics.pan
        out = np.array([*out / np.linalg.norm(out), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        glyph_up = math.cos(lean) * up + math.sin(lean) * out
        face = math.sin(lean) * up - math.cos(lean) * out
        edge = np.array([*(self.spot + out[:2] * thickness / 2), self.floor])
        edge[2] += SET_DOWN_GAP
        center = edge + glyph_up * length / 2 + face * thickness / 2
        return center, math.pi / 2 - lean, np.cross(out, up)

    def in_hand(self, state: State) -> np.ndarray:
        """(3,): the tile's center in the gripper's frame, where it sits."""
        origin, rotation = self.kinematics.gripper_pose(
            state.q[None].astype(np.float32)
        )
        return rotation[0].inv().apply(state.tile_pos - origin[0])

    def poses(
        self,
        point: np.ndarray,
        target: np.ndarray,
        rotation: np.ndarray,
        start: np.ndarray,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        """Poses putting point, in the gripper's frame, at target, turned to
        rotation, that pad_clear passes, solved from SEEDS starts, start
        first; one per configuration, the nearest in joint space first."""
        k = self.kinematics
        starts = k.random_starts(rng, SEEDS)
        starts[0] = start
        starts[:, -1] = start[-1]
        targets = np.tile(target, (SEEDS, 1))
        rotations = np.tile(rotation, (SEEDS, 1))
        q = k.solve_pose(point, targets, rotations, starts)
        q = q[k.check_pose(point, targets, rotations, q) & self.pad_clear(q)]
        order = np.argsort(np.linalg.norm(q[:, :-1] - start[:-1], axis=1))
        return [q[i] for i in distinct(q[order, :-1], order)]

    def line(
        self,
        point: np.ndarray,
        q: np.ndarray,
        points: np.ndarray,
        rotation: np.ndarray,
        clear: Clear | None = None,
    ) -> np.ndarray | None:
        """Poses, (points + 1, joints), from q along points, (points, 3),
        point held to each turned to rotation, solved one from the one
        before, all clear (pad_clear unless given); None if one fails."""
        k = self.kinematics
        clear = self.pad_clear if clear is None else clear
        path = [q.astype(np.float32)]
        for target in points:
            nxt = k.solve_pose(point, target[None], rotation[None], path[-1][None])
            if not (
                k.check_pose(point, target[None], rotation[None], nxt)[0]
                and clear(nxt)[0]
                and np.abs(nxt[0, :-1] - path[-1][:-1]).max() < BRANCH_JUMP_RAD
            ):
                return None
            path.append(nxt[0])
        return np.array(path)

    def free(self, start: np.ndarray, goal: np.ndarray, gripper: float) -> Moves:
        """A straight move in joint space, the gripper turning to gripper on
        the same profile; as the tray policy's."""
        path = np.stack([start, goal]).astype(float)
        path[1, -1] = gripper
        return Moves(
            *min_jerk(path, steps_for(path, self.peak_speed, CONTROL_HZ), CONTROL_HZ)
        )

    def straight(self, path: np.ndarray, gripper: float) -> Moves:
        """Along path, a straight line, its gripper held at gripper, no
        joint faster than the free moves and APPROACH_SPEED on average; as
        the tray policy's."""
        path = path.astype(float)
        path[:, -1] = gripper
        steps = max(
            steps_for(path, self.peak_speed, CONTROL_HZ),
            math.ceil(LINE_STEP * (len(path) - 1) / APPROACH_SPEED * CONTROL_HZ),
        )
        return Moves(*min_jerk(path, steps, CONTROL_HZ))

    def timed(self, path: np.ndarray, seconds: float) -> Moves:
        """Along path over seconds, on a minimum-jerk profile."""
        steps = max(2, round(seconds * CONTROL_HZ))
        return Moves(*min_jerk(path.astype(float), steps, CONTROL_HZ))
