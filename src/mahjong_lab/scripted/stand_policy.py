"""The stand task's scripted policy, adapted from v0's stand_tile
(archive/v0/src/env/lightbox/newton/stand_tile.py) onto the tray policy's tools.

An episode runs in segments, each planned from the env's state as the one
before ends:

1. Pick: where the stand grasp reaches the tile, it: the jaws close along
   the tile's +x straight down, its center held GRASP_ALONG toward the top
   of the glyph from where the jaws close and FINGERTIPS_ABOVE_BOTTOM deep,
   v0's grasp; the wrist camera's side, the gripper's +y, then lies along
   the glyph's top. Elsewhere the tray policy's grasp: the least lean of
   TILTS, the jaws either way round. Lifted PICK_HOVER, and picked again,
   up to PICK_TRIES in all, if the tile is not where the grasp holds it.
2. Lay down: a tile in the stand grasp is carried over the stand spot at
   the highest of CARRY_HEIGHTS the arm reaches and lowered straight down
   until it lies flat SET_DOWN_GAP above the board, its near bottom edge
   where its standing center is to be, the glyph's top pointing out from
   the pan axis. Any other grasp sets the tile down flat in that place and
   lets go: a hand held within FLAT_LEAN of straight down turned to lay it
   as the stand needs, or as near as the wrist turns; a leaning one leaning
   as it picked, so the tile lies flat, turned as the arm's plane allows.
   The tile is picked there again, straight down, and set down turned,
   until it lies within SPOT_TOLERANCE and YAW_TOLERANCE of the lay-down's,
   up to REGRASPS times; then the stand grasp takes it, lifts it and lays
   it down as above. Tipped up straight from where it was set down, a tile
   the jaws had let go of, sunk into the board under MuJoCo-Warp, fell
   back flat in 3 of 6 episodes; laid down in the hand, none did.
3. Tip up: about its near bottom edge, where the tile actually lies, from
   lying flat to leaning STAND_TILT away from the arm, over TIP_S. The
   fingers lean out in the arm's own plane, which turns with the pan
   (solve_tilted). A tile leaning TIP_TOLERANCE more than meant, pivoting
   in the jaws, is tipped on by the difference, as v0 did.
4. Let go and leave: the jaws open slowly to GRIPPER_RELEASE, and the tile
   rocks back onto its end, glyph facing the arm; the arm turns to the
   zero pose, the fingers sweeping out and up over the tile, then rests.

v0 backed the gripper out sideways off the fixed jaw before rising. Here,
with the jaws parted only GRIPPER_RELEASE, the moving jaw dragged the tile
on the way: on Newton, 16 starts, it turned 1 or 2 tiles past 20 degrees;
turning straight to the zero pose stood all 16. v0 turned a tile its wrist
could not grasp a quarter turn where it lay; here every regrasp happens at
the lay-down's place, off the pad, which the stand spot's room keeps clear.
Moves switch on time, as the tray policy's; the goals carry the servo
feedforward. Points are in the arm's frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import Layout, Vec2
from mahjong_lab.scripted.feedforward import ServoFeedforward
from mahjong_lab.scripted.grasp import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PICK_HOVER,
    PLACE_HOVER,
    TILTS,
    Clear,
    grasp,
)
from mahjong_lab.scripted.kinematics import SEEDS, ArmKinematics, top_down
from mahjong_lab.scripted.reach_policy import SPEED_FRACTION
from mahjong_lab.scripted.trajectory import held_direction, min_jerk, steps_for
from mahjong_lab.scripted.tray_policy import (
    APPROACH_SPEED,
    CLOSE_S,
    GRIP_S,
    LIFTED_S,
    LINE_STEP,
    POCKET_RELEASE,
    Moves,
    distinct,
    hold,
)
from mahjong_lab.tasks.common.spec import CONTROL_HZ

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
TIP_TOLERANCE = math.radians(4.0)
"""v0's: a tipped-up tile leaning this much more than STAND_TILT, having
pivoted in the jaws, is tipped on by the difference."""
TIP_ON_S = 0.8
"""v0's: how long tipping on takes."""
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
LET_GO_S = 0.3
"""The tray policy's RELEASE_S: how long the jaws take to open on a tile set
down flat."""
LET_GONE_S = 0.3
"""The tray policy's RELEASED_S: how long the opened jaws hold still before
they rise."""
GRASP_TOLERANCE = 0.01
"""v0's: a lifted tile counts as held when its center lies this near where
the grasp holds it; otherwise it is let go and picked again."""
PICK_TRIES = 2
"""v0's GRASP_ATTEMPTS: picks of a tile in all."""
FLAT_LEAN = math.radians(5.0)
"""A tile held within this of square to the fingers is set down turned as
asked, the hand straight down; held leaning more, it is set down leaning
as it was picked, so it lies flat."""
SPOT_TOLERANCE = 0.005
"""How near the lay-down's place a tile set down there has to lie for the
stand grasp to take it where it lies; the tip-up pivots on where it does
lie, so the tile stands this much off at most, against the task's 2 cm."""
YAW_TOLERANCE = math.radians(5.0)
"""How near the lay-down's turn a tile set down there has to lie, against
the task's 20 degrees of face turn."""
REGRASPS = 3
"""Times a tile set down at the lay-down's place is picked and set down
turned again, at most."""
BRANCH_JUMP_RAD = 0.3
"""v0's BRANCH_JUMP: a joint turning more than this between neighboring
poses of a path left the arm's branch for another."""
CARRY_TRIES = 16
"""Of the carry's poses over the stand spot, nearest first, how many have
the lay-down's line tried."""
REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class State:
    """What a segment is planned from: the env's state as it starts."""

    q: np.ndarray
    """(joints,): the arm's joint positions, in SO101_JOINTS' order."""
    tile_pos: np.ndarray
    """(3,): the target's center, in the arm's frame."""
    tile_rot: np.ndarray
    """(3, 3): the target's rotation."""


@dataclass(frozen=True)
class Pivot:
    """The edge a flat tile is tipped up about."""

    spot: np.ndarray
    """(2,): where the tile's center is to stand."""
    out: np.ndarray
    """(3,): horizontal, from the arm toward the top of the flat tile's
    glyph."""
    bottom: float
    """The edge's height."""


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


def yaw_of(x: np.ndarray) -> float:
    """The turn about +z of a vector's horizontal part [rad]."""
    return math.atan2(float(x[1]), float(x[0]))


def turn_between(a: float, b: float) -> float:
    """b - a wrapped into [-pi, pi]."""
    return math.remainder(b - a, 2 * math.pi)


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
        self.tray_point = grasp(layout, k).point
        self.feedforward = ServoFeedforward(k, coulomb)
        self.peak_speed = SPEED_FRACTION * layout.arm_servo.max_velocity
        arm_z = layout.arm.pos[2]
        self.spot = k.pan + np.array(spot_from_pan)
        self.floor = layout.table_top_z - arm_z
        self.pad_top = layout.pad.top_z - arm_z
        out = self.spot - k.pan
        out = np.array([*out / np.linalg.norm(out), 0.0])
        self.pivot = Pivot(self.spot, out, self.floor + SET_DOWN_GAP)
        """Where the lay-down puts the tile's edge."""
        self.flat_yaw = yaw_of(np.cross(out, UP))
        """The laid-down tile's turn: its +x across the arm's radial."""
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

        def goal() -> np.ndarray:
            return self.goal[env_index].copy()

        def stop(why: str) -> None:
            self.failures[env_index] = why

        for _ in range(PICK_TRIES):
            moves = self.stand_grasp(rng, state, self.pad_clear, lift=True)
            point = self.held
            if moves is None:
                moves = self.any_grasp(rng, state, self.pad_clear)
                point = self.tray_point
            if moves is None:
                return stop("no grasp off the pad")
            state = yield moves
            if np.linalg.norm(self.in_hand(state) - point) < GRASP_TOLERANCE:
                break
            let_go = self.let_go(goal())
            if let_go is None:
                return stop("cannot rise off a missed tile")
            state = yield let_go
        else:
            return stop("the tile keeps slipping out of the jaws")
        if point is self.held:
            moves = self.lay_down(rng, state, goal())
            if moves is None:
                return stop("no carry over the stand spot")
            state = yield moves
        else:
            for regrasp in range(REGRASPS + 1):
                if regrasp:
                    moves = self.any_grasp(rng, state, self.board_clear, tilts=(0.0,))
                    if moves is None:
                        return stop("no grasp at the lay-down's place")
                    state = yield moves
                moves = self.set_down(rng, state, goal())
                if moves is None:
                    return stop("no set-down at the lay-down's place")
                state = yield moves
                if not self.lies_ready(state):
                    continue
                moves = self.stand_grasp(rng, state, self.board_clear, lift=True)
                if moves is not None:
                    break
            else:
                return stop("the tile does not lie as the stand needs")
            state = yield moves
            moves = self.lay_down(rng, state, goal())
            if moves is None:
                return stop("no lay-down after the regrasp")
            state = yield moves
        pivot = self.pivot_of(state)
        moves = self.tip_up(state, goal(), pivot, math.pi / 2, STAND_TILT, TIP_S)
        if moves is None:
            return stop("no tip-up path")
        state = yield moves
        excess = self.lean_of(state) - STAND_TILT
        if excess > TIP_TOLERANCE:
            lean = max(STAND_TILT - excess, 0.0)
            moves = self.tip_up(state, goal(), pivot, STAND_TILT, lean, TIP_ON_S)
            if moves is not None:
                state = yield moves
        yield self.leave(goal())

    def stand_grasp(
        self, rng: np.random.Generator, state: State, clear: Clear, lift: bool
    ) -> Moves | None:
        """Approach, grasp along the tile's +x straight down and, if lift,
        lift; None if no grasp's line holds."""
        rotation = top_down(yaw_of(state.tile_rot[:, 0]))[0]
        start = state.q.copy()
        start[-1] = GRIPPER_OPEN
        top = state.tile_pos + [0.0, 0.0, PICK_HOVER]
        up = None
        for q in self.poses(self.held, state.tile_pos, rotation, start, rng, clear):
            up = self.line(self.held, q, segment(state.tile_pos, top), rotation, clear)
            if up is not None:
                break
        if up is None:
            return None
        return self.grasp_moves(state.q, up, lift)

    def any_grasp(
        self,
        rng: np.random.Generator,
        state: State,
        clear: Clear,
        tilts: tuple[float, ...] | np.ndarray = TILTS,
    ) -> Moves | None:
        """The tray policy's grasp: the least lean of tilts whose line back
        along the fingers holds, the jaws either way round, the wrist
        camera up first; approach, grasp and lift. None if none holds."""
        k = self.kinematics
        x = state.tile_rot[:, 0].copy()
        x[2] = 0.0
        across = x / np.linalg.norm(x)
        start = state.q.copy()
        start[-1] = GRIPPER_OPEN
        targets = np.tile(state.tile_pos, (SEEDS, 1))
        for tilt in tilts:
            for flip in (False, True):
                starts = k.random_starts(rng, SEEDS)
                starts[0] = start
                starts[:, -1] = GRIPPER_OPEN
                q, rotations, ok = k.solve_tilted(
                    self.tray_point,
                    targets,
                    np.full(SEEDS, tilt),
                    np.tile(across, (SEEDS, 1)),
                    starts,
                    flip=flip,
                )
                ok &= clear(q)
                index = np.flatnonzero(ok)
                order = index[
                    np.argsort(np.linalg.norm(q[index, :-1] - start[:-1], axis=1))
                ]
                for i in distinct(q[order, :-1], order):
                    fingers = -Rotation.from_quat(rotations[i]).apply(UP)
                    back = state.tile_pos - PICK_HOVER * fingers
                    up = self.line(
                        self.tray_point,
                        q[i],
                        segment(state.tile_pos, back),
                        rotations[i],
                        clear,
                    )
                    if up is not None:
                        return self.grasp_moves(state.q, up, lift=True)
        return None

    def grasp_moves(self, start: np.ndarray, up: np.ndarray, lift: bool) -> Moves:
        """Approach the line up's top, come down it, close and, if lift,
        go back up it."""
        down = up[::-1].copy()
        closed = np.r_[down[-1, :-1], GRIPPER_CLOSED]
        parts = [
            ("approach", self.free(start, down[0], GRIPPER_OPEN)),
            ("descend", self.straight(down, GRIPPER_OPEN)),
            (
                "close",
                hold(np.r_[down[-1, :-1], GRIPPER_OPEN], CLOSE_S, GRIPPER_CLOSED),
            ),
            ("grip", hold(closed, GRIP_S)),
        ]
        if lift:
            parts += [
                ("lift", self.straight(up, GRIPPER_CLOSED)),
                ("lifted", hold(np.r_[up[-1, :-1], GRIPPER_CLOSED], LIFTED_S)),
            ]
        return Moves.join(parts)

    def let_go(self, goal: np.ndarray) -> Moves | None:
        """Open the jaws where they are and rise PICK_HOVER, the gripper
        turned as it is; None if the line up does not hold."""
        origin, rotation = self.kinematics.gripper_pose(goal[None].astype(np.float32))
        here = origin[0] + rotation[0].apply(self.tray_point)
        opened = np.r_[goal[:-1], GRIPPER_OPEN]
        up = self.line(
            self.tray_point,
            opened,
            segment(here, here + [0.0, 0.0, PICK_HOVER]),
            rotation[0].as_quat(),
            self.board_clear,
        )
        if up is None:
            return None
        return Moves.join(
            [
                ("let go", hold(goal, LET_GO_S, GRIPPER_OPEN)),
                ("rise", self.straight(up, GRIPPER_OPEN)),
            ]
        )

    def lay_down(
        self, rng: np.random.Generator, state: State, goal: np.ndarray
    ) -> Moves | None:
        """Carry the tile from goal over the stand spot and lay it down
        flat, from where it sits in the hand; None if no carry's lay-down
        holds."""
        held = self.in_hand(state)
        flat, _, across = self.lean_pose(math.pi / 2, self.pivot)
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

    def set_down(
        self, rng: np.random.Generator, state: State, goal: np.ndarray
    ) -> Moves | None:
        """Carry the tile from goal to the lay-down's place, set it down
        flat, let go and rise; None if no set-down holds. A tile held
        square to the fingers is turned as the lay-down needs, else a
        quarter or half turn off it; one held leaning is set down leaning
        as it was picked, turned as the arm's plane allows."""
        held = self.in_hand(state)
        hand = self.hand_of(state)
        flat, _, _ = self.lean_pose(math.pi / 2, self.pivot)
        top = flat + [0.0, 0.0, PLACE_HOVER]
        z_in_tile = hand.T @ UP
        lean = math.acos(float(np.clip(z_in_tile[2], -1.0, 1.0)))
        k = self.kinematics
        if lean < FLAT_LEAN:
            x_in_hand = hand @ np.array([1.0, 0.0, 0.0])
            for turn in (0.0, math.pi / 2, -math.pi / 2, math.pi):
                rotation = top_down(self.flat_yaw + turn - yaw_of(x_in_hand))[0]
                for q in self.poses(held, top, rotation, goal, rng, self.board_clear):
                    path = self.line(
                        held, q, segment(top, flat), rotation, self.board_clear
                    )
                    if path is not None:
                        return self.set_down_moves(goal, path, held, rotation)
            return None
        offset = yaw_of(-z_in_tile)

        def turned(azimuth: np.ndarray) -> np.ndarray:
            return (
                Rotation.from_euler("z", (azimuth - offset)[:, None])
                * Rotation.from_matrix(hand.T)
            ).as_quat()

        starts = k.random_starts(rng, SEEDS)
        starts[0] = goal
        q, rotations, ok = k.solve_turned(
            held, np.tile(top, (SEEDS, 1)), turned, starts
        )
        ok &= self.board_clear(q)
        index = np.flatnonzero(ok)
        order = index[np.argsort(np.linalg.norm(q[index, :-1] - goal[:-1], axis=1))]
        for i in distinct(q[order, :-1], order):
            path = self.line(
                held, q[i], segment(top, flat), rotations[i], self.board_clear
            )
            if path is not None:
                return self.set_down_moves(goal, path, held, rotations[i])
        return None

    def set_down_moves(
        self, goal: np.ndarray, path: np.ndarray, held: np.ndarray, rotation: np.ndarray
    ) -> Moves:
        """Carry from goal to path's top, lower the tile along it, part the
        jaws to the tray policy's POCKET_RELEASE and back out along the
        fingers, which do not then drag the tile; straight up, the way it
        came, where that line does not hold. A leaning hand rising straight
        up flipped a tile over on Newton."""
        down = path.copy()
        parted = np.r_[down[-1, :-1], POCKET_RELEASE].astype(np.float32)
        origin, turned = self.kinematics.gripper_pose(parted[None])
        here = origin[0] + turned[0].apply(held)
        fingers = -Rotation.from_quat(rotation).apply(UP)
        back = self.line(
            held,
            parted,
            segment(here, here - PLACE_HOVER * fingers),
            rotation,
            self.board_clear,
        )
        if back is None:
            back = down[::-1]
        return Moves.join(
            [
                ("carry", self.free(goal, down[0], GRIPPER_CLOSED)),
                ("lower", self.straight(down, GRIPPER_CLOSED)),
                (
                    "let go",
                    hold(
                        np.r_[down[-1, :-1], GRIPPER_CLOSED], LET_GO_S, POCKET_RELEASE
                    ),
                ),
                ("let gone", hold(parted, LET_GONE_S)),
                ("back out", self.straight(back, POCKET_RELEASE)),
            ]
        )

    def lies_ready(self, state: State) -> bool:
        """Whether the tile lies flat at the lay-down's place, turned as the
        lay-down turns it, within SPOT_TOLERANCE and YAW_TOLERANCE."""
        flat, _, _ = self.lean_pose(math.pi / 2, self.pivot)
        face_up = state.tile_rot[2, 2] > math.cos(YAW_TOLERANCE)
        near = np.linalg.norm(state.tile_pos[:2] - flat[:2]) < SPOT_TOLERANCE
        turn = turn_between(self.flat_yaw, yaw_of(state.tile_rot[:, 0]))
        return bool(face_up and near and abs(turn) < YAW_TOLERANCE)

    def pivot_of(self, state: State) -> Pivot:
        """The edge to tip the flat tile up about, where it lies: its near
        bottom edge, across the top of its glyph."""
        _, length, thickness = self.layout.tile_size
        out = state.tile_rot[:, 1].copy()
        out[2] = 0.0
        out /= np.linalg.norm(out)
        spot = state.tile_pos[:2] - out[:2] * (length + thickness) / 2
        bottom = state.tile_pos[2] - thickness / 2
        return Pivot(spot, out, bottom)

    def lean_of(self, state: State) -> float:
        """How far the tile's glyph-up leans from vertical [rad]."""
        return math.acos(float(np.clip(state.tile_rot[2, 1], -1.0, 1.0)))

    def tip_up(
        self,
        state: State,
        goal: np.ndarray,
        pivot: Pivot,
        lean_from: float,
        lean_to: float,
        seconds: float,
    ) -> Moves | None:
        """Tip the tile from goal about pivot, from leaning lean_from to
        lean_to [rad] away from the arm, over seconds, from where it sits in
        the hand; None if the path leaves the arm's branch or reach."""
        held = self.in_hand(state)
        steps = max(1, math.ceil(round(abs(lean_from - lean_to) / LEAN_STEP, 6)))
        leans = lean_from + (lean_to - lean_from) * np.arange(1, steps + 1) / steps
        path = [np.r_[goal[:-1], GRIPPER_CLOSED].astype(np.float32)]
        k = self.kinematics
        for lean in leans:
            center, tilt, across = self.lean_pose(float(lean), pivot)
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
                ("tip up", self.timed(tipped, seconds)),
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

    def lean_pose(
        self, lean: float, pivot: Pivot
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """The tile's center, (3,), leaning lean [rad] from upright away from
        the arm about pivot; the fingers' tilt from straight down; and the
        tile's x, (3,), across pivot's out."""
        _, length, thickness = self.layout.tile_size
        glyph_up = math.cos(lean) * UP + math.sin(lean) * pivot.out
        face = math.sin(lean) * UP - math.cos(lean) * pivot.out
        edge = np.array([*(pivot.spot + pivot.out[:2] * thickness / 2), pivot.bottom])
        center = edge + glyph_up * length / 2 + face * thickness / 2
        return center, math.pi / 2 - lean, np.cross(pivot.out, UP)

    def in_hand(self, state: State) -> np.ndarray:
        """(3,): the tile's center in the gripper's frame, where it sits."""
        origin, rotation = self.kinematics.gripper_pose(
            state.q[None].astype(np.float32)
        )
        return rotation[0].inv().apply(state.tile_pos - origin[0])

    def hand_of(self, state: State) -> np.ndarray:
        """(3, 3): the tile's rotation in the gripper's frame."""
        _, rotation = self.kinematics.gripper_pose(state.q[None].astype(np.float32))
        return rotation[0].inv().as_matrix() @ state.tile_rot

    def poses(
        self,
        point: np.ndarray,
        target: np.ndarray,
        rotation: np.ndarray,
        start: np.ndarray,
        rng: np.random.Generator,
        clear: Clear,
    ) -> list[np.ndarray]:
        """Poses putting point, in the gripper's frame, at target, turned to
        rotation, that clear passes, solved from SEEDS starts, start first;
        one per configuration, the nearest in joint space first."""
        k = self.kinematics
        starts = k.random_starts(rng, SEEDS)
        starts[0] = start
        starts[:, -1] = start[-1]
        targets = np.tile(target, (SEEDS, 1))
        rotations = np.tile(rotation, (SEEDS, 1))
        q = k.solve_pose(point, targets, rotations, starts)
        q = q[k.check_pose(point, targets, rotations, q) & clear(q)]
        order = np.argsort(np.linalg.norm(q[:, :-1] - start[:-1], axis=1))
        return [q[i] for i in distinct(q[order, :-1], order)]

    def line(
        self,
        point: np.ndarray,
        q: np.ndarray,
        points: np.ndarray,
        rotation: np.ndarray,
        clear: Clear,
    ) -> np.ndarray | None:
        """Poses, (points + 1, joints), from q along points, (points, 3),
        point held to each turned to rotation, solved one from the one
        before, all clear; None if one fails."""
        k = self.kinematics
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
