"""The stand task's scripted policy, adapted from v0's stand_tile
(src/env/lightbox/newton/stand_tile.py) onto the tray policy's tools.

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
   The jaws part to parted_rad(state): RELEASE_SPARE past where they
   stop on the held tile, GRIPPER_RELEASE at least.
   What follows the tip-up is after_stand(env_index, rng, state, goal)'s,
   a generator of segments as episode is. A policy chaining a task onto
   the stand, as the rack's is to, overrides it: it may keep leave(state,
   goal, then), the release and the turn clear of the still rocking tile,
   and go on from the zero pose, cleared(goal, parted_rad(state)), with
   then, a move of its own in place of the rest, while the tile settles.

v0 backed the gripper out sideways off the fixed jaw before rising. Here,
with the jaws parted only GRIPPER_RELEASE, the moving jaw dragged the tile
on the way: on Newton, 16 starts, it turned 1 or 2 tiles past 20 degrees;
turning straight to the zero pose stood all 16. v0 turned a tile its wrist
could not grasp a quarter turn where it lay; here every regrasp happens at
the lay-down's place, off the pad, which the stand spot's room keeps clear.
Moves switch on time, as the tray policy's; the goals carry the servo
feedforward. Points are in the arm's frame.

The tray policy's demonstrations that trained its best learned policy
(experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md) took four
options, which this policy takes too, all off by default, where it plans
as it did before them. A varying policy never stops between moves: within
a segment each move starts while the one before it ends (Moves.blend);
a learned policy replanning every 10 steps hovered where the tray's
demonstrations had stopped. No pose is held for more than 9 steps:
segments end in holds of LIFTED_S at most, as the next is planned from
the env's state, the parted jaws wait VARY_SETTLE_S, not SETTLE_S, for
the tile to rock onto its end, and the closed jaws still grip GRIP_S, 6
steps, before they lift; lifted at once, as the tray policy's are, tiles slipped
in the jaws on Newton and the set-downs after them failed. Where the stand
grasp takes the tile off the pad, the episode's first pick, it draws per
pick, as the tray policy's does, how far from the fixed jaw the tile lies
as the jaws open around it, how high over the tile the descent starts and
how fast it goes. A tray grasp off the pad leads into the set-downs and
regrasps, which are not varied, and is not either: drawn, it left tiles
skewed in the hand, and far ones, leaning 15 degrees and descended onto
fast, missed, on Newton. The lay-down and the tip-up, which is precise,
are not varied. A detouring policy approaches the first pick, on
PICK_DETOUR_P of episodes, off its hover, drawn by PICK_PUSHES, and comes
back through the hover in one move and on down, as the tray policy's
(tray_policy.detour). The draws and the detours come from streams of
their own spawned from the episode's, as the tray policy's, so the
episode's other draws are the same either way. Whether a pick off the pad
holds the tile is judged against where the closed jaws hold it, pushed
onto the fixed jaw, however far off it the jaws opened. A policy made to
start still holds the arm where the episode starts it for
start_still_steps first. Pick records how the first pick went, for the
recording.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial.transform import Rotation

from env.mahjong.assets import SO101_JOINTS, SO101_REST_DEG
from env.mahjong.layout import Layout, Vec2
from env.mahjong.scripted.feedforward import ServoFeedforward
from env.mahjong.scripted.grasp import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PICK_HOVER,
    PLACE_HOVER,
    TILE_OFF_FIXED_JAW,
    TILE_OFF_FIXED_JAW_RANGE,
    TILTS,
    Clear,
    grasp,
)
from env.mahjong.scripted.kinematics import SEEDS, ArmKinematics, top_down
from env.mahjong.scripted.reach_policy import SPEED_FRACTION
from env.mahjong.scripted.trajectory import held_direction, min_jerk, steps_for
from env.mahjong.scripted.tray_policy import (
    APPROACH_SPEED,
    APPROACH_SPEED_RANGE,
    CLOSE_S,
    GRIP_S,
    LIFTED_S,
    LINE_STEP,
    PICK_DETOUR_P,
    PICK_HOVER_RANGE,
    PICK_PUSHES,
    POCKET_RELEASE,
    Moves,
    detour,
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
faster, the moving jaw drags it along and can tip it over. The least they
part to (parted_rad)."""
STOOD_LEAN = math.radians(8.0)
"""A tile leaning more than this from upright once the parted jaws have
waited has not rocked onto its end."""
SIDE_STEP = 0.0015
"""How far the hand moves off the fixed jaw [m] when the tile has not
rocked onto its end, along the gripper's -x: short of the moving jaw's
gap, RELEASE_SPARE's. On PhysX a quarter of the tiles stayed leaning
against the fixed jaw, which the jaws had pushed them onto, and went over
with the fingers as they turned to the zero pose; v0 always moved 5 mm off
it, which on Newton dragged tiles with the moving jaw."""
SIDE_STEP_S = 0.2
"""How long the step off the fixed jaw takes."""
RELEASE_SPARE = 0.05
"""How far past where they stop on the held tile the jaws part [rad], about
2.6 mm: on Newton they stop at 0.040 to 0.045 and GRIPPER_RELEASE is
further; on PhysX they stop at 0.094, and parted only to GRIPPER_RELEASE
they still held a quarter of the tiles, which went over with the fingers
as they turned to the zero pose (2026-10-21, 7 of 32 episodes)."""
RELEASE_S = 0.6
"""v0's: how long the jaws take to part."""
SETTLE_S = 0.5
"""How long the parted jaws hold still while the tile rocks back onto its
end: on Newton it stood within 4 to 10 degrees of upright as the jaws
finished parting."""
VARY_SETTLE_S = 0.3
"""How long a varying policy's parted jaws hold still, the longest hold
under the 10 steps a learned policy runs between predictions. Turning to
the zero pose as soon as the jaws had parted, the fingers going out and
up as the tile rocked back toward the arm, left 1 tile of 64 lying flat
on Newton; 0.3 s later it stood."""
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


@dataclass
class Pick:
    """How a pick off the pad is to go, and, once planned, how it goes."""

    off_fixed_jaw: float = TILE_OFF_FIXED_JAW
    """How far from the fixed jaw's inner face the tile lies as the jaws
    open around it."""
    hover: float = PICK_HOVER
    """How far back along the fingers from the grasp the descent starts;
    once planned, on a step of the line."""
    speed: float = APPROACH_SPEED
    """The descent's mean speed [m/s]."""
    detours: np.random.Generator | None = None
    """The stream the approach's detour draws from; None for no detour."""
    grasp_point: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """(3,): the tile's center in the gripper's frame, as the pick plans
    it."""
    grasp_tilt: float = 0.0
    """How far the fingers lean from straight down at the grasp [rad]."""
    stand_grasp: bool = False
    """Whether the stand grasp took the tile, not the tray policy's."""
    detour: np.ndarray = field(default_factory=lambda: np.zeros(4))
    """How far off the hover the approach went, (3,) [m], and how far
    wrist_roll turned [rad]; zeros for none."""


def held_center(
    layout: Layout, kinematics: ArmKinematics, off_fixed_jaw: float = TILE_OFF_FIXED_JAW
) -> np.ndarray:
    """(3,): where the stand grasp holds a tile's center, in the gripper's
    frame: the tray policy's across the jaws, the tile off_fixed_jaw from
    the fixed jaw, GRASP_ALONG off it along the gripper's y,
    FINGERTIPS_ABOVE_BOTTOM deep."""
    point = grasp(layout, kinematics, off_fixed_jaw).point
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


def line_length(hover: float) -> float:
    """How far a grasp's line runs back along the fingers for a descent
    from hover and the lift to PICK_HOVER: a whole number of LINE_STEPs,
    so both end on a step, as the tray policy's."""
    return math.ceil(round(max(hover, PICK_HOVER) / LINE_STEP, 6)) * LINE_STEP


def yaw_of(x: np.ndarray) -> float:
    """The turn about +z of a vector's horizontal part [rad]."""
    return math.atan2(float(x[1]), float(x[0]))


END_FOR_END = np.array([-1.0, -1.0, 1.0])
"""Scales a tile's rotation's columns to turn it half a turn about its
face's normal: the same tile taken by its other end."""


def turn_between(a: float, b: float) -> float:
    """b - a wrapped into [-pi, pi]."""
    return math.remainder(b - a, 2 * math.pi)


class StandPolicy:
    def __init__(
        self,
        layout: Layout,
        spot_from_pan: Vec2,
        num_envs: int,
        coulomb: bool,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
        either_end_up: bool = False,
    ):
        """spot_from_pan: the standing tile's center from the pan axis [m].
        coulomb: whether the engine running the scene has the servo's
        Coulomb friction, as Newton has and PhysX has not. detour: whether
        to approach the first pick off its hover at times and come back
        through it. vary: whether to draw the first pick's grasp, hover and
        speed and never stop between moves. start_still_steps: how long to
        hold the arm still where it starts before the first move.
        either_end_up: whether the tile may stand on either end, as
        StandSpec.either_end_up judges it; the episode then takes it as
        turned half a turn where that needs the wrist turned less
        (turned_back)."""
        self.either_end_up = either_end_up
        self.detours = detour
        self.vary = vary
        self.start_still_steps = start_still_steps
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
        self.flipped = np.zeros(num_envs, dtype=bool)
        """Whether each environment's episode takes its tile as turned half
        a turn about its face's normal, its glyph's top for its bottom."""
        self.direction = np.zeros((num_envs, len(REST)))
        self.picks: list[Pick | None] = [None] * num_envs
        """How each environment's episode's first pick off the pad goes,
        once planned."""

    def start(self, env_index: int, rng: np.random.Generator, state: State) -> None:
        """Plan env_index's episode's first segment from state."""
        self.flipped[env_index] = self.either_end_up and self.turned_back(state)
        state = self.oriented(env_index, state)
        self.failures[env_index] = None
        self.picks[env_index] = None
        self.goal[env_index] = state.q
        self.steps[env_index] = 0
        episode = self.episodes[env_index] = self.episode(env_index, rng, state)
        self.moves[env_index] = next(episode, None)

    def turned_back(self, state: State) -> bool:
        """Whether the flat tile's +x turns more than a quarter turn from
        the pan axis's bearing to it. The stand grasp lines the gripper's +y
        up with the glyph's top, so such a tile needs the wrist turned the
        most; taken by its other end, the least. Of 640 layouts of
        Mahjong-StandRack7TwosFaces, the stand grasp took the target
        straight off the pad on 294; with such tiles taken by their other
        end, on 372, every one of the 319 within 0.24 m of the pan axis
        among them; trying the other end where that one is out of reach, on
        379. Past about 0.25 m the grasp, straight down, mostly does not
        reach."""
        bearing = yaw_of(state.tile_pos[:2] - self.kinematics.pan)
        return abs(turn_between(bearing, yaw_of(state.tile_rot[:, 0]))) > math.pi / 2

    def oriented(self, env_index: int, state: State) -> State:
        """state, its tile turned half a turn about its face's normal if
        env_index's episode takes it so."""
        if not self.flipped[env_index]:
            return state
        return replace(state, tile_rot=state.tile_rot * END_FOR_END)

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
                        moves = self.moves[e] = episode.send(
                            self.oriented(e, observe(e))
                        )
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

        draws = rng.spawn(1)[0] if self.vary else None
        detours = rng.spawn(1)[0] if self.detours else None
        for attempt in range(PICK_TRIES):
            pick = Pick(detours=None if attempt else detours)
            if draws is not None:
                pick.off_fixed_jaw = draws.uniform(*TILE_OFF_FIXED_JAW_RANGE)
                pick.hover = draws.uniform(*PICK_HOVER_RANGE)
                pick.speed = draws.uniform(*APPROACH_SPEED_RANGE)
            moves = self.stand_grasp(rng, state, self.pad_clear, lift=True, pick=pick)
            if moves is None and self.either_end_up and not attempt:
                # The end turned_back chose is out of reach: the other may
                # not be, 2 of 40 targets past 0.24 m of the pan axis.
                other = replace(state, tile_rot=state.tile_rot * END_FOR_END)
                moves = self.stand_grasp(
                    rng, other, self.pad_clear, lift=True, pick=pick
                )
                if moves is not None:
                    self.flipped[env_index] = not self.flipped[env_index]
                    state = other
            # Against where the closed jaws hold the tile, pushed onto the
            # fixed jaw however far off it the jaws opened.
            point, stood = self.held, True
            if moves is None:
                # Not varied: the set-down and regrasps it leads to are not.
                pick = Pick(detours=pick.detours)
                moves = self.any_grasp(rng, state, self.pad_clear, pick=pick)
                point, stood = self.tray_point, False
            if moves is None:
                return stop("no grasp off the pad")
            if not attempt:
                self.picks[env_index] = pick
                if self.start_still_steps:
                    still = hold(state.q, self.start_still_steps / CONTROL_HZ)
                    moves = Moves.join([("start", still), (None, moves)])
            state = yield moves
            if np.linalg.norm(self.in_hand(state) - point) < GRASP_TOLERANCE:
                break
            let_go = self.let_go(goal())
            if let_go is None:
                return stop("cannot rise off a missed tile")
            state = yield let_go
        else:
            return stop("the tile keeps slipping out of the jaws")
        if stood:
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
        yield from self.after_stand(env_index, rng, state, goal())

    def after_stand(
        self, env_index: int, rng: np.random.Generator, state: State, goal: np.ndarray
    ) -> Generator[Moves, State, None]:
        """The episode's segments once the tile is tipped up and held
        leaning STAND_TILT, planned from state, the arm's goal at goal, as
        episode's: by default, let go of it, turn clear of it and rest. A
        policy chaining a task onto the stand overrides it, and may yield
        from self.leave(state, goal, then), then a move of its own from
        self.cleared(goal, self.parted_rad(state)) in place of the rest; a
        failure is set in self.failures[env_index] before returning."""
        cleared = self.cleared(goal, self.parted_rad(state))
        home = Moves.join([("home", self.free(cleared, REST, REST[-1]))])
        yield from self.leave(state, goal, home)

    def stand_grasp(
        self,
        rng: np.random.Generator,
        state: State,
        clear: Clear,
        lift: bool,
        pick: Pick | None = None,
    ) -> Moves | None:
        """Approach, grasp along the tile's +x straight down and, if lift,
        lift; None if no grasp's line holds. A pick off the pad goes as pick
        says, which records how it went."""
        x = state.tile_rot[:, 0]
        rotation = top_down(yaw_of(x))[0]
        start = state.q.copy()
        start[-1] = GRIPPER_OPEN
        held, length = self.held, PICK_HOVER
        if pick is not None:
            held = held_center(self.layout, self.kinematics, pick.off_fixed_jaw)
            length = line_length(pick.hover)
        top = state.tile_pos + [0.0, 0.0, length]
        up = None
        for q in self.poses(held, state.tile_pos, rotation, start, rng, clear):
            up = self.line(held, q, segment(state.tile_pos, top), rotation, clear)
            if up is not None:
                break
        if up is None:
            return None
        if pick is not None:
            pick.grasp_point, pick.grasp_tilt, pick.stand_grasp = held, 0.0, True
        across = np.array([x[0], x[1], 0.0]) / math.hypot(x[0], x[1])
        return self.grasp_moves(state.q, up, lift, pick, held, 0.0, across, clear)

    def any_grasp(
        self,
        rng: np.random.Generator,
        state: State,
        clear: Clear,
        tilts: tuple[float, ...] | np.ndarray = TILTS,
        pick: Pick | None = None,
    ) -> Moves | None:
        """The tray policy's grasp: the least lean of tilts whose line back
        along the fingers holds, the jaws either way round, the wrist
        camera up first; approach, grasp and lift. None if none holds. A
        pick off the pad goes as pick says, which records how it went."""
        k = self.kinematics
        x = state.tile_rot[:, 0].copy()
        x[2] = 0.0
        across = x / np.linalg.norm(x)
        start = state.q.copy()
        start[-1] = GRIPPER_OPEN
        targets = np.tile(state.tile_pos, (SEEDS, 1))
        point, length = self.tray_point, PICK_HOVER
        if pick is not None:
            point = grasp(self.layout, k, pick.off_fixed_jaw).point
            length = line_length(pick.hover)
        for tilt in tilts:
            for flip in (False, True):
                starts = k.random_starts(rng, SEEDS)
                starts[0] = start
                starts[:, -1] = GRIPPER_OPEN
                q, rotations, ok = k.solve_tilted(
                    point,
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
                    back = state.tile_pos - length * fingers
                    up = self.line(
                        point,
                        q[i],
                        segment(state.tile_pos, back),
                        rotations[i],
                        clear,
                    )
                    if up is not None:
                        if pick is not None:
                            pick.grasp_point, pick.grasp_tilt = point, float(tilt)
                        return self.grasp_moves(
                            state.q, up, True, pick, point, float(tilt), across, clear
                        )
        return None

    def grasp_moves(
        self,
        start: np.ndarray,
        up: np.ndarray,
        lift: bool,
        pick: Pick | None = None,
        point: np.ndarray | None = None,
        tilt: float = 0.0,
        across: np.ndarray | None = None,
        clear: Clear | None = None,
    ) -> Moves:
        """Approach the line up's top, come down it, close and, if lift,
        go back up it. A pick off the pad comes down from pick's hover at
        its speed, approached off the hover on a detour if it has one: the
        detour holds point, in the gripper's frame, the fingers leaning
        tilt, the jaws across across, clear; the lift ends PICK_HOVER up.
        A varying policy blends the approach into the descent."""
        speed = APPROACH_SPEED
        if pick is not None:
            # The line's points lie LINE_STEP apart, as line_length has it.
            down = up[: round(pick.hover / LINE_STEP) + 1][::-1].copy()
            pick.hover = (len(down) - 1) * LINE_STEP
            up = up[: round(PICK_HOVER / LINE_STEP) + 1]
            speed = pick.speed
        else:
            down = up[::-1].copy()
        down[:, -1] = GRIPPER_OPEN
        goal, descent = down[0], down
        if pick is not None and pick.detours is not None:
            assert point is not None and across is not None and clear is not None
            origin, rotation = self.kinematics.gripper_pose(down[:1])
            at = origin[0] + rotation[0].apply(point)
            out = detour(
                self.kinematics,
                clear,
                pick.detours,
                PICK_DETOUR_P,
                PICK_PUSHES,
                point,
                down[0],
                at,
                tilt,
                across,
            )
            if out is not None:
                path, pick.detour = out
                # Back through the hover and on down in one move: the way
                # out reversed, then the descent.
                goal, descent = path[-1], np.concatenate([path[::-1], down[1:]])
        approach = self.free(start, goal, GRIPPER_OPEN)
        descend = self.straight(descent, GRIPPER_OPEN, speed)
        close = hold(np.r_[down[-1, :-1], GRIPPER_OPEN], CLOSE_S, GRIPPER_CLOSED)
        closed = np.r_[down[-1, :-1], GRIPPER_CLOSED]
        parts = [
            *self.blended(("approach", approach), ("descend", descend)),
            ("close", close),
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
                        *self.blended(
                            ("carry", self.free(goal, path[0], GRIPPER_CLOSED)),
                            ("lay down", self.straight(path, GRIPPER_CLOSED)),
                        ),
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
                *self.blended(
                    ("carry", self.free(goal, down[0], GRIPPER_CLOSED)),
                    ("lower", self.straight(down, GRIPPER_CLOSED)),
                ),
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

    def parted_rad(self, state: State) -> float:
        """How far the jaws part to let the tipped-up tile go [rad], from
        state, the tile held: RELEASE_SPARE past where they stopped on it,
        GRIPPER_RELEASE at least."""
        return max(GRIPPER_RELEASE, float(state.q[-1]) + RELEASE_SPARE)

    def leave(
        self, state: State, goal: np.ndarray, then: Moves
    ) -> Generator[Moves, State, State]:
        """From goal, the tile tipped up in the jaws as state has it, part
        them to parted_rad(state) and wait for the tile to rock onto its
        end; if it has not, step SIDE_STEP off the fixed jaw and wait
        again. Then turn to the zero pose, cleared(goal, parted_rad(state)),
        the fingers going out and up over the tile, and on to then, which
        starts there, its parts named as they are. Segments as episode's;
        returns the state as then ends."""
        width = self.parted_rad(state)
        held = np.r_[goal[:-1], GRIPPER_CLOSED]
        parted = np.r_[goal[:-1], width]
        settle = VARY_SETTLE_S if self.vary else SETTLE_S
        state = yield Moves.join(
            [
                ("release", hold(held, RELEASE_S, width)),
                ("settle", hold(parted, settle)),
            ]
        )
        if self.lean_of(state) > STOOD_LEAN:
            step = self.side_step(parted)
            if step is not None:
                state = yield Moves.join(
                    [
                        ("side step", self.timed(step, SIDE_STEP_S)),
                        ("settle", hold(step[-1], settle)),
                    ]
                )
                parted = step[-1]
        to_zero = self.free(parted, self.cleared(goal, width), width)
        return (yield Moves.join(self.blended(("to zero", to_zero), (None, then))))

    def side_step(self, parted: np.ndarray) -> np.ndarray | None:
        """Poses, (n, joints), moving the hand SIDE_STEP along the gripper's
        -x from parted, off the fixed jaw, the fingers tilted and turned
        across as they are (solve_tilted: the arm has five joints, so its
        plane follows the hand); None if the line does not hold."""
        k = self.kinematics
        origin, turned = k.gripper_pose(parted[None].astype(np.float32))
        x = turned[0].apply(np.array([1.0, 0.0, 0.0]))
        z = turned[0].apply(UP)
        tilt = np.array([math.acos(float(np.clip(z[2], -1.0, 1.0)))])
        path = [parted.astype(np.float32)]
        for target in segment(origin[0], origin[0] - SIDE_STEP * x, SIDE_STEP / 3):
            q, _, ok = k.solve_tilted(
                np.zeros(3), target[None], tilt, x[None], path[-1][None]
            )
            q[0, -1] = parted[-1]
            if not (
                ok[0]
                and self.board_clear(q)[0]
                and np.abs(q[0, :-1] - path[-1][:-1]).max() < BRANCH_JUMP_RAD
            ):
                return None
            path.append(q[0])
        return np.array(path)

    def cleared(self, goal: np.ndarray, width: float = GRIPPER_RELEASE) -> np.ndarray:
        """(joints,): where leave turns the arm from goal, clear of the
        standing tile: the zero pose, panned as at goal, the jaws parted to
        width, leave's parted_rad."""
        return np.r_[goal[0], np.zeros(len(REST) - 2), width]

    def blended(
        self, first: tuple[str | None, Moves], then: tuple[str | None, Moves]
    ) -> list[tuple[str | None, Moves]]:
        """Two moves, then starting where first ends, for Moves.join: one
        after the other, or, varying, blended into one."""
        if not self.vary:
            return [first, then]
        return [(None, Moves.blend(Moves.join([first]), Moves.join([then])))]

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

    def straight(
        self, path: np.ndarray, gripper: float, speed: float = APPROACH_SPEED
    ) -> Moves:
        """Along path, a straight line, its gripper held at gripper, no
        joint faster than the free moves and speed on average; as the tray
        policy's."""
        path = path.astype(float)
        path[:, -1] = gripper
        steps = max(
            steps_for(path, self.peak_speed, CONTROL_HZ),
            math.ceil(LINE_STEP * (len(path) - 1) / speed * CONTROL_HZ),
        )
        return Moves(*min_jerk(path, steps, CONTROL_HZ))

    def timed(self, path: np.ndarray, seconds: float) -> Moves:
        """Along path over seconds, on a minimum-jerk profile."""
        steps = max(2, round(seconds * CONTROL_HZ))
        return Moves(*min_jerk(path.astype(float), steps, CONTROL_HZ))
