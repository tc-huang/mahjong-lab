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

"""The rack tasks' scripted policies, RackPolicy for the Rack tasks and
StandRackPolicy, which stands the tile up first, for the StandRack ones:
take the tile standing at the stand spot from above and set it in the
rack, glyph toward front_cam, against the stop; adapted from v0's
RackPolicy._into_rack (archive/v0/src/env/lightbox/newton/rack.py) onto
the stand policy's tools, which RackingPolicy, the two's base, holds them
with.

Two segments, each planned from the env's state as the one before ends:

1. Pick: fingers straight down over the standing tile, the jaws closing
   across its thickness, the fixed jaw on its face and the moving one
   behind it (v0's grasp: a jaw beside the tile would sit between it and a
   neighbor in the rack). The jaws hold the top GRIP_DEPTH of the tile, so
   the fingertips, 2 GRIP_DEPTH below its top, clear the rack's walls once
   it is down. The fixed jaw comes down FIXED_JAW_GAP in front of the face:
   nearer, it caught the tile's top edge on v0; farther, the closing moving
   jaw tipped the standing tile over toward the arm first. Down from
   PICK_HOVER straight above the grasp, the jaws close slowly (CLOSE_S),
   and the tile rises PICK_HOVER.
2. Into the rack: from where the tile actually sits in the hand, turned
   about the vertical so its face points along the scene's +x, toward
   front_cam: carried to PLACE_HOVER over the slot against the stop, set
   down upright with its front bottom edge at the lip's clearance,
   SLIDE_IN short of the stop, slid SLIDE_IN + SLIDE_PRESS toward it at
   SLIDE_SPEED, the tile still held, and let go slowly over RELEASE_S, so
   that it tips back onto the back wall with the moving jaw; the hand then
   rises PLACE_HOVER and rests.

Sliding takes up the error along the groove, which has no lead-in: the
stop leaves -1 to 2 mm, and the tile sits in the hand a few millimeters
off where it was meant to. Across the groove the walls' 2 mm clearance and
1.5 mm lead-ins catch a tile set down off by as much. The tile is slid in
the hand, not pushed: v0 pushed with the closed jaws' outer face, and
MuJoCo's convex hull of a jaw, flaring about 20 degrees upward, met the
tile's top edge and rolled it over the stop.

The mechanisms of the tray policy's best demonstrations
(scripted.tray_policy) apply, each an option. A detouring policy
approaches the pick's hover off it on PICK_DETOUR_P of episodes and the
place's on PLACE_DETOUR_P, by PICK_PUSHES and PLACE_PUSHES
(scripted.moves), and comes back through it without stopping. A varying policy
draws the pick's hover (PICK_HOVER_RANGE) and descent speed
(APPROACH_SPEED_RANGE), how far in front of the face the fixed jaw comes
down (FIXED_JAW_GAP_RANGE) and how far short of the stop the tile is set
down (SLIDE_IN_RANGE), and blends consecutive moves (Moves.blend), the
closed jaws rising at once. Both draw from streams of their own, spawned
from the episode's, so a seed plans the same moves without them. A policy
made to start still holds the arm where it starts first. Points are in the
arm's frame.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import Layout, Rack, Vec2, Vec3
from mahjong_lab.scripted.grasp import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PICK_HOVER,
    PLACE_HOVER,
    grasp,
)
from mahjong_lab.scripted.kinematics import ArmKinematics, top_down
from mahjong_lab.scripted.moves import (
    APPROACH_SPEED,
    APPROACH_SPEED_RANGE,
    GRIP_S,
    LIFTED_S,
    PICK_DETOUR_P,
    PICK_HOVER_RANGE,
    PICK_PUSHES,
    PLACE_DETOUR_P,
    PLACE_PUSHES,
    Moves,
    detour,
    hold,
)
from mahjong_lab.scripted.planning import LINE_STEP
from mahjong_lab.scripted.policy import REST
from mahjong_lab.scripted.stand_policy import (
    StandPolicy,
    State,
    segment,
    yaw_of,
)
from mahjong_lab.scripted.trajectory import min_jerk
from mahjong_lab.tasks.common.spec import CONTROL_HZ

GRIP_DEPTH = 0.007
"""v0's: how far below the tile's top the jaws' pads hold it; the
fingertips reach as far again below, 15 mm above the rack's floor once the
tile is down, over its 12 mm back wall and 5 mm lip."""
CLOSE_S = 0.8
"""How long the jaws take to close on the standing tile: twice the tray
policy's (scripted.moves). Closing at the tray's pace, the moving jaw
struck the tile hard enough to lift and roll it in the hand about the
jaws' axis; let go in the rack rolled, it rights itself away from the
stop."""
FIXED_JAW_GAP = 0.001
"""v0's: how far in front of the standing tile's face the fixed jaw comes
down."""
FIXED_JAW_GAP_RANGE = (0.001, 0.004)
"""Of a varying policy, the same drawn per pick. The tray policy draws its
tile off the fixed jaw from 5 to 10 mm, but a standing tile is not a flat
one: closing on it from that far, the moving jaw tips it over toward the
fixed jaw before squeezing it."""
SET_DOWN_GAP = 0.001
"""v0's: the lowest corner's height above the groove's floor as the tile
is set down."""
SLIDE_IN = 0.004
"""v0's: how far short of the stop the tile is set down."""
SLIDE_IN_RANGE = (0.005, 0.010)
"""Of a varying policy, the same drawn per place. Set down SLIDE_IN short
every time, the demonstrations slide alike, and a learned policy may slide
by rote rather than to the stop it sees. Drawn farther out than SLIDE_IN,
not around it: a learned policy sets the tile down off by a few
millimeters, as the hand holds it, and set down on the stop it fails,
where set down farther it slides a little longer."""
SLIDE_PRESS = 0.001
"""v0's: how far past touching the stop the slide aims, so the servos,
which stop short of their goals, still bring the tile against it."""
SLIDE_SPEED = 0.01
"""v0's [m/s]."""
RELEASE_S = 0.8
"""v0's RELEASE_TIME: the jaws open slowly, so the tile, tipping back
about 5 mm at its top toward the moving jaw, leans back with it."""
RELEASED_S = 0.3
"""v0's: how long the opened jaws hold still before they rise; within the
tray policy's 9 still steps."""


@dataclass(frozen=True)
class Groove:
    """The rack's groove, as the place needs it: v0's Rack, from the
    rack's groove in its own frame (layout.Rack) and its pose in the arm's.

    In the rack's frame the origin is under its middle, +x runs from the
    front lip to the back wall, the groove along y, the stop at +y."""

    pos: np.ndarray
    """(3,): the rack's frame origin, in the arm's frame."""
    rot: np.ndarray
    """(3, 3): the rack's frame in the arm's."""
    rack: Rack
    tile_size: Vec3
    """layout.json's: width (x), height (y) and thickness (z)."""

    @property
    def to_stop(self) -> np.ndarray:
        """(3,): along the groove toward the stop, in the arm's frame."""
        return self.rot[:, 1]

    def floor_z(self, x: float) -> float:
        """The floor's height at the rack's x."""
        (x0, z0), (ax, az) = self.rack.floor_origin_xz, self.rack.floor_along_xz
        return z0 + (x - x0) * az / ax

    def set_down(self, tile_rot: np.ndarray, left_y: float) -> np.ndarray:
        """(3,): where a tile turned tile_rot, (3, 3) in the arm's frame,
        is set down in the groove, in the arm's frame: its +y-most corner at
        the rack's left_y, its front bottom edge at the lip's clearance, its
        lowest corner SET_DOWN_GAP above the floor. v0's Rack.set_down."""
        rot = self.rot.T @ tile_rot
        half = np.array(self.tile_size) / 2
        signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
        corners = (rot @ (half * signs).T).T
        front = (
            self.rack.floor_origin_xz[0]
            + self.rack.clearance * self.rack.floor_along_xz[0]
        )
        x = front - corners[:, 0].min()
        z = max(
            self.floor_z(x + c[0]) + SET_DOWN_GAP - c[2] for c in corners if c[2] < 0
        )
        local = np.array([x, left_y - corners[:, 1].max(), z])
        return self.pos + self.rot @ local


def groove(layout: Layout) -> Groove:
    """The rack's groove where layout.json puts the rack, in the arm's
    frame."""
    rack = layout.rack
    return Groove(
        pos=np.array(rack.pose.pos) - np.array(layout.arm.pos),
        rot=Rotation.from_quat(rack.pose.rot).as_matrix(),
        rack=rack,
        tile_size=layout.tile_size,
    )


def rack_held_center(
    layout: Layout, kinematics: ArmKinematics, gap: float
) -> np.ndarray:
    """(3,): where the rack grasp holds a standing tile's center, in the
    gripper's frame: across its thickness, its face gap off the fixed jaw's
    inner face, its top 2 GRIP_DEPTH above the fingertips."""
    inner = grasp(layout, kinematics).fixed_jaw_inner_x
    _, length, thickness = layout.tile_size
    return np.array(
        [
            inner + gap + thickness / 2,
            0.0,
            kinematics.tip[2] + 2 * GRIP_DEPTH - length / 2,
        ]
    )


@dataclass
class RackDraws:
    """What a detouring or varying policy drew for an episode, as recorded."""

    pick_detour: np.ndarray | None = None
    """(4,): how far off the pick's hover the approach went, (3,) [m], and
    how far wrist_roll turned [rad]; None if it went straight to it."""
    hover: float = PICK_HOVER
    approach_speed: float = APPROACH_SPEED
    fixed_jaw_gap: float = FIXED_JAW_GAP
    slide_in: float = SLIDE_IN


class RackingPolicy(StandPolicy):
    """What the rack tasks' policies share: the groove, the rack grasp,
    what each episode drew, and the segments that take a standing tile into
    the rack (racking), on the stand policy's tools. RackPolicy starts its
    episodes at them; StandRackPolicy stands the tile up first."""

    start_standing: bool
    """Whether the policy's tasks start with the tile standing at the stand
    spot (RackSpec.start_standing)."""

    def __init__(
        self,
        layout: Layout,
        spot_from_pan: Vec2,
        num_envs: int,
        coulomb: bool,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
        rack: Groove | None = None,
        either_end_up: bool = False,
    ):
        """detour, vary, start_still_steps: as the tray policy's. rack: the
        groove, by default where layout.json puts the rack. either_end_up:
        as the stand policy's."""
        super().__init__(
            layout,
            spot_from_pan,
            num_envs,
            coulomb,
            detour,
            vary,
            start_still_steps,
            either_end_up,
        )
        self.groove = groove(layout) if rack is None else rack
        self.draws: list[RackDraws] = [RackDraws() for _ in range(num_envs)]

    def start(self, env_index: int, rng: np.random.Generator, state: State) -> None:
        """As StandPolicy's, the episode's draws cleared first."""
        self.draws[env_index] = RackDraws()
        super().start(env_index, rng, state)

    def racking(
        self,
        env_index: int,
        rng: np.random.Generator,
        state: State,
        start: np.ndarray,
        still: int,
    ) -> Generator[Moves, State, None]:
        """The rack's segments, from the arm's goal start, holding it still
        steps first: the pick of the standing tile, then the place."""
        draws = self.draws[env_index]
        sub = rng.spawn(1)[0] if self.vary else None
        detours = rng.spawn(1)[0] if self.detours else None
        if sub is not None:
            draws.hover = float(sub.uniform(*PICK_HOVER_RANGE))
            draws.approach_speed = float(sub.uniform(*APPROACH_SPEED_RANGE))
            draws.fixed_jaw_gap = float(sub.uniform(*FIXED_JAW_GAP_RANGE))
            draws.slide_in = float(sub.uniform(*SLIDE_IN_RANGE))
        moves = self.pick_standing(rng, detours, draws, state, start, still)
        if moves is None:
            return self.stop(env_index, "no grasp of the standing tile")
        state = yield moves
        moves = self.into_rack(
            rng, detours, state, self.goal[env_index].copy(), draws.slide_in
        )
        if moves is None:
            return self.stop(env_index, "no place in the rack")
        yield moves

    def pick_standing(
        self,
        rng: np.random.Generator,
        detours: np.random.Generator | None,
        draws: RackDraws,
        state: State,
        from_q: np.ndarray,
        still: int,
    ) -> Moves | None:
        """From the goal from_q: approach the hover over the standing tile,
        come down, close and lift; None if no grasp's line holds."""
        held = rack_held_center(self.layout, self.kinematics, draws.fixed_jaw_gap)
        face = state.tile_rot[:, 2]
        # The gripper's x, the way the moving jaw opens, away from the face:
        # the fixed jaw, on the gripper's -x side of the tile, on the face.
        yaw = yaw_of(-face)
        rotation = top_down(yaw)[0]
        start = from_q.copy()
        start[-1] = GRIPPER_OPEN
        steps = math.ceil(round(max(draws.hover, PICK_HOVER) / LINE_STEP, 6))
        length = steps * LINE_STEP
        top = state.tile_pos + [0.0, 0.0, length]
        up = None
        for q in self.poses(
            held, state.tile_pos, rotation, start, rng, self.board_clear
        ):
            up = self.line(
                held, q, segment(state.tile_pos, top), rotation, self.board_clear
            )
            if up is not None:
                break
        if up is None:
            return None
        spacing = length / (len(up) - 1)
        down = up[: round(draws.hover / spacing) + 1][::-1].copy()
        lift = up[: round(PICK_HOVER / spacing) + 1]
        goal, descent = down[0], down
        if detours is not None:
            across = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            out = detour(
                self.kinematics,
                self.board_clear,
                detours,
                PICK_DETOUR_P,
                PICK_PUSHES,
                held,
                down[0],
                state.tile_pos + [0.0, 0.0, draws.hover],
                0.0,
                across,
            )
            if out is not None:
                path, draws.pick_detour = out
                goal, descent = path[-1], np.concatenate([path[::-1], down[1:]])
        approach = self.free(from_q, goal, GRIPPER_OPEN)
        descend = self.straight(descent, GRIPPER_OPEN, draws.approach_speed)
        close = hold(np.r_[down[-1, :-1], GRIPPER_OPEN], CLOSE_S, GRIPPER_CLOSED)
        rise = self.straight(lift, GRIPPER_CLOSED)
        risen = hold(np.r_[lift[-1, :-1], GRIPPER_CLOSED], LIFTED_S)
        parts: list[tuple[str | None, Moves]] = []
        if still:
            parts.append(("start", hold(from_q, still / CONTROL_HZ)))
        if self.vary:
            parts += [
                (
                    None,
                    Moves.blend(
                        Moves.join([("approach", approach)]),
                        Moves.join([("descend", descend)]),
                    ),
                ),
                ("close", close),
            ]
        else:
            grip = hold(np.r_[down[-1, :-1], GRIPPER_CLOSED], GRIP_S)
            parts += [
                ("approach", approach),
                ("descend", descend),
                ("close", close),
                ("grip", grip),
            ]
        parts += [("lift", rise), ("lifted", risen)]
        return Moves.join(parts)

    def into_rack(
        self,
        rng: np.random.Generator,
        detours: np.random.Generator | None,
        state: State,
        goal: np.ndarray,
        slide_in: float = SLIDE_IN,
    ) -> Moves | None:
        """From goal, the lift's end: carry the tile, from where it sits in
        the hand, over the slot against the stop, turned to face +x; set it
        down slide_in short of the stop, slide it to the stop, let go, rise
        and rest. None if no place's line holds."""
        held = self.in_hand(state)
        hand = self.hand_of(state)
        # Fingers down, the gripper's rotation is a turn about +z: the
        # face's horizontal heading in the hand plus the turn is the scene's
        # +x, 0.
        yaw = -math.atan2(hand[1, 2], hand[0, 2])
        rotation = top_down(yaw)[0]
        tile_rot = Rotation.from_quat(rotation).as_matrix() @ hand
        stop = self.groove.rack.stop_face_y
        seated = self.groove.set_down(tile_rot, stop - slide_in)
        above = seated + [0.0, 0.0, PLACE_HOVER]
        slid = seated + self.groove.to_stop * (slide_in + SLIDE_PRESS)
        for q in self.poses(held, above, rotation, goal, rng, self.board_clear):
            down = self.line(
                held, q, segment(above, seated), rotation, self.board_clear
            )
            if down is None:
                continue
            slide = self.line(
                held, down[-1], segment(seated, slid), rotation, self.board_clear
            )
            if slide is None:
                continue
            opened = np.r_[slide[-1, :-1], GRIPPER_OPEN]
            origin, turned = self.kinematics.gripper_pose(
                opened[None].astype(np.float32)
            )
            here = origin[0] + turned[0].apply(held)
            up = self.line(
                held,
                opened,
                segment(here, here + [0.0, 0.0, PLACE_HOVER]),
                rotation,
                self.board_clear,
            )
            if up is None:
                continue
            return self.place_moves(detours, held, above, goal, down, slide, up, yaw)
        return None

    def place_moves(
        self,
        detours: np.random.Generator | None,
        held: np.ndarray,
        above: np.ndarray,
        goal: np.ndarray,
        down: np.ndarray,
        slide: np.ndarray,
        up: np.ndarray,
        yaw: float,
    ) -> Moves:
        """The place's moves along the lines planned."""
        hover, lowering = down[0], down
        if detours is not None:
            out = detour(
                self.kinematics,
                self.board_clear,
                detours,
                PLACE_DETOUR_P,
                PLACE_PUSHES,
                held,
                down[0],
                above,
                0.0,
                np.array([math.cos(yaw), math.sin(yaw), 0.0]),
            )
            if out is not None:
                path, _ = out
                hover, lowering = path[-1], np.concatenate([path[::-1], down[1:]])
        transfer = self.free(goal, hover, GRIPPER_CLOSED)
        lower = self.straight(lowering, GRIPPER_CLOSED)
        steps = max(
            2, math.ceil(LINE_STEP * (len(slide) - 1) / SLIDE_SPEED * CONTROL_HZ)
        )
        slide_moves = Moves(*min_jerk(slide.astype(float), steps, CONTROL_HZ))
        release = hold(np.r_[slide[-1, :-1], GRIPPER_CLOSED], RELEASE_S, GRIPPER_OPEN)
        released = hold(np.r_[slide[-1, :-1], GRIPPER_OPEN], RELEASED_S)
        rise = self.straight(up, GRIPPER_OPEN)
        home = self.free(up[-1], REST, REST[-1])
        if self.vary:
            return Moves.join(
                [
                    (
                        None,
                        Moves.blend(
                            Moves.blend(
                                Moves.join([("transfer", transfer)]),
                                Moves.join([("lower", lower)]),
                            ),
                            Moves.join([("slide", slide_moves)]),
                        ),
                    ),
                    ("release", release),
                    ("released", released),
                    (
                        None,
                        Moves.blend(
                            Moves.join([("rise", rise)]), Moves.join([("home", home)])
                        ),
                    ),
                ]
            )
        return Moves.join(
            [
                ("transfer", transfer),
                ("lower", lower),
                ("slide", slide_moves),
                ("release", release),
                ("released", released),
                ("rise", rise),
                ("home", home),
            ]
        )


class RackPolicy(RackingPolicy):
    """The Rack tasks' policy: its episodes start with the tile standing at
    the stand spot, and take it into the rack."""

    start_standing = True

    def episode(
        self, env_index: int, rng: np.random.Generator, state: State
    ) -> Generator[Moves, State, None]:
        """The rack's segments, from the tile standing (racking)."""
        start = state.q.copy()
        yield from self.racking(env_index, rng, state, start, self.start_still_steps)


class StandRackPolicy(RackingPolicy):
    """The StandRack tasks' policy: the stand policy's episode, the tile
    face up on the pad stood up, then taken into the rack."""

    start_standing = False

    def after_stand(
        self, env_index: int, rng: np.random.Generator, state: State, goal: np.ndarray
    ) -> Generator[Moves, State, None]:
        """Let go of the tipped-up tile and turn clear of it as the stand
        policy does, then take it into the rack from there: the way over to
        it gives the tile the time to rock onto its end."""
        cleared = self.cleared(goal, self.parted_rad(state))
        state = yield from self.leave(
            state, goal, Moves.join([("cleared", hold(cleared, 0))])
        )
        yield from self.racking(env_index, rng, state, self.goal[env_index].copy(), 0)
