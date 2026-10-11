"""The scripted policy of the tray tasks, which demonstrates them, adapted
from v0's pick_place (src/env/lightbox/newton/pick_place.py) onto the reach
policy's tools.

An episode is planned twice. As it starts: from where the arm starts, a
free move to PICK_HOVER back along the fingers from the target with the
jaws opening, straight in along them to grasp it (scripted.grasp), the
jaws closing, and straight back out. Near the arm the fingers point
straight down; farther out, they lean outward by the least of
scripted.grasp's TILTS that grasps the tile. Once lifted, from where the
tile actually sits in the hand, as the jaws push it against the fixed one:
a free move to PLACE_HOVER above the pocket, the tile's long side along the
pocket's, straight down until it rests on the floor, the jaws opening, and
straight up again.

Each pose is chosen among the IK's solutions, the least lean first, and at
each lean the wrist camera, on the gripper's +y side, up, or facing away
from the pan axis when straight down (v0's policy found it hitting the
shoulder's housing over the tray otherwise), before the other way round;
only those that scripted.grasp.Clear passes and whose straight line holds
and passes too, the nearest in joint space first. Moves switch on time; free moves peak at
the reach policy's speed, straight ones near the tiles average
APPROACH_SPEED. The goals carry the servo feedforward. It runs on the arm's
own Newton and MuJoCo models. Points are in the arm's frame.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from env.mahjong.layout import Layout
from env.mahjong.scripted.feedforward import ServoFeedforward
from env.mahjong.scripted.grasp import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PICK_HOVER,
    PLACE_HOVER,
    TILTS,
    Clear,
    Grasp,
    grasp,
)
from env.mahjong.scripted.kinematics import SEEDS, ArmKinematics
from env.mahjong.scripted.reach_policy import JUMP_RAD, SPEED_FRACTION
from env.mahjong.scripted.trajectory import held_direction, min_jerk, steps_for
from env.mahjong.tasks.reach.spec import CONTROL_HZ

APPROACH_SPEED = 0.05
"""v0's [m/s]: the mean speed of a straight move near the tiles."""
CLOSE_S = 0.4
"""v0's: how long the jaws take to close on the tile."""
GRIP_S = 0.2
"""v0's: how long the closed jaws hold still before the lift."""
LIFTED_S = 0.3
"""How long the lifted tile is held still before the place is planned, as
v0's 0.2 s after the lift, rounded up for the tile to stop swinging."""
SETTLE_S = 0.2
"""v0's: how long the tile rests on the pocket's floor before the jaws open."""
RELEASE_S = 0.3
"""v0's: how long the jaws take to open."""
RELEASED_S = 0.3
"""v0's: how long the open jaws hold still before they leave."""
POCKET_RELEASE = 0.13
"""v0's [rad]: how far the jaws open in the pocket. 0.10 left the tile, turned
in the pocket's clearance, wedged between the fingertips, which carried it
out; 0.12 and 0.14 both let go; past about 0.15 the moving jaw would reach
the finger relief's back wall."""
RELEASE_GAP = -0.0015
"""v0's: how far below where the tile sits seated the place aims, so the
servos, which stop short of their goals by up to their friction over kp,
press it onto the floor."""
LINE_STEP = 0.001
"""As the reach policy's descent: the task's tolerances' resolution."""
DISTINCT_RAD = 0.01
"""How far apart two poses' joints have to be [rad] for both lines to be
tried: SEEDS starts land on a few configurations, each many times over, and
where one line fails its near copies fail too, each after solving its points
one by one."""


@dataclass
class Moves:
    """Joint-space samples, one per control step, (steps, joints) each."""

    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    phases: tuple[tuple[str, int], ...] = ()
    """Each named part's name and the step it ends before."""

    @staticmethod
    def join(parts: list[tuple[str, "Moves"]]) -> "Moves":
        ends = np.cumsum([len(m.q) for _, m in parts])
        return Moves(
            q=np.concatenate([m.q for _, m in parts]),
            qd=np.concatenate([m.qd for _, m in parts]),
            qdd=np.concatenate([m.qdd for _, m in parts]),
            phases=tuple(
                (name, int(end)) for (name, _), end in zip(parts, ends, strict=True)
            ),
        )


@dataclass
class TrayPlan:
    pick: Moves
    grasp_rotation: np.ndarray
    """(4,): the gripper's rotation at the grasp, (x, y, z, w)."""
    grasp_tilt: float
    """How far the fingers lean from straight down at the grasp [rad]."""
    place: Moves | None = None
    place_rotation: np.ndarray | None = None
    lifted: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """(joints,): where the pick leaves the arm, the tile in its hand."""

    def phase(self, step: int) -> str:
        """The name of the part of the plan step falls in."""
        moves = [self.pick] + ([self.place] if self.place is not None else [])
        for m in moves:
            for name, end in m.phases:
                if step < end:
                    return name
            step -= len(m.q)
        return "after"

    def at(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the arm is to be at the end of step, how fast it moves and
        speeds up; still at the last pose planned after the moves."""
        moves = [self.pick] + ([self.place] if self.place is not None else [])
        for m in moves:
            if step < len(m.q):
                return m.q[step], m.qd[step], m.qdd[step]
            step -= len(m.q)
        last = moves[-1].q[-1]
        return last, np.zeros_like(last), np.zeros_like(last)


def distinct(q: np.ndarray, index: np.ndarray) -> list[int]:
    """Of poses q, (n, joints), the index of each that is DISTINCT_RAD or
    more from every one before it, in order."""
    kept: list[int] = []
    for i in range(len(q)):
        if all(np.abs(q[i] - q[j]).max() >= DISTINCT_RAD for j in kept):
            kept.append(i)
    return [int(index[i]) for i in kept]


def hold(q: np.ndarray, seconds: float, gripper: float | None = None) -> Moves:
    """q held for seconds, the gripper moving to gripper on a minimum-jerk
    profile if given."""
    steps = max(1, round(seconds * CONTROL_HZ))
    path = np.repeat(q[None], 2, axis=0)
    if gripper is not None:
        path[1, -1] = gripper
    return Moves(*min_jerk(path, steps, CONTROL_HZ))


class TrayPolicy:
    def __init__(self, layout: Layout, num_envs: int, coulomb: bool):
        """coulomb: whether the engine running the scene has the servo's
        Coulomb friction, as Newton has and PhysX has not."""
        self.layout = layout
        self.kinematics = ArmKinematics(layout, batch=SEEDS)
        self.hold: Grasp = grasp(layout, self.kinematics)
        self.feedforward = ServoFeedforward(self.kinematics, coulomb)
        self.peak_speed = SPEED_FRACTION * layout.arm_servo.max_velocity
        self.pan = np.array(layout.pan_axis_xy) - np.array(layout.arm.pos[:2])
        tray = layout.tray
        self.seated = (
            np.array(tray.pose.pos)
            - np.array(layout.arm.pos)
            + [0.0, 0.0, tray.seated_tile_center_z + RELEASE_GAP]
        )
        self.clear = Clear(layout, self.kinematics)
        self.plans: list[TrayPlan | None] = [None] * num_envs
        self.rngs: list[np.random.Generator | None] = [None] * num_envs
        """Each environment's episode's stream, the place drawing after the
        pick."""
        self.steps = np.zeros(num_envs, dtype=int)
        self.direction = np.zeros((num_envs, len(self.kinematics.lower)))

    def poses(
        self,
        point: np.ndarray,
        target: np.ndarray,
        tilt: float,
        across: np.ndarray,
        flip: bool,
        start: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Poses, (n, joints), putting point, in the gripper's frame, at
        target, (3,), turned as kinematics.tilted turns it for tilt, across,
        (3,), and flip, that Clear passes, and their rotations, (n, 4);
        solved from SEEDS starts, start first."""
        k = self.kinematics
        starts = k.random_starts(rng, SEEDS)
        starts[0, :-1] = start[:-1]
        q, rotations, ok = k.solve_tilted(
            point,
            np.tile(target, (SEEDS, 1)),
            np.full(SEEDS, tilt),
            np.tile(across, (SEEDS, 1)),
            starts,
            flip=flip,
        )
        ok &= self.clear(q)
        return q[ok], rotations[ok]

    def line(
        self,
        point: np.ndarray,
        q: np.ndarray,
        bottom: np.ndarray,
        offset: np.ndarray,
        rotation: np.ndarray,
    ) -> np.ndarray | None:
        """Poses, (points, joints), from q, which puts point at bottom, along
        the straight line to bottom + offset, (3,), every LINE_STEP, the
        gripper turned to rotation, (4,), all of them clear; None if a point
        fails. All at once from q, else, if a joint turns more than JUMP_RAD
        between neighbors, point by point."""
        k = self.kinematics
        n = max(2, math.ceil(round(np.linalg.norm(offset) / LINE_STEP, 6)) + 1)
        targets = bottom + np.linspace(0.0, 1.0, n)[:, None] * offset
        rotations = np.tile(rotation, (n, 1))
        if n <= SEEDS:
            path = k.solve_pose(
                point,
                np.concatenate([targets, np.repeat(targets[-1:], SEEDS - n, 0)]),
                np.tile(rotation, (SEEDS, 1)),
                np.tile(q, (SEEDS, 1)).astype(np.float32),
            )[:n]
            path[0] = q
            if (
                k.check_pose(point, targets, rotations, path).all()
                and np.abs(np.diff(path, axis=0)).max() <= JUMP_RAD
                and self.clear(path).all()
            ):
                return path
        path = np.zeros((n, len(q)), dtype=np.float32)
        path[0] = q
        for i in range(1, n):
            path[i] = k.solve_pose(
                point, targets[i : i + 1], rotations[i : i + 1], path[i - 1 : i]
            )[0]
            ok = k.check_pose(
                point, targets[i : i + 1], rotations[i : i + 1], path[i : i + 1]
            )[0] and bool(self.clear(path[i : i + 1])[0])
            if not ok:
                return None
        return path

    def choose(
        self,
        point: np.ndarray,
        bottom: np.ndarray,
        options: list[tuple[float, np.ndarray, bool, float]],
        start: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """The lean, the gripper's rotation and the line, (points, joints),
        from bottom: the first of options, each a lean, the tile's x, (3,), a
        flip, and how far the line runs back along the fingers, with a pose
        whose line holds, the nearest in joint space first."""
        for tilt, across, flip, length in options:
            q, rotations = self.poses(point, bottom, tilt, across, flip, start, rng)
            order = np.argsort(np.linalg.norm(q[:, :-1] - start[:-1], axis=1))
            for i in distinct(q[order, :-1], order):
                fingers = -Rotation.from_quat(rotations[i]).apply([0.0, 0.0, 1.0])
                path = self.line(point, q[i], bottom, -length * fingers, rotations[i])
                if path is not None:
                    return tilt, rotations[i], path
        raise RuntimeError(f"no line backs out from {np.round(bottom, 4)}")

    def free(self, start: np.ndarray, goal: np.ndarray, gripper: float) -> Moves:
        """A straight move in joint space, the gripper turning to gripper on
        the same profile."""
        path = np.stack([start, goal])
        path[1, -1] = gripper
        return Moves(
            *min_jerk(path, steps_for(path, self.peak_speed, CONTROL_HZ), CONTROL_HZ)
        )

    def straight(self, path: np.ndarray, gripper: float) -> Moves:
        """Along path, a straight line, its gripper held at gripper, no
        joint faster than the free moves and APPROACH_SPEED on average."""
        path = path.copy()
        path[:, -1] = gripper
        steps = max(
            steps_for(path, self.peak_speed, CONTROL_HZ),
            math.ceil(LINE_STEP * (len(path) - 1) / APPROACH_SPEED * CONTROL_HZ),
        )
        return Moves(*min_jerk(path, steps, CONTROL_HZ))

    def reset(
        self,
        env_index: int,
        rng: np.random.Generator,
        start: np.ndarray,
        center: np.ndarray,
        tile_yaw: float,
    ) -> TrayPlan:
        """Plan the pick of a tile whose center is at center, (3,), turned
        tile_yaw about +z, from the arm's joint positions start."""
        across = np.array([math.cos(tile_yaw), math.sin(tile_yaw), 0.0])
        tilt, rotation, up = self.choose(
            self.hold.point,
            center,
            [(t, across, flip, PICK_HOVER) for t in TILTS for flip in (False, True)],
            start,
            rng,
        )
        down = up[::-1].copy()
        down[:, -1] = GRIPPER_OPEN
        closed = down[-1].copy()
        closed[-1] = GRIPPER_CLOSED
        pick = Moves.join(
            [
                ("approach", self.free(start, down[0], GRIPPER_OPEN)),
                ("descend", self.straight(down, GRIPPER_OPEN)),
                ("close", hold(down[-1], CLOSE_S, GRIPPER_CLOSED)),
                ("grip", hold(closed, GRIP_S)),
                ("lift", self.straight(up, GRIPPER_CLOSED)),
                ("lifted", hold(np.r_[up[-1, :-1], GRIPPER_CLOSED], LIFTED_S)),
            ]
        )
        plan = TrayPlan(
            pick=pick,
            grasp_rotation=rotation,
            grasp_tilt=float(tilt),
            lifted=pick.q[-1].copy(),
        )
        self.plans[env_index] = plan
        self.rngs[env_index] = rng
        self.steps[env_index] = 0
        self.direction[env_index] = 0
        return plan

    def lifted(self, env_index: int) -> bool:
        """Whether env_index has lifted its tile and waits for its place."""
        plan = self.plans[env_index]
        return (
            plan is not None
            and plan.place is None
            and self.steps[env_index] >= len(plan.pick.q)
        )

    def place(
        self, env_index: int, in_hand: np.ndarray, in_hand_yaw: float
    ) -> TrayPlan:
        """Plan the place of the tile env_index holds, its center at
        in_hand, (3,) in the gripper's frame, turned in_hand_yaw from the
        gripper's x about the gripper's z."""
        plan, rng = self.plans[env_index], self.rngs[env_index]
        assert plan is not None and rng is not None
        # The tile's long side, its y, along the pocket's long axis, the
        # tray's x: the tile's x at a quarter turn, either way. Fingers down,
        # the gripper's z is up, so yaws add.
        yaw = math.pi / 2 - in_hand_yaw
        across = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        _, rotation, up = self.choose(
            in_hand,
            self.seated,
            [(0.0, across, flip, PLACE_HOVER) for flip in (False, True)],
            plan.lifted,
            rng,
        )
        down = up[::-1].copy()
        down[:, -1] = GRIPPER_CLOSED
        opened = down[-1].copy()
        opened[-1] = POCKET_RELEASE
        plan.place = Moves.join(
            [
                ("transfer", self.free(plan.lifted, down[0], GRIPPER_CLOSED)),
                ("lower", self.straight(down, GRIPPER_CLOSED)),
                ("settle", hold(down[-1], SETTLE_S)),
                ("release", hold(down[-1], RELEASE_S, POCKET_RELEASE)),
                ("released", hold(opened, RELEASED_S)),
                ("retreat", self.straight(up, POCKET_RELEASE)),
            ]
        )
        plan.place_rotation = rotation
        return plan

    def act(self) -> np.ndarray:
        """Every environment's servo goals for this control step, (envs,
        joints); an environment waiting for its place holds its lift."""
        n, joints = self.direction.shape
        planned = np.zeros((3, n, joints))
        for env, plan in enumerate(self.plans):
            if plan is None:
                raise RuntimeError(f"environment {env} has no plan")
            planned[:, env] = plan.at(self.steps[env])
        self.direction = held_direction(planned[1], self.direction)
        self.steps += 1
        q, qd, qdd = planned
        return self.feedforward(q, qd, qdd, direction=self.direction)
