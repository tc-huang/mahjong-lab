"""The scripted policy of the tray tasks, which demonstrates them, adapted
from v0's pick_place (src/env/lightbox/newton/pick_place.py) onto the reach
policy's tools.

An episode is planned twice. As it starts: from where the arm starts, a
free move to PICK_HOVER above the target with the jaws opening, straight
down to grasp it (scripted.grasp), the jaws closing, and straight up again.
Once lifted, from where the tile actually sits in the hand, as the jaws
push it against the fixed one: a free move to PLACE_HOVER above the pocket,
the tile's long side along the pocket's, straight down until it rests on
the floor, the jaws opening, and straight up again.

Each pose is chosen among the IK's solutions for both ways the jaws can
face: only those whose straight line holds, then those that keep the wrist
camera, on the gripper's +y side, facing away from the pan axis (v0's
policy found it hitting the shoulder's housing over the tray otherwise),
then the nearest in joint space. Moves switch on time; free moves peak at
the reach policy's speed, straight ones near the tiles average
APPROACH_SPEED. The goals carry the servo feedforward. It runs on the arm's
own Newton and MuJoCo models. Points are in the arm's frame.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from env.mahjong.layout import Layout
from env.mahjong.scripted.feedforward import ServoFeedforward
from env.mahjong.scripted.grasp import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PICK_HOVER,
    PLACE_HOVER,
    Grasp,
    grasp,
)
from env.mahjong.scripted.kinematics import SEEDS, ArmKinematics, top_down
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
    grasp_yaw: float
    """The gripper's yaw at the grasp [rad]."""
    place: Moves | None = None
    place_yaw: float | None = None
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
        yaw: float,
        start: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Poses, (n, joints), putting point, in the gripper's frame, at
        target with the fingers down and the gripper at yaw; solved from
        SEEDS starts, start first."""
        starts = self.kinematics.random_starts(rng, SEEDS)
        starts[0, :-1] = start[:-1]
        targets = np.tile(target, (SEEDS, 1))
        rotations = np.tile(top_down(yaw)[0], (SEEDS, 1))
        q = self.kinematics.solve_pose(point, targets, rotations, starts)
        return q[self.kinematics.check_pose(point, targets, rotations, q)]

    def line(
        self,
        point: np.ndarray,
        q: np.ndarray,
        bottom: np.ndarray,
        height: float,
        yaw: float,
    ) -> np.ndarray | None:
        """Poses, (points, joints), from q, which puts point at bottom, up
        the straight line height above it every LINE_STEP, the gripper at
        yaw; None if a point fails. All at once from q, else, if a joint
        turns more than JUMP_RAD between neighbors, point by point."""
        n = max(2, math.ceil(height / LINE_STEP) + 1)
        targets = bottom + np.linspace(0.0, height, n)[:, None] * [0.0, 0.0, 1.0]
        rotations = np.tile(top_down(yaw)[0], (n, 1))
        if n <= SEEDS:
            path = self.kinematics.solve_pose(
                point,
                np.concatenate([targets, np.repeat(targets[-1:], SEEDS - n, 0)]),
                np.tile(rotations[0], (SEEDS, 1)),
                np.tile(q, (SEEDS, 1)).astype(np.float32),
            )[:n]
            path[0] = q
            if (
                self.kinematics.check_pose(point, targets, rotations, path).all()
                and np.abs(np.diff(path, axis=0)).max() <= JUMP_RAD
            ):
                return path
        path = np.zeros((n, len(q)), dtype=np.float32)
        path[0] = q
        for k in range(1, n):
            path[k] = self.kinematics.solve_pose(
                point, targets[k : k + 1], rotations[k : k + 1], path[k - 1 : k]
            )[0]
            if not self.kinematics.check_pose(
                point, targets[k : k + 1], rotations[k : k + 1], path[k : k + 1]
            )[0]:
                return None
        return path

    def facing_in(self, q: np.ndarray, target: np.ndarray) -> bool:
        """Whether the wrist camera, on the gripper's +y side, faces the pan
        axis at q."""
        _, rotation = self.kinematics.gripper_pose(q[None])
        radial = target[:2] - self.pan
        return bool(rotation.apply([0.0, 1.0, 0.0])[0, :2] @ radial < 0)

    def choose(
        self,
        point: np.ndarray,
        bottom: np.ndarray,
        height: float,
        yaws: list[float],
        start: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[float, np.ndarray]:
        """The gripper's yaw and the line, (points, joints), from bottom up
        height, by the module's order of preference."""
        candidates = [
            (
                self.facing_in(q, bottom),
                float(np.linalg.norm(q[:-1] - start[:-1])),
                yaw,
                q,
            )
            for yaw in yaws
            for q in self.poses(point, bottom, yaw, start, rng)
        ]
        for _, _, yaw, q in sorted(candidates, key=lambda c: (c[0], c[1])):
            path = self.line(point, q, bottom, height, yaw)
            if path is not None:
                return yaw, path
        raise RuntimeError(f"no line rises from {np.round(bottom, 4)}")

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
        yaw, up = self.choose(
            self.hold.point,
            center,
            PICK_HOVER,
            [tile_yaw, tile_yaw + math.pi],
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
        plan = TrayPlan(pick=pick, grasp_yaw=yaw, lifted=pick.q[-1].copy())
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
        yaws = [math.pi / 2 - in_hand_yaw, -math.pi / 2 - in_hand_yaw]
        yaw, up = self.choose(in_hand, self.seated, PLACE_HOVER, yaws, plan.lifted, rng)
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
        plan.place_yaw = yaw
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
