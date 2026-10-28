"""The arm's kinematics on its own Newton model, apart from whatever engine
runs the scene: inverse kinematics putting the fixed jaw's tip at a target,
and the check that a pose does, within the joint limits, with nothing below
the tip; and, for grasping, inverse kinematics putting any point of the
gripper's frame at a target with the gripper turned as asked, and its
check. tools/check_reach.py measures how far the tip reaches with it, and
the scripted policies plan their poses with it.

Every pose and point is in the arm's frame, whose axes are the scene's.
"""

from collections.abc import Callable

import newton
import numpy as np
import warp as wp
from newton import ik
from newton.usd import SchemaResolverMjc, SchemaResolverNewton
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import Layout

GRIPPER = "gripper"
# Every model and array here, whatever warp's default device is.
DEVICE = "cpu"
BELOW_TIP = ("gripper", "camera_mount", "moving_jaw_so101_v1")
# The task's smallest tolerances are 1 mm (the face's -1 mm height band, the
# 1 mm push); a tenth of that.
IK_TOLERANCE = 1e-4
# The precision of the float32 poses Newton computes at 0.1 m: about 1e-7 m,
# rounded up.
FLOAT_TOLERANCE = 1e-6
# The gripper's turn that moves the tip, about 0.1 m from the gripper's
# origin, by IK_TOLERANCE.
ROTATION_TOLERANCE = IK_TOLERANCE / 0.1
# On a 5 mm grid, 16, 32, 64 and 128 random starts, each followed by starts
# from neighbors, reached 99.46, 99.81, 99.96 and 100 % of the pad; 64 and
# 128 differed at one point.
SEEDS = 128


def top_down(yaw: float | np.ndarray) -> np.ndarray:
    """Gripper rotations, (n, 4) as quaternions (x, y, z, w) in the arm's
    frame, pointing the fingers, along the gripper's -z, straight down, with
    the gripper's x, the way the moving jaw opens, at each yaw [rad], (n,)."""
    yaw = np.asarray(yaw, dtype=float).reshape(-1)
    x = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=-1)
    z = np.broadcast_to([0.0, 0.0, 1.0], x.shape)
    return Rotation.from_matrix(np.stack([x, np.cross(z, x), z], axis=-1)).as_quat()


def tilted(
    azimuth: np.ndarray,
    tilt: np.ndarray,
    across: np.ndarray,
    flip: np.ndarray | bool = False,
) -> np.ndarray:
    """Gripper rotations, (n, 4) as quaternions (x, y, z, w), leaning the
    fingers tilt [rad] outward from straight down, in the vertical plane at
    each azimuth [rad] about +z, (n,) each, with the gripper's x, the way
    the jaws close, projecting onto +-across, (n, 3) horizontal. Of the two
    signs, the one turning the gripper's +y, its wrist camera's side, up, or
    outward when straight down; the other where flip, (n,) or one for all.
    A five-joint arm leans its fingers only in its own vertical plane, so a
    tilted gripper's x is horizontal only along that plane's normal; off it,
    the x leaves the horizontal."""
    azimuth = np.asarray(azimuth, dtype=float).reshape(-1)
    tilt = np.asarray(tilt, dtype=float).reshape(-1)
    out = np.stack([np.cos(azimuth), np.sin(azimuth), np.zeros_like(azimuth)], -1)
    fingers = np.sin(tilt)[:, None] * out
    fingers[:, 2] = -np.cos(tilt)
    z = -fingers
    x = across - np.einsum("ni,ni->n", across, z)[:, None] * z
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    up = np.where(tilt > 1e-9, y[:, 2], np.einsum("ni,ni->n", y, out)) >= 0
    x = np.where((up != np.asarray(flip, dtype=bool))[:, None], x, -x)
    return Rotation.from_matrix(np.stack([x, np.cross(z, x), z], axis=-1)).as_quat()


def body_index(model: newton.Model, name: str) -> int:
    (index,) = [
        i for i, label in enumerate(model.body_label) if label.endswith(f"/{name}")
    ]
    return index


def collider_points(model: newton.Model, body: int) -> tuple[np.ndarray, np.ndarray]:
    """Points in the body's frame, each with a radius, among which the lowest
    point of its colliders lies in any direction: a box's corners, a sphere's
    center, a capsule's two ends, a convex mesh's vertices; none for a body
    without colliders."""
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    points, radii = [], []
    for i in range(model.shape_count):
        if (
            model.shape_body.numpy()[i] != body
            or not model.shape_flags.numpy()[i] & collide
        ):
            continue
        xform = model.shape_transform.numpy()[i]
        rot, pos = Rotation.from_quat(xform[3:7]).as_matrix(), xform[:3]
        scale = model.shape_scale.numpy()[i]
        kind = newton.GeoType(model.shape_type.numpy()[i])
        local: np.ndarray
        if kind == newton.GeoType.BOX:
            local = np.array(np.meshgrid(*[[-h, h] for h in scale])).reshape(3, -1).T
            radius = 0.0
        elif kind == newton.GeoType.SPHERE:
            local, radius = np.zeros((1, 3)), scale[0]
        elif kind == newton.GeoType.CAPSULE:
            local, radius = np.array([[0, 0, -scale[1]], [0, 0, scale[1]]]), scale[0]
        elif kind == newton.GeoType.CONVEX_MESH:
            local, radius = np.asarray(model.shape_source[i].vertices) * scale, 0.0
        else:
            raise ValueError(f"{model.shape_label[i]}: no lowest point for {kind.name}")
        points.append(local @ rot.T + pos)
        radii.append(np.full(len(local), radius))
    if not points:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(points), np.concatenate(radii)


def in_world(body_q: np.ndarray, body: int, points: np.ndarray) -> np.ndarray:
    """points, (p, 3) in the body's frame, at each of body_q's poses, as
    ArmKinematics.body_poses gives them: (n, p, 3) in the arm's frame."""
    rot = Rotation.from_quat(body_q[:, body, 3:7]).as_matrix()
    return np.einsum("nij,pj->npi", rot, points) + body_q[:, body, None, :3]


class ArmKinematics:
    """The arm's IK, for the tip or the gripper's pose, its forward
    kinematics, and the check that nothing but the tip goes below it, in
    batches of problems."""

    def __init__(self, layout: Layout, batch: int):
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(
            str(layout.arm_usd),
            schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()],
        )
        self.model = builder.finalize(device=DEVICE)
        self.batch = batch
        self.tip = np.array(layout.fixed_jaw_tip_in_gripper)
        self.pan = np.array(layout.pan_axis_xy) - np.array(layout.arm.pos[:2])
        """The shoulder_pan axis, (2,) in the arm's frame."""
        self.gripper = body_index(self.model, GRIPPER)
        self.lower = self.model.joint_limit_lower.numpy()
        self.upper = self.model.joint_limit_upper.numpy()
        many = newton.ModelBuilder()
        many.replicate(builder, batch)
        self.many = many.finalize(device=DEVICE)
        self.state = self.many.state()
        self._solvers: dict[
            tuple[int, tuple[float, ...], bool, float],
            tuple[ik.IKSolver, ik.IKObjectivePosition, ik.IKObjectiveRotation | None],
        ] = {}
        """An IK solver per number of problems, gripper-frame point and
        whether it turns the gripper, built once: building one costs more
        than solving with it."""
        self.below = [
            (
                body_index(self.model, name),
                *collider_points(self.model, body_index(self.model, name)),
            )
            for name in BELOW_TIP
        ]

    def tip_is_lowest(self) -> bool:
        """Whether no collider of Newton's gripper body sits below the tip in
        the gripper's frame; Newton's convex hulls may sit higher than the
        mesh the tip is a vertex of, not lower."""
        points, radii = collider_points(self.model, self.gripper)
        return (points[:, 2] - radii).min() >= self.tip[2] - FLOAT_TOLERANCE

    def random_starts(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Arm poses uniform within the limits, the gripper closed."""
        q = rng.uniform(self.lower, self.upper, (n, len(self.lower)))
        q[:, -1] = self.lower[-1]
        return q.astype(np.float32)

    def solve(self, targets: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """Joint positions putting the tip at each target; the gripper held."""
        return self._solve(self.tip, targets, None, starts)

    def solve_pose(
        self,
        point: np.ndarray,
        targets: np.ndarray,
        rotations: np.ndarray,
        starts: np.ndarray,
    ) -> np.ndarray:
        """Joint positions putting point, (3,) in the gripper's frame, at each
        target, (n, 3), with the gripper turned to each rotation, (n, 4) as
        quaternions (x, y, z, w); the gripper held."""
        return self._solve(point, targets, rotations, starts)

    def solve_tilted(
        self,
        point: np.ndarray,
        targets: np.ndarray,
        tilt: np.ndarray,
        across: np.ndarray,
        starts: np.ndarray,
        flip: np.ndarray | bool = False,
        tries: int = 4,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint positions putting point, (3,) in the gripper's frame, at each
        target, (n, 3), n at most batch, the gripper turned as tilted() turns
        it for each tilt, (n,), across, (n, 3), and flip, in the arm's own
        plane; the rotations used, (n, 4); and which hold, by check_pose. The
        plane is not the target's azimuth from the pan axis, as the point sits
        off wrist_roll's axis: a problem not yet solved takes its plane from a
        solve that weighs the turn lightly, and tries again; a solved one keeps
        its plane."""
        pan = self.pan
        azimuth = np.arctan2(targets[:, 1] - pan[1], targets[:, 0] - pan[0])
        q = starts.astype(np.float32).copy()
        flip = np.broadcast_to(np.asarray(flip, dtype=bool), (len(targets),))
        rotations = tilted(azimuth, tilt, across, flip)
        ok = np.zeros(len(targets), dtype=bool)
        for attempt in range(tries):
            left = np.flatnonzero(~ok)
            if not len(left):
                break
            rotations[left] = tilted(
                azimuth[left], tilt[left], across[left], flip[left]
            )
            solved = self.solve_pose(point, targets[left], rotations[left], q[left])
            good = self.check_pose(point, targets[left], rotations[left], solved)
            ok[left[good]] = True
            q[left[good]] = solved[good]
            redo = left[~good]
            if not len(redo) or attempt == tries - 1:
                break
            soft = self._solve(point, targets[redo], rotations[redo], q[redo], 0.05)
            _, rotation = self.gripper_pose(soft)
            z = rotation.apply([0.0, 0.0, 1.0])
            leaning = tilt[redo] > 1e-9
            azimuth[redo[leaning]] = np.arctan2(-z[leaning, 1], -z[leaning, 0])
            q[redo] = soft
        return q, rotations, ok

    def solve_turned(
        self,
        point: np.ndarray,
        targets: np.ndarray,
        turned: Callable[[np.ndarray], np.ndarray],
        starts: np.ndarray,
        tries: int = 4,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """As solve_tilted, the gripper's rotation, (n, 4), given by
        turned(azimuth), azimuth (n,) [rad] the arm's own plane: point, (3,)
        in the gripper's frame, at each target, (n, 3), n at most batch.
        Returns the joint positions, the rotations used and which hold, by
        check_pose. A problem not yet solved takes its plane from a solve
        that weighs the turn lightly, and tries again."""
        pan = self.pan
        azimuth = np.arctan2(targets[:, 1] - pan[1], targets[:, 0] - pan[0])
        q = starts.astype(np.float32).copy()
        rotations = turned(azimuth)
        ok = np.zeros(len(targets), dtype=bool)
        for attempt in range(tries):
            left = np.flatnonzero(~ok)
            if not len(left):
                break
            rotations[left] = turned(azimuth)[left]
            solved = self.solve_pose(point, targets[left], rotations[left], q[left])
            good = self.check_pose(point, targets[left], rotations[left], solved)
            ok[left[good]] = True
            q[left[good]] = solved[good]
            redo = left[~good]
            if not len(redo) or attempt == tries - 1:
                break
            soft = self._solve(point, targets[redo], rotations[redo], q[redo], 0.05)
            _, rotation = self.gripper_pose(soft)
            z = rotation.apply([0.0, 0.0, 1.0])
            azimuth[redo] = np.arctan2(-z[:, 1], -z[:, 0])
            q[redo] = soft
        return q, rotations, ok

    def _solve(
        self,
        point: np.ndarray,
        targets: np.ndarray,
        rotations: np.ndarray | None,
        starts: np.ndarray,
        weight: float = 1.0,
    ) -> np.ndarray:
        positions = wp.array(targets, dtype=wp.vec3, device=DEVICE)
        key = (
            len(targets),
            tuple(float(v) for v in point),
            rotations is not None,
            weight,
        )
        if key not in self._solvers:
            mask = np.ones(len(self.lower), dtype=bool)
            mask[-1] = False
            position = ik.IKObjectivePosition(
                link_index=self.gripper,
                link_offset=wp.vec3(*point),
                target_positions=positions,
            )
            objectives: list[ik.IKObjective] = [position]
            rotation = None
            if rotations is not None:
                rotation = ik.IKObjectiveRotation(
                    link_index=self.gripper,
                    link_offset_rotation=wp.quat(0.0, 0.0, 0.0, 1.0),
                    target_rotations=wp.array(rotations, dtype=wp.vec4, device=DEVICE),
                    weight=weight,
                )
                objectives.append(rotation)
            objectives.append(
                ik.IKObjectiveJointLimit(
                    joint_limit_lower=self.model.joint_limit_lower,
                    joint_limit_upper=self.model.joint_limit_upper,
                )
            )
            # With the gripper turned, analytic Jacobians: Newton 1.6.0's
            # rotation residual takes atan2 of a sqrt that is 0 when the turn
            # is exact, so its autodiff Jacobian turns NaN there and every
            # later step of that solve is rejected. A lift solved a millimeter
            # at a time from exact poses froze that way at about 1 in 10,000
            # grid points, whatever their reach. The tip's IK keeps autodiff.
            solver = ik.IKSolver(
                model=self.model,
                n_problems=len(targets),
                objectives=objectives,
                jacobian_mode=(
                    ik.IKJacobianType.AUTODIFF
                    if rotation is None
                    else ik.IKJacobianType.ANALYTIC
                ),
                joint_dof_mask=wp.array(mask, dtype=wp.bool, device=DEVICE),
            )
            self._solvers[key] = (solver, position, rotation)
        solver, position, rotation = self._solvers[key]
        position.set_target_positions(positions)
        if rotation is not None and rotations is not None:
            rotation.set_target_rotations(
                wp.array(rotations, dtype=wp.vec4, device=DEVICE)
            )
        q = wp.array(starts, dtype=wp.float32, device=DEVICE)
        solver.step(q, q)
        return q.numpy()

    def gripper_pose(self, q: np.ndarray) -> tuple[np.ndarray, Rotation]:
        """The gripper's origin, (n, 3), and rotation at each pose of q,
        (n, joints), n at most batch."""
        body_q = self.body_poses(q)[:, self.gripper]
        return body_q[:, :3], Rotation.from_quat(body_q[:, 3:7])

    def check_pose(
        self,
        point: np.ndarray,
        targets: np.ndarray,
        rotations: np.ndarray,
        q: np.ndarray,
    ) -> np.ndarray:
        """Whether each pose puts point, (3,) in the gripper's frame, within
        IK_TOLERANCE of its target with the gripper within ROTATION_TOLERANCE
        of its rotation, within the joint limits."""
        origin, rotation = self.gripper_pose(q)
        reached = (
            np.linalg.norm(origin + rotation.apply(point) - targets, axis=-1)
            < IK_TOLERANCE
        )
        turned = (rotation.inv() * Rotation.from_quat(rotations)).magnitude()
        within = np.all(
            (q >= self.lower - FLOAT_TOLERANCE) & (q <= self.upper + FLOAT_TOLERANCE),
            axis=-1,
        )
        return reached & (turned < ROTATION_TOLERANCE) & within

    def body_poses(self, q: np.ndarray) -> np.ndarray:
        """Every body's pose, (n, bodies, 7) as position and quaternion
        (x, y, z, w) in the arm's frame, at each pose of q, (n, joints), n at
        most batch."""
        n = len(q)
        padded = np.zeros((self.batch, q.shape[1]), dtype=np.float32)
        padded[:n] = q
        joint_q = wp.array(padded.reshape(-1), dtype=wp.float32, device=DEVICE)
        newton.eval_fk(self.many, joint_q, self.many.joint_qd, self.state)
        return self.state.body_q.numpy().reshape(self.batch, -1, 7)[:n]

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The tip, (n, 3), and the lowest point of the colliders of
        BELOW_TIP, (n,), at each pose of q, (n, joints), n at most batch."""
        body_q = self.body_poses(q)
        tip = in_world(body_q, self.gripper, self.tip[None])[:, 0]
        lowest = np.min(
            [
                (in_world(body_q, body, points)[..., 2] - radii).min(-1)
                for body, points, radii in self.below
            ],
            axis=0,
        )
        return tip, lowest

    def check(
        self, targets: np.ndarray, q: np.ndarray, floor: float | None = None
    ) -> np.ndarray:
        """Whether each pose puts the tip within IK_TOLERANCE of its target,
        within the joint limits, with nothing below the tip, or, given a
        floor height, nothing below the floor."""
        tip, lowest = self.forward(q)
        reached = np.linalg.norm(tip - targets, axis=-1) < IK_TOLERANCE
        within = np.all(
            (q >= self.lower - FLOAT_TOLERANCE) & (q <= self.upper + FLOAT_TOLERANCE),
            axis=-1,
        )
        least = tip[:, 2] if floor is None else floor
        return reached & within & (lowest >= least - FLOAT_TOLERANCE)
