"""The arm's kinematics on its own Newton model, apart from whatever engine
runs the scene: inverse kinematics putting the fixed jaw's tip at a target,
and the check that a pose does, within the joint limits, with nothing below
the tip. tools/check_reach.py measures how far the tip reaches with it, and
the scripted policy plans its poses with it.

Every pose and point is in the arm's frame, whose axes are the scene's.
"""

import newton
import numpy as np
import warp as wp
from newton import ik
from newton.usd import SchemaResolverMjc, SchemaResolverNewton
from scipy.spatial.transform import Rotation

from env.mahjong.layout import Layout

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
# On a 5 mm grid, 16, 32, 64 and 128 random starts, each followed by starts
# from neighbors, reached 99.46, 99.81, 99.96 and 100 % of the pad; 64 and
# 128 differed at one point.
SEEDS = 128


def body_index(model: newton.Model, name: str) -> int:
    (index,) = [
        i for i, label in enumerate(model.body_label) if label.endswith(f"/{name}")
    ]
    return index


def collider_points(model: newton.Model, body: int) -> tuple[np.ndarray, np.ndarray]:
    """Points in the body's frame, each with a radius, among which the lowest
    point of its colliders lies in any direction: a box's corners, a sphere's
    center, a capsule's two ends, a convex mesh's vertices."""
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
    return np.concatenate(points), np.concatenate(radii)


def in_world(body_q: np.ndarray, body: int, points: np.ndarray) -> np.ndarray:
    """points, (p, 3) in the body's frame, at each of body_q's poses, as
    ArmKinematics.body_poses gives them: (n, p, 3) in the arm's frame."""
    rot = Rotation.from_quat(body_q[:, body, 3:7]).as_matrix()
    return np.einsum("nij,pj->npi", rot, points) + body_q[:, body, None, :3]


class ArmKinematics:
    """IK for the tip and the check below it, in batches of problems."""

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
        self.gripper = body_index(self.model, GRIPPER)
        self.lower = self.model.joint_limit_lower.numpy()
        self.upper = self.model.joint_limit_upper.numpy()
        many = newton.ModelBuilder()
        many.replicate(builder, batch)
        self.many = many.finalize(device=DEVICE)
        self.state = self.many.state()
        self._solvers: dict[int, tuple[ik.IKSolver, ik.IKObjectivePosition]] = {}
        """An IK solver per number of problems, built once: building one
        costs more than solving with it."""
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
        positions = wp.array(targets, dtype=wp.vec3, device=DEVICE)
        if len(targets) not in self._solvers:
            mask = np.ones(len(self.lower), dtype=bool)
            mask[-1] = False
            position = ik.IKObjectivePosition(
                link_index=self.gripper,
                link_offset=wp.vec3(*self.tip),
                target_positions=positions,
            )
            solver = ik.IKSolver(
                model=self.model,
                n_problems=len(targets),
                objectives=[
                    position,
                    ik.IKObjectiveJointLimit(
                        joint_limit_lower=self.model.joint_limit_lower,
                        joint_limit_upper=self.model.joint_limit_upper,
                    ),
                ],
                joint_dof_mask=wp.array(mask, dtype=wp.bool, device=DEVICE),
            )
            self._solvers[len(targets)] = (solver, position)
        solver, position = self._solvers[len(targets)]
        position.set_target_positions(positions)
        q = wp.array(starts, dtype=wp.float32, device=DEVICE)
        solver.step(q, q)
        return q.numpy()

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
