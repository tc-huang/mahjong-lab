"""Check how far from the shoulder_pan axis the fixed jaw's tip can touch a
tile's face on the pad.

Runs in Isaac Lab's environment, which has Newton. --write measures the
radius within which every grid point is reached and writes it, with what it
was measured with, to reach.json (read by env.mahjong.layout.read_reach);
without it, the check reads reach.json and exits with 1 if a point within
its radius is not reached:

    python -m env.mahjong.tools.check_reach --write assets/scenes/mahjong/reach.json
    python -m env.mahjong.tools.check_reach

The tip is the layout's, the lowest vertex of the jaw's printed part. For
each point of a 1 mm grid over the pad, at the height of a face-up tile's
face, Newton's IK puts the tip there with the gripper closed at its lower
limit: first from random starting poses, then, until no point is added,
from the pose that reached a neighboring point. A point is reached when a
solution puts the tip within IK_TOLERANCE of it, within the joint limits,
with no collider of the gripper, the moving jaw or the camera mount below
the tip. Finding such a pose proves the point reachable; not finding one
does not prove it unreachable, so the random starts are as many as it took
for the result to stop changing.

The radius is the nearest unreached grid point's, less a grid step, the
resolution of the check. Rerun it when the pad moves or the arm changes.
Every point and pose are in the arm's frame, whose axes are the scene's.
"""

import argparse
import json
import sys
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton import ik
from newton.usd import SchemaResolverMjc, SchemaResolverNewton
from scipy.spatial.transform import Rotation

from env.mahjong.layout import Layout, read_layout, read_reach

GRIPPER = "gripper"
# Every model and array here, whatever warp's default device is.
DEVICE = "cpu"
BELOW_TIP = ("gripper", "camera_mount", "moving_jaw_so101_v1")
# The task's smallest tolerances are 1 mm (the face's -1 mm height band, the
# 1 mm push); a tenth of that.
IK_TOLERANCE = 1e-4
# A grid point per millimeter, the resolution of the task's tolerances.
STEP = 1e-3
# The precision of the float32 poses Newton computes at 0.1 m: about 1e-7 m,
# rounded up.
FLOAT_TOLERANCE = 1e-6
# On a 5 mm grid, 16, 32, 64 and 128 random starts, each followed by starts
# from neighbors, reached 99.46, 99.81, 99.96 and 100 % of the pad; 64 and
# 128 differed at one point.
SEEDS = 128
NEIGHBORS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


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


class Reach:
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
        mask = np.ones(len(self.lower), dtype=bool)
        mask[-1] = False
        solver = ik.IKSolver(
            model=self.model,
            n_problems=len(targets),
            objectives=[
                ik.IKObjectivePosition(
                    link_index=self.gripper,
                    link_offset=wp.vec3(*self.tip),
                    target_positions=wp.array(targets, dtype=wp.vec3, device=DEVICE),
                ),
                ik.IKObjectiveJointLimit(
                    joint_limit_lower=self.model.joint_limit_lower,
                    joint_limit_upper=self.model.joint_limit_upper,
                ),
            ],
            joint_dof_mask=wp.array(mask, dtype=wp.bool, device=DEVICE),
        )
        q = wp.array(starts, dtype=wp.float32, device=DEVICE)
        solver.step(q, q)
        return q.numpy()

    def check(self, targets: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Whether each pose puts the tip within IK_TOLERANCE of its target,
        within the joint limits, with nothing below the tip."""
        n = len(q)
        padded = np.zeros((self.batch, q.shape[1]), dtype=np.float32)
        padded[:n] = q
        joint_q = wp.array(padded.reshape(-1), dtype=wp.float32, device=DEVICE)
        newton.eval_fk(self.many, joint_q, self.many.joint_qd, self.state)
        body_q = self.state.body_q.numpy().reshape(self.batch, -1, 7)[:n]

        def world(body, points):
            rot = Rotation.from_quat(body_q[:, body, 3:7]).as_matrix()
            return np.einsum("nij,pj->npi", rot, points) + body_q[:, body, None, :3]

        tip = world(self.gripper, self.tip[None])[:, 0]
        reached = np.linalg.norm(tip - targets, axis=-1) < IK_TOLERANCE
        within = np.all(
            (q >= self.lower - FLOAT_TOLERANCE) & (q <= self.upper + FLOAT_TOLERANCE),
            axis=-1,
        )
        lowest = np.min(
            [
                (world(body, points)[..., 2] - radii).min(-1)
                for body, points, radii in self.below
            ],
            axis=0,
        )
        return reached & within & (lowest >= tip[:, 2] - FLOAT_TOLERANCE)


def pad_grid(layout: Layout, stride: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Every stride-th point of the 1 mm grid over the pad, and the height of
    a face-up tile's face."""
    axes = []
    for center, size in zip(layout.pad.center_xy, layout.pad.size_xy):
        n = round(size / STEP) + 1
        axes.append((center - size / 2 + STEP * np.arange(n))[::stride])
    return axes[0], axes[1], layout.pad.top_z + layout.tile_size[2]


def reach_grid(
    reach: Reach, targets: np.ndarray, shape: tuple[int, int], seeds: int
) -> np.ndarray:
    """Which targets, a grid of shape, the tip reaches."""
    ok = np.zeros(len(targets), dtype=bool)
    poses = np.zeros((len(targets), len(reach.lower)), dtype=np.float32)

    def attempt(index: np.ndarray, starts: np.ndarray) -> None:
        for s in range(0, len(index), reach.batch):
            chunk = index[s : s + reach.batch]
            q = reach.solve(targets[chunk], starts[s : s + reach.batch])
            good = reach.check(targets[chunk], q)
            ok[chunk[good]] = True
            poses[chunk[good]] = q[good]

    rng = np.random.default_rng(0)
    for _ in range(seeds):
        index = np.flatnonzero(~ok)
        attempt(index, reach.random_starts(rng, len(index)))
    while True:
        i, j = np.unravel_index(np.flatnonzero(~ok), shape)
        source = np.full(len(i), -1)
        for di, dj in NEIGHBORS:
            ni, nj = i + di, j + dj
            inside = (ni >= 0) & (ni < shape[0]) & (nj >= 0) & (nj < shape[1])
            neighbor = np.ravel_multi_index(
                (ni.clip(0, shape[0] - 1), nj.clip(0, shape[1] - 1)), shape
            )
            take = (source < 0) & inside & ok[neighbor]
            source[take] = neighbor[take]
        frontier = source >= 0
        before = ok.sum()
        attempt(
            np.ravel_multi_index((i[frontier], j[frontier]), shape),
            poses[source[frontier]],
        )
        if ok.sum() == before:
            return ok


def unreached(seeds: int = SEEDS, batch: int = 8192, stride: int = 1) -> np.ndarray:
    """The pad points, (n, 2) in the scene's frame, the tip does not reach."""
    layout = read_layout()
    assert layout.arm.rot == (0.0, 0.0, 0.0, 1.0), "the arm must not be turned"
    reach = Reach(layout, batch)
    assert reach.tip_is_lowest(), "a collider of Newton's gripper sits below the tip"
    x, y, face_z = pad_grid(layout, stride)
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    targets = np.column_stack([xy, np.full(len(xy), face_z)]) - np.array(layout.arm.pos)
    return xy[~reach_grid(reach, targets, (len(x), len(y)), seeds)]


def pan_distance(layout: Layout, xy: np.ndarray) -> np.ndarray:
    return np.hypot(*(np.asarray(xy) - np.array(layout.pan_axis_xy)).T)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check how far the tip reaches.")
    parser.add_argument(
        "--write", type=Path, help="measure the radius and write it here"
    )
    parser.add_argument(
        "--seeds", type=int, default=SEEDS, help="random starting poses per point"
    )
    parser.add_argument(
        "--stride", type=int, default=1, help="check every stride-th grid point"
    )
    args = parser.parse_args()
    wp.init()
    layout = read_layout()
    missed = pan_distance(layout, unreached(args.seeds, stride=args.stride))
    if args.write:
        x, y, _ = pad_grid(layout, args.stride)
        corners = np.array([(cx, cy) for cx in (x[0], x[-1]) for cy in (y[0], y[-1])])
        radius = (
            missed.min() - STEP * args.stride
            if len(missed)
            else pan_distance(layout, corners).max()
        )
        reach = {
            "radius_from_pan_axis_m": float(radius),
            "tip_in_gripper_m": list(layout.fixed_jaw_tip_in_gripper),
            "grid_step_m": STEP * args.stride,
            "seeds": args.seeds,
            "unreached_points": len(missed),
        }
        args.write.write_text(json.dumps(reach, indent=2) + "\n")
        print(
            f"the tip reaches every pad point within {radius:.4f} m; wrote {args.write}"
        )
        return
    radius = read_reach().radius_from_pan_axis
    inside = missed[missed <= radius]
    if len(inside):
        print(
            f"{len(inside)} pad points within {radius:.4f} m not reached, nearest at {inside.min():.4f} m"
        )
        sys.exit(1)
    print(f"the tip reaches every pad point within {radius:.4f} m")


if __name__ == "__main__":
    main()
