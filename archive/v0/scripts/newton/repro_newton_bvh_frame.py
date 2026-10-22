# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mujoco==3.12.0", "mujoco-warp==3.12.0", "newton==1.6.0", "numpy", "warp-lang==1.17.0"]
# ///
"""Newton's SolverMuJoCo loses contacts when it rewrites a body's inertial frame.

SolverMuJoCo compiles each body with its full inertia tensor, then writes its
own eigendecomposition into body_iquat. MuJoCo keeps the BVH it built in the
compiled frame. Where the two frames differ, here by 180 degrees, the body's
BVH no longer bounds its geoms, and the midphase culls real contacts.

Body A: a free body with the inertia below, a 1 cm box OFFSET from its center
of mass and two small boxes at it (MuJoCo takes the BVH midphase only for
bodies with more than one geom). Body B: a free body whose box overlaps A's by
2 mm. No margin or gap, which would pad the boxes and hide the problem.

Tested with newton 1.6.0, mujoco 3.12.0, mujoco-warp 3.12.0 and warp 1.17.0 on
the CPU, on macOS arm64 and in the isaaclab3-newton-cpu:c9f9e22 image (Linux
aarch64). SolverMuJoCo imports mujoco_warp even with use_mujoco_cpu=True.

Usage:
    uv run scripts/newton/repro_newton_bvh_frame.py
"""

import itertools

import mujoco
import newton
import numpy as np
import warp as wp

INERTIA = (
    np.array(
        [[31.942, -0.372, -6.652], [-0.372, 48.35, -0.068], [-6.652, -0.068, 36.918]]
    )
    * 1e-6
)  # kg m^2 about the center of mass
HALF = 0.005
CFG = newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0)


def build(offset):
    builder = newton.ModelBuilder(gravity=0.0)
    a = builder.add_body(
        xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()),
        mass=0.09,
        inertia=wp.mat33(*INERTIA.flatten()),
        lock_inertia=True,
    )
    builder.add_shape_box(
        a,
        xform=wp.transform(offset, wp.quat_identity()),
        hx=HALF,
        hy=HALF,
        hz=HALF,
        cfg=CFG,
    )
    for x in (-0.004, 0.004):
        builder.add_shape_box(
            a,
            xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
            hx=0.002,
            hy=0.002,
            hz=0.002,
            cfg=CFG,
        )
    where = np.array(offset) + (0.0, 0.0, 0.5) + (2 * HALF - 0.002, 0.0, 0.0)
    b = builder.add_body(
        xform=wp.transform(tuple(where), wp.quat_identity()), mass=0.02
    )
    builder.add_shape_box(b, hx=HALF, hy=HALF, hz=HALF, cfg=CFG)
    builder.add_shape_box(
        b,
        xform=wp.transform((0.0, 0.0, 0.02), wp.quat_identity()),
        hx=0.002,
        hy=0.002,
        hz=0.002,
        cfg=CFG,
    )
    return builder.finalize(device="cpu")


def contacts(model, midphase):
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True)
    if not midphase:
        solver.mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
    solver.step(model.state(), model.state(), model.control(), None, 1e-4)
    return solver.mj_data.ncon, solver.mj_model


def mat(q):
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def outside_bvh(m, body):
    """mm by which the body's geoms reach outside its BVH root, in its inertial frame."""
    root = m.bvh_aabb[m.body_bvhadr[body]]
    pts = [
        m.geom_pos[g]
        + mat(m.geom_quat[g]) @ (m.geom_aabb[g][:3] + np.array(s) * m.geom_aabb[g][3:])
        for g in np.flatnonzero(m.geom_bodyid == body)
        for s in itertools.product((-1, 1), repeat=3)
    ]
    pts = (np.array(pts) - m.body_ipos[body]) @ mat(m.body_iquat[body])
    return 1000 * max(0.0, float(np.max(np.abs(pts - root[:3]) - root[3:])))


def compiled_frame_angle(m):
    """Degrees between body A's inertial frame as MuJoCo compiles the tensor and as Newton writes it."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(
        mass=0.09,
        ipos=[0, 0, 0],
        explicitinertial=True,
        fullinertia=[*np.diag(INERTIA), INERTIA[0, 1], INERTIA[0, 2], INERTIA[1, 2]],
    )
    body.add_geom(size=[0.001, 0, 0])
    body.add_freejoint()
    rel = mat(spec.compile().body_iquat[1]).T @ mat(m.body_iquat[1])
    return np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1)))


for offset in [(0.04, 0, 0), (0, 0.04, 0), (0, 0, 0.04)]:
    on, m = contacts(build(offset), midphase=True)
    off, _ = contacts(build(offset), midphase=False)
    print(
        f"A's box at {offset}: {on} contacts with the midphase, {off} without; "
        f"A's geoms {outside_bvh(m, 1):.1f} mm outside its BVH; frames {compiled_frame_angle(m):.0f} deg apart"
    )
