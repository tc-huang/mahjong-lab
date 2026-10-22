"""The arm's kinematics for the scripted policies, as a MuJoCo model.

Newton builds it from the arm's USD, the way the Newton examples' SolverMuJoCo
does, so the policies' gripper-frame constants (grasp point, jaw faces) carry
over unchanged; only kinematics are used, whichever engine simulates.
"""

from pathlib import Path

from .layout import ROOT

ARM_USD = ROOT / "assets/robots/so_follower/so_follower_12v_vinmooog.usda"
# The arm's links, by their prim path in ARM_USD.
LINKS = {
    "base": "/so101/Geometry/base",
    "shoulder": "/so101/Geometry/base/shoulder",
    "upper_arm": "/so101/Geometry/base/shoulder/upper_arm",
    "lower_arm": "/so101/Geometry/base/shoulder/upper_arm/lower_arm",
    "wrist": "/so101/Geometry/base/shoulder/upper_arm/lower_arm/wrist",
    "gripper": "/so101/Geometry/base/shoulder/upper_arm/lower_arm/wrist/gripper",
    "moving_jaw_so101_v1": (
        "/so101/Geometry/base/shoulder/upper_arm/lower_arm/wrist/gripper/"
        "moving_jaw_so101_v1"
    ),
}


def mj_body_name(prim_path: str) -> str:
    """Newton names MuJoCo bodies after their prim path."""
    return prim_path.replace("/", "_")


def arm_mj_model(usd: Path = ARM_USD):
    """The arm alone, its base fixed at the origin, as a mujoco.MjModel."""
    import newton
    from newton.usd import SchemaResolverMjc, SchemaResolverNewton

    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(
        str(usd), schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()]
    )
    model = builder.finalize(device="cpu")
    return newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True).mj_model
