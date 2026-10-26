"""Isaac Lab environments of the SO-101 light box mahjong tasks.

One environment per task of layout.json: the static scene (with the rack for
the rack tasks), the SO-101, every tile on the pad and, for the tray tasks,
the tray, with absolute joint position targets as the action, as the Newton
examples' scripted policies send them. An episode ends when the task's
success check passes (terminations.py) or its time runs out. Physics is a
preset chosen at launch:

- physics=isaacsim_physx (default): PhysX, with Isaac Sim.
- physics=newton_mjwarp: Newton's MuJoCo-Warp solver; runs kit-less, also on
  the CPU (../docker/isaaclab-newton-cpu), at about 20 ms per control step for 4
  environments on 4 cores.

The arm keeps the timing of the Newton examples: 240 Hz physics, 60 Hz
control.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_tasks.utils import preset
from isaaclab_tasks.utils.presets import set_isaac_rtx_global_settings

from . import terminations
from .kinematics import ARM_USD
from .layout import LAB_ASSETS, cameras, read_layout

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
SIM_DT = 1 / 240
DECIMATION = 4

# The arm's MuJoCo actuators (SERVO in
# assets/robots/so_follower/build_so_follower.py, the STS3215 12 V at LeRobot's
# P 16) as Isaac Lab PD drives: kp, the joint's
# damping (the actuator has no kv), armature and the force range, half of it on
# the gripper as LeRobot sets. MuJoCo's frictionloss (0.2 N m) has no match:
# Isaac Lab's joint friction is a unitless PhysX coefficient. Nor does the
# firmware's rate limit and command delay, which Newton's Sim applies.
_KP = 18.2335
_KD = 1.2586
_ARMATURE = 0.028
_EFFORT_LIMIT = 6.3796
_GRIPPER_EFFORT_LIMIT = 6.3796 * 0.5

SO101_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ARM_USD),
        # Without its MuJoCo actuators and its fixed joint to the world: the
        # actuators below drive it, and fix_root_link anchors it in each env.
        variants={"simulator": "isaaclab"},
        fix_root_link=True,
        # The USD's joints have no UsdPhysics drives (its MuJoCo actuators are
        # off). Without one PhysX has no drive to set the PD gains on, and the
        # arm sags; an acceleration drive held it 20 times looser than Newton.
        joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
        joint_drive_props_create_if_missing=True,
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos=dict.fromkeys(JOINTS, 0.0)),
    actuators={
        "servos": ImplicitActuatorCfg(
            joint_names_expr=list(JOINTS[:-1]),
            stiffness=_KP,
            damping=_KD,
            armature=_ARMATURE,
            joint_effort_limit=_EFFORT_LIMIT,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=[JOINTS[-1]],
            stiffness=_KP,
            damping=_KD,
            armature=_ARMATURE,
            joint_effort_limit=_GRIPPER_EFFORT_LIMIT,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

# The Newton examples' solver settings (elliptic cone and impratio 10, from
# so101.usda's own physics scene, and MuJoCo's own contacts) on MuJoCo-Warp.
# Keep ls_iterations at its default of 50: at 15 the line search ran out on
# nearly every step and printed a warning each time.
PHYSICS = preset(
    default=PhysxCfg(),
    isaacsim_physx=PhysxCfg(),
    newton_mjwarp=NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            cone="elliptic",
            impratio=10.0,
            njmax=300,
            nconmax=600,
        ),
        num_substeps=1,
    ),
)


@configclass
class MahjongSceneCfg(InteractiveSceneCfg):
    """The static scene and the arm; the static scene's file, the tiles and the
    tray are set per task."""

    env_spacing = 1.2
    replicate_physics = True
    lightbox = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Env",
        spawn=sim_utils.UsdFileCfg(usd_path=str(LAB_ASSETS / "env_open.usda")),
    )
    robot: ArticulationCfg = SO101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class ActionsCfg:
    joint_positions = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(JOINTS),
        scale=1.0,
        use_default_offset=False,
        preserve_order=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=list(JOINTS), preserve_order=True
                )
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class NoRewardsCfg:
    """No rewards yet: the tasks are run by scripted policies."""


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Set per task; a scripted runner that judges episodes itself drops them.
    success: DoneTerm | None = None
    # Only the reach tasks fail early: settled over another tile.
    failure: DoneTerm | None = None


@configclass
class MahjongEnvCfg(ManagerBasedRLEnvCfg):
    """A task's scene; subclasses name the task, a key of layout.json, and
    give it its time."""

    task: str = "rack"
    scene: MahjongSceneCfg = MahjongSceneCfg(num_envs=4)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: NoRewardsCfg = NoRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        layout = read_layout(self.task)
        self.scene.lightbox = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Env",
            spawn=sim_utils.UsdFileCfg(usd_path=str(LAB_ASSETS / layout.env)),
        )
        self.scene.robot.init_state.pos = layout.arm.pos
        self.scene.robot.init_state.rot = layout.arm.rot
        if layout.tray:
            # Kinematic: it stays put, but a reset can move it.
            self.scene.tray = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Tray",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(LAB_ASSETS / f"tray_{layout.tray.variant}.usda")
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=layout.tray.pose.pos, rot=layout.tray.pose.rot
                ),
            )
        for name, pose in layout.tiles.items():
            setattr(
                self.scene,
                f"tile_{name}",
                RigidObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Tile_{name}",
                    spawn=sim_utils.UsdFileCfg(
                        usd_path=str(LAB_ASSETS / f"tile_{name}.usda")
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=pose.pos, rot=pose.rot
                    ),
                ),
            )
        self.terminations.success = DoneTerm(
            func=terminations.task_success, params={"task": self.task}
        )
        if layout.kind == "reach":
            self.terminations.failure = DoneTerm(
                func=terminations.task_failed, params={"task": self.task}
            )
        self.decimation = DECIMATION
        self.sim.dt = SIM_DT
        self.sim.render_interval = DECIMATION
        self.sim.physics = PHYSICS
        # From the arm's left, as the replay renders' close-ups.
        self.sim.default_visualizer_cfg = VisualizerCfg(
            eye=(-0.50, 0.30, 0.92), lookat=(-0.06, 0.0, 0.64)
        )


# The tasks, easier to harder. Each gets the time the Newton example's
# scripted policy is given.


@configclass
class MahjongTrayRoundEnvCfg(MahjongEnvCfg):
    """Seat the red dragon in the round tray's pocket, at any yaw."""

    task: str = "tray_round"
    episode_length_s: float = 20.0


@configclass
class MahjongTrayRectEnvCfg(MahjongEnvCfg):
    """Seat the red dragon in the tile-shaped tray's pocket, turned to fit."""

    task: str = "tray_rect"
    episode_length_s: float = 20.0


@configclass
class MahjongStandEnvCfg(MahjongEnvCfg):
    """Stand the red dragon up on its end at the target, glyph facing the arm."""

    task: str = "stand"
    episode_length_s: float = 30.0


@configclass
class MahjongRackOneEnvCfg(MahjongEnvCfg):
    """Set the red dragon in the rack against the stop."""

    task: str = "rack_one"
    episode_length_s: float = 50.0


@configclass
class MahjongRackTwoEnvCfg(MahjongEnvCfg):
    """Set the red dragon, then the green dragon, in the rack from the left."""

    task: str = "rack"
    episode_length_s: float = 90.0


# The reach tasks: hover the closed jaws over one tile and stay. They test
# telling the tiles apart, step by step, apart from grasping.


@configclass
class MahjongReachSingleEnvCfg(MahjongEnvCfg):
    """Hover over the 2 of dots, alone on the pad."""

    task: str = "reach_single"
    episode_length_s: float = 15.0


@configclass
class MahjongReachFixedEnvCfg(MahjongEnvCfg):
    """Hover over the 2 of dots, among seven tiles."""

    task: str = "reach_fixed"
    episode_length_s: float = 15.0


@configclass
class MahjongReachRandomEnvCfg(MahjongEnvCfg):
    """Hover over the tile the instruction names, among seven tiles."""

    task: str = "reach_random"
    episode_length_s: float = 15.0


def add_cameras(cfg: MahjongEnvCfg) -> None:
    """Add the scenes' side_cam and gripper_cam, as scene entities of those
    names, rendering RGB at the scenes' resolution. Rendering them costs time,
    so the tasks leave them out; Isaac Lab needs --enable_cameras for them."""
    spec = cameras()
    width, height = spec["resolution"]
    common = {
        "update_period": 0.0,
        "width": width,
        "height": height,
        "data_types": ["rgb"],
    }
    cfg.scene.side_cam = CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{spec['side_cam']['prim']}", spawn=None, **common
    )
    lens = spec["gripper_cam"]
    cfg.scene.gripper_cam = CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{lens['prim']}",
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=lens["focal_length"],
            horizontal_aperture=lens["horizontal_aperture"],
            vertical_aperture=lens["vertical_aperture"],
            clipping_range=tuple(spec["clipping_range"]),
        ),
        # The webcam's frame is already a USD camera frame.
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        **common,
    )
    # As Isaac Lab's visuomotor tasks render for imitation learning.
    for camera in (cfg.scene.side_cam, cfg.scene.gripper_cam):
        set_isaac_rtx_global_settings(camera.renderer_cfg, antialiasing_mode="DLAA")
    cfg.num_rerenders_on_reset = 3


# Kit's view, wider than the shared one: from outside the open front, above
# the arm's left, so the whole arm, the pad and the tray or rack show.
KIT_EYE = (-0.65, 0.35, 1.10)
KIT_LOOKAT = (-0.10, 0.0, 0.70)


def view_env0_in_kit(cfg: MahjongEnvCfg) -> None:
    """Aim the Kit viewport at env_0, from KIT_EYE. The shared view's eye and
    lookat are world coordinates, which with more than one environment fall
    between them, inside a light box's wall; only Kit can take them from an
    environment's origin. Its config needs Isaac Sim, so call this only for
    --viz kit."""
    from isaaclab_visualizers.kit import KitVisualizerCfg

    cfg.sim.default_visualizer_cfg = KitVisualizerCfg(
        eye=KIT_EYE, lookat=KIT_LOOKAT, origin_type="env", origin_env_index=0
    )
