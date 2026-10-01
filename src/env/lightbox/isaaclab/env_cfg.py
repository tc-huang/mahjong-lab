"""Isaac Lab environments of the SO-101 light box rack tasks.

One environment per scene of scripts/build_lightbox.py that has the rack:
the static scene, the SO-101 and every tile on the pad, with absolute joint
position targets as the action, as src/env/lightbox/newton/rack.py's scripted
policy sends them. Physics is a preset chosen at launch:

- physics=isaacsim_physx (default): PhysX, with Isaac Sim.
- physics=newton_mjwarp: Newton's MuJoCo-Warp solver; runs kit-less, also on
  the CPU (docker/isaaclab-newton-cpu), at about 20 ms per control step for 4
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

# The arm's MuJoCo actuators (SERVO in scripts/build_so101_vinmooog.py, the
# STS3215 12 V at LeRobot's P 16) as Isaac Lab PD drives: kp, the joint's
# damping (the actuator has no kv), armature and the force range, half of it on
# the gripper as LeRobot sets. MuJoCo's frictionloss (0.2 N m) has no match:
# Isaac Lab's joint friction is a unitless PhysX coefficient.
_KP = 16.94
_KD = 1.259
_ARMATURE = 0.0280
_EFFORT_LIMIT = 6.58
_GRIPPER_EFFORT_LIMIT = 6.58 * 0.5

SO101_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(LAB_ASSETS / "so101.usda"),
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
    """The static scene and the arm; the tiles are added per task."""

    env_spacing = 1.2
    replicate_physics = True
    lightbox = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Env",
        spawn=sim_utils.UsdFileCfg(usd_path=str(LAB_ASSETS / "env_rack.usda")),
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
class NoTermsCfg:
    """No rewards or terminations: a scripted runner scores and ends episodes."""


@configclass
class MahjongEnvCfg(ManagerBasedRLEnvCfg):
    """A rack task's scene; subclasses name the task (see layout.SCENES)."""

    task: str = "sequence"
    scene: MahjongSceneCfg = MahjongSceneCfg(num_envs=4)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: NoTermsCfg = NoTermsCfg()
    terminations: NoTermsCfg = NoTermsCfg()

    def __post_init__(self) -> None:
        layout = read_layout(self.task)
        self.scene.robot.init_state.pos = layout.arm.pos
        self.scene.robot.init_state.rot = layout.arm.rot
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
        self.decimation = DECIMATION
        # Scripted episodes run to completion; the runner ends them.
        self.episode_length_s = 600.0
        self.sim.dt = SIM_DT
        self.sim.render_interval = DECIMATION
        self.sim.physics = PHYSICS
        # From the arm's left, as the replay renders' close-ups.
        self.sim.default_visualizer_cfg = VisualizerCfg(
            eye=(-0.50, 0.30, 0.92), lookat=(-0.06, 0.0, 0.64)
        )


@configclass
class MahjongRackEnvCfg(MahjongEnvCfg):
    task: str = "rack"


@configclass
class MahjongPickEnvCfg(MahjongEnvCfg):
    task: str = "pick"


@configclass
class MahjongSequenceEnvCfg(MahjongEnvCfg):
    task: str = "sequence"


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
