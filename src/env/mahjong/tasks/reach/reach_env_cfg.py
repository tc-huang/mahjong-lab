"""The reach task in Isaac Lab: the scene, what the policy sees, how an
episode is laid out and how it ends. config/<arm>/ adds the actions and the
number of tiles."""

from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from env.mahjong.assets import SO101_JOINTS
from env.mahjong.scene_cfg import PHYSICS_HZ, MahjongSceneCfg, PhysicsCfg, tiles_cfg
from env.mahjong.tasks.reach import mdp
from env.mahjong.tasks.reach.spec import CONTROL_HZ, reach_spec


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=list(SO101_JOINTS), preserve_order=True
                )
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class ImagesCfg(ObsGroup):
        """RGB as the cameras give it, as LeRobot records it."""

        front_cam = ObsTerm(
            func=mdp.image_rgb,
            params={"sensor_cfg": SceneEntityCfg("front_cam"), "normalize": False},
        )
        gripper_cam = ObsTerm(
            func=mdp.image_rgb,
            params={"sensor_cfg": SceneEntityCfg("gripper_cam"), "normalize": False},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class TaskCfg(ObsGroup):
        target_face = ObsTerm(func=mdp.target_face)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    images: ImagesCfg = ImagesCfg()
    task: TaskCfg = TaskCfg()


@configclass
class EventCfg:
    # The arm to its default pose; the tiles, a collection, are lay_out's.
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    lay_out = EventTerm(func=mdp.lay_out, mode="reset")
    offset_start = EventTerm(func=mdp.offset_start, mode="reset")
    step_physics_once = EventTerm(func=mdp.step_physics_once, mode="startup")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.reach_outcome, params={"outcome": "success"})
    pushed = DoneTerm(func=mdp.reach_outcome, params={"outcome": "pushed"})
    wrong_tile = DoneTerm(func=mdp.reach_outcome, params={"outcome": "wrong_tile"})


@configclass
class RewardsCfg:
    """None: the task is for imitation learning."""


@configclass
class ReachEnvCfg(ManagerBasedRLEnvCfg):
    num_tiles: int = MISSING  # type: ignore[assignment]
    """Tiles on the pad; the rest of ReachSpec keeps its defaults."""
    faces: str | None = None
    """A name in FACE_SETS to lay out one tile of each of its faces only;
    None lays out all 42 (spec.reach_spec)."""
    start_offset_deg: float = 0.0
    """How far each joint may start from SO101_REST_DEG, drawn per episode
    (mdp.offset_start); 0 starts every episode at rest."""
    scene: MahjongSceneCfg = MahjongSceneCfg(num_envs=1)
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()

    def __post_init__(self):
        spec = reach_spec(self.num_tiles, self.faces)
        self.scene.tiles = tiles_cfg(spec.copies_per_face)
        self.episode_length_s = spec.episode_length_s
        self.decimation = PHYSICS_HZ // CONTROL_HZ
        self.sim.dt = 1 / PHYSICS_HZ
        self.sim.render_interval = self.decimation
        # RTX cameras otherwise keep the frame rendered before a reset, so an
        # episode's first observation shows the last episode or an empty pad;
        # 3 as Isaac Lab's visuomotor tasks, letting RTX's temporal
        # antialiasing settle. Newton's renderer needs none.
        self.num_rerenders_on_reset = 3
        self.sim.physics = PhysicsCfg()
