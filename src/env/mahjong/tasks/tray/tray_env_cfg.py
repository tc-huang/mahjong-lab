"""The tray task in Isaac Lab: the reach task's scene with the tray, what
the policy sees, how an episode is laid out and how it ends. config/<arm>/
adds the actions and the number of tiles."""

from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from env.mahjong.scene_cfg import (
    PHYSICS_HZ,
    MahjongSceneCfg,
    PhysicsCfg,
    tiles_cfg,
    tray_cfg,
)
from env.mahjong.tasks.reach.reach_env_cfg import ObservationsCfg, RewardsCfg
from env.mahjong.tasks.reach.spec import CONTROL_HZ
from env.mahjong.tasks.tray import mdp
from env.mahjong.tasks.tray.spec import tray_spec


@configclass
class EventCfg:
    # The arm to its default pose; the tiles, a collection, are lay_out's.
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # Isaac Lab's reset_root_state_uniform on the arm's base, set with the
    # env's arm_pose_range (tools.runtime.task_cfg); none keeps it put.
    move_arm: EventTerm | None = None
    # mdp.move_front_cam, set with the env's front_cam_jitter.
    move_front_cam: EventTerm | None = None
    # Isaac Lab's reset_root_state_uniform on the tray, set with the env's
    # tray_pose_range; it moves only a kinematic tray (scene_cfg.tray_cfg).
    move_tray: EventTerm | None = None
    lay_out = EventTerm(func=mdp.lay_out, mode="reset")
    offset_start = EventTerm(func=mdp.offset_start, mode="reset")
    step_physics_once = EventTerm(func=mdp.step_physics_once, mode="startup")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.tray_outcome, params={"outcome": "success"})
    pushed = DoneTerm(func=mdp.tray_outcome, params={"outcome": "pushed"})
    dropped = DoneTerm(func=mdp.tray_outcome, params={"outcome": "dropped"})


@configclass
class TrayEnvCfg(ManagerBasedRLEnvCfg):
    num_tiles: int = MISSING  # type: ignore[assignment]
    """Tiles on the pad; the rest of TraySpec keeps its defaults."""
    faces: str | None = None
    """A name in FACE_SETS to lay out one tile of each of its faces only;
    None lays out all 42 (spec.tray_spec)."""
    target_radius_m: float | None = None
    """How far from the pan axis the target may lie, in place of TraySpec's,
    to lay targets nearer; None keeps the spec's."""
    start_offset_deg: float = 0.0
    """How far each joint may start from SO101_REST_DEG, drawn per episode
    (the reach task's mdp.offset_start); 0 starts every episode at rest."""
    grasp_spread_m: float = 0.0
    """TraySpec's, for a varying policy's grasps (tools.runtime.task_cfg's
    vary)."""
    arm_pose_range: dict[str, tuple[float, float]] | None = None
    """How far the arm's base may stand off where layout.json puts it, drawn
    per episode by Isaac Lab's reset_root_state_uniform (EventCfg.move_arm),
    as its pose_range: "x", "y", "z" [m], "roll", "pitch", "yaw" [rad]; None
    keeps it there. The pad, its tiles, the tray and front_cam stay."""
    tray_pose_range: dict[str, tuple[float, float]] | None = None
    """How far the tray may stand off where layout.json puts it, drawn per
    episode by Isaac Lab's reset_root_state_uniform (EventCfg.move_tray), as
    its pose_range: "x", "y" [m] and "yaw" [rad], on the box's base board;
    None keeps it there, a static collider."""
    tray_spread_m: float = 0.0
    """TraySpec's, for a moving tray."""
    front_cam_jitter: tuple[float, float] | None = None
    """How far front_cam may stand off where the scene puts it, drawn per
    episode by mdp.move_front_cam (EventCfg.move_front_cam): along each of
    the scene's axes [m] and about each of its own [rad]; None keeps it
    there."""
    scene: MahjongSceneCfg = MahjongSceneCfg(num_envs=1)
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()

    def __post_init__(self):
        spec = tray_spec(self.num_tiles, self.faces)
        self.scene.tiles = tiles_cfg(spec.copies_per_face)
        self.scene.tray = tray_cfg()
        self.episode_length_s = spec.episode_length_s
        self.decimation = PHYSICS_HZ // CONTROL_HZ
        self.sim.dt = 1 / PHYSICS_HZ
        self.sim.render_interval = self.decimation
        # As the reach task's: RTX keeps the frame rendered before a reset.
        self.num_rerenders_on_reset = 3
        self.sim.physics = PhysicsCfg()
