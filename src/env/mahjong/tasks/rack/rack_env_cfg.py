"""The rack tasks in Isaac Lab: the reach task's scene with the rack and no
tray, what the policy sees, how an episode is laid out and how it ends.
config/<arm>/ adds the actions, the number of tiles and where an episode
starts."""

from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from env.mahjong.scene_cfg import (
    PHYSICS_HZ,
    MahjongSceneCfg,
    PhysicsCfg,
    rack_cfg,
    tiles_cfg,
)
from env.mahjong.tasks.rack import mdp
from env.mahjong.tasks.rack.spec import rack_spec
from env.mahjong.tasks.reach.reach_env_cfg import ObservationsCfg, RewardsCfg
from env.mahjong.tasks.reach.spec import CONTROL_HZ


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
    success = DoneTerm(func=mdp.rack_outcome, params={"outcome": "success"})
    pushed = DoneTerm(func=mdp.rack_outcome, params={"outcome": "pushed"})
    dropped = DoneTerm(func=mdp.rack_outcome, params={"outcome": "dropped"})


@configclass
class RackEnvCfg(ManagerBasedRLEnvCfg):
    num_tiles: int = MISSING  # type: ignore[assignment]
    """Tiles on the pad, the target among them; the rest of RackSpec keeps
    its defaults."""
    faces: str | None = None
    """A name in FACE_SETS to lay out one tile of each of its faces only;
    None lays out all 42 (spec.rack_spec)."""
    start_standing: bool = False
    """Whether an episode starts with the target standing at the stand spot
    (a Rack task) rather than laid on the pad (a StandRack task)."""
    target_radius_m: float | None = None
    """How far from the pan axis the target may lie, in place of
    RackSpec's; None keeps the spec's."""
    start_offset_deg: float = 0.0
    """How far each joint may start from SO101_REST_DEG, drawn per episode
    (the reach task's mdp.offset_start); 0 starts every episode at rest."""
    grasp_spread_m: float = 0.0
    """StandSpec's, for a varying policy's grasps (tools.runtime.task_cfg's
    vary): the stand's first pick, in a StandRack task, draws its grasp."""
    scene: MahjongSceneCfg = MahjongSceneCfg(num_envs=1)
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()

    def __post_init__(self):
        spec = rack_spec(self.num_tiles, self.faces, self.start_standing)
        self.scene.tiles = tiles_cfg(spec.copies_per_face)
        self.scene.rack = rack_cfg()
        self.episode_length_s = spec.episode_length_s
        self.decimation = PHYSICS_HZ // CONTROL_HZ
        self.sim.dt = 1 / PHYSICS_HZ
        self.sim.render_interval = self.decimation
        # As the reach task's: RTX keeps the frame rendered before a reset.
        self.num_rerenders_on_reset = 3
        self.sim.physics = PhysicsCfg()
