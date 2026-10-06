"""Run the reach tasks outside Isaac Lab's CLI, on either physics engine.

The engine is a preset of scene_cfg.PhysicsCfg, picked with Isaac Lab's
resolve_presets as the CLI's physics= does, so the presets keep their own
settings. Isaac Lab's launch_simulation then starts Isaac Sim's Kit when the
engine needs it and does nothing for Newton. Kit starts once per process, so
one session holds every environment made in it:

    with session("isaacsim_physx", "cuda:0"):
        env = make_env(5, num_envs=2, physics="isaacsim_physx", device="cuda:0")
"""

from collections.abc import Generator
from contextlib import contextmanager

from isaaclab.app.sim_launcher import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import env.mahjong.tasks  # noqa: F401
from env.mahjong.tasks.reach.config.so101 import task_id

PHYSICS = ("newton_mjwarp", "isaacsim_physx")


def reach_cfg(
    num_tiles: int,
    *,
    num_envs: int,
    physics: str,
    device: str,
    seed: int | None = None,
    cameras: bool = True,
):
    """The task's config on physics, the preset of scene_cfg.PhysicsCfg."""
    assert physics in PHYSICS, physics
    cfg = load_cfg_from_registry(task_id(num_tiles), "env_cfg_entry_point")
    cfg = resolve_presets(cfg, (physics,))
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    cfg.seed = seed
    if not cameras:
        cfg.scene.side_cam = None
        cfg.scene.gripper_cam = None
        cfg.observations.images = None
    return cfg


@contextmanager
def session(physics: str, device: str, cameras: bool = True) -> Generator[None]:
    """Starts what physics needs, Kit for PhysX, for the reach tasks."""
    cfg = reach_cfg(1, num_envs=1, physics=physics, device=device, cameras=cameras)
    with launch_simulation(cfg, {"headless": True, "device": device}):
        yield


def make_env(num_tiles: int, **kwargs) -> ManagerBasedRLEnv:
    """The task as reach_cfg configures it, inside a session."""
    return ManagerBasedRLEnv(reach_cfg(num_tiles, **kwargs))
