"""Run the reach tasks outside Isaac Lab's CLI, on either physics engine.

The engine is a preset of scene_cfg.PhysicsCfg, picked with Isaac Lab's
resolve_presets as the CLI's physics= does, so the presets keep their own
settings. Isaac Lab's launch_simulation then starts Isaac Sim's Kit when the
engine needs it and does nothing for Newton. Kit starts once per process, so
one session holds every environment made in it, and starts before
anything imports pxr, which Kit's USD extensions cannot load after:

    with session("isaacsim_physx", "cuda:0"):
        env = make_env(5, num_envs=2, physics="isaacsim_physx", device="cuda:0")
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from isaaclab.app.sim_launcher import launch_simulation
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import env.mahjong.tasks  # noqa: F401
from env.mahjong.tasks.reach.config.so101 import task_id

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

PHYSICS = ("newton_mjwarp", "isaacsim_physx")
RENDERER = {"newton_mjwarp": "newton_renderer", "isaacsim_physx": "isaacsim_rtx"}
"""The cameras' renderer per engine. Under PhysX, Newton's renderer left
gripper_cam where it started: the links' poses only reach a camera prim
riding them through Kit's own cameras."""


def presets(physics: str) -> tuple[str, str]:
    """The presets to resolve for physics: the engine and its renderer."""
    assert physics in PHYSICS, physics
    return physics, RENDERER[physics]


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
    cfg = load_cfg_from_registry(task_id(num_tiles), "env_cfg_entry_point")
    cfg = resolve_presets(cfg, presets(physics))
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


def make_env(num_tiles: int, **kwargs) -> "ManagerBasedRLEnv":
    """The task as reach_cfg configures it, inside a session."""
    from isaaclab.envs import ManagerBasedRLEnv

    return ManagerBasedRLEnv(reach_cfg(num_tiles, **kwargs))
