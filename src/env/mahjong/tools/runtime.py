"""Run the reach and tray tasks outside Isaac Lab's CLI, on either physics
engine.

The engine is a preset of scene_cfg.PhysicsCfg, picked with Isaac Lab's
resolve_presets as the CLI's physics= does, so the presets keep their own
settings. Isaac Lab's launch_simulation then starts Isaac Sim's Kit when the
engine needs it and does nothing for Newton. Kit starts once per process, so
one session holds every environment made in it, and starts before
anything imports pxr, which Kit's USD extensions cannot load after:

    with session("isaacsim_physx", "cuda:0"):
        env = make_env(5, num_envs=2, physics="isaacsim_physx", device="cuda:0")
"""

import math
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from isaaclab.app.sim_launcher import launch_simulation
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import env.mahjong.tasks  # noqa: F401
from env.mahjong.scene_cfg import PhysicsCfg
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
    faces: str | None = None,
    start_offset_deg: float = 0.0,
):
    """The reach task's config on physics, the preset of
    scene_cfg.PhysicsCfg; faces names a set in FACE_SETS to lay out instead
    of all 42, and start_offset_deg how far each joint may start from
    rest."""
    return task_cfg(
        task_id(num_tiles, faces),
        num_envs=num_envs,
        physics=physics,
        device=device,
        seed=seed,
        cameras=cameras,
        start_offset_deg=start_offset_deg,
    )


def task_cfg(
    task: str,
    *,
    num_envs: int,
    physics: str,
    device: str,
    seed: int | None = None,
    cameras: bool = True,
    start_offset_deg: float = 0.0,
    arm_shift_m: float = 0.0,
    arm_turn_rad: float = 0.0,
    vary: bool = False,
    cam_shift_m: float = 0.0,
    cam_turn_rad: float = 0.0,
    tray_shift_m: float = 0.0,
    tray_turn_rad: float = 0.0,
):
    """The registered task's config on physics, as reach_cfg's; a tray
    task's arm base moves per episode by up to arm_shift_m along each axis
    and arm_turn_rad about the vertical (TrayEnvCfg.arm_pose_range), its
    front_cam by up to cam_shift_m along each axis and cam_turn_rad about
    each (TrayEnvCfg.front_cam_jitter), its tray by up to tray_shift_m
    along x and y and tray_turn_rad about the vertical
    (TrayEnvCfg.tray_pose_range), and with vary a tray or stand task's
    tiles keep room for a varying policy's grasps."""
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg = resolve_presets(cfg, presets(physics))
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    cfg.seed = seed
    cfg.start_offset_deg = start_offset_deg
    if vary:
        from env.mahjong.scripted.grasp import (
            TILE_OFF_FIXED_JAW,
            TILE_OFF_FIXED_JAW_RANGE,
        )

        cfg.grasp_spread_m = TILE_OFF_FIXED_JAW_RANGE[1] - TILE_OFF_FIXED_JAW
    if arm_shift_m or arm_turn_rad:
        from isaaclab.envs.mdp import reset_root_state_uniform
        from isaaclab.managers import EventTermCfg, SceneEntityCfg

        cfg.arm_pose_range = {
            **{axis: (-arm_shift_m, arm_shift_m) for axis in ("x", "y", "z")},
            "yaw": (-arm_turn_rad, arm_turn_rad),
        }
        cfg.events.move_arm = EventTermCfg(
            func=reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": cfg.arm_pose_range,
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
    if tray_shift_m or tray_turn_rad:
        from isaaclab.envs.mdp import reset_root_state_uniform
        from isaaclab.managers import EventTermCfg, SceneEntityCfg

        from env.mahjong.layout import read_layout
        from env.mahjong.scene_cfg import tray_cfg

        cfg.scene.tray = tray_cfg(movable=True)
        cfg.tray_pose_range = {
            "x": (-tray_shift_m, tray_shift_m),
            "y": (-tray_shift_m, tray_shift_m),
            "yaw": (-tray_turn_rad, tray_turn_rad),
        }
        # Turned by t, the footprint's half size along x grows by at most
        # sy / 2 sin t, along y sx / 2 sin t.
        sx, sy, _ = read_layout().tray.size
        cfg.tray_spread_m = tray_shift_m + max(sx, sy) / 2 * math.sin(tray_turn_rad)
        cfg.events.move_tray = EventTermCfg(
            func=reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": cfg.tray_pose_range,
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("tray"),
            },
        )
    if (cam_shift_m or cam_turn_rad) and not cameras:
        raise ValueError("front_cam cannot move without the cameras")
    if cam_shift_m or cam_turn_rad:
        from isaaclab.managers import EventTermCfg

        from env.mahjong.tasks.tray.mdp import move_front_cam

        cfg.front_cam_jitter = (cam_shift_m, cam_turn_rad)
        cfg.events.move_front_cam = EventTermCfg(
            func=move_front_cam,
            mode="reset",
            params={"shift_m": cam_shift_m, "turn_rad": cam_turn_rad},
        )
        # Newton's renderer otherwise keeps rendering from where it started.
        cfg.scene.front_cam = cfg.scene.front_cam.replace(
            update_latest_camera_pose=True
        )
    if not cameras:
        cfg.scene.front_cam = None
        cfg.scene.gripper_cam = None
        cfg.observations.images = None
    return cfg


@contextmanager
def session(physics: str, device: str, cameras: bool = True) -> Generator[None]:
    """Starts what physics needs, Kit for PhysX, for the reach tasks."""
    cfg = reach_cfg(1, num_envs=1, physics=physics, device=device, cameras=cameras)
    with launch_simulation(cfg, {"headless": True, "device": device}):
        yield


def fail_inside(ok: bool) -> None:
    """Ends the process with 1 unless ok, called inside session: under
    PhysX, Kit ends the process with 0 as the session closes, whatever
    sys.exit is called with after it."""
    if not ok:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def make_env(num_tiles: int, **kwargs) -> "ManagerBasedRLEnv":
    """The task as reach_cfg configures it, inside a session."""
    from isaaclab.envs import ManagerBasedRLEnv

    return ManagerBasedRLEnv(reach_cfg(num_tiles, **kwargs))


OUTCOMES = ("success", "pushed", "wrong_tile", "dropped", "time_out")
"""The reach and tray tasks' termination terms."""


def outcome(env: "ManagerBasedRLEnv", env_index: int) -> str:
    """How env_index's episode, which ended this step, ended, by the terms
    the env has."""
    manager = env.termination_manager
    return next(
        name
        for name in OUTCOMES
        if name in manager.active_terms and bool(manager.get_term(name)[env_index])
    )


class SolverUse:
    """The most constraint rows and contacts, on average, an environment
    has needed of MuJoCo-Warp's njmax and nconmax; None on other engines."""

    def __init__(self, env: "ManagerBasedRLEnv", physics: str):
        self.num_envs = env.num_envs
        self.constraints: int | None = None
        self.contacts: float | None = None
        self.data = None
        if physics == "newton_mjwarp":
            from isaaclab_newton.physics.newton_manager import NewtonManager

            self.data = NewtonManager._solver.mjw_data
            self.constraints, self.contacts = 0, 0.0

    def update(self) -> None:
        if self.data is None or self.constraints is None or self.contacts is None:
            return
        self.constraints = max(self.constraints, int(self.data.nefc.numpy().max()))
        contacts = float(self.data.nacon.numpy()[0]) / self.num_envs
        self.contacts = max(self.contacts, contacts)

    @property
    def within(self) -> bool:
        """Whether the buffers held: always, where there are none."""
        if self.constraints is None or self.contacts is None:
            return True
        solver = PhysicsCfg().newton_mjwarp.solver_cfg
        return self.constraints <= solver.njmax and self.contacts <= solver.nconmax
