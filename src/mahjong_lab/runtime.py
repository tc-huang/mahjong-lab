# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run the mahjong tasks outside Isaac Lab's CLI, on any physics engine.

The engine is a preset of scene_cfg.PhysicsCfg, picked with Isaac Lab's
resolve_presets as the CLI's physics= does, so the presets keep their own
settings. Isaac Lab's launch_simulation then starts Isaac Sim's Kit when the
engine needs it, OVRTX for OvPhysX's cameras, and nothing for Newton. Kit
starts once per process, so one session holds every environment made in
it, and starts before anything imports pxr, which Kit's USD extensions
cannot load after:

    with session("isaacsim_physx", "cuda:0"):
        env = make_reach_env(5, num_envs=2, physics="isaacsim_physx", device="cuda:0")
"""

import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from isaaclab.app.sim_launcher import launch_simulation
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import mahjong_lab.tasks  # noqa: F401
from mahjong_lab.tasks.common.scene_cfg import PhysicsCfg
from mahjong_lab.tasks.common.spec import OUTCOMES
from mahjong_lab.tasks.reach.config.so101 import task_id
from mahjong_lab.tasks.tray.variation import STILL, TrayVariation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from mahjong_lab.engines import KITLESS, MIRABILIS_QUALITIES, PHYSICS, RENDERER

__all__ = ["KITLESS", "MIRABILIS_QUALITIES", "PHYSICS", "RENDERER"]


def presets(physics: str) -> tuple[str, str]:
    """The presets to resolve for physics: the engine and its renderer."""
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
    mirabilis: str | None = None,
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
        mirabilis=mirabilis,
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
    grasp_spread_m: float = 0.0,
    variation: TrayVariation = STILL,
    mirabilis: str | None = None,
):
    """The registered task's config on physics, as reach_cfg's; a tray
    task's arm base, front_cam and tray move per episode as variation says,
    and a picking task's tiles keep grasp_spread_m more room for a varying
    policy's grasps (scripted.grasp.VARY_SPREAD_M). mirabilis, one of
    MIRABILIS_QUALITIES, renders the cameras with mirabilis instead of the
    engine's renderer (render_with_mirabilis)."""
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg = resolve_presets(cfg, presets(physics))
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    cfg.seed = seed
    cfg.start_offset_deg = start_offset_deg
    if grasp_spread_m:
        cfg.grasp_spread_m = grasp_spread_m
    if not cameras:
        cfg.scene.front_cam = None
        cfg.scene.gripper_cam = None
        cfg.observations.images = None
    elif mirabilis:
        render_with_mirabilis(cfg, physics, mirabilis)
    if variation != STILL:
        cfg.apply_variation(variation)
    return cfg


def render_with_mirabilis(cfg, physics: str, quality: str) -> None:
    """Renders cfg's cameras with mirabilis, Metal's ray tracing on Apple
    Silicon (github.com/tc-huang/mirabilis), in quality, one of
    MIRABILIS_QUALITIES, in mirabilis' environment. It reads Newton's model,
    as Newton's renderer does, so it renders an engine without Kit,
    KITLESS."""
    if physics not in KITLESS:
        raise ValueError(f"mirabilis renders {', '.join(KITLESS)}, not {physics}")
    if quality not in MIRABILIS_QUALITIES:
        raise ValueError(f"mirabilis has no {quality} quality")
    from isaaclab_mirabilis.renderer import MirabilisRendererCfg

    cfg.scene.front_cam.renderer_cfg = MirabilisRendererCfg(quality=quality)
    cfg.scene.gripper_cam.renderer_cfg = MirabilisRendererCfg(quality=quality)


@contextmanager
def session(
    physics: str,
    device: str,
    cameras: bool = True,
    viz: str | None = None,
    mirabilis: str | None = None,
) -> Generator[None]:
    """Starts what physics needs, Kit for isaacsim_physx and OVRTX for
    ovphysx's cameras, for any mahjong task, from the reach task's config;
    with mirabilis, the quality the cameras render in
    (render_with_mirabilis), no renderer of the engine's. viz names Isaac
    Lab visualizers to watch it in, as its CLI's --viz does, e.g. "viser";
    OvPhysX takes any but kit."""
    cfg = reach_cfg(
        1,
        num_envs=1,
        physics=physics,
        device=device,
        cameras=cameras,
        mirabilis=mirabilis,
    )
    launcher = {"headless": True, "device": device}
    if viz:
        launcher["visualizer"] = viz
    with launch_simulation(cfg, launcher):
        if physics == "ovphysx":
            register_ovphysx_schemas()
        yield


def register_ovphysx_schemas() -> None:
    """Registers OvPhysX's USD schemas with pxr now. OvPhysX registers them
    only as it makes its first stage, and pxr's schema registry, once built,
    takes no more: a model read from USD before the first env, as the
    scripted policies' kinematics read the arm, left the tiles without
    their colliders, falling through the pad. Isaac Lab exposes the
    registration as OvPhysxManager's private method alone."""
    from isaaclab_ov.physics.ovphysx_manager import OvPhysxManager

    OvPhysxManager._ensure_physx_schemas_registered()


def fail_inside(ok: bool) -> None:
    """Ends the process with 1 unless ok, called inside session: under
    PhysX, Kit ends the process with 0 as the session closes, whatever
    sys.exit is called with after it."""
    if not ok:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def make_reach_env(num_tiles: int, **kwargs) -> "ManagerBasedRLEnv":
    """The reach task as reach_cfg configures it, inside a session."""
    from isaaclab.envs import ManagerBasedRLEnv

    return ManagerBasedRLEnv(reach_cfg(num_tiles, **kwargs))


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
