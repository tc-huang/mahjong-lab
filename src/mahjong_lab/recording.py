"""What a recorded reach, tray or stand episode holds, in the HDF5 layout of Isaac
Lab's recorders, and what its file's env_args say: the format
src/data/isaaclab_to_lerobot.py turns into a LeRobot dataset.

Each episode has, per control step, obs/joint_pos (6,), the joint positions
acted on, in SO101_JOINTS' order; obs/<camera> (height, width, 3) uint8, each
camera's RGB; actions (6,), the servo goals sent; intended_actions (6,),
the goals the demonstration intends, which label the step: the actions, but
while the scripted policy pushes the arm off its hover; and states, the
scene's after the step. Once per episode: initial_state; target (1,), the target's
face as an index into env_args' instructions; episode (3,), its (seed,
environment, episode) as the layout's random stream numbers them; and
plan/waypoint_height and plan/hover_height [m], as the reach policy drew
them, or plan/grasp_tilt [rad], how far the tray policy leaned the fingers,
plan/pick_detour (4,), plan/grasp_x [m], the tile's center along the
gripper's x as the pick planned it, plan/hover [m], plan/approach_speed
[m/s], plan/arm_shift (3,) [m] and plan/arm_yaw [rad], where the arm's
base stood off where layout.json puts it, and plan/cam_shift (3,) [m] and
plan/cam_turn (3,) [rad], how far front_cam stood off the scene's pose
(tasks.tray.mdp.move_front_cam), zeros where it stays, and plan/tray_shift
(3,) [m] and plan/tray_yaw [rad], where the tray stood off layout.json's;
a stand episode's plan/ has the first pick's of these, grasp_tilt,
pick_detour, grasp_x, hover and approach_speed. Its success attribute is the task's success termination. Successful
episodes go to the file, the others beside it, to <name>_failed.hdf5.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.envs.mdp.recorders.recorders_cfg import (
    InitialStateRecorderCfg,
    PostStepStatesRecorderCfg,
    PreStepActionsRecorderCfg,
)
from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg
from isaaclab.utils import configclass

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.faces import faces
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.spec import CONTROL_HZ
from mahjong_lab.tasks.reach.instruction import instruction

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.scripted.rack_policy import RackDraws
    from mahjong_lab.scripted.reach_policy import Plan
    from mahjong_lab.scripted.stand_policy import Pick
    from mahjong_lab.scripted.tray_bridge import PlannedPick


class ObservationsRecorder(RecorderTerm):
    """The observations each step acts on: the joint positions and every
    camera's RGB, moved to the CPU as they are taken: Isaac Lab keeps an
    episode's steps until it ends, and on the GPU the frames of StandRack's
    long episodes, 1.8 MB a step for each environment's two cameras, ran a
    48 GB GPU out of memory with 16 environments recording."""

    def record_pre_step(self):
        obs = self._env.obs_buf
        images = {name: rgb.cpu() for name, rgb in obs["images"].items()}
        return "obs", {"joint_pos": obs["policy"], **images}


class TargetRecorder(RecorderTerm):
    def record_post_reset(self, env_ids: Sequence[int]):
        return "target", episode_term(self._env).target_face[env_ids, None]


class EpisodeRecorder(RecorderTerm):
    def record_post_reset(self, env_ids: Sequence[int]):
        term = episode_term(self._env)
        ids = torch.as_tensor(env_ids, dtype=torch.long).cpu()
        seeds = torch.full_like(ids, term.seed)
        return "episode", torch.stack([seeds, ids, term.episodes[ids] - 1], dim=1)


@configclass
class ReachRecorderCfg(RecorderManagerBaseCfg):
    initial_state = InitialStateRecorderCfg()
    states = PostStepStatesRecorderCfg()
    actions = PreStepActionsRecorderCfg()
    obs = RecorderTermCfg(class_type=ObservationsRecorder)
    target = RecorderTermCfg(class_type=TargetRecorder)
    episode = RecorderTermCfg(class_type=EpisodeRecorder)
    dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_FAILED_IN_SEPARATE_FILES
    # Isaac Lab's gzip runs on one core and takes longer than the episodes
    # take to simulate; the files are deleted once converted.
    dataset_compression = False


def recorder_cfg(path: Path) -> ReachRecorderCfg:
    """Recorders writing to path, an .hdf5 file."""
    return ReachRecorderCfg(
        dataset_export_dir_path=str(path.parent), dataset_filename=path.stem
    )


def file_args(
    env: ManagerBasedRLEnv,
    physics: str,
    perturb: bool,
    instruct: Callable[[str], str] = instruction,
    extra: dict | None = None,
) -> dict:
    """The env_args of env's files: how to read their episodes, each target's
    instruction as instruct words it, and how they were varied: the arm's
    start offset, whether the policy pushed it, and any extra."""
    robot = env.scene["robot"]
    joints = [robot.joint_names.index(j) for j in SO101_JOINTS]
    limits = robot.data.joint_pos_limits.torch[0, joints]
    return {
        "sim_args": {
            "dt": env.cfg.sim.dt,
            "decimation": env.cfg.decimation,
            "num_envs": env.num_envs,
        },
        "fps": CONTROL_HZ,
        "task": None,
        "instructions": [instruct(f.id) for f in faces()],
        "joint_names": list(SO101_JOINTS),
        "joint_range": limits.tolist(),
        "cameras": list(env.observation_manager.active_terms["images"]),
        "num_tiles": env.cfg.num_tiles,
        "seed": episode_term(env).seed,
        "physics": physics,
        "start_offset_deg": env.cfg.start_offset_deg,
        "perturb": perturb,
        **(extra or {}),
    }


def describe_files(
    env: ManagerBasedRLEnv,
    physics: str,
    perturb: bool,
    instruct: Callable[[str], str] = instruction,
    extra: dict | None = None,
) -> None:
    """Have env's recorders write file_args into their files."""
    args = file_args(env, physics, perturb, instruct, extra)
    env.cfg.get_ep_meta = lambda: args


def plan_fields(plans: dict[int, Plan]) -> dict[str, torch.Tensor]:
    """What to record of plans, by environment, those of episodes that have
    just started, as ReachExpert.reset returns them: each field one row per plan,
    in plans' order. plans must not be empty."""
    heights = torch.tensor(
        [[p.waypoint_height, p.hover_height] for p in plans.values()]
    )
    return {"waypoint_height": heights[:, :1], "hover_height": heights[:, 1:]}


def tray_plan_fields(
    env: ManagerBasedRLEnv, picks: dict[int, PlannedPick]
) -> dict[str, torch.Tensor]:
    """What to record of picks, by environment, those of episodes that have
    just started, as TrayExpert.reset returns them, each field one row per
    pick, in picks' order: how far the tray policy leans the fingers to
    grasp, how far off the hover the approach goes, zeros for none, the
    grasp, hover and speed it drew, and where the arm's base, front_cam and
    the tray stand, front_cam's as env drew it. picks must not be empty."""
    env_ids = list(picks)
    plans = [pick.plan for pick in picks.values()]
    tilts = torch.tensor([[p.grasp_tilt] for p in plans])
    detours = torch.tensor(
        np.array([p.detours.get("pick", np.zeros(4)) for p in plans]),
        dtype=torch.float32,
    )
    drawn = torch.tensor(
        [[p.grasp_point[0], p.hover, p.approach_speed] for p in plans],
        dtype=torch.float32,
    )
    shifts = torch.tensor(
        np.array([pick.arm_shift for pick in picks.values()]), dtype=torch.float32
    )
    yaws = torch.tensor(
        [[np.arctan2(p.arm_turn[1, 0], p.arm_turn[0, 0])] for p in picks.values()],
        dtype=torch.float32,
    )
    cam_shift, cam_turn = front_cam_draws(env, env_ids)
    tray_shifts = torch.tensor(
        np.array([pick.tray_shift for pick in picks.values()]), dtype=torch.float32
    )
    tray_yaws = torch.tensor(
        [[pick.tray_yaw] for pick in picks.values()], dtype=torch.float32
    )
    return {
        "grasp_tilt": tilts,
        "pick_detour": detours,
        "grasp_x": drawn[:, :1],
        "hover": drawn[:, 1:2],
        "approach_speed": drawn[:, 2:],
        "arm_shift": shifts,
        "arm_yaw": yaws,
        "cam_shift": cam_shift,
        "cam_turn": cam_turn,
        "tray_shift": tray_shifts,
        "tray_yaw": tray_yaws,
    }


def stand_plan_fields(picks: dict[int, Pick | None]) -> dict[str, torch.Tensor]:
    """What to record of picks, by environment, the stand policy's first
    picks off the pad in episodes that have just started, as
    StandExpert.reset returns them, each field one row per pick, in picks'
    order, as tray_plan_fields names them: how far the fingers lean, how far
    off the hover the approach goes, zeros for none, and the grasp, hover
    and speed drawn. An episode stopped before its first pick was planned,
    None, records zeros. picks must not be empty."""
    rows = np.array(
        [
            [p.grasp_tilt, *p.detour, p.grasp_point[0], p.hover, p.speed]
            if p is not None
            else np.zeros(8)
            for p in picks.values()
        ]
    )
    plan = torch.tensor(rows, dtype=torch.float32)
    return {
        "grasp_tilt": plan[:, :1],
        "pick_detour": plan[:, 1:5],
        "grasp_x": plan[:, 5:6],
        "hover": plan[:, 6:7],
        "approach_speed": plan[:, 7:],
    }


def rack_plan_fields(draws: dict[int, RackDraws]) -> dict[str, torch.Tensor]:
    """What to record of draws, by environment, how the rack policy's pick
    of the standing tile goes in Rack episodes that have just started, as
    RackExpert.reset returns them, each field one row per draw, in draws'
    order, as stand_plan_fields names a pick's: how far off the hover the
    approach goes, zeros for none, and the fixed jaw's gap, hover and speed
    drawn. A StandRack episode plans its rack pick only once the tile
    stands, mid-episode, so it records the stand's first pick instead
    (stand_plan_fields). draws must not be empty."""
    rows = np.array(
        [
            [
                *(np.zeros(4) if d.pick_detour is None else d.pick_detour),
                d.fixed_jaw_gap,
                d.hover,
                d.approach_speed,
            ]
            for d in draws.values()
        ]
    )
    plan = torch.tensor(rows, dtype=torch.float32)
    return {
        "pick_detour": plan[:, :4],
        "fixed_jaw_gap": plan[:, 4:5],
        "hover": plan[:, 5:6],
        "approach_speed": plan[:, 6:],
    }


def front_cam_draws(
    env: ManagerBasedRLEnv, env_ids: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """How far env_ids' front_cam stands off the scene's pose, shift (n, 3)
    [m] and turn (n, 3) [rad], as tasks.tray.mdp.move_front_cam drew them;
    zeros if it does not move."""
    manager = env.event_manager
    if "move_front_cam" not in manager.active_terms.get("reset", []):
        zeros = torch.zeros(len(env_ids), 3)
        return zeros, zeros.clone()
    # A class term's cfg holds the term itself once the manager made it.
    term = manager.get_term_cfg("move_front_cam").func
    return term.shift[env_ids].cpu(), term.turn[env_ids].cpu()
