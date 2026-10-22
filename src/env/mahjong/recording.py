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

from env.mahjong.assets import SO101_JOINTS
from env.mahjong.faces import faces
from env.mahjong.tasks.reach.instruction import instruction
from env.mahjong.tasks.reach.mdp import episode_term
from env.mahjong.tasks.reach.spec import CONTROL_HZ

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from isaaclab.envs import ManagerBasedRLEnv

    from env.mahjong.scripted.rack_policy import RackPolicy
    from env.mahjong.scripted.reach_policy import ReachPolicy
    from env.mahjong.scripted.stand_policy import StandPolicy
    from env.mahjong.scripted.tray_policy import TrayPolicy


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


def record_plans(
    env: ManagerBasedRLEnv, policy: ReachPolicy, env_ids: list[int]
) -> None:
    """Add the plans of env_ids' episodes, which have just started, to their
    episodes."""
    if not env_ids:
        return
    plans = [policy.plans[e] for e in env_ids]
    if any(plan is None for plan in plans):
        raise RuntimeError(f"environments {env_ids} are not all planned")
    heights = torch.tensor(
        [[p.waypoint_height, p.hover_height] for p in plans if p is not None]
    )
    env.recorder_manager.add_to_episodes(
        "plan",
        {"waypoint_height": heights[:, :1], "hover_height": heights[:, 1:]},
        env_ids,
    )


def record_tray_plans(
    env: ManagerBasedRLEnv, policy: TrayPolicy, env_ids: list[int]
) -> None:
    """Add how far the tray policy leans the fingers to grasp in env_ids'
    episodes, which have just started, how far off the hover their
    approaches go, zeros for none, the grasp, hover and speed it drew, and
    where each arm's base stands, to their episodes."""
    if not env_ids:
        return
    plans = [policy.plans[e] for e in env_ids]
    if any(plan is None for plan in plans):
        raise RuntimeError(f"environments {env_ids} are not all planned")
    tilts = torch.tensor([[p.grasp_tilt] for p in plans if p is not None])
    detours = torch.tensor(
        np.array([p.detours.get("pick", np.zeros(4)) for p in plans if p is not None]),
        dtype=torch.float32,
    )
    drawn = torch.tensor(
        [[p.grasp_point[0], p.hover, p.approach_speed] for p in plans if p is not None],
        dtype=torch.float32,
    )
    frames = [policy.frames[e] for e in env_ids]
    shifts = torch.tensor(np.array([s for _, s in frames]), dtype=torch.float32)
    yaws = torch.tensor(
        [[np.arctan2(t[1, 0], t[0, 0])] for t, _ in frames], dtype=torch.float32
    )
    cam_shift, cam_turn = front_cam_draws(env, env_ids)
    trays = [policy.trays[e] for e in env_ids]
    tray_shifts = torch.tensor(np.array([s for _, s in trays]), dtype=torch.float32)
    tray_yaws = torch.tensor([[y] for y, _ in trays], dtype=torch.float32)
    env.recorder_manager.add_to_episodes(
        "plan",
        {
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
        },
        env_ids,
    )


def record_stand_plans(
    env: ManagerBasedRLEnv, policy: StandPolicy, env_ids: list[int]
) -> None:
    """Add how the stand policy's first pick off the pad goes in env_ids'
    episodes, which have just started, to their episodes, as
    record_tray_plans names them: how far the fingers lean, how far off the
    hover the approach goes, zeros for none, and the grasp, hover and speed
    drawn. An episode stopped before its first pick was planned records
    zeros."""
    if not env_ids:
        return
    picks = [policy.picks[e] for e in env_ids]
    rows = np.array(
        [
            [p.grasp_tilt, *p.detour, p.grasp_point[0], p.hover, p.speed]
            if p is not None
            else np.zeros(8)
            for p in picks
        ]
    )
    plan = torch.tensor(rows, dtype=torch.float32)
    env.recorder_manager.add_to_episodes(
        "plan",
        {
            "grasp_tilt": plan[:, :1],
            "pick_detour": plan[:, 1:5],
            "grasp_x": plan[:, 5:6],
            "hover": plan[:, 6:7],
            "approach_speed": plan[:, 7:],
        },
        env_ids,
    )


def record_rack_plans(
    env: ManagerBasedRLEnv, policy: RackPolicy, env_ids: list[int]
) -> None:
    """Add how the rack policy's pick of the standing tile goes in env_ids'
    episodes, which have just started standing, as record_stand_plans
    names a pick's: how far off the hover the approach goes, zeros for
    none, and the fixed jaw's gap, hover and speed drawn. A StandRack
    episode plans its rack pick only once the tile stands, mid-episode, so
    it records the stand's first pick instead (record_stand_plans)."""
    if not env_ids:
        return
    draws = [policy.draws[e] for e in env_ids]
    rows = np.array(
        [
            [
                *(np.zeros(4) if d.pick_detour is None else d.pick_detour),
                d.fixed_jaw_gap,
                d.hover,
                d.approach_speed,
            ]
            for d in draws
        ]
    )
    plan = torch.tensor(rows, dtype=torch.float32)
    env.recorder_manager.add_to_episodes(
        "plan",
        {
            "pick_detour": plan[:, :4],
            "fixed_jaw_gap": plan[:, 4:5],
            "hover": plan[:, 5:6],
            "approach_speed": plan[:, 6:],
        },
        env_ids,
    )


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
