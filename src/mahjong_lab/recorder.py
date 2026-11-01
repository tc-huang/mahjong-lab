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

"""What a recorded reach, tray, stand or rack episode holds, in the HDF5
layout of Isaac Lab's recorders, and what its file's env_args say: the format
src/data/isaaclab_to_lerobot.py turns into a LeRobot dataset.

Each episode has, per control step, obs/joint_pos (6,), the joint positions
acted on, in SO101_JOINTS' order; obs/<camera> (height, width, 3) uint8, each
camera's RGB; actions (6,), the servo goals sent; intended_actions (6,),
the goals the demonstration intends, which label the step: the actions, but
while the scripted policy pushes the arm off its hover; states, the
scene's after the step; and tile_pose (tiles, 7), every tile's position
from the environment's origin and its quaternion after the step, which
states leaves out: Isaac Lab's InteractiveScene.get_state skips rigid
object collections. Once per episode: initial_state and
initial_tile_pose; laid_tiles (tiles,), the tiles on the pad by index in
the collection, the target first; target (1,), the target's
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
pick_detour, grasp_x, hover and approach_speed, as a StandRack episode's
does; a Rack episode's has how the pick of its standing tile went,
plan/pick_detour, plan/fixed_jaw_gap [m], how far in front of the face the
fixed jaw came down, plan/hover and plan/approach_speed, and
plan/slide_in [m], how far short of the stop its place set the tile down.
Each task's bridge in scripted makes its plan/ fields, its expert's
plan_fields; and outcome (1,), the termination term that ended it, as an
index into env_args' outcomes, -1 for none of them. Its success attribute
is the task's success termination.
Successful episodes go to the file, the others beside it, to
<name>_failed.hdf5.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp.recorders.recorders_cfg import (
    InitialStateRecorderCfg,
    PostStepStatesRecorderCfg,
    PreStepActionsRecorderCfg,
)
from isaaclab.managers import RecorderManager, RecorderTerm, RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.datasets import EpisodeData

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.faces import faces, index
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.spec import CONTROL_HZ, OUTCOMES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from isaaclab.envs import ManagerBasedRLEnv


def as_torch(data) -> torch.Tensor:
    """An asset's data as a tensor: Newton gives warp arrays."""
    return data.torch if hasattr(data, "torch") else data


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


class TilePosesRecorder(RecorderTerm):
    """Every tile's pose, position from the environment's origin and
    quaternion as Isaac Lab gives them, which the recorded states lack;
    nothing in a scene without tiles."""

    def poses(self) -> torch.Tensor | None:
        tiles = self._env.scene.rigid_object_collections.get("tiles")
        if tiles is None:
            return None
        pos = (
            as_torch(tiles.data.body_link_pos_w) - self._env.scene.env_origins[:, None]
        )
        return torch.cat([pos, as_torch(tiles.data.body_link_quat_w)], dim=-1)

    def record_post_reset(self, env_ids: Sequence[int]):
        poses = self.poses()
        return (None, None) if poses is None else ("initial_tile_pose", poses[env_ids])

    def record_post_step(self):
        poses = self.poses()
        return (None, None) if poses is None else ("tile_pose", poses)


class LaidTilesRecorder(RecorderTerm):
    """The tiles laid out on the pad, by index in the collection, the
    target first, as lay_out's on_pad holds them."""

    def record_post_reset(self, env_ids: Sequence[int]):
        return "laid_tiles", episode_term(self._env).on_pad[env_ids]


class TargetRecorder(RecorderTerm):
    def record_post_reset(self, env_ids: Sequence[int]):
        return "target", episode_term(self._env).target_face[env_ids, None]


class EpisodeRecorder(RecorderTerm):
    def record_post_reset(self, env_ids: Sequence[int]):
        term = episode_term(self._env)
        ids = torch.as_tensor(env_ids, dtype=torch.long).cpu()
        seeds = torch.full_like(ids, term.seed)
        return "episode", torch.stack([seeds, ids, term.episodes[ids] - 1], dim=1)


class OutcomeRecorder(RecorderTerm):
    """How each episode ended, as an index into OUTCOMES, -1 for none of
    them. Added to the episodes only, not returned: Isaac Lab resets an env
    before its first episode too, and an outcome there would export that
    empty episode as a failed one."""

    def record_pre_reset(self, env_ids: Sequence[int]):
        recorder = self._env.recorder_manager
        ended = [e for e in env_ids if not recorder.get_episode(e).is_empty()]
        if ended:
            recorder.add_to_episodes("outcome", outcome_codes(self._env, ended), ended)
        return None, None


def outcome_codes(env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> torch.Tensor:
    """(env_ids, 1): the first of OUTCOMES' terms each of env_ids ended by."""
    manager = env.termination_manager
    codes = torch.full((len(env_ids), 1), -1, dtype=torch.long)
    for code, name in reversed(list(enumerate(OUTCOMES))):
        if name in manager.active_terms:
            codes[manager.get_term(name)[list(env_ids)].cpu()] = code
    return codes


@configclass
class RecorderCfg(RecorderManagerBaseCfg):
    initial_state = InitialStateRecorderCfg()
    states = PostStepStatesRecorderCfg()
    actions = PreStepActionsRecorderCfg()
    obs = RecorderTermCfg(class_type=ObservationsRecorder)
    tiles = RecorderTermCfg(class_type=TilePosesRecorder)
    laid_tiles = RecorderTermCfg(class_type=LaidTilesRecorder)
    target = RecorderTermCfg(class_type=TargetRecorder)
    episode = RecorderTermCfg(class_type=EpisodeRecorder)
    outcome = RecorderTermCfg(class_type=OutcomeRecorder)
    dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_FAILED_IN_SEPARATE_FILES
    # Isaac Lab's gzip runs on one core and takes longer than the episodes
    # take to simulate; the files are deleted once converted.
    dataset_compression = False


class KeptRecorderManager(RecorderManager):
    """A recorder manager exporting only the episodes keep marks, for a
    served evaluation: Isaac Lab resets an environment within the step that
    ends its episode, and serve.py lets the next run on unreported until the
    batch resets. Those are dropped step by step, their frames with them, and
    never exported."""

    def __init__(self, cfg: RecorderCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.keep = [False] * env.num_envs

    def keep_all(self, keep: bool) -> None:
        """Mark every environment's episode, from now on, kept or not."""
        self.keep = [keep] * len(self.keep)
        self._clear()

    def drop(self, env_ids: Sequence[int]) -> None:
        """Keep none of env_ids' episodes from now on."""
        for env_id in env_ids:
            self.keep[env_id] = False
        self._clear()

    def _clear(self) -> None:
        for env_id, keep in enumerate(self.keep):
            if not keep and not self.get_episode(env_id).is_empty():
                self._episodes[env_id] = EpisodeData()

    def record_pre_step(self) -> None:
        super().record_pre_step()
        self._clear()

    def record_post_step(self) -> None:
        super().record_post_step()
        self._clear()

    def export_episodes(self, env_ids=None, demo_ids=None) -> None:
        self._clear()
        super().export_episodes(env_ids, demo_ids)


def recorder_cfg(path: Path) -> RecorderCfg:
    """Recorders writing to path, an .hdf5 file."""
    return RecorderCfg(
        dataset_export_dir_path=str(path.parent), dataset_filename=path.stem
    )


def tile_faces(env: ManagerBasedRLEnv) -> list[int]:
    """Each tile's face, an index into faces(), in the collection's order."""
    tiles = env.scene.rigid_object_collections.get("tiles")
    if tiles is None:
        return []
    return [index(name.rsplit("_", 1)[0]) for name in tiles.body_names]


def file_args(
    env: ManagerBasedRLEnv,
    physics: str,
    perturb: bool,
    instruct: Callable[[str], str],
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
        "tile_faces": tile_faces(env),
        "num_tiles": env.cfg.num_tiles,
        "seed": episode_term(env).seed,
        "physics": physics,
        "start_offset_deg": env.cfg.start_offset_deg,
        "perturb": perturb,
        "outcomes": list(OUTCOMES),
        **(extra or {}),
    }


def describe_files(
    env: ManagerBasedRLEnv,
    physics: str,
    perturb: bool,
    instruct: Callable[[str], str],
    extra: dict | None = None,
) -> None:
    """Have env's recorders write file_args into their files."""
    args = file_args(env, physics, perturb, instruct, extra)
    env.cfg.get_ep_meta = lambda: args
