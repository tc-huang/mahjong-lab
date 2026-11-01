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

"""The reset every mahjong task shares: laying an episode's tiles out, which
each task's lay_out completes, and where the arm starts."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.managers import EventTermCfg, ManagerTermBase
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.faces import faces, index
from mahjong_lab.layout import read_layout
from mahjong_lab.tasks.common.sampling import LayoutSpec, Sampler, episode_rng
from mahjong_lab.tasks.common.scene_cfg import tile_names
from mahjong_lab.tasks.common.success import face_corners

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

START_STREAM = 2
"""The spawn key of the arm's start within an episode's SeedSequence; the
scripted policy's is 1."""
LAY_OUT = "lay_out"
"""The name of the lay_out term in every task's events, which episode_term
looks up and TaskEnvCfg checks."""


def env_indices(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None
) -> torch.Tensor:
    """env_ids as an event gets them, as a CPU tensor of indices."""
    every = torch.arange(env.num_envs)
    if env_ids is None:
        return every
    if isinstance(env_ids, slice):
        return every[env_ids]
    return env_ids.cpu()


class lay_out(ManagerTermBase):
    """Samples each resetting environment's episode, parks every tile and
    lays the episode's on the pad; keeps what the other terms need of it.

    An environment's episodes draw from episode_rng(seed, its index, its
    count of episodes so far), seed being cfg.seed, or 0 when it is None,
    until reseed changes it.
    env.extras gets "instruction", a sentence per environment, and
    "episode", its (seed, environment, episode) rows. Each task's lay_out
    gives make_spec, make_sampler and instruction.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.spec = self.make_spec(env)
        self.seed = 0 if env.cfg.seed is None else env.cfg.seed
        self.layout = read_layout()
        self.sampler = self.make_sampler()
        tiles = env.scene["tiles"]
        self.copies: dict[str, list[int]] = {f.id: [] for f in faces()}
        for name in tile_names(self.spec.copies_per_face):
            self.copies[name.rsplit("_", 1)[0]].append(tiles.body_names.index(name))
        n, device = env.num_envs, env.device
        self.episodes = torch.zeros(n, dtype=torch.long)
        self.target_face = torch.zeros(n, dtype=torch.long, device=device)
        """Index into faces() of each environment's target."""
        self.on_pad = torch.zeros(
            n, self.spec.num_tiles, dtype=torch.long, device=device
        )
        """The tiles on the pad, by index in the collection; the target first."""
        self.laid_corners = torch.zeros(n, self.spec.num_tiles, 4, 3, device=device)
        """Where the corners of their faces were laid, in the world frame."""
        self.instructions = [""] * n

    def reseed(self, seed: int) -> None:
        """Draw the episodes from now on as a new env seeded with seed would:
        from seed, each environment's count starting over."""
        self.seed = seed
        self.episodes.zero_()

    def make_spec(self, env: ManagerBasedRLEnv) -> LayoutSpec:
        """The task's spec, from env.cfg."""
        raise NotImplementedError

    def make_sampler(self) -> Sampler:
        """The sampler laying self.spec's episodes out."""
        raise NotImplementedError

    def instruction(self, face_id: str) -> str:
        """The sentence naming face_id's tile as the target."""
        raise NotImplementedError

    def __call__(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None):
        tiles = env.scene["tiles"]
        ids = env_indices(env, env_ids)
        origins = env.scene.env_origins[ids]
        poses = tiles.data.default_body_pose.torch[ids].clone()
        poses[..., :3] += origins[:, None]
        z = self.layout.pad.top_z + self.layout.tile_size[2] / 2
        for row, env_id in enumerate(ids.tolist()):
            episode = self.sampler.sample(
                episode_rng(self.seed, env_id, int(self.episodes[env_id]))
            )
            free = {face: list(copies) for face, copies in self.copies.items()}
            for slot, tile in enumerate(episode.tiles):
                body = free[tile.face_id].pop(0)
                self.on_pad[env_id, slot] = body
                yaw = torch.tensor([tile.yaw], device=poses.device)
                poses[row, body, :3] = torch.tensor([*tile.xy, z], device=poses.device)
                poses[row, body, :3] += origins[row]
                poses[row, body, 3:] = quat_from_euler_xyz(0 * yaw, 0 * yaw, yaw)[0]
            self.target_face[env_id] = index(episode.target.face_id)
            self.instructions[env_id] = self.instruction(episode.target.face_id)
            self.episodes[env_id] += 1
        # On the env's device: PhysX's kernels take no CPU tensor there.
        on_device = ids.to(env.device)
        tiles.write_body_pose_to_sim_index(body_poses=poses, env_ids=on_device)
        tiles.write_body_velocity_to_sim_index(
            body_velocities=tiles.data.default_body_vel.torch[on_device].clone(),
            env_ids=on_device,
        )
        laid = torch.gather(
            poses, 1, self.on_pad[ids, :, None].expand(-1, -1, 7).to(poses.device)
        )
        self.laid_corners[ids] = face_corners(
            laid[..., :3], matrix_from_quat(laid[..., 3:]), self.layout.tile_size
        )
        env.extras["instruction"] = list(self.instructions)
        env.extras["episode"] = torch.stack(
            [
                torch.full_like(self.episodes, self.seed),
                torch.arange(env.num_envs),
                self.episodes - 1,
            ],
            dim=1,
        )


class offset_start(ManagerTermBase):
    """Starts each resetting environment's arm off its rest pose by up to
    cfg.start_offset_deg on every joint, uniformly within the joint's
    limits, drawn from the episode's own stream; at rest when that is 0.
    Runs after lay_out, which counts the episode."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        robot = env.scene["robot"]
        self.joints = [robot.joint_names.index(j) for j in SO101_JOINTS]
        rest = robot.data.default_joint_pos.torch[0, self.joints].cpu().numpy()
        limits = robot.data.soft_joint_pos_limits.torch[0, self.joints].cpu().numpy()
        offset = math.radians(env.cfg.start_offset_deg)
        self.low = np.maximum(rest - offset, limits[:, 0])
        self.high = np.minimum(rest + offset, limits[:, 1])
        self.enabled = offset > 0

    def __call__(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None):
        if not self.enabled:
            return
        episode = episode_term(env)
        ids = env_indices(env, env_ids)
        starts = [
            start_rng(episode.seed, e, int(episode.episodes[e]) - 1).uniform(
                self.low, self.high
            )
            for e in ids.tolist()
        ]
        robot = env.scene["robot"]
        robot.write_joint_position_to_sim_index(
            position=torch.tensor(
                np.array(starts), dtype=torch.float32, device=env.device
            ),
            joint_ids=self.joints,
            env_ids=ids.to(env.device),
        )


def start_rng(seed: int, env_index: int, episode_index: int) -> np.random.Generator:
    """The arm's start's own stream for an episode, apart from the layout's
    and the policy's."""
    sequence = np.random.SeedSequence(
        [seed, env_index, episode_index], spawn_key=(START_STREAM,)
    )
    return np.random.default_rng(sequence)


def step_physics_once(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None):
    """One physics step at startup. Until physics has stepped, RTX renders
    the scene as it was built whatever a reset writes, so the first reset's
    frames would show the arm straight up and no tiles on the pad, however
    often they are rendered again. The reset that follows lays every tile
    and the arm out anew."""
    env.sim.step(render=True)


def episode_term(env: ManagerBasedRLEnv) -> lay_out:
    """The lay_out term of env's reset events."""
    return env.event_manager.get_term_cfg(LAY_OUT).func
