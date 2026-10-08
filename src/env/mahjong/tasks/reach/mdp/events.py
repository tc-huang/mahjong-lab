"""The reach task's reset: laying an episode's tiles out."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import EventTermCfg, ManagerTermBase
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz

from env.mahjong.faces import faces, index
from env.mahjong.layout import read_layout, read_reach
from env.mahjong.scene_cfg import tile_names
from env.mahjong.tasks.reach.instruction import instruction
from env.mahjong.tasks.reach.sampling import Sampler, episode_rng
from env.mahjong.tasks.reach.spec import reach_spec
from env.mahjong.tasks.reach.success import face_corners

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class lay_out(ManagerTermBase):
    """Samples each resetting environment's episode, parks every tile and
    lays the episode's on the pad; keeps what the other terms need of it.

    An environment's episodes draw from episode_rng(seed, its index, its
    count of episodes so far), seed being cfg.seed, or 0 when it is None. env.extras gets "instruction", a sentence per
    environment, and "episode", its (seed, environment, episode) rows.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.spec = reach_spec(env.cfg.num_tiles, env.cfg.faces)
        self.seed = 0 if env.cfg.seed is None else env.cfg.seed
        self.layout = read_layout()
        self.sampler = Sampler(self.spec, self.layout, read_reach())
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

    def __call__(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None):
        tiles = env.scene["tiles"]
        every = torch.arange(env.num_envs)
        if env_ids is None:
            ids = every
        elif isinstance(env_ids, slice):
            ids = every[env_ids]
        else:
            ids = env_ids.cpu()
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
            self.instructions[env_id] = instruction(episode.target.face_id)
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


def step_physics_once(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None):
    """One physics step at startup. Until physics has stepped, RTX renders
    the scene as it was built whatever a reset writes, so the first reset's
    frames would show the arm straight up and no tiles on the pad, however
    often they are rendered again. The reset that follows lays every tile
    and the arm out anew."""
    env.sim.step(render=True)


def episode_term(env: ManagerBasedRLEnv) -> lay_out:
    """The lay_out term of env's reset events."""
    return env.event_manager.get_term_cfg("lay_out").func
