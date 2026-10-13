"""Between the tray env and its scripted policy: what the policy reads of
each episode, which is the env's own state, and its plans, the pick's as
each episode starts and the place's once its tile is lifted. Steps the env
episode after episode, as the reach policy's rollout does."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat

from env.mahjong.layout import Layout
from env.mahjong.scripted.bridge import coulomb, joint_positions
from env.mahjong.scripted.reach_policy import policy_rng
from env.mahjong.scripted.rollout import Step
from env.mahjong.scripted.tray_policy import TrayPolicy
from env.mahjong.tasks.reach.mdp import episode_term

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def make_policy(
    env: ManagerBasedRLEnv,
    layout: Layout,
    perturb: bool = False,
    detour: bool = False,
) -> TrayPolicy:
    return TrayPolicy(layout, env.num_envs, coulomb(env), perturb, detour)


def targets(
    env: ManagerBasedRLEnv, layout: Layout, env_ids: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The targets' centers, (n, 3) in the arm's frame, rotations,
    (n, 3, 3), and yaws, (n,) [rad]."""
    episode = episode_term(env)
    data = env.scene["tiles"].data
    ids = torch.tensor(env_ids, device=env.device)
    body = episode.on_pad[ids, 0]
    pos = data.body_link_pos_w.torch[ids, body] - env.scene.env_origins[ids]
    rot = matrix_from_quat(data.body_link_quat_w.torch[ids, body])
    arm = torch.tensor(layout.arm.pos, device=env.device)
    rot_np = rot.cpu().numpy()
    yaw = np.arctan2(rot_np[:, 1, 0], rot_np[:, 0, 0])
    return (pos - arm).cpu().numpy(), rot_np, yaw


def gripper_poses(
    env: ManagerBasedRLEnv, layout: Layout, env_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The gripper body's origins, (n, 3) in the arm's frame, and
    rotations, (n, 3, 3)."""
    robot = env.scene["robot"]
    gripper = robot.body_names.index("gripper")
    ids = torch.tensor(env_ids, device=env.device)
    pos = robot.data.body_link_pos_w.torch[ids, gripper] - env.scene.env_origins[ids]
    rot = matrix_from_quat(robot.data.body_link_quat_w.torch[ids, gripper])
    arm = torch.tensor(layout.arm.pos, device=env.device)
    return (pos - arm).cpu().numpy(), rot.cpu().numpy()


def in_hand(
    env: ManagerBasedRLEnv, layout: Layout, env_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Where each target sits in the hand: its center, (n, 3) in the
    gripper's frame, and its x's turn from the gripper's x about the
    gripper's z, (n,) [rad]."""
    center, rot, _ = targets(env, layout, env_ids)
    origin, grip = gripper_poses(env, layout, env_ids)
    local = np.einsum("nji,nj->ni", grip, center - origin)
    x = np.einsum("nji,nj->ni", grip, rot[:, :, 0])
    return local, np.arctan2(x[:, 1], x[:, 0])


def replan(
    env: ManagerBasedRLEnv, layout: Layout, policy: TrayPolicy, env_ids: list[int]
) -> None:
    """Plan the picks of the episodes the environments env_ids have just
    started."""
    if not env_ids:
        return
    episode = episode_term(env)
    centers, _, yaws = targets(env, layout, env_ids)
    starts = joint_positions(env, env_ids)
    for row, env_id in enumerate(env_ids):
        rng = policy_rng(episode.seed, env_id, int(episode.episodes[env_id]) - 1)
        policy.reset(env_id, rng, starts[row], centers[row], float(yaws[row]))


def place(env: ManagerBasedRLEnv, layout: Layout, policy: TrayPolicy) -> list[int]:
    """Plan the places of the environments whose tiles are lifted; returns
    them."""
    lifted = [e for e in range(env.num_envs) if policy.lifted(e)]
    if lifted:
        local, turn = in_hand(env, layout, lifted)
        for row, env_id in enumerate(lifted):
            policy.place(env_id, local[row], float(turn[row]))
    return lifted


def rollout(
    env: ManagerBasedRLEnv, layout: Layout, policy: TrayPolicy
) -> Iterator[Step]:
    """Reset env, then step it with policy for as long as the caller
    iterates; each step is yielded before the episodes it ended are
    replanned. Each step adds the goals the policy intended to the env's
    recorded episodes as intended_actions, apart from the pushed ones it
    took."""
    env.reset()
    planned = list(range(env.num_envs))
    while True:
        start = time.perf_counter()
        replan(env, layout, policy, planned)
        place(env, layout, policy)
        planning_s = time.perf_counter() - start
        goals = policy.act()
        intended = torch.tensor(goals.intended, dtype=torch.float32, device=env.device)
        taken = torch.tensor(goals.taken, dtype=torch.float32, device=env.device)
        env.recorder_manager.add_to_episodes("intended_actions", intended)
        _, _, terminated, truncated, _ = env.step(taken)
        ended = (terminated | truncated).cpu().nonzero().flatten().tolist()
        yield Step(planned, ended, planning_s)
        planned = ended
