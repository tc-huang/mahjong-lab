"""Between the reach env and its scripted policy: what the policy reads of
each episode, which is the env's own state, and ReachExpert, the policy
bound to an env, which plans each episode as it starts and gives the
policy's goals as the env's actions. The policy itself needs no Isaac
Lab."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat, quat_apply
from isaaclab_newton.physics import NewtonCfg

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.layout import Layout
from mahjong_lab.recording import plan_fields
from mahjong_lab.scripted.reach_policy import Plan, ReachPolicy, policy_rng
from mahjong_lab.tasks.common.mdp.events import episode_term

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def coulomb(env: ManagerBasedRLEnv) -> bool:
    """Whether the engine has the servo's Coulomb friction: Newton reads it
    from the arm's USD, PhysX does not."""
    return isinstance(env.cfg.sim.physics, NewtonCfg)


def make_policy(
    env: ManagerBasedRLEnv, layout: Layout, perturb: bool = False
) -> ReachPolicy:
    return ReachPolicy(layout, env.num_envs, coulomb(env), perturb)


def target_faces(
    env: ManagerBasedRLEnv, layout: Layout, env_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The centers and normals of the targets' faces, (n, 3) each, in the
    arm's frame."""
    episode = episode_term(env)
    data = env.scene["tiles"].data
    ids = torch.tensor(env_ids, device=env.device)
    body = episode.on_pad[ids, 0]
    pos = data.body_link_pos_w.torch[ids, body] - env.scene.env_origins[ids]
    normal = matrix_from_quat(data.body_link_quat_w.torch[ids, body])[..., :, 2]
    face = pos + normal * layout.tile_size[2] / 2
    arm = torch.tensor(layout.arm.pos, device=env.device)
    return (face - arm).cpu().numpy(), normal.cpu().numpy()


def joint_positions(env: ManagerBasedRLEnv, env_ids: list[int]) -> np.ndarray:
    """(n, joints), in SO101_JOINTS' order."""
    robot = env.scene["robot"]
    joints = [robot.joint_names.index(j) for j in SO101_JOINTS]
    return robot.data.joint_pos.torch[env_ids][:, joints].cpu().numpy()


def tip_errors(
    env: ManagerBasedRLEnv, layout: Layout, policy: ReachPolicy
) -> np.ndarray:
    """Where the fixed jaw's tip is against where each environment's plan
    hovers it, (envs, 3), in the arm's frame."""
    robot = env.scene["robot"]
    gripper = robot.body_names.index("gripper")
    pos = robot.data.body_link_pos_w.torch[:, gripper]
    quat = robot.data.body_link_quat_w.torch[:, gripper]
    offset = torch.tensor(layout.fixed_jaw_tip_in_gripper, device=env.device)
    tip = pos + quat_apply(quat, offset.expand_as(pos)) - env.scene.env_origins
    arm = torch.tensor(layout.arm.pos, device=env.device)
    hovers = np.array([plan.hover for plan in policy.plans if plan is not None])
    return (tip - arm).cpu().numpy() - hovers


def clearances(env: ManagerBasedRLEnv, policy: ReachPolicy) -> np.ndarray:
    """How high the arm's lowest collider below the tip stands above each
    environment's target face, (envs,) [m], by the policy's kinematics at
    the arm's joint positions."""
    _, lowest = policy.kinematics.forward(
        joint_positions(env, list(range(env.num_envs)))
    )
    faces = np.array([plan.face[2] for plan in policy.plans if plan is not None])
    return lowest - faces


def env_action(env: ManagerBasedRLEnv, goals: np.ndarray) -> torch.Tensor:
    """A policy's servo goals, (envs, joints), as env's action, absolute
    joint positions in SO101_JOINTS' order."""
    return torch.tensor(goals, dtype=torch.float32, device=env.device)


class ReachExpert:
    """The reach task's scripted policy bound to env: what reads env for
    it and gives its goals to env."""

    def __init__(
        self, env: ManagerBasedRLEnv, layout: Layout, perturb: bool = False
    ) -> None:
        self.env = env
        self.layout = layout
        self.policy = make_policy(env, layout, perturb)

    def reset(self, env_ids: list[int]) -> dict[int, Plan]:
        """Plan the episodes the environments env_ids have just begun, and
        have the env judge each one's success from its plan's judged_from;
        returns the plans, by environment."""
        if not env_ids:
            return {}
        episode = episode_term(self.env)
        faces, normals = target_faces(self.env, self.layout, env_ids)
        starts = joint_positions(self.env, env_ids)
        plans = {}
        for row, env_id in enumerate(env_ids):
            rng = policy_rng(episode.seed, env_id, int(episode.episodes[env_id]) - 1)
            new_plan = self.policy.reset(
                env_id, rng, starts[row], faces[row], normals[row]
            )
            episode.judged_from[env_id] = new_plan.judged_from
            plans[env_id] = new_plan
        return plans

    def select_action(self) -> torch.Tensor:
        """The policy's goals for this control step, the demonstration's
        own, which label the step, as env's action."""
        return env_action(self.env, self.policy.select_action())

    def pushed(self, intended_action: torch.Tensor) -> torch.Tensor:
        """What env is to take for the step select_action has just given
        intended_action for: intended_action, or, when the policy perturbs,
        the goals its pushes send (ReachPolicy.pushed)."""
        if not self.policy.perturb:
            return intended_action
        return env_action(self.env, self.policy.pushed())

    def plan_fields(self, plans: dict[int, Plan]) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of plans, as reset returns them,
        field by field (recording.plan_fields)."""
        return plan_fields(plans)


def episodes_ended(terminated: torch.Tensor, truncated: torch.Tensor) -> list[int]:
    """The environments whose episode a step ended, from env.step's
    terminated and truncated; the env has reset them, so their next
    episodes have just begun."""
    return (terminated | truncated).cpu().nonzero().flatten().tolist()
