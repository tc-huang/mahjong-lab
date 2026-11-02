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

from mahjong_lab.layout import Layout
from mahjong_lab.scripted.bridge import coulomb, joint_positions
from mahjong_lab.scripted.expert import PlannedExpert
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.reach_policy import Plan, ReachPolicy
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.reach.mdp.events import reach_term

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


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


def reach_plan_fields(plans: dict[int, Plan]) -> dict[str, torch.Tensor]:
    """What to record of plans, by environment, those of episodes that have
    just started, as ReachExpert.reset returns them: each field one row per plan,
    in plans' order. plans must not be empty."""
    heights = torch.tensor(
        [[p.waypoint_height, p.hover_height] for p in plans.values()]
    )
    return {"waypoint_height": heights[:, :1], "hover_height": heights[:, 1:]}


class ReachExpert(PlannedExpert[Plan]):
    """The reach task's scripted policy bound to env."""

    policy: ReachPolicy

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        perturb: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        super().__init__(env, layout)
        self.policy = ReachPolicy(
            layout, env.num_envs, coulomb(env), perturb, start_still_steps
        )

    def reset(self, env_ids: list[int]) -> dict[int, Plan]:
        """Plan the episodes the environments env_ids have just begun, and
        have the env judge each one's success from its plan's judged_from;
        returns the plans, by environment."""
        if not env_ids:
            return {}
        episode = reach_term(self.env)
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

    def plan_fields(self, plans: dict[int, Plan]) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of plans, as reset returns them,
        field by field (reach_plan_fields)."""
        return reach_plan_fields(plans)
