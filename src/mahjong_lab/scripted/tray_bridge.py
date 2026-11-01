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

"""Between the tray env and its scripted policy: what the policy reads of
each episode, which is the env's own state, its plans, the pick's as each
episode begins and the place's once its tile is lifted, and TrayExpert,
the policy bound to an env, which makes those plans and gives the
policy's goals as the env's actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat

from mahjong_lab.layout import Layout
from mahjong_lab.scripted.bridge import coulomb, joint_positions
from mahjong_lab.scripted.expert import PlannedExpert
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.tray_policy import TrayPlan, TrayPolicy
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.tray.pose import tray_poses

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def arm_frames(
    env: ManagerBasedRLEnv, layout: Layout, env_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Where each environment's arm base stands, as the env's domain
    randomization may move it: its rotation, (n, 3, 3), and its shift from
    where layout.json puts it, (n, 3), in the scene's frame. The arm's own
    frame is the base's; layout.json's arm is not turned."""
    robot = env.scene["robot"]
    ids = torch.tensor(env_ids, device=env.device)
    pos = robot.data.root_link_pos_w.torch[ids] - env.scene.env_origins[ids]
    rot = matrix_from_quat(robot.data.root_link_quat_w.torch[ids])
    arm = torch.tensor(layout.arm.pos, device=env.device)
    return rot.cpu().numpy(), (pos - arm).cpu().numpy()


def in_arm_frame(
    env: ManagerBasedRLEnv,
    layout: Layout,
    env_ids: list[int],
    pos: torch.Tensor,
    rot: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Poses in the scene's frame, positions (n, 3) and rotations (n, 3, 3)
    as tensors, in each environment's arm's frame, as arrays."""
    turn, shift = arm_frames(env, layout, env_ids)
    rel = pos.cpu().numpy() - np.array(layout.arm.pos) - shift
    return (
        np.einsum("nji,nj->ni", turn, rel),
        np.einsum("nji,njk->nik", turn, rot.cpu().numpy()),
    )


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
    center, rot_np = in_arm_frame(env, layout, env_ids, pos, rot)
    yaw = np.arctan2(rot_np[:, 1, 0], rot_np[:, 0, 0])
    return center, rot_np, yaw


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
    return in_arm_frame(env, layout, env_ids, pos, rot)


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


def tray_frames(
    env: ManagerBasedRLEnv, layout: Layout, env_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Where each environment's tray stands, as the env's domain
    randomization may move it: its turn about +z, (n,) [rad], and its shift
    from where layout.json puts it, (n, 3), in the scene's frame."""
    pos, rot = tray_poses(env)
    ids = torch.tensor(env_ids, device=env.device)
    shift = pos[ids] - torch.tensor(layout.tray.pose.pos, device=env.device)
    yaw = torch.atan2(rot[ids, 1, 0], rot[ids, 0, 0])
    return yaw.cpu().numpy(), shift.cpu().numpy()


def sync_frames(
    env: ManagerBasedRLEnv, layout: Layout, policy: TrayPolicy, env_ids: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Give policy where the arm bases and trays of env_ids stand; returns
    them, as arm_frames and tray_frames do: the arm bases' turns and
    shifts, then the trays'."""
    turn, shift = arm_frames(env, layout, env_ids)
    tray_yaw, tray_shift = tray_frames(env, layout, env_ids)
    for row, env_id in enumerate(env_ids):
        policy.set_frame(env_id, turn[row], shift[row])
        policy.set_tray(env_id, float(tray_yaw[row]), tray_shift[row])
    return turn, shift, tray_yaw, tray_shift


@dataclass(frozen=True)
class PlannedPick:
    """An episode's pick as replan plans it, and where the episode's arm
    base and tray stood for it."""

    plan: TrayPlan
    arm_turn: np.ndarray
    """(3, 3): the arm base's turn about +z from where layout.json puts it."""
    arm_shift: np.ndarray
    """(3,): the arm base's shift from there [m]."""
    tray_yaw: float
    """The tray's turn about +z from where layout.json puts it [rad]."""
    tray_shift: np.ndarray
    """(3,): the tray's shift from there [m]."""


def replan(
    env: ManagerBasedRLEnv, layout: Layout, policy: TrayPolicy, env_ids: list[int]
) -> dict[int, PlannedPick]:
    """Plan the picks of the episodes the environments env_ids have just
    started; returns them, by environment."""
    if not env_ids:
        return {}
    episode = episode_term(env)
    turn, shift, tray_yaw, tray_shift = sync_frames(env, layout, policy, env_ids)
    centers, _, yaws = targets(env, layout, env_ids)
    starts = joint_positions(env, env_ids)
    picks = {}
    for row, env_id in enumerate(env_ids):
        rng = policy_rng(episode.seed, env_id, int(episode.episodes[env_id]) - 1)
        picks[env_id] = PlannedPick(
            policy.reset(env_id, rng, starts[row], centers[row], float(yaws[row])),
            turn[row],
            shift[row],
            float(tray_yaw[row]),
            tray_shift[row],
        )
    return picks


def place(env: ManagerBasedRLEnv, layout: Layout, policy: TrayPolicy) -> None:
    """Plan the places of the environments whose tiles are lifted."""
    lifted = [e for e in range(env.num_envs) if policy.lifted(e)]
    if lifted:
        local, turn = in_hand(env, layout, lifted)
        for row, env_id in enumerate(lifted):
            policy.place(env_id, local[row], float(turn[row]))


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


class TrayExpert(PlannedExpert[PlannedPick]):
    """The tray task's scripted policy bound to env."""

    policy: TrayPolicy

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        perturb: bool = False,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        super().__init__(env, layout)
        self.policy = TrayPolicy(
            layout, env.num_envs, coulomb(env), perturb, detour, vary, start_still_steps
        )

    def reset(self, env_ids: list[int]) -> dict[int, PlannedPick]:
        """Plan the picks of the episodes the environments env_ids have just
        begun; returns them, by environment."""
        return replan(self.env, self.layout, self.policy, env_ids)

    def select_action(self) -> torch.Tensor:
        """The policy's goals for this control step, the demonstration's
        own, which label the step, as env's action, once the places of the
        environments whose tiles are lifted are planned. The places stay
        the policy's own: nothing records them."""
        place(self.env, self.layout, self.policy)
        return super().select_action()

    def plan_fields(self, picks: dict[int, PlannedPick]) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of picks, as reset returns them,
        field by field (tray_plan_fields)."""
        return tray_plan_fields(self.env, picks)
