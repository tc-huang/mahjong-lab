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

"""Run in Isaac Lab's environment: the arm held over target tiles, on
pytest's --physics and --device, with and without the servo feedforward."""

import pytest

pytest.importorskip("isaaclab_newton")

import numpy as np
import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.utils.hydra import resolve_presets

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.runtime import presets
from mahjong_lab.scripted.feedforward import ServoFeedforward
from mahjong_lab.scripted.kinematics import IK_TOLERANCE, SEEDS, ArmKinematics
from mahjong_lab.tasks.common.sampling import Sampler, episode_rng
from mahjong_lab.tasks.common.scene_cfg import PHYSICS_HZ, MahjongSceneCfg, PhysicsCfg
from mahjong_lab.tasks.reach.spec import ReachSpec

pytestmark = pytest.mark.sim

EPISODES = 8
HOVER_M = 0.0045
"""The middle of the height band, until the scripted policy draws one."""
SECONDS = 1.5
SPEC = ReachSpec(num_tiles=1)


def hover_targets() -> np.ndarray:
    """Over the targets of EPISODES episodes, in the arm's frame."""
    layout = read_layout()
    sampler = Sampler(SPEC, layout, read_reach())
    face = layout.pad.top_z + layout.tile_size[2]
    xy = [sampler.sample(episode_rng(0, 0, e)).target.xy for e in range(EPISODES)]
    points = np.array([[x, y, face + HOVER_M] for x, y in xy])
    return points - np.array(layout.arm.pos)


def hover_poses(kinematics: ArmKinematics, targets: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(0)
    q = np.zeros((len(targets), len(SO101_JOINTS)), dtype=np.float32)
    solved = np.zeros(len(targets), dtype=bool)
    for _ in range(SEEDS):
        left = np.flatnonzero(~solved)
        if not len(left):
            break
        found = kinematics.solve(
            targets[left], kinematics.random_starts(rng, len(left))
        )
        good = kinematics.check(targets[left], found)
        q[left[good]] = found[good]
        solved[left[good]] = True
    assert solved.all(), "a target within reach found no pose"
    return q


@pytest.fixture(scope="module")
def errors(physics, device):
    """The tip's distance from its target after SECONDS, without and with
    the feedforward, per target."""
    layout = read_layout()
    kinematics = ArmKinematics(layout, batch=EPISODES)
    targets = hover_targets()
    q = hover_poses(kinematics, targets)
    goals = {
        "without": q,
        "with": ServoFeedforward(kinematics)(q.astype(float)).astype(np.float32),
    }
    cfg = resolve_presets(MahjongSceneCfg(num_envs=EPISODES), presets(physics))
    cfg.front_cam = None
    cfg.gripper_cam = None
    sim_cfg = resolve_presets(
        SimulationCfg(dt=1 / PHYSICS_HZ, physics=PhysicsCfg()), presets(physics)
    )
    out = {}
    with build_simulation_context(device=device, sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(cfg)
        sim.reset()
        robot = scene["robot"]
        ids = [robot.joint_names.index(j) for j in SO101_JOINTS]
        gripper = robot.body_names.index("gripper")
        tip = torch.tensor(layout.fixed_jaw_tip_in_gripper, device=scene.device)
        for name, goal in goals.items():
            robot.write_joint_position_to_sim_index(
                position=torch.tensor(q, device=scene.device), joint_ids=ids
            )
            robot.write_joint_velocity_to_sim_index(
                velocity=torch.zeros(EPISODES, len(ids), device=scene.device),
                joint_ids=ids,
            )
            robot.actuators.target_command.set_position_index(
                value=torch.tensor(goal, device=scene.device), joint_ids=ids
            )
            for _ in range(round(SECONDS * PHYSICS_HZ)):
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(1 / PHYSICS_HZ)
            pos = robot.data.body_link_pos_w.torch[:, gripper]
            quat = robot.data.body_link_quat_w.torch[:, gripper]
            at = pos + quat_apply(quat, tip.expand_as(pos)) - scene.env_origins
            reached = at.cpu().numpy() - np.array(layout.arm.pos)
            out[name] = np.linalg.norm(reached - targets, axis=1)
    return out


def test_without_it_the_tip_sags_past_the_height_band(errors):
    low, _ = SPEC.height_band_m

    assert errors["without"].max() > -low


def test_with_it_the_tip_holds_its_target(errors, physics):
    """To the IK's tolerance on Newton, whose model the feedforward is
    drawn from. PhysX's drives sag less, so the feedforward overshoots
    there: 0.165 mm at most on OvPhysX's official build. Elsewhere the tip
    holds within half the height band's room below the target."""
    low, _ = SPEC.height_band_m
    tolerance = IK_TOLERANCE if physics == "newton_mjwarp" else -low / 2
    assert errors["with"].max() < tolerance
