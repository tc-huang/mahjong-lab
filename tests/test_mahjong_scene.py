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

"""Run in Isaac Lab's environment: the scene on pytest's --physics and
--device, two environments each with a reach episode of MAX_TILES laid
out."""

from dataclasses import dataclass

import pytest

pytest.importorskip("isaaclab_newton")

import newton
import numpy as np
import torch
import warp as wp
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext, build_simulation_context
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz
from isaaclab_tasks.utils.hydra import resolve_presets
from scipy.spatial.transform import Rotation

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.runtime import presets
from mahjong_lab.scripted.kinematics import (
    DEVICE,
    FLOAT_TOLERANCE,
    IK_TOLERANCE,
    ArmKinematics,
)
from mahjong_lab.tasks.common.sampling import Sampler, episode_rng
from mahjong_lab.tasks.common.scene_cfg import (
    PHYSICS_HZ,
    MahjongSceneCfg,
    PhysicsCfg,
    tile_names,
    tiles_cfg,
)
from mahjong_lab.tasks.common.spec import MAX_TILES
from mahjong_lab.tasks.common.success import face_corners
from mahjong_lab.tasks.reach.spec import ReachSpec

pytestmark = pytest.mark.sim

NUM_ENVS = 2
SECONDS = 2
SPEC = ReachSpec(num_tiles=MAX_TILES)


@dataclass
class Settled:
    scene: InteractiveScene
    sim: SimulationContext
    laid: list[list[int]]
    """Per environment, the indices of the tiles on the pad."""
    shift: torch.Tensor
    """(envs, tiles): each tile's largest corner shift [m]."""
    constraints: int | None
    """The most constraint rows an environment needed; MuJoCo-Warp only."""
    contacts: float | None
    """The most contacts an environment needed, on average; MuJoCo-Warp only."""


def lay_out(scene: InteractiveScene) -> list[list[int]]:
    """Each environment's episode, as reach events will lay it out: every
    tile written, the episode's on the pad and the rest parked. OvPhysX
    writes an environment's every tile from its cached poses, so a write of
    some alone, right after the reset, put the others at zero."""
    layout = read_layout()
    tiles = scene["tiles"]
    sampler = Sampler(SPEC, layout, read_reach())
    parked = tiles.data.default_body_pose.torch.cpu()
    laid = []
    for env in range(NUM_ENVS):
        free = tile_names(SPEC.copies_per_face)
        poses = parked[env].clone()
        poses[:, :3] += scene.env_origins[env].cpu()
        ids = []
        for t in sampler.sample(episode_rng(0, env, 0)).tiles:
            name = next(n for n in free if n.rsplit("_", 1)[0] == t.face_id)
            free.remove(name)
            ids.append(tiles.body_names.index(name))
            pos = torch.tensor([*t.xy, layout.pad.top_z + layout.tile_size[2] / 2])
            yaw = torch.tensor([t.yaw])
            quat = quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), yaw)[0]
            poses[ids[-1]] = torch.cat([pos + scene.env_origins[env].cpu(), quat])
        tiles.write_body_pose_to_sim_index(
            body_poses=poses[None].to(scene.device), env_ids=[env]
        )
        laid.append(ids)
    return laid


def corners(scene: InteractiveScene) -> torch.Tensor:
    data = scene["tiles"].data
    return face_corners(
        data.body_link_pos_w.torch,
        matrix_from_quat(data.body_link_quat_w.torch),
        read_layout().tile_size,
    )


def pose_arm(settled: Settled, q: np.ndarray) -> None:
    """Put the arm at joint positions q, (envs, joints), without stepping."""
    robot = settled.scene["robot"]
    robot.write_joint_position_to_sim_index(
        position=torch.tensor(q, dtype=torch.float32, device=settled.scene.device),
        joint_ids=[robot.joint_names.index(j) for j in SO101_JOINTS],
    )
    settled.sim.forward()
    settled.scene.update(0.0)


def drive_arm(settled: Settled, q: np.ndarray, steps: int = 3) -> None:
    """Put the arm at q and step there, rendering, as an episode moves it:
    PhysX passes the links' poses on to the cameras only then."""
    robot = settled.scene["robot"]
    ids = [robot.joint_names.index(j) for j in SO101_JOINTS]
    target = torch.tensor(q, dtype=torch.float32, device=settled.scene.device)
    robot.write_joint_position_to_sim_index(position=target, joint_ids=ids)
    robot.actuators.target_command.set_position_index(value=target, joint_ids=ids)
    for _ in range(steps):
        settled.scene.write_data_to_sim()
        settled.sim.step(render=True)
        settled.scene.update(1 / PHYSICS_HZ)


def random_q(seed: int) -> np.ndarray:
    reach = ArmKinematics(read_layout(), batch=1)
    rng = np.random.default_rng(seed)
    return rng.uniform(reach.lower, reach.upper, (NUM_ENVS, len(SO101_JOINTS)))


def gripper_pose(settled: Settled) -> tuple[np.ndarray, np.ndarray]:
    robot = settled.scene["robot"]
    gripper = robot.body_names.index("gripper")
    pos = robot.data.body_link_pos_w.torch[:, gripper]
    rot = matrix_from_quat(robot.data.body_link_quat_w.torch[:, gripper])
    return pos.cpu().numpy(), rot.cpu().numpy()


@pytest.fixture(scope="module")
def settled(physics, device, mirabilis):
    """The scene after SECONDS of nothing touching the tiles."""
    cfg = resolve_presets(MahjongSceneCfg(num_envs=NUM_ENVS), presets(physics))
    if mirabilis:
        from isaaclab_mirabilis.renderer import MirabilisRendererCfg

        cfg.front_cam.renderer_cfg = MirabilisRendererCfg(quality=mirabilis)
        cfg.gripper_cam.renderer_cfg = MirabilisRendererCfg(quality=mirabilis)
    cfg.tiles = tiles_cfg(SPEC.copies_per_face)
    sim_cfg = resolve_presets(
        SimulationCfg(dt=1 / PHYSICS_HZ, physics=PhysicsCfg()), (physics,)
    )
    mjwarp = physics == "newton_mjwarp"
    with build_simulation_context(device=device, sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(cfg)
        sim.reset()
        laid = lay_out(scene)
        scene.update(0.0)
        start = corners(scene)
        constraints, contacts = None, None
        if mjwarp:
            from isaaclab_newton.physics.newton_manager import NewtonManager

            data = NewtonManager._solver.mjw_data
            constraints, contacts = 0, 0.0
        for _ in range(SECONDS * PHYSICS_HZ):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(1 / PHYSICS_HZ)
            if mjwarp:
                constraints = max(constraints, int(data.nefc.numpy().max()))
                contacts = max(contacts, data.nacon.numpy()[0] / NUM_ENVS)
        shift = (corners(scene) - start).norm(dim=-1).amax(dim=-1)
        yield Settled(scene, sim, laid, shift, constraints, contacts)


def test_the_episode_lies_on_the_pad(settled):
    layout = read_layout()
    z = settled.scene["tiles"].data.body_link_pos_w.torch[..., 2]
    on_pad = layout.pad.top_z + layout.tile_size[2] / 2

    for env, ids in enumerate(settled.laid):
        assert (z[env, ids] - on_pad).abs().max() < SPEC.max_corner_shift_m


def test_no_tile_moves_as_far_as_a_push(settled):
    assert settled.shift.max() <= SPEC.max_corner_shift_m


def test_the_solver_keeps_within_its_buffers(settled):
    if settled.constraints is None:
        pytest.skip("njmax and nconmax are MuJoCo-Warp's")
    solver = PhysicsCfg().newton_mjwarp.solver_cfg

    assert settled.constraints <= solver.njmax
    assert settled.contacts <= solver.nconmax


def test_the_jaw_tip_is_where_newtons_kinematics_put_it(settled):
    reach = ArmKinematics(read_layout(), batch=1)
    q = random_q(0)
    pose_arm(settled, q)
    pos, rot = gripper_pose(settled)
    tip = pos + rot @ reach.tip - settled.scene.env_origins.cpu().numpy()
    arm = read_layout().arm
    state = reach.model.state()

    for env in range(NUM_ENVS):
        joint_q = wp.array(q[env].astype(np.float32), dtype=wp.float32, device=DEVICE)
        newton.eval_fk(reach.model, joint_q, reach.model.joint_qd, state)
        body = state.body_q.numpy()[reach.gripper]
        expected = Rotation.from_quat(body[3:7]).apply(reach.tip) + body[:3]
        expected = Rotation.from_quat(arm.rot).apply(expected) + arm.pos
        assert np.linalg.norm(tip[env] - expected) < IK_TOLERANCE


def test_gripper_cam_rides_the_gripper(settled):
    cam = settled.scene["gripper_cam"]

    def in_gripper():
        pos, rot = gripper_pose(settled)
        return np.einsum("nji,nj->ni", rot, cam.data.pos_w.torch.cpu().numpy() - pos)

    # Two poses that touch nothing, so the steps add no contacts: the rest
    # pose, and the zero pose, the arm level 23 cm over the pad.
    robot = settled.scene["robot"]
    ids = [robot.joint_names.index(j) for j in SO101_JOINTS]
    rest = robot.data.default_joint_pos.torch[:, ids].cpu().numpy()
    drive_arm(settled, rest)
    before = in_gripper()
    drive_arm(settled, np.zeros_like(rest))
    after = in_gripper()

    assert np.abs(after - before).max() < FLOAT_TOLERANCE


def test_both_cameras_render(settled):
    width, height = read_layout().cameras.resolution

    for name in ("front_cam", "gripper_cam"):
        rgb = settled.scene[name].data.output["rgb"]
        assert tuple(rgb.shape) == (NUM_ENVS, height, width, 3)
