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

"""Run in Isaac Lab's environment: each rack task, two environments without
cameras, on pytest's --physics and --device. The target is moved by hand,
as no policy picks it up here."""

import math

import pytest

pytest.importorskip("isaaclab_newton")

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import (
    read_grasp,
    read_layout,
    read_rack,
    read_reach,
    read_stand,
)
from mahjong_lab.runtime import task_cfg
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.rack.instruction import instruction
from mahjong_lab.tasks.rack.spec import rack_spec
from mahjong_lab.tasks.stand.sampling import sampler
from mahjong_lab.tasks.stand.spec import stand_spec
from mahjong_lab.tasks.stand.success import Spot, inside, standing

TASKS = {
    "Mahjong-StandRack7TwosFaces-SO101-v1": (7, "twos", False),
    "Mahjong-StandRack1RedFaces-SO101-v1": (1, "red", False),
    "Mahjong-Rack7TwosFaces-SO101-v1": (7, "twos", True),
    "Mahjong-Rack1RedFaces-SO101-v1": (1, "red", True),
}
NUM_ENVS = 2
SEED = 7
LAYOUT = read_layout()
RACK = LAYOUT.rack
W, H, T = LAYOUT.tile_size
SPOT_XY = read_stand().spot_xy
DROP_XY = (LAYOUT.pad.center_xy[0] - LAYOUT.pad.size_xy[0] / 2 - 0.04, 0.08)
"""On the box's base board between the arm and the pad, out of both rooms."""


@pytest.fixture(scope="module", params=list(TASKS))
def rack(request, physics, device):
    from isaaclab.envs import ManagerBasedRLEnv

    env = ManagerBasedRLEnv(
        task_cfg(
            request.param,
            num_envs=NUM_ENVS,
            physics=physics,
            device=device,
            seed=SEED,
            cameras=False,
        )
    )
    try:
        _, extras = env.reset()
        yield env, extras, TASKS[request.param]
    finally:
        env.close()


def expected(num_tiles: int, faces: str, env_index: int, episode: int):
    """The stand task's episode of the same seed."""
    laying = sampler(
        stand_spec(num_tiles, faces), LAYOUT, read_reach(), read_grasp(), read_stand()
    )
    return laying.sample(episode_rng(SEED, env_index, episode))


def hold(env):
    return env.scene["robot"].data.default_joint_pos.torch.clone()


def target_pose(env, env_index: int):
    tiles = env.scene["tiles"]
    body = int(env.event_manager.get_term_cfg("lay_out").func.on_pad[env_index, 0])
    pose = torch.cat(
        [tiles.data.body_link_pos_w.torch, tiles.data.body_link_quat_w.torch], dim=-1
    )[env_index, body].clone()
    pose[:3] -= env.scene.env_origins[env_index]
    return body, pose


def place(env, env_index: int, xyz, quat) -> None:
    """The target's center to xyz in the scene's frame, turned to quat, at
    rest."""
    tiles = env.scene["tiles"]
    body, pose = target_pose(env, env_index)
    pose[:3] = (
        torch.tensor(xyz, dtype=pose.dtype, device=pose.device)
        + env.scene.env_origins[env_index]
    )
    pose[3:] = torch.tensor(quat, dtype=pose.dtype, device=pose.device)
    tiles.write_body_pose_to_sim_index(
        body_poses=pose[None, None], body_ids=[body], env_ids=[env_index]
    )
    tiles.write_body_velocity_to_sim_index(
        body_velocities=torch.zeros(1, 1, 6, device=pose.device),
        body_ids=[body],
        env_ids=[env_index],
    )


def seated_pose():
    """(center, quat (x, y, z, w)): in the groove against the stop and the
    back wall, leaning back with the floor, glyph toward front_cam; a little
    clear of each, to settle onto them."""
    lean = math.radians(RACK.lean_deg)
    up = np.array([math.sin(lean), 0.0, math.cos(lean)])
    face = np.array([-math.cos(lean), 0.0, math.sin(lean)])
    rot = np.column_stack([np.cross(up, face), up, face])
    xz = (
        np.array(RACK.floor_origin_xz)
        + (RACK.groove_width - T / 2 - 0.0003) * np.array(RACK.floor_along_xz)
        + (H / 2 + 0.0003) * np.array(RACK.floor_normal_xz)
    )
    local = np.array([xz[0], RACK.stop_face_y - W / 2 - 0.0005, xz[1]])
    turn = Rotation.from_quat(RACK.pose.rot).as_matrix()
    center = np.array(RACK.pose.pos) + turn @ local
    return center.tolist(), Rotation.from_matrix(turn @ rot).as_quat().tolist()


def run_until_ended(env, steps: int) -> list[list[bool]]:
    ended = []
    for _ in range(steps):
        _, _, terminated, _, _ = env.step(hold(env))
        ended.append(terminated.tolist())
        if terminated.any():
            break
    return ended


def test_reset_lays_the_decoys_out_as_the_stand_task(rack):
    env, extras, (num_tiles, faces, start_standing) = rack
    tiles = env.scene["tiles"]
    on_pad = env.event_manager.get_term_cfg("lay_out").func.on_pad
    pos = (tiles.data.body_link_pos_w.torch - env.scene.env_origins[:, None]).cpu()

    for e in range(NUM_ENVS):
        laid = expected(num_tiles, faces, e, 0).tiles
        names = [tiles.body_names[i] for i in on_pad[e].tolist()]
        assert [n.rsplit("_", 1)[0] for n in names] == [t.face_id for t in laid]
        first = 1 if start_standing else 0
        xy = pos[e, on_pad[e, first:].cpu(), :2].numpy()
        decoys = np.array([t.xy for t in laid[first:]]).reshape(-1, 2)
        assert np.allclose(xy, decoys, atol=1e-6)
    assert extras["instruction"] == [
        instruction(expected(num_tiles, faces, e, 0).target.face_id)
        for e in range(NUM_ENVS)
    ]


def test_a_rack_episode_starts_with_the_target_standing_off_the_spot(rack):
    env, _, (num_tiles, faces, start_standing) = rack
    if not start_standing:
        pytest.skip("a StandRack episode starts with the target on the pad")
    spec = rack_spec(num_tiles, faces, start_standing)
    pan = np.array(LAYOUT.pan_axis_xy)
    spot = Spot(
        xy=SPOT_XY,
        pan_xy=LAYOUT.pan_axis_xy,
        floor_z=LAYOUT.table_top_z,
        room=read_stand().keep_out,
    )
    starts = []
    for e in range(NUM_ENVS):
        _, pose = target_pose(env, e)
        center = pose[:3].cpu().numpy()
        rot = Rotation.from_quat(pose[3:].cpu().numpy()).as_matrix()
        to_arm = pan - center[:2]
        face = rot[:2, 2]
        turn = math.atan2(face[0] * to_arm[1] - face[1] * to_arm[0], face @ to_arm)
        starts.append(center)

        assert np.abs(center[:2] - np.array(SPOT_XY)).max() <= spec.start_offset_m
        assert abs(math.degrees(turn)) <= spec.start_yaw_deg + 1e-3
        assert center[2] == pytest.approx(LAYOUT.table_top_z + H / 2, abs=1e-6)
        assert standing(
            spec,
            LAYOUT.tile_size,
            spot,
            torch.tensor(center[None]),
            torch.tensor(rot)[None].float(),
        ).item()
    assert not np.allclose(starts[0], starts[1])


def test_holding_the_start_pose_ends_nothing_and_moves_no_tile(rack):
    env, _, (num_tiles, faces, start_standing) = rack
    env.reset()
    spec = rack_spec(num_tiles, faces, start_standing)
    start = [target_pose(env, e)[1] for e in range(NUM_ENVS)]
    for _ in range(spec.dwell_steps + 1):
        _, _, terminated, truncated, _ = env.step(hold(env))
        assert not terminated.any() and not truncated.any()

    for e in range(NUM_ENVS):
        _, pose = target_pose(env, e)
        assert (pose[:3] - start[e][:3]).norm().item() < 0.0005
        turned = (
            Rotation.from_quat(pose[3:].cpu().numpy())
            * Rotation.from_quat(start[e][3:].cpu().numpy()).inv()
        )
        assert turned.magnitude() < math.radians(0.5)


def test_a_tile_set_in_the_rack_succeeds_after_the_dwell(rack):
    env, _, (num_tiles, faces, start_standing) = rack
    env.reset()
    spec = rack_spec(num_tiles, faces, start_standing)
    place(env, 0, *seated_pose())
    ended = run_until_ended(env, spec.dwell_steps + 15)

    assert ended[-1] == [True, False]
    assert env.termination_manager.get_term("success").tolist() == [True, False]
    assert len(ended) >= spec.dwell_steps


def test_a_tile_lifted_and_let_fall_off_both_rooms_is_dropped(rack):
    env, _, (num_tiles, faces, start_standing) = rack
    env.reset()
    spec = rack_spec(num_tiles, faces, start_standing)
    point = torch.tensor([DROP_XY])
    assert not inside(point, read_stand().keep_out).item()
    assert not inside(point, read_rack().keep_out).item()
    _, pose = target_pose(env, 1)
    flat = Rotation.identity().as_quat().tolist()
    place(env, 1, (*DROP_XY, pose[2].item() + 0.03), flat)
    ended = run_until_ended(env, 3 * spec.dwell_steps)

    assert ended[-1] == [False, True]
    assert env.termination_manager.get_term("dropped").tolist() == [False, True]
