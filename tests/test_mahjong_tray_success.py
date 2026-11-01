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

import math

import torch
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_layout
from mahjong_lab.tasks.common.success import face_corners
from mahjong_lab.tasks.tray.spec import TraySpec
from mahjong_lab.tasks.tray.success import judge, seated

SPEC = TraySpec(num_tiles=2)
LAYOUT = read_layout()
TRAY = LAYOUT.tray
SIZE = LAYOUT.tile_size
W, H, T = SIZE
PAD_Z = LAYOUT.pad.top_z + T / 2
LAID = (0.0, 0.0, PAD_Z)
DECOY = (0.1, 0.0, PAD_Z)
TX, TY, TZ = TRAY.pose.pos
SEATED = (TX, TY, TZ + TRAY.seated_tile_center_z)
ALONG = Rotation.from_euler("z", 90, degrees=True).as_matrix()
"""The tile's long side, its y, along the pocket's long axis, the tray's x."""
AWAY = (0.0, 0.0, 0.3)
"""A grasp point far from every tile: the hand is empty."""
HELD = 0.098
"""The gripper joint's position on a held tile [rad]."""
OPEN = 0.13
"""As the jaws open in the pocket [rad]."""


def rot(matrix=None) -> torch.Tensor:
    return torch.eye(3) if matrix is None else torch.tensor(matrix, dtype=torch.float32)


def one(pos, matrix=None):
    return torch.tensor([pos], dtype=torch.float32), rot(matrix)[None]


def run(path, decoy=DECOY):
    """The verdicts over path, a list of (target center, target rotation,
    grasp point[, gripper position]) per step, the gripper at HELD unless
    given, the decoy at decoy throughout."""
    laid_pos = torch.tensor([[LAID, DECOY]], dtype=torch.float32)
    laid_rot = torch.eye(3).expand(1, 2, 3, 3)
    laid_corners = face_corners(laid_pos, laid_rot, SIZE)
    seated_steps = torch.zeros(1, dtype=torch.long)
    loose_steps = torch.zeros(1, dtype=torch.long)
    lifted = torch.zeros(1, dtype=torch.bool)
    verdicts = []
    for center, matrix, grasp, *jaw in path:
        pos = torch.tensor([[center, decoy]], dtype=torch.float32)
        rots = torch.stack([rot(matrix), torch.eye(3)])[None]
        verdict = judge(
            SPEC,
            SIZE,
            TRAY,
            seated_steps=seated_steps,
            loose_steps=loose_steps,
            lifted=lifted,
            grasp_point=torch.tensor([grasp], dtype=torch.float32),
            gripper=torch.tensor([jaw[0] if jaw else HELD]),
            tile_pos=pos,
            tile_rot=rots,
            laid_pos=laid_pos[:, 0],
            laid_corners=laid_corners,
        )
        seated_steps, loose_steps, lifted = (
            verdict.seated_steps,
            verdict.loose_steps,
            verdict.lifted,
        )
        verdicts.append(verdict)
    return verdicts


def lifted_up():
    """Picked up and held 3 cm above where it was laid."""
    up = (LAID[0], LAID[1], LAID[2] + 0.03)
    return [(up, None, up)] * 5


def test_a_seated_tile_sits_in_the_pocket():
    assert seated(*one(SEATED, ALONG), SIZE, TRAY).item()


def test_a_tile_across_the_pocket_rests_on_its_rim_unseated():
    rim = TZ + TRAY.size[2] + T / 2
    assert not seated(*one((SEATED[0], SEATED[1], rim)), SIZE, TRAY).item()


def test_a_tile_too_high_or_tilted_is_not_seated():
    high = (SEATED[0], SEATED[1], SEATED[2] + 2 * TRAY.seated_height_tolerance)
    assert not seated(*one(high, ALONG), SIZE, TRAY).item()
    tilted = (
        ALONG
        @ Rotation.from_euler("x", TRAY.max_tilt_deg + 1, degrees=True).as_matrix()
    )
    assert not seated(*one(SEATED, tilted), SIZE, TRAY).item()


def test_placing_and_letting_go_succeeds_after_the_dwell():
    path = lifted_up() + [(SEATED, ALONG, SEATED)] * 5
    path += [(SEATED, ALONG, AWAY)] * SPEC.dwell_steps
    verdicts = run(path)
    assert verdicts[-1].success.item()
    assert not verdicts[-2].success.item()
    assert not any(v.failure.item() for v in verdicts)


def test_holding_the_tile_in_the_pocket_is_not_success():
    path = lifted_up() + [(SEATED, ALONG, SEATED)] * (2 * SPEC.dwell_steps)
    assert not any(v.success.item() for v in run(path))


def test_opening_the_jaws_on_a_seated_tile_succeeds_after_the_dwell():
    path = lifted_up() + [(SEATED, ALONG, SEATED)] * 5
    path += [(SEATED, ALONG, SEATED, OPEN)] * SPEC.dwell_steps
    verdicts = run(path)
    assert verdicts[-1].success.item()
    assert not verdicts[-2].success.item()


def test_jaws_short_of_released_on_a_seated_tile_are_not_success():
    ajar = SPEC.released_rad - 0.01
    path = lifted_up() + [(SEATED, ALONG, SEATED, ajar)] * (2 * SPEC.dwell_steps)
    assert not any(v.success.item() for v in run(path))


def test_letting_go_off_the_pocket_is_a_drop():
    off = (LAID[0] + 0.05, LAID[1], LAID[2])
    path = lifted_up() + [(off, None, AWAY)] * SPEC.dwell_steps
    verdicts = run(path)
    assert verdicts[-1].dropped.item()
    assert not verdicts[-2].dropped.item()


def test_a_tile_never_picked_up_is_not_dropped():
    path = [(LAID, None, AWAY)] * (2 * SPEC.dwell_steps)
    assert not any(v.dropped.item() for v in run(path))


def test_moving_the_target_is_not_a_push_but_moving_a_decoy_is():
    nudged = (LAID[0] + 0.01, LAID[1], LAID[2])
    assert not run([(nudged, None, AWAY)])[-1].pushed.item()
    decoy = (DECOY[0] + 0.002, DECOY[1], DECOY[2])
    assert run([(LAID, None, AWAY)], decoy=decoy)[-1].pushed.item()


def test_a_tile_held_in_the_air_is_not_dropped():
    path = lifted_up() * (SPEC.dwell_steps // 5 + 2)
    assert not any(v.failure.item() for v in run(path))


def test_a_tile_held_near_one_end_in_the_air_is_not_dropped():
    up = (LAID[0], LAID[1], LAID[2] + 0.03)
    by_its_end = (up[0], up[1] + H / 2, up[2])
    path = lifted_up() + [(by_its_end, None, up)] * (2 * SPEC.dwell_steps)
    assert not any(v.failure.item() for v in run(path))


def test_a_tile_past_the_held_radius_is_dropped():
    up = (LAID[0], LAID[1], LAID[2] + 0.03)
    slipped = (up[0], up[1], up[2] - SPEC.held_m * 1.1)
    path = lifted_up() + [(slipped, None, up)] * SPEC.dwell_steps
    assert run(path)[-1].dropped.item()


def test_the_hand_radii_come_from_the_tile():
    assert math.isclose(SPEC.in_hand_m, W / 2)
    assert SPEC.held_m > H / 2


def moved_tray(shift, yaw_deg):
    """A tray moved by shift, (3,), and turned yaw_deg about +z, as
    judge takes it, with a tile seated in its pocket, along it."""
    turn = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    tray_pos = torch.tensor([[TX + shift[0], TY + shift[1], TZ + shift[2]]])
    seated_at = (
        TX + shift[0],
        TY + shift[1],
        TZ + shift[2] + TRAY.seated_tile_center_z,
    )
    return tray_pos, rot(turn)[None], seated_at, turn @ ALONG


def test_a_tile_seated_in_a_moved_and_turned_tray_sits_in_its_pocket():
    tray_pos, tray_rot, at, along = moved_tray((0.005, -0.004, 0.0), 10)
    assert seated(*one(at, along), SIZE, TRAY, tray_pos, tray_rot).item()
    # Where the layout's tray would have held it, it is not in this one.
    assert not seated(*one(SEATED, ALONG), SIZE, TRAY, tray_pos, tray_rot).item()


def test_a_turned_trays_pocket_is_square_to_the_tray_not_the_scene():
    tray_pos, tray_rot, at, _ = moved_tray((0.0, 0.0, 0.0), 30)
    # Square to the scene, the tile's corners reach past the turned pocket.
    assert not seated(*one(at, ALONG), SIZE, TRAY, tray_pos, tray_rot).item()


def test_without_a_tray_pose_the_layouts_tray_judges_as_before():
    tray_pos, tray_rot, _, _ = moved_tray((0.0, 0.0, 0.0), 0)
    for pos, matrix in (
        (SEATED, ALONG),
        ((SEATED[0] + 0.01, SEATED[1], SEATED[2]), ALONG),
    ):
        assert (
            seated(*one(pos, matrix), SIZE, TRAY).item()
            == seated(*one(pos, matrix), SIZE, TRAY, tray_pos, tray_rot).item()
        )
