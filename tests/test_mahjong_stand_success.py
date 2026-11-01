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
from dataclasses import replace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_layout, read_stand
from mahjong_lab.tasks.common.success import face_corners
from mahjong_lab.tasks.stand.spec import StandSpec
from mahjong_lab.tasks.stand.success import Spot, judge, standing

SPEC = StandSpec(num_tiles=2)
LAYOUT = read_layout()
SIZE = LAYOUT.tile_size
W, H, T = SIZE
PAN = np.array(LAYOUT.pan_axis_xy)
SPOT_XY = PAN + np.array(SPEC.spot_from_pan_m)
ROOM = read_stand().keep_out
SPOT = Spot(
    xy=(float(SPOT_XY[0]), float(SPOT_XY[1])),
    pan_xy=LAYOUT.pan_axis_xy,
    floor_z=LAYOUT.table_top_z,
    room=ROOM,
)
STANDS = (SPOT_XY[0], SPOT_XY[1], LAYOUT.table_top_z + H / 2)
PAD_Z = LAYOUT.pad.top_z + T / 2
LAID = (PAN[0] + 0.2, PAN[1], PAD_Z)
DECOY = (PAN[0] + 0.25, PAN[1] + 0.05, PAD_Z)
AWAY = (0.0, 0.0, 0.3)
"""A held center far from every tile: the hand is empty."""


def upright(turn_deg: float = 0.0, lean_deg: float = 0.0) -> np.ndarray:
    """A tile on its end at the spot, its face toward the pan axis turned
    turn_deg about vertical, leaning lean_deg about its x."""
    out = (SPOT_XY - PAN) / np.linalg.norm(SPOT_XY - PAN)
    face = -np.array([*out, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    rot = np.column_stack([np.cross(up, face), up, face])
    turn = Rotation.from_euler("z", turn_deg, degrees=True).as_matrix()
    lean = Rotation.from_rotvec(rot[:, 0] * math.radians(lean_deg)).as_matrix()
    return lean @ turn @ rot


UPSIDE_DOWN = np.diag([-1.0, -1.0, 1.0])
"""Half a turn about the face's normal, in the tile's frame: the top of the
glyph down."""


def stands(center=STANDS, matrix=None, spec=SPEC) -> bool:
    rot = upright() if matrix is None else matrix
    return bool(
        standing(
            spec,
            SIZE,
            SPOT,
            torch.tensor([center], dtype=torch.float32),
            torch.tensor(rot, dtype=torch.float32)[None],
        ).item()
    )


def run(path, decoy=DECOY):
    """The verdicts over path, a list of (target center, target rotation,
    held center) per step, the decoy at decoy throughout."""
    laid_pos = torch.tensor([[LAID, DECOY]], dtype=torch.float32)
    laid_corners = face_corners(laid_pos, torch.eye(3).expand(1, 2, 3, 3), SIZE)
    standing_steps = torch.zeros(1, dtype=torch.long)
    loose_steps = torch.zeros(1, dtype=torch.long)
    lifted = torch.zeros(1, dtype=torch.bool)
    verdicts = []
    for center, matrix, held in path:
        rot = (
            torch.eye(3)
            if matrix is None
            else torch.tensor(matrix, dtype=torch.float32)
        )
        verdict = judge(
            SPEC,
            SIZE,
            SPOT,
            standing_steps=standing_steps,
            loose_steps=loose_steps,
            lifted=lifted,
            held_center=torch.tensor([[held, AWAY]], dtype=torch.float32),
            tile_pos=torch.tensor([[center, decoy]], dtype=torch.float32),
            tile_rot=torch.stack([rot, torch.eye(3)])[None],
            laid_pos=laid_pos[:, 0],
            laid_corners=laid_corners,
        )
        standing_steps, loose_steps, lifted = (
            verdict.standing_steps,
            verdict.loose_steps,
            verdict.lifted,
        )
        verdicts.append(verdict)
    return verdicts


def lifted_up():
    """Picked up and held 3 cm above where it was laid."""
    up = (LAID[0], LAID[1], LAID[2] + 0.03)
    return [(up, None, up)] * 5


def test_a_tile_on_its_end_at_the_spot_facing_the_arm_stands():
    assert stands()


def test_a_tile_leaning_past_the_tilt_limit_does_not_stand():
    assert stands(matrix=upright(lean_deg=SPEC.max_tilt_deg - 1))
    assert not stands(matrix=upright(lean_deg=SPEC.max_tilt_deg + 1))


def test_a_tile_turned_from_the_arm_past_the_limit_does_not_stand():
    assert stands(matrix=upright(turn_deg=SPEC.max_face_error_deg - 1))
    assert not stands(matrix=upright(turn_deg=SPEC.max_face_error_deg + 1))
    assert not stands(matrix=upright(turn_deg=180.0))


def test_a_tile_off_the_spot_or_off_the_floor_does_not_stand():
    x, y, z = STANDS
    assert not stands((x + SPEC.max_position_error_m + 0.001, y, z))
    assert not stands((x, y, z + SPEC.height_tolerance_m + 0.001))


def test_a_tile_lying_flat_at_the_spot_does_not_stand():
    x, y, _ = STANDS
    assert not stands((x, y, LAYOUT.table_top_z + T / 2), np.eye(3))


def test_a_tile_on_its_other_end_stands_unless_its_glyph_must_be_upright():
    other_end = upright() @ UPSIDE_DOWN

    assert other_end[2, 1] < -0.99
    assert stands(matrix=other_end)
    assert not stands(matrix=other_end, spec=replace(SPEC, either_end_up=False))


def test_a_tile_on_its_other_end_leaning_past_the_tilt_limit_does_not_stand():
    assert stands(matrix=upright(lean_deg=SPEC.max_tilt_deg - 1) @ UPSIDE_DOWN)
    assert not stands(matrix=upright(lean_deg=SPEC.max_tilt_deg + 1) @ UPSIDE_DOWN)


def test_standing_out_of_the_hand_for_the_dwell_succeeds():
    path = lifted_up() + [(STANDS, upright(), AWAY)] * SPEC.dwell_steps
    verdicts = run(path)

    assert not any(v.success.item() for v in verdicts[:-1])
    assert verdicts[-1].success.item()
    assert not any(v.failure.item() for v in verdicts)


def test_standing_still_in_the_hand_does_not_succeed():
    path = lifted_up() + [(STANDS, upright(), STANDS)] * (2 * SPEC.dwell_steps)

    assert not any(v.success.item() for v in run(path))


def test_let_go_lying_flat_off_the_spots_room_drops_after_the_dwell():
    verdicts = run(lifted_up() + [(LAID, None, AWAY)] * SPEC.dwell_steps)

    assert not any(v.dropped.item() for v in verdicts[:-1])
    assert verdicts[-1].dropped.item()


def test_set_down_flat_in_the_spots_room_is_not_dropped():
    x, y, _ = STANDS
    flat = (x, y, LAYOUT.table_top_z + T / 2)
    verdicts = run(lifted_up() + [(flat, None, AWAY)] * (3 * SPEC.dwell_steps))

    assert not any(v.dropped.item() or v.success.item() for v in verdicts)


def test_held_by_either_grasp_is_in_the_hand():
    up = (LAID[0], LAID[1], LAID[2] + 0.03)
    second = (up[0] + 0.005, up[1], up[2])
    laid_pos = torch.tensor([[LAID, DECOY]], dtype=torch.float32)
    corners = face_corners(laid_pos, torch.eye(3).expand(1, 2, 3, 3), SIZE)
    verdict = judge(
        SPEC,
        SIZE,
        SPOT,
        standing_steps=torch.zeros(1, dtype=torch.long),
        loose_steps=torch.full((1,), SPEC.dwell_steps - 1),
        lifted=torch.ones(1, dtype=torch.bool),
        held_center=torch.tensor([[AWAY, second]], dtype=torch.float32),
        tile_pos=torch.tensor([[up, DECOY]], dtype=torch.float32),
        tile_rot=torch.eye(3).expand(1, 2, 3, 3),
        laid_pos=laid_pos[:, 0],
        laid_corners=corners,
    )

    assert verdict.loose_steps.item() == 0 and not verdict.dropped.item()


def test_rocking_back_onto_its_end_within_the_dwell_is_not_dropped():
    rocking = [(STANDS, upright(lean_deg=20.0), AWAY)] * (SPEC.dwell_steps - 1)
    path = lifted_up() + rocking + [(STANDS, upright(), AWAY)] * SPEC.dwell_steps
    verdicts = run(path)

    assert not any(v.dropped.item() for v in verdicts)
    assert verdicts[-1].success.item()


def test_a_decoy_nudged_past_the_threshold_is_pushed():
    x, y, z = DECOY
    nudged = (x + SPEC.max_corner_shift_m + 0.0005, y, z)
    verdicts = run([(LAID, None, AWAY)], decoy=nudged)

    assert verdicts[-1].pushed.item()
