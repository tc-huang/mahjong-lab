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
import pytest
import torch
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_layout, read_rack, read_stand
from mahjong_lab.tasks.common.success import face_corners
from mahjong_lab.tasks.rack.spec import RackSpec
from mahjong_lab.tasks.rack.success import RackSite, judge, seat, seated
from mahjong_lab.tasks.stand.success import Spot, inside

SPEC = RackSpec(num_tiles=2, start_standing=True)
LAYOUT = read_layout()
RACK = LAYOUT.rack
SIZE = LAYOUT.tile_size
W, H, T = SIZE
PAN = np.array(LAYOUT.pan_axis_xy)
SPOT_XY = PAN + np.array(SPEC.spot_from_pan_m)
SPOT = Spot(
    xy=(float(SPOT_XY[0]), float(SPOT_XY[1])),
    pan_xy=LAYOUT.pan_axis_xy,
    floor_z=LAYOUT.table_top_z,
    room=read_stand().keep_out,
)
SITE = RackSite(
    rack=RACK, released_rad=read_rack().released_rad, room=read_rack().keep_out
)
TURN = Rotation.from_quat(RACK.pose.rot).as_matrix()
"""The rack's frame in the scene's."""
STANDS = (SPOT_XY[0], SPOT_XY[1], LAYOUT.table_top_z + H / 2)
PAD_Z = LAYOUT.pad.top_z + T / 2
DECOY = (PAN[0] + 0.25, PAN[1] + 0.05, PAD_Z)
LOOSE = (PAN[0] + 0.2, PAN[1], PAD_Z)
"""On the pad, out of both rooms."""
AWAY = (0.0, 0.0, 0.3)
"""A held center far from every tile: the hand is empty."""
HELD = SITE.released_rad - 0.02
"""The gripper joint's position on a tile held across its thickness, short
of released [rad]."""
OPEN = SITE.released_rad + 0.01


def standing_rot() -> np.ndarray:
    """On its end, its face toward the pan axis."""
    out = (SPOT_XY - PAN) / np.linalg.norm(SPOT_XY - PAN)
    face = -np.array([*out, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return np.column_stack([np.cross(up, face), up, face])


def in_rack(
    across: float | None = None,
    lift: float = 0.0,
    lean_deg: float = 0.0,
    turn_deg: float = 0.0,
    gap: float = 0.0,
) -> tuple[tuple[float, float, float], np.ndarray]:
    """A tile in the groove, in the scene's frame: by default seated against
    the back wall and the stop, leaning back with the floor, its face square
    to the lip; off that by across down the floor, lift along its normal,
    lean_deg back, turn_deg about the normal and gap from the stop."""
    lean = math.radians(RACK.lean_deg + lean_deg)
    up = np.array([math.sin(lean), 0.0, math.cos(lean)])
    face = np.array([-math.cos(lean), 0.0, math.sin(lean)])
    rot = np.column_stack([np.cross(up, face), up, face])
    nx, nz = RACK.floor_normal_xz
    normal = np.array([nx, 0.0, nz])
    rot = Rotation.from_rotvec(normal * math.radians(turn_deg)).as_matrix() @ rot
    u = RACK.groove_width - T / 2 if across is None else across
    xz = (
        np.array(RACK.floor_origin_xz)
        + u * np.array(RACK.floor_along_xz)
        + (H / 2 + lift) * np.array(RACK.floor_normal_xz)
    )
    local = np.array([xz[0], RACK.stop_face_y - W / 2 - gap, xz[1]])
    center = np.array(RACK.pose.pos) + TURN @ local
    return (float(center[0]), float(center[1]), float(center[2])), TURN @ rot


SEATED, SEATED_ROT = in_rack()


UPSIDE_DOWN = np.diag([-1.0, -1.0, 1.0])
"""Half a turn about the face's normal, in the tile's frame: the top of the
glyph down."""


def sits(pose=None, spec=SPEC) -> bool:
    center, rot = in_rack() if pose is None else pose
    return bool(
        seated(
            spec,
            SIZE,
            RACK,
            torch.tensor([center], dtype=torch.float32),
            torch.tensor(rot, dtype=torch.float32)[None],
        ).item()
    )


def run(path, decoy=DECOY):
    """The verdicts over path, a list of (target center, target rotation,
    held center[, gripper position]) per step, the gripper at HELD unless
    given, the target starting standing at the spot, the decoy at decoy
    throughout."""
    start = torch.tensor([STANDS, DECOY], dtype=torch.float32)
    start_rot = torch.stack([torch.tensor(standing_rot()).float(), torch.eye(3)])
    laid_corners = face_corners(start[None], start_rot[None], SIZE)
    seated_steps = torch.zeros(1, dtype=torch.long)
    loose_steps = torch.zeros(1, dtype=torch.long)
    lifted = torch.zeros(1, dtype=torch.bool)
    verdicts = []
    for center, matrix, held, *jaw in path:
        rot = (
            torch.eye(3)
            if matrix is None
            else torch.tensor(matrix, dtype=torch.float32)
        )
        verdict = judge(
            SPEC,
            SIZE,
            SPOT,
            SITE,
            seated_steps=seated_steps,
            loose_steps=loose_steps,
            lifted=lifted,
            held_center=torch.tensor([[AWAY, AWAY, held]], dtype=torch.float32),
            gripper=torch.tensor([jaw[0] if jaw else HELD]),
            tile_pos=torch.tensor([[center, decoy]], dtype=torch.float32),
            tile_rot=torch.stack([rot, torch.eye(3)])[None],
            start_pos=start[None, 0],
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
    """Taken from the spot and held 3 cm above where it stood."""
    up = (STANDS[0], STANDS[1], STANDS[2] + 0.03)
    return [(up, standing_rot(), up)] * 5


def test_a_seated_tile_faces_front_cam_and_sits_in_the_rack():
    face = SEATED_ROT[:, 2]

    assert face[0] > 0.95
    assert sits()


def test_the_same_tile_facing_the_arm_does_not_sit():
    half_turn = Rotation.from_euler("z", 180, degrees=True).as_matrix()

    assert (half_turn @ SEATED_ROT)[0, 2] < -0.95
    assert not sits((SEATED, half_turn @ SEATED_ROT))


def test_a_tile_on_its_other_end_sits_unless_its_glyph_must_be_upright():
    other_end = SEATED_ROT @ UPSIDE_DOWN

    assert other_end[2, 1] < 0.0
    assert sits((SEATED, other_end))
    assert not sits((SEATED, other_end), spec=replace(SPEC, either_end_up=False))


def test_a_tile_on_its_other_end_leaning_off_the_slope_does_not_sit():
    limit = SPEC.max_lean_error_deg
    center, rot = in_rack(lean_deg=limit - 1)
    assert sits((center, rot @ UPSIDE_DOWN))
    center, rot = in_rack(lean_deg=limit + 1)
    assert not sits((center, rot @ UPSIDE_DOWN))


def test_the_seat_of_a_seated_tile_is_v0s():
    at = seat(
        RACK,
        SIZE,
        torch.tensor([SEATED], dtype=torch.float32),
        torch.tensor(SEATED_ROT, dtype=torch.float32)[None],
    )

    assert at.across.item() == pytest.approx(RACK.groove_width - T / 2, abs=1e-6)
    assert at.height_error.item() == pytest.approx(0.0, abs=1e-6)
    assert at.lean_error.item() == pytest.approx(0.0, abs=1e-3)
    assert at.face_error.item() == pytest.approx(0.0, abs=1e-3)
    assert at.stop_gap.item() == pytest.approx(0.0, abs=1e-6)


def test_a_tile_past_either_wall_by_more_than_the_slack_does_not_sit():
    slack = SPEC.groove_slack_m
    back = RACK.groove_width - T / 2
    assert sits(in_rack(across=back + slack - 0.0001))
    assert not sits(in_rack(across=back + slack + 0.0001))
    assert sits(in_rack(across=T / 2 - slack + 0.0001))
    assert not sits(in_rack(across=T / 2 - slack - 0.0001))


def test_a_tile_off_the_floor_past_the_tolerance_does_not_sit():
    tolerance = SPEC.seat_height_tolerance_m
    for sign in (1, -1):
        assert sits(in_rack(lift=sign * (tolerance - 0.0001)))
        assert not sits(in_rack(lift=sign * (tolerance + 0.0001)))


def test_a_tile_leaning_off_the_floors_slope_past_the_limit_does_not_sit():
    limit = SPEC.max_lean_error_deg
    for sign in (1, -1):
        assert sits(in_rack(lean_deg=sign * (limit - 0.5)))
        assert not sits(in_rack(lean_deg=sign * (limit + 0.5)))


def test_a_tile_turned_from_square_past_the_limit_does_not_sit():
    limit = SPEC.max_face_yaw_error_deg
    for sign in (1, -1):
        assert sits(in_rack(turn_deg=sign * (limit - 1)))
        assert not sits(in_rack(turn_deg=sign * (limit + 1)))


def test_a_tile_off_the_stop_past_the_gaps_does_not_sit():
    assert sits(in_rack(gap=SPEC.max_stop_gap_m - 0.0001))
    assert not sits(in_rack(gap=SPEC.max_stop_gap_m + 0.0001))
    assert sits(in_rack(gap=SPEC.min_stop_gap_m + 0.0001))
    assert not sits(in_rack(gap=SPEC.min_stop_gap_m - 0.0001))


def test_seating_and_letting_go_succeeds_after_the_dwell():
    path = lifted_up() + [(SEATED, SEATED_ROT, SEATED)] * 5
    path += [(SEATED, SEATED_ROT, AWAY)] * SPEC.dwell_steps
    verdicts = run(path)

    assert verdicts[-1].success.item()
    assert not verdicts[-2].success.item()
    assert not any(v.failure.item() for v in verdicts)


def test_holding_the_tile_in_the_rack_is_not_success():
    path = lifted_up() + [(SEATED, SEATED_ROT, SEATED)] * (2 * SPEC.dwell_steps)

    assert not any(v.success.item() for v in run(path))


def test_opening_the_jaws_on_a_seated_tile_succeeds_after_the_dwell():
    path = lifted_up() + [(SEATED, SEATED_ROT, SEATED)] * 5
    path += [(SEATED, SEATED_ROT, SEATED, OPEN)] * SPEC.dwell_steps
    verdicts = run(path)

    assert verdicts[-1].success.item()
    assert not verdicts[-2].success.item()


def test_jaws_short_of_released_on_a_seated_tile_are_not_success():
    ajar = SITE.released_rad - 0.01
    path = lifted_up() + [(SEATED, SEATED_ROT, SEATED, ajar)] * (2 * SPEC.dwell_steps)

    assert not any(v.success.item() for v in run(path))


def test_let_go_off_both_rooms_drops_after_the_dwell():
    assert not inside(torch.tensor([LOOSE[:2]]), SPOT.room).item()
    assert not inside(torch.tensor([LOOSE[:2]]), SITE.room).item()
    verdicts = run(lifted_up() + [(LOOSE, None, AWAY)] * SPEC.dwell_steps)

    assert not any(v.dropped.item() for v in verdicts[:-1])
    assert verdicts[-1].dropped.item()


def test_lying_in_the_stand_spots_room_is_not_dropped():
    flat = (STANDS[0], STANDS[1], LAYOUT.table_top_z + T / 2)
    verdicts = run(lifted_up() + [(flat, None, AWAY)] * (3 * SPEC.dwell_steps))

    assert not any(v.dropped.item() or v.success.item() for v in verdicts)


def test_lying_beside_the_rack_in_its_room_is_not_dropped():
    x, y, _ = RACK.pose.pos
    beside = (x + RACK.size[0] / 2 + 0.015, y, LAYOUT.table_top_z + T / 2)
    assert inside(torch.tensor([beside[:2]]), SITE.room).item()
    verdicts = run(lifted_up() + [(beside, None, AWAY)] * (3 * SPEC.dwell_steps))

    assert not any(v.dropped.item() or v.success.item() for v in verdicts)


def test_standing_at_the_spot_again_is_neither_dropped_nor_success():
    path = lifted_up() + [(STANDS, standing_rot(), AWAY)] * (3 * SPEC.dwell_steps)
    verdicts = run(path)

    assert not any(v.dropped.item() or v.success.item() for v in verdicts)


def test_a_tile_never_lifted_from_its_start_is_not_dropped():
    path = [(LOOSE, None, AWAY)] * (2 * SPEC.dwell_steps)

    assert not any(v.dropped.item() for v in run(path))


def test_held_by_the_racks_top_grasp_is_in_the_hand():
    up = (LOOSE[0], LOOSE[1], LOOSE[2] + 0.05)
    near = (up[0] + SPEC.in_hand_m - 0.001, up[1], up[2])
    verdicts = run(lifted_up() + [(up, None, near)] * (2 * SPEC.dwell_steps))

    assert not any(v.dropped.item() for v in verdicts)


def test_a_decoy_nudged_past_the_threshold_is_pushed():
    x, y, z = DECOY
    nudged = (x + SPEC.max_corner_shift_m + 0.0005, y, z)
    verdicts = run([(STANDS, standing_rot(), AWAY)], decoy=nudged)

    assert verdicts[-1].pushed.item()
    assert not run([(STANDS, standing_rot(), AWAY)])[-1].pushed.item()
