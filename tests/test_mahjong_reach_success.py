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

import pytest
import torch
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_layout
from mahjong_lab.tasks.common.success import face_corners
from mahjong_lab.tasks.reach.spec import ReachSpec
from mahjong_lab.tasks.reach.success import judge, over_faces

SPEC = ReachSpec(num_tiles=2)
SIZE = read_layout().tile_size
W, H, T = SIZE
TARGET = (0.0, 0.0, T / 2)
DECOY = (0.1, 0.0, T / 2)


def rot(*euler: tuple[str, float]) -> torch.Tensor:
    axes = "".join(a for a, _ in euler)
    return torch.tensor(
        Rotation.from_euler(axes, [v for _, v in euler]).as_matrix(),
        dtype=torch.float32,
    )


def tiles(*poses):
    """Tile centers and rotations, (1, tiles, 3) and (1, tiles, 3, 3), from
    (center, rotation) pairs; a rotation of None is face up, unturned."""
    pos = torch.tensor([p for p, _ in poses], dtype=torch.float32)
    rots = torch.stack([torch.eye(3) if r is None else r for _, r in poses])
    return pos[None], rots[None]


def tip_on(center, dx=0.0, dy=0.0, up=0.005):
    x, y, z = center
    return torch.tensor([[x + dx, y + dy, z + T / 2 + up]])


def run(tip, steps, laid=None, now=None):
    """The verdict after holding tip for steps, the tiles laid at laid and
    now at now."""
    laid = laid or ((TARGET, None), (DECOY, None))
    now = now or laid
    laid_pos, laid_rot = tiles(*laid)
    pos, rots = tiles(*now)
    held = torch.zeros(1, len(laid), dtype=torch.long)
    for _ in range(steps):
        verdict = judge(
            SPEC,
            SIZE,
            held_steps=held,
            tip=tip,
            tile_pos=pos,
            tile_rot=rots,
            laid_corners=face_corners(laid_pos, laid_rot, SIZE),
        )
        held = verdict.held_steps
    return verdict


def over(tip, pose):
    pos, rots = tiles(pose)
    return bool(over_faces(tip, pos, rots, SIZE, SPEC.height_band_m)[0, 0])


def test_dwell_is_a_second_of_control_steps():
    assert SPEC.dwell_steps == 30


def test_over_the_target_for_the_dwell_succeeds():
    assert not run(tip_on(TARGET), SPEC.dwell_steps - 1).success
    verdict = run(tip_on(TARGET), SPEC.dwell_steps)

    assert verdict.success and not verdict.failure


@pytest.mark.parametrize(
    ("dx", "dy", "inside"),
    [
        (W / 2 * 0.99, H / 2 * 0.99, True),
        (W / 2 * 1.01, 0.0, False),
        (0.0, H / 2 * 1.01, False),
    ],
)
def test_the_tip_has_to_be_within_the_face(dx, dy, inside):
    assert over(tip_on(TARGET, dx, dy), (TARGET, None)) is inside


@pytest.mark.parametrize(
    ("up", "inside"),
    [(-0.0009, True), (-0.0011, False), (0.0099, True), (0.0101, False)],
)
def test_the_tip_has_to_be_within_the_height_band(up, inside):
    assert over(tip_on(TARGET, up=up), (TARGET, None)) is inside


def test_the_face_turns_with_the_tile():
    beside = tip_on(TARGET, dy=H / 2 * 0.9)

    assert over(beside, (TARGET, None))
    assert not over(beside, (TARGET, rot(("z", math.pi / 2))))


def test_height_is_along_the_tiles_own_z():
    tilted = rot(("x", math.radians(10)))
    normal = tilted[:, 2]
    face_center = torch.tensor(TARGET) + normal * T / 2
    tip = (face_center + normal * 0.005)[None]

    assert over(tip, (TARGET, tilted))
    assert not over(tip_on(TARGET, dy=H / 2 * 0.9, up=0.0), (TARGET, tilted))


def test_leaving_the_face_restarts_the_dwell():
    pos, rots = tiles((TARGET, None), (DECOY, None))
    held = torch.zeros(1, 2, dtype=torch.long)
    path = [tip_on(TARGET)] * (SPEC.dwell_steps - 1) + [tip_on(TARGET, dx=W)]
    for tip in path + [tip_on(TARGET)]:
        verdict = judge(
            SPEC,
            SIZE,
            held_steps=held,
            tip=tip,
            tile_pos=pos,
            tile_rot=rots,
            laid_corners=face_corners(pos, rots, SIZE),
        )
        held = verdict.held_steps

    assert not verdict.success
    assert verdict.held_steps.tolist() == [[1, 0]]


def test_dwelling_over_another_tile_fails():
    verdict = run(tip_on(DECOY), SPEC.dwell_steps)

    assert verdict.wrong_tile and verdict.failure and not verdict.success


@pytest.mark.parametrize(
    ("moved", "pushed"),
    [
        (((0.0009, 0.0, T / 2), None), False),
        (((0.0011, 0.0, T / 2), None), True),
        ((TARGET, rot(("z", math.radians(5)))), True),
    ],
)
def test_moving_a_corner_too_far_fails(moved, pushed):
    verdict = run(tip_on(DECOY, up=0.05), 1, now=(moved, (DECOY, None)))

    assert bool(verdict.pushed) is pushed


def test_a_push_spoils_the_success():
    nudged = ((TARGET[0], TARGET[1] + 0.002, TARGET[2]), None)
    verdict = run(tip_on(nudged[0]), SPEC.dwell_steps, now=(nudged, (DECOY, None)))

    assert verdict.pushed and not verdict.success


def test_environments_are_judged_apart():
    pos, rots = tiles((TARGET, None), (DECOY, None))
    pos, rots = pos.expand(2, -1, -1), rots.expand(2, -1, -1, -1)
    verdict = judge(
        SPEC,
        SIZE,
        held_steps=torch.tensor([[SPEC.dwell_steps - 1, 0], [0, 0]]),
        tip=torch.cat([tip_on(TARGET), tip_on(DECOY)]),
        tile_pos=pos,
        tile_rot=rots,
        laid_corners=face_corners(pos, rots, SIZE),
    )

    assert verdict.success.tolist() == [True, False]
    assert verdict.held_steps.tolist() == [[SPEC.dwell_steps, 0], [0, 1]]
