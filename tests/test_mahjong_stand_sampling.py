import math

import numpy as np
from shapely.geometry import Polygon, box

from env.mahjong.layout import read_grasp, read_layout, read_reach, read_stand
from env.mahjong.tasks.reach.sampling import Sampler, corners, episode_rng, rectangle
from env.mahjong.tasks.stand.instruction import instruction
from env.mahjong.tasks.stand.sampling import rooms, sampler, target_radius
from env.mahjong.tasks.stand.spec import stand_spec

SEEDS = range(200)
SPEC = stand_spec(7, "twos")
LAYOUT = read_layout()
GRASP = read_grasp()
STAND = read_stand()
PAN = np.array(LAYOUT.pan_axis_xy)
ROOM = Polygon(STAND.keep_out)
EPISODES = [
    sampler(SPEC, LAYOUT, read_reach(), GRASP, STAND).sample(episode_rng(s, 0, 0))
    for s in SEEDS
]


def room(tile) -> Polygon:
    distance = float(np.hypot(*(np.array(tile.xy) - PAN)))
    table = rooms(SPEC, LAYOUT, GRASP)
    half = next((h for far, *h in table if distance < far), table[-1][1:])
    return Polygon(rectangle(np.array(half), np.array(tile.xy), tile.yaw))


def test_stand_json_was_measured_at_the_specs_spot():
    assert np.allclose(STAND.spot_xy, PAN + np.array(SPEC.spot_from_pan_m), atol=1e-9)


def test_the_spots_room_keeps_off_the_pad():
    center = np.array(LAYOUT.pad.center_xy)
    half = np.array(LAYOUT.pad.size_xy) / 2
    pad = box(*(center - half), *(center + half))

    assert ROOM.intersection(pad).area < 1e-6


def test_the_target_lies_within_the_radius_the_policy_picks_from():
    radius = target_radius(SPEC, GRASP)
    for episode in EPISODES:
        target = episode.target
        reach = np.hypot(*(corners(LAYOUT, np.array(target.xy), target.yaw) - PAN).T)
        assert reach.max() <= radius + 1e-9


def test_the_targets_x_never_points_back_at_the_arm():
    for episode in EPISODES:
        target = episode.target
        out = math.atan2(target.xy[1] - PAN[1], target.xy[0] - PAN[0])
        assert math.cos(target.yaw - out) >= 0.0


def test_turning_the_target_leaves_every_tile_where_the_tray_layout_put_it():
    plain = Sampler(
        SPEC,
        LAYOUT,
        read_reach(),
        clearance=sampler(SPEC, LAYOUT, read_reach(), GRASP, STAND).clearance,
    )
    for s, episode in zip(SEEDS, EPISODES, strict=True):
        before = plain.sample(episode_rng(s, 0, 0))
        assert [t.xy for t in before.tiles] == [t.xy for t in episode.tiles]
        assert [t.yaw for t in before.tiles[1:]] == [t.yaw for t in episode.tiles[1:]]
        turn = (episode.target.yaw - before.target.yaw) % (2 * math.pi)
        assert min(turn, abs(turn - math.pi), 2 * math.pi - turn) < 1e-9


def test_no_tile_or_room_reaches_into_the_spots_room():
    for episode in EPISODES:
        for tile in episode.tiles:
            assert not room(tile).relate_pattern(ROOM, "2********")
            outline = Polygon(corners(LAYOUT, np.array(tile.xy), tile.yaw))
            assert not outline.relate_pattern(ROOM, "2********")


def test_the_instruction_names_the_target():
    assert instruction("dots_2") == "Stand the Two Dots tile up."
