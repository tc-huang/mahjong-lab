import numpy as np
from shapely.geometry import Polygon

from env.mahjong.layout import read_grasp, read_layout, read_reach, read_stand
from env.mahjong.tasks.common.sampling import corners, episode_rng, rectangle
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


def test_the_target_lies_within_the_radius_the_policy_picks_from():
    radius = target_radius(SPEC, GRASP)
    for episode in EPISODES:
        target = episode.target
        reach = np.hypot(*(corners(LAYOUT, np.array(target.xy), target.yaw) - PAN).T)
        assert reach.max() <= radius + 1e-9


def test_the_target_lies_anywhere_the_arm_grasps_it():
    assert target_radius(SPEC, GRASP) == GRASP.radius_from_pan_axis
    reach = [np.hypot(*(np.array(e.target.xy) - PAN)) for e in EPISODES]
    assert max(reach) > 0.30


def test_no_tile_or_room_reaches_into_the_spots_room():
    for episode in EPISODES:
        for tile in episode.tiles:
            assert not room(tile).relate_pattern(ROOM, "2********")
            outline = Polygon(corners(LAYOUT, np.array(tile.xy), tile.yaw))
            assert not outline.relate_pattern(ROOM, "2********")


def test_the_instruction_names_the_target():
    assert instruction("dots_2") == "Stand the Two Dots tile up."
