import numpy as np
import pytest
from shapely.geometry import Polygon

from env.mahjong.layout import read_grasp, read_layout, read_reach
from env.mahjong.tasks.reach.sampling import corners, episode_rng, rectangle
from env.mahjong.tasks.tray.instruction import instruction
from env.mahjong.tasks.tray.sampling import kept_half_size, sampler, tray_outline
from env.mahjong.tasks.tray.spec import TraySpec, tray_spec

SEEDS = range(200)
LAYOUT = read_layout()
GRASP = read_grasp()


def episodes(spec):
    laying = sampler(spec, LAYOUT, read_reach(), GRASP)
    return [laying.sample(episode_rng(seed, 0, 0)) for seed in SEEDS]


@pytest.fixture(scope="module", params=[TraySpec(num_tiles=17), tray_spec(7, "twos")])
def laid(request):
    return request.param, episodes(request.param)


def kept(spec, tile) -> Polygon:
    half = np.array(kept_half_size(spec, LAYOUT, GRASP))
    return Polygon(rectangle(half, np.array(tile.xy), tile.yaw))


def test_the_kept_room_holds_the_jaws_and_the_sliding_target():
    spec = tray_spec(7, "twos")
    half_x, half_y = kept_half_size(spec, LAYOUT, GRASP)
    width, height, _ = LAYOUT.tile_size
    assert half_x >= GRASP.keep_out_half_size[0] + spec.keep_out_margin_m
    assert half_x >= width / 2 + GRASP.tile_slide + spec.keep_out_margin_m
    assert half_y >= height / 2 + spec.keep_out_margin_m


def test_the_target_lies_where_the_arm_grasps_it(laid):
    spec, eps = laid
    pan = np.array(LAYOUT.pan_axis_xy)
    for ep in eps:
        points = corners(LAYOUT, np.array(ep.target.xy), ep.target.yaw)
        radius = min(GRASP.radius_from_pan_axis, spec.target_radius_m)
        assert (np.hypot(*(points - pan).T) <= radius).all()


def test_no_decoy_and_not_the_tray_comes_into_the_kept_room(laid):
    spec, eps = laid
    tray = tray_outline(LAYOUT)
    for ep in eps:
        room = kept(spec, ep.target)
        assert not room.relate_pattern(tray, "2********")
        for decoy in ep.tiles[1:]:
            outline = Polygon(corners(LAYOUT, np.array(decoy.xy), decoy.yaw))
            assert not room.relate_pattern(outline, "2********")


def test_it_still_lays_num_tiles_out(laid):
    spec, eps = laid
    assert all(len(ep.tiles) == spec.num_tiles for ep in eps)


def test_the_instruction_names_the_target():
    assert (
        instruction("dots_2") == "Pick up the Two Dots tile and place it in the tray."
    )
