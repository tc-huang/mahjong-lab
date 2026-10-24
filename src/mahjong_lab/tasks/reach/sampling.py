"""How a reach episode lays its tiles out: common.sampling's way, keeping
no room around the tiles."""

from mahjong_lab.layout import Layout, Reach
from mahjong_lab.tasks.common.sampling import Sampler
from mahjong_lab.tasks.reach.spec import ReachSpec


def sampler(spec: ReachSpec, layout: Layout, reach: Reach) -> Sampler:
    return Sampler(spec, layout, reach)
