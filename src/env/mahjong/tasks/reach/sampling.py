"""How a reach episode lays its tiles out: common.sampling's way, keeping
no room around the tiles."""

from env.mahjong.layout import Layout, Reach
from env.mahjong.tasks.common.sampling import Sampler
from env.mahjong.tasks.reach.spec import ReachSpec


def sampler(spec: ReachSpec, layout: Layout, reach: Reach) -> Sampler:
    return Sampler(spec, layout, reach)
