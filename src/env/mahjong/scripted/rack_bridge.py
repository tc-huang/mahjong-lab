"""Between the rack envs and their scripted policy: the stand policy's
bridge, whose state and rollout the rack policy shares, with the policy
made for a rack task."""

from __future__ import annotations

from typing import TYPE_CHECKING

from env.mahjong.layout import Layout
from env.mahjong.scripted.bridge import coulomb
from env.mahjong.scripted.rack_policy import RackPolicy
from env.mahjong.scripted.stand_bridge import rollout, start, state
from env.mahjong.tasks.rack.spec import rack_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["make_policy", "rollout", "start", "state"]


def make_policy(
    env: ManagerBasedRLEnv,
    layout: Layout,
    standing: bool,
    detour: bool = False,
    vary: bool = False,
    start_still_steps: int = 0,
) -> RackPolicy:
    """standing: whether env's tile starts standing at the stand spot, as
    the Rack tasks lay it out, rather than face up on the pad."""
    spec = rack_spec(env.cfg.num_tiles, env.cfg.faces, standing)
    return RackPolicy(
        layout,
        spec.spot_from_pan_m,
        env.num_envs,
        coulomb(env),
        standing,
        detour=detour,
        vary=vary,
        start_still_steps=start_still_steps,
        either_end_up=spec.either_end_up,
    )
