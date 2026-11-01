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

"""Run where Newton is: the stand policy's episodes made to detour, vary and
start still (scripted.stand_policy), and a policy chaining onto the stand
(after_stand); planned offline from the rest pose as
test_mahjong_stand_plan.py's, the tile following the gripper between each
grasp and its let-go (scripts/check_stand_tile.simulate)."""

import copy
import math

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_grasp, read_layout, read_reach, read_stand
from mahjong_lab.scripted.grasp import (
    GRIPPER_OPEN,
    PICK_HOVER,
    TILE_OFF_FIXED_JAW,
    TILE_OFF_FIXED_JAW_RANGE,
)
from mahjong_lab.scripted.moves import (
    APPROACH_SPEED,
    APPROACH_SPEED_RANGE,
    PICK_HOVER_RANGE,
    PICK_PUSHES,
    Moves,
)
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.stand_policy import (
    GRIPPER_RELEASE,
    REST,
    SIDE_STEP,
    STAND_TILT,
    TIP_S,
    VARY_SETTLE_S,
    StandPolicy,
    State,
)
from mahjong_lab.scripts.check_stand_tile import simulate
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.stand.sampling import sampler
from mahjong_lab.tasks.stand.spec import stand_spec

EPISODES = 8
STILL = 10
LAYOUT = read_layout()
SPEC = stand_spec(7, "twos")
ARM = np.array(LAYOUT.arm.pos)


def starts():
    laying = sampler(SPEC, LAYOUT, read_reach(), read_grasp(), read_stand())
    center_z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2
    for e in range(EPISODES):
        target = laying.sample(episode_rng(0, 0, e)).target
        yield State(
            q=REST.copy(),
            tile_pos=np.array([*target.xy, center_z]) - ARM,
            tile_rot=Rotation.from_euler("z", target.yaw).as_matrix(),
        )


def plan(policy: StandPolicy, episodes: int = EPISODES):
    """Each episode's segments, why it stopped short and its first pick."""
    out = []
    for e, start in enumerate(starts()):
        if e == episodes:
            break
        moves_list, why = simulate(policy, policy_rng(0, 0, e), start)
        out.append((moves_list, why, copy.deepcopy(policy.picks[0])))
    return out


def policy(**options) -> StandPolicy:
    return StandPolicy(LAYOUT, SPEC.spot_from_pan_m, 1, coulomb=True, **options)


@pytest.fixture(scope="module")
def plain():
    return plan(policy())


@pytest.fixture(scope="module")
def detoured():
    return plan(policy(detour=True))


@pytest.fixture(scope="module")
def varied():
    p = policy(detour=True, vary=True)
    return p, plan(p)


def names(moves) -> list[str]:
    return [name for name, _ in moves.phases]


def ends(moves) -> dict[str, tuple[int, int]]:
    out, start = {}, 0
    for name, end in moves.phases:
        out[name] = (start, end)
        start = end
    return out


def longest_still(q: np.ndarray) -> int:
    """The most steps in a row over which no goal changes, the gripper's
    included, but for the run that reaches the end."""
    still = np.all(np.abs(np.diff(q, axis=0)) < 1e-9, axis=1)
    if still[-1]:
        still = still[: len(still) - int(np.argmin(still[::-1]))]
    longest = run = 0
    for s in still:
        run = run + 1 if s else 0
        longest = max(longest, run)
    return longest


@pytest.mark.sim
def test_every_varied_episode_is_planned_to_its_end(varied):
    _, episodes = varied
    assert [why for _, why, _ in episodes] == [None] * EPISODES


@pytest.mark.sim
def test_a_stand_grasp_off_the_pad_draws_its_grasp_hover_and_speed(varied):
    p, episodes = varied
    offs, hovers, speeds = [], [], []
    for _, _, pick in episodes:
        if not pick.stand_grasp:
            continue
        offs.append(pick.grasp_point[0] - p.tray_point[0] + TILE_OFF_FIXED_JAW)
        hovers.append(pick.hover)
        speeds.append(pick.speed)
    for values, (lo, hi), step in (
        (offs, TILE_OFF_FIXED_JAW_RANGE, 1e-9),
        (hovers, PICK_HOVER_RANGE, 0.0005),
        (speeds, APPROACH_SPEED_RANGE, 1e-9),
    ):
        assert lo - step <= min(values) and max(values) <= hi + step
        assert len(set(np.round(values, 6))) == len(values) > 1


@pytest.mark.sim
def test_no_goal_is_held_longer_than_a_policy_replans(plain, varied):
    _, episodes = varied
    for moves_list, _, _ in episodes:
        q = np.concatenate([m.q for m in moves_list])
        assert longest_still(q) <= 9
    # Unvaried, the jaws waited SETTLE_S, 15 steps, for the tile to rock.
    assert (
        max(
            longest_still(np.concatenate([m.q for m in moves_list]))
            for moves_list, _, _ in plain
        )
        == 15
    )


@pytest.mark.sim
def test_a_tray_grasp_off_the_pad_is_not_varied(varied):
    p, episodes = varied
    trays = [pick for _, _, pick in episodes if not pick.stand_grasp]
    assert trays
    for pick in trays:
        np.testing.assert_array_equal(pick.grasp_point, p.tray_point)
        assert (pick.off_fixed_jaw, pick.speed) == (TILE_OFF_FIXED_JAW, APPROACH_SPEED)
        assert math.isclose(pick.hover, PICK_HOVER, abs_tol=1e-9)


@pytest.mark.sim
def test_the_closed_jaws_grip_before_they_lift(varied):
    _, episodes = varied
    for moves_list, _, _ in episodes:
        first = names(moves_list[0])
        assert first[first.index("close") + 1 :][:2] == ["grip", "lift"]


@pytest.mark.sim
def test_the_parted_jaws_wait_no_longer_than_a_policy_replans(varied):
    _, episodes = varied
    for moves_list, _, _ in episodes:
        release, leave = moves_list[-2:]
        assert names(release) == ["release", "settle"]
        assert names(leave) == ["to zero", "home"]
        start, end = ends(release)["settle"]
        assert end - start == round(VARY_SETTLE_S * 30) <= 9
        np.testing.assert_allclose(release.q[start:end, -1], GRIPPER_RELEASE)
        np.testing.assert_allclose(leave.q[-1], REST, atol=1e-9)


def in_hand_state(p: StandPolicy, q: np.ndarray) -> State:
    """The state with the arm at q holding the tile square where the stand
    grasp holds it."""
    origin, rotation = p.kinematics.gripper_pose(q[None].astype(np.float32))
    return State(
        q=q,
        tile_pos=origin[0] + rotation[0].apply(p.held),
        tile_rot=rotation[0].as_matrix(),
    )


@pytest.mark.sim
def test_the_lay_down_ends_and_the_tip_up_goes_as_unvaried(plain):
    unvaried, varying = policy(), policy(vary=True)
    # Episode 1 takes the tile in the stand grasp: pick, lay down, tip up.
    moves_list, _, _ = plain[1]
    lifted = moves_list[0].q[-1]
    laid = [
        p.lay_down(policy_rng(0, 0, 1), in_hand_state(p, lifted), lifted)
        for p in (unvaried, varying)
    ]
    assert names(laid[0]) == names(laid[1]) == ["carry", "lay down", "laid"]
    assert len(laid[1].q) < len(laid[0].q)
    np.testing.assert_allclose(laid[1].q[-1], laid[0].q[-1])
    on = laid[0].q[-1]
    tipped = [
        p.tip_up(in_hand_state(p, on), on, p.pivot, math.pi / 2, STAND_TILT, TIP_S)
        for p in (unvaried, varying)
    ]
    np.testing.assert_array_equal(tipped[1].q, tipped[0].q)


@pytest.mark.sim
def test_detours_change_only_the_way_to_the_first_descent(plain, detoured):
    picked = 0
    for (plain_list, _, _), (moves_list, why, pick) in zip(
        plain, detoured, strict=True
    ):
        assert why is None
        assert len(moves_list) == len(plain_list)
        if not pick.detour.any():
            for a, b in zip(moves_list, plain_list, strict=True):
                np.testing.assert_array_equal(a.q, b.q)
            continue
        picked += 1
        first, plain_first = moves_list[0], plain_list[0]
        assert names(first) == names(plain_first)
        # From the close on, and every segment after, the same.
        close, plain_close = ends(first)["close"][0], ends(plain_first)["close"][0]
        np.testing.assert_array_equal(first.q[close:], plain_first.q[plain_close:])
        for a, b in zip(moves_list[1:], plain_list[1:], strict=True):
            np.testing.assert_array_equal(a.q, b.q)
        off = pick.detour[:3]
        assert np.linalg.norm(off[:2]) <= PICK_PUSHES.across_max_m + 1e-9
        assert PICK_PUSHES.lift_m[0] - 1e-9 <= off[2] <= PICK_PUSHES.lift_m[1] + 1e-9
        assert abs(pick.detour[3]) <= PICK_PUSHES.roll_max_rad + 1e-9
    assert 0 < picked < EPISODES


@pytest.mark.sim
def test_the_arm_holds_still_then_moves_at_once():
    still = plan(policy(detour=True, vary=True, start_still_steps=STILL), 2)
    moved = plan(policy(detour=True, vary=True), 2)
    for (held_list, _, _), (moved_list, _, _) in zip(still, moved, strict=True):
        held = held_list[0]
        assert held.phases[0] == ("start", STILL)
        np.testing.assert_allclose(held.q[:STILL], np.repeat(REST[None], STILL, 0))
        np.testing.assert_allclose(held.qd[:STILL], 0.0, atol=1e-12)
        np.testing.assert_array_equal(held.q[STILL:], moved_list[0].q)
        assert np.abs(held.q[STILL] - REST).max() > 0
        for a, b in zip(held_list[1:], moved_list[1:], strict=True):
            np.testing.assert_array_equal(a.q, b.q)


class Chained(StandPolicy):
    """Goes on from the stand to a pose of its own, then holds it."""

    onward = np.r_[0.3, -0.5, 0.4, 0.6, 0.0, GRIPPER_OPEN]

    def after_stand(self, env_index, rng, state, goal):
        cleared = self.cleared(goal, self.parted_rad(state))
        then = Moves.join([("onward", self.free(cleared, self.onward, GRIPPER_OPEN))])
        state = yield from self.leave(state, goal, then)
        assert isinstance(state, State)
        yield Moves.join([("there", self.free(state.q, state.q, GRIPPER_OPEN))])


@pytest.mark.sim
@pytest.mark.parametrize("vary", [False, True])
def test_a_policy_chained_onto_the_stand_goes_on_from_the_zero_pose(vary):
    chained = Chained(LAYOUT, SPEC.spot_from_pan_m, 1, coulomb=True, vary=vary)
    moves_list, why = simulate(chained, policy_rng(0, 0, 1), next(starts()))
    assert why is None
    release, leave, there = moves_list[-3:]
    assert names(there) == ["there"]
    assert names(release) == ["release", "settle"]
    assert names(leave) == ["to zero", "onward"]
    np.testing.assert_allclose(leave.q[-1], Chained.onward, atol=1e-9)
    if not vary:
        to_zero = ends(leave)["to zero"][1]
        goal = moves_list[-4].q[-1]
        np.testing.assert_allclose(leave.q[to_zero - 1], chained.cleared(goal))


@pytest.mark.sim
def test_the_side_step_moves_the_hand_off_the_fixed_jaw_turned_as_it_was():
    chained = Chained(LAYOUT, SPEC.spot_from_pan_m, 1, coulomb=True)
    moves_list, why = simulate(chained, policy_rng(0, 0, 1), next(starts()))
    assert why is None
    parted = moves_list[-3].q[-1].astype(np.float32)
    step = chained.side_step(parted)
    assert step is not None
    k = chained.kinematics
    origin, turned = k.gripper_pose(np.stack([step[0], step[-1]]).astype(np.float32))
    moved = turned[0].inv().apply(origin[1] - origin[0])
    np.testing.assert_allclose(moved, [-SIDE_STEP, 0.0, 0.0], atol=2e-4)
    assert (turned[1] * turned[0].inv()).magnitude() < math.radians(1.0)
    assert np.all(step[:, -1] == parted[-1])
