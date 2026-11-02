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

"""Run where Newton is: the scripted policy's plans for environment 0's
first episodes, planned offline from the rest pose as the reach env starts
them, without and with pushes off the hover. The seventh once flipped the
arm's configuration on its way down and pushed its tile."""

import numpy as np
import pytest

pytest.importorskip("newton")

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.scripted import reach_policy
from mahjong_lab.scripted.kinematics import FLOAT_TOLERANCE, IK_TOLERANCE
from mahjong_lab.scripted.planning import SPEED_FRACTION, policy_rng
from mahjong_lab.scripted.reach_policy import ReachPolicy
from mahjong_lab.tasks.common.sampling import Sampler, episode_rng
from mahjong_lab.tasks.common.spec import FACE_SETS
from mahjong_lab.tasks.reach.spec import ReachSpec

EPISODES = 8
REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
UP = np.array([0.0, 0.0, 1.0])
STEPS = 300
"""Control steps run per episode, past every plan's pushes."""


def faces(layout) -> list[np.ndarray]:
    """Each episode's target face, in the arm's frame."""
    sampler = Sampler(ReachSpec(num_tiles=1), layout, read_reach())
    face_z = layout.pad.top_z + layout.tile_size[2]
    return [
        np.array([*sampler.sample(episode_rng(0, 0, e)).target.xy, face_z])
        - np.array(layout.arm.pos)
        for e in range(EPISODES)
    ]


def forward(policy: ReachPolicy, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """policy.kinematics.forward over q, (n, joints), batch by batch."""
    batch = policy.kinematics.batch
    parts = [
        policy.kinematics.forward(q[i : i + batch]) for i in range(0, len(q), batch)
    ]
    return np.concatenate([t for t, _ in parts]), np.concatenate([w for _, w in parts])


def run(policy: ReachPolicy, layout) -> list[tuple[np.ndarray, np.ndarray]]:
    """policy's goals, intended and taken, (STEPS, joints) each, over each
    episode."""
    runs = []
    for e, face in enumerate(faces(layout)):
        policy.reset(0, policy_rng(0, 0, e), REST, face, UP)
        acted = [(policy.select_action(), policy.pushed()) for _ in range(STEPS)]
        runs.append(
            (
                np.array([intended[0] for intended, _ in acted]),
                np.array([taken[0] for _, taken in acted]),
            )
        )
    return runs


@pytest.fixture(scope="module")
def planned():
    """Each episode's plan, and its tip and lowest collider at each step."""
    layout = read_layout()
    policy = ReachPolicy(layout, 1, coulomb=True)
    plans = []
    for episode, face in enumerate(faces(layout)):
        plan = policy.reset(0, policy_rng(0, 0, episode), REST, face, UP)
        tip, lowest = policy.kinematics.forward(plan.q)
        plans.append((plan, tip, lowest))
    return plans


@pytest.fixture(scope="module")
def pushed():
    """Each episode's plan with pushes, and its tip and lowest collider at
    each step of them."""
    layout = read_layout()
    policy = ReachPolicy(layout, 1, coulomb=True, perturb=True)
    plans = []
    for episode, face in enumerate(faces(layout)):
        plan = policy.reset(0, policy_rng(0, 0, episode), REST, face, UP)
        assert plan.perturbation is not None
        tip, lowest = forward(policy, plan.perturbation.q)
        plans.append((plan, tip, lowest))
    return plans


def test_the_descent_keeps_the_tip_on_the_hovers_vertical(planned):
    for plan, tip, _ in planned:
        stopped = np.flatnonzero(np.abs(plan.qd[:-1]).max(axis=1) == 0)
        descent = tip[stopped[0] :]
        across = np.linalg.norm(descent[:, :2] - plan.hover[:2], axis=1)

        assert across.max() < IK_TOLERANCE


def test_nothing_goes_below_the_hover(planned):
    for plan, _, lowest in planned:
        assert lowest.min() >= plan.hover[2] - FLOAT_TOLERANCE


def test_no_joint_outruns_the_planned_speed(planned):
    top = SPEED_FRACTION * read_layout().arm_servo.max_velocity

    for plan, _, _ in planned:
        assert np.abs(plan.qd).max() <= top + FLOAT_TOLERANCE


def test_pushing_leaves_the_plan_as_it_was(planned, pushed):
    for (plan, _, _), (with_pushes, _, _) in zip(planned, pushed, strict=True):
        np.testing.assert_array_equal(plan.q, with_pushes.q)


def test_pushes_start_once_the_moves_end_and_end_at_the_hover(pushed):
    for plan, _, _ in pushed:
        p = plan.perturbation
        assert p.start == len(plan.q)
        assert plan.judged_from == p.end > p.start
        np.testing.assert_allclose(p.q[-1], plan.q[-1], atol=FLOAT_TOLERANCE)


def test_pushes_move_the_tip_off_the_hover(pushed):
    for plan, tip, _ in pushed:
        assert np.linalg.norm(tip - plan.hover, axis=1).max() > IK_TOLERANCE


def test_nothing_goes_below_the_hover_while_pushed(pushed):
    for plan, _, lowest in pushed:
        assert lowest.min() >= plan.hover[2] - FLOAT_TOLERANCE


def test_no_joint_outruns_the_planned_speed_while_pushed(pushed):
    top = SPEED_FRACTION * read_layout().arm_servo.max_velocity

    for plan, _, _ in pushed:
        assert np.abs(plan.perturbation.qd).max() <= top + FLOAT_TOLERANCE


@pytest.mark.sim
def test_the_labels_are_the_unpushed_goals(pushed):
    layout = read_layout()
    plain = run(ReachPolicy(layout, 1, coulomb=True), layout)
    perturbed = run(ReachPolicy(layout, 1, coulomb=True, perturb=True), layout)

    assert all(plan.judged_from < STEPS for plan, _, _ in pushed)
    for (unpushed, sent), (intended, taken) in zip(plain, perturbed, strict=True):
        np.testing.assert_array_equal(sent, unpushed)
        np.testing.assert_array_equal(intended, unpushed)
        assert np.abs(taken - intended).max() > 0


def test_a_draw_with_no_descending_hover_is_drawn_again(monkeypatch):
    """The first episode of environment 4 at seed 13 of Reach1RedFaces: its
    first draw of IK starts has no hover that descends, and the recording
    of 500 episodes stopped there."""
    layout = read_layout()
    spec = ReachSpec(num_tiles=1, faces=FACE_SETS["red"])
    target = Sampler(spec, layout, read_reach()).sample(episode_rng(13, 4, 0)).target
    face = np.array([*target.xy, layout.pad.top_z + layout.tile_size[2]])
    face -= np.array(layout.arm.pos)
    policy = ReachPolicy(layout, 1, coulomb=True)

    with monkeypatch.context() as once:
        once.setattr(reach_policy, "PLAN_TRIES", 1)
        with pytest.raises(RuntimeError, match="no pose descends"):
            policy.reset(0, policy_rng(13, 4, 0), REST, face, UP)

    plan = policy.reset(0, policy_rng(13, 4, 0), REST, face, UP)
    assert np.isfinite(plan.q).all()


@pytest.mark.parametrize("perturb", [False, True])
def test_a_policy_made_to_start_still_holds_the_arm_then_plans_as_before(perturb):
    layout = read_layout()
    face = faces(layout)[0]
    still = ReachPolicy(layout, 1, coulomb=True, perturb=perturb, start_still_steps=10)
    plain = ReachPolicy(layout, 1, coulomb=True, perturb=perturb)
    held = still.reset(0, policy_rng(0, 0, 0), REST, face, UP)
    moved = plain.reset(0, policy_rng(0, 0, 0), REST, face, UP)
    np.testing.assert_allclose(held.q[:10], np.repeat(REST[None], 10, 0))
    np.testing.assert_allclose(held.qd[:10], 0.0)
    np.testing.assert_allclose(held.qdd[:10], 0.0)
    np.testing.assert_allclose(held.q[10:], moved.q)
    assert held.judged_from == (moved.judged_from + 10 if perturb else 0)
