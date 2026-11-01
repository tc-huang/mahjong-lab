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

"""Run in Isaac Lab's environment: the tray task as scripts/dagger.py serves
it, on pytest's --physics and --device. A stand-in for the learned policy,
the scripted pick, goes down on a decoy in environment 0 and on the target
in environment 1; the scripted policy should take environment 0 over as it
comes down and pick the target, and leave environment 1 alone. Under
MuJoCo-Warp the place fails (scripts/mahjong/scene/tray.py), so only the
takeover, the pick and what is written are checked."""

import json

import pytest

pytest.importorskip("isaaclab_newton")

import h5py
import numpy as np

from mahjong_lab.runtime import task_cfg

pytestmark = pytest.mark.sim

TASK = "Mahjong-Tray7TwosFaces-SO101-v1"
STEPS = 260
"""Enough for the stand-in to come down on the decoy, and for the scripted
policy to rise, go over and lift the target; short of dagger.STALL_STEPS."""


def decoy(env, layout, env_id: int):
    """Environment env_id's first decoy: its center in the arm's frame, and
    its yaw."""
    import torch
    from isaaclab.utils.math import matrix_from_quat

    from mahjong_lab.tasks.common.mdp.events import episode_term

    data = env.scene["tiles"].data
    body = episode_term(env).on_pad[env_id, 1]
    pos = data.body_link_pos_w.torch[env_id, body] - env.scene.env_origins[env_id]
    rot = matrix_from_quat(data.body_link_quat_w.torch[env_id, body][None])[0]
    rot = rot.cpu().numpy()
    arm = torch.tensor(layout.arm.pos, device=env.device)
    return (pos - arm).cpu().numpy(), float(np.arctan2(rot[1, 0], rot[0, 0]))


@pytest.fixture(scope="module")
def served(physics, device, mirabilis, tmp_path_factory):
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.recorder import file_args
    from mahjong_lab.scripted.bridge import coulomb, joint_positions
    from mahjong_lab.scripted.intervention import DemoWriter
    from mahjong_lab.scripted.planning import policy_rng
    from mahjong_lab.scripted.tray_bridge import replan
    from mahjong_lab.scripted.tray_policy import TrayPolicy
    from mahjong_lab.scripts.dagger import DaggerVectorEnv
    from mahjong_lab.tasks.tray.instruction import instruction

    out = tmp_path_factory.mktemp("dagger")
    cfg = task_cfg(
        TASK, num_envs=2, physics=physics, device=device, seed=5, mirabilis=mirabilis
    )
    env = ManagerBasedRLEnv(cfg)
    filled = []
    try:
        writer = DemoWriter(
            out, "seed5", file_args(env, physics, False, instruction), per_file=1
        )
        vector = DaggerVectorEnv(
            env,
            writer=writer,
            on_file=filled.append,
            detour=False,
            stratify=False,
            first_batch=0,
            log=out / "episodes.jsonl",
        )
        vector.reset()
        layout = vector.layout
        learner = TrayPolicy(layout, env.num_envs, coulomb(env))
        center, yaw = decoy(env, layout, 0)
        start = joint_positions(env, [0])[0]
        learner.reset(0, policy_rng(5, 0, 0), start, center, yaw)
        replan(env, layout, learner, [1])
        taken_at = None
        for step in range(STEPS):
            vector.step(learner.select_action())
            if taken_at is None and vector.taken[0] is not None:
                taken_at = step
        diag = {k: v.copy() for k, v in vector.diag.items()}
        taken = [vector.taken[0], vector.taken[1]]
        steps_taken = len(taken[0].actions) if taken[0] else 0
        # As if environment 0's episode had ended successfully.
        vector._write(0, "success")
        vector._end(0)
        yield taken_at, taken, steps_taken, diag, filled, out
    finally:
        env.close()


def test_the_scripted_policy_takes_over_the_wrong_pick_alone(served):
    taken_at, taken, *_ = served
    assert taken[0] is not None and taken[0].rule == "wrong_tile"
    assert taken[1] is None
    assert taken_at is not None and taken_at > 10


def test_then_it_picks_the_target(served):
    _, _, _, diag, *_ = served
    assert diag["min_grasp_mm"][0] < 11
    assert diag["max_lift_mm"][0] > 10


def test_what_it_did_is_written_from_the_takeover(served):
    taken_at, _, steps_taken, _, filled, out = served
    assert len(filled) == 1
    with h5py.File(filled[0]) as file:
        demo = file["data/demo_0"]
        assert demo.attrs["takeover_rule"] == "wrong_tile"
        assert demo.attrs["takeover_step"] == taken_at
        assert len(demo["actions"]) == steps_taken == STEPS - taken_at
        assert demo["obs/front_cam"].shape[1:] == (480, 640, 3)
        assert demo["obs/joint_pos"].shape == (steps_taken, 6)
    rows = [
        json.loads(line) for line in (out / "dagger.jsonl").read_text().splitlines()
    ]
    assert rows[0]["rule"] == "wrong_tile" and rows[0]["outcome"] == "success"
