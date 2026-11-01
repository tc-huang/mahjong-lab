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

"""Run in mirabilis' environment on a Mac, with src/ on the path: the tray
task's cameras rendered with mirabilis (runtime.render_with_mirabilis),
whose newton quality draws the frames Newton's renderer does."""

import pytest

pytest.importorskip("isaaclab_mirabilis")

import numpy as np

from mahjong_lab.runtime import task_cfg

TASK = "Mahjong-Tray1RedFaces-SO101-v1"
CAMERAS = ("front_cam", "gripper_cam")


def first_frames(mirabilis: str | None) -> dict[str, np.ndarray]:
    """Each camera's RGB after the first reset, and which renderer drew it."""
    from isaaclab.envs import ManagerBasedRLEnv

    cfg = task_cfg(
        TASK,
        num_envs=1,
        physics="newton_mjwarp",
        device="cpu",
        seed=3,
        mirabilis=mirabilis,
    )
    env = ManagerBasedRLEnv(cfg)
    try:
        env.reset()
        frames = {
            name: env.scene.sensors[name].data.output["rgb"].cpu().numpy()
            for name in CAMERAS
        }
        frames["renderer"] = np.array(
            [type(env.scene.sensors[name]._renderer).__name__ for name in CAMERAS]
        )
        return frames
    finally:
        env.close()


@pytest.fixture(scope="module")
def frames():
    return first_frames(None), first_frames("newton")


def test_mirabilis_renders_the_cameras(frames):
    newton, mirabilis = frames
    assert set(newton["renderer"]) == {"NewtonWarpRenderer"}
    assert set(mirabilis["renderer"]) == {"MirabilisRenderer"}


@pytest.mark.parametrize("camera", CAMERAS)
def test_newton_quality_draws_newtons_frames(frames, camera):
    newton, mirabilis = frames
    assert newton[camera].any()
    np.testing.assert_array_equal(mirabilis[camera], newton[camera])


def test_renders_newton_only():
    with pytest.raises(ValueError, match="newton_mjwarp"):
        task_cfg(
            TASK,
            num_envs=1,
            physics="isaacsim_physx",
            device="cpu",
            mirabilis="newton",
        )
