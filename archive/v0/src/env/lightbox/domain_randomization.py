"""Domain randomization of the light box scenes, drawn per environment.

The tiles' layout is already random. These groups vary what the real setup
varies but the scene fixes; each can be turned on by itself:

- camera: side_cam's pose, by the scene's position_jitter_m (world x, y and
  z) and rotation_jitter_rad (roll, pitch and yaw about the camera's own
  axes), the bounds of NVIDIA's Sim-to-Real SO-101 workshop for its external
  camera. The real C920 stands on a stand that is set up again each session.
  gripper_cam stays: its mount is fitted to the real webcam's frames.
- light: the tube's exposure and color temperature in each environment, and
  the room's illuminance and color temperature, by the room light's own
  ranges in the scene. The room light is a dome, which lights every
  environment at once, so all environments share one draw of it.
- arm: the arm's start, each arm joint off the zero pose by up to
  ARM_START_DEG; the gripper stays closed.

This module only draws the values; the runner applies them. Each group draws
from its own stream, (seed, 2, group), so a seed lays out the same tiles with
or without randomization, and turning one group on or off leaves the others'
draws as they were. Action noise draws from (seed, 1).
"""

from dataclasses import dataclass

import numpy as np

GROUPS = ("camera", "light", "arm")
# The tube's exposure, in stops, about the scene's. The real tube dims from 1
# to 100 % and the C920 exposes automatically; the scene renders with neither,
# so the range stays near the scene's brightness. Chosen, not measured.
TUBE_EXPOSURE_EV = (-1.0, 0.5)
# The tube's color temperature, toward warm from the 6500 K the scene sets,
# for the C920's automatic white balance. Chosen, not measured.
TUBE_CCT_K = (5000.0, 6500.0)
ARM_START_DEG = 5.0


@dataclass(frozen=True)
class Bounds:
    """The ranges the scene stores, read from its USD by the runner."""

    side_cam_shift_m: tuple[float, float, float]
    side_cam_turn_rad: tuple[float, float, float]
    room_lux: tuple[float, float]
    room_cct_k: tuple[float, float]


def draw(groups, bounds: Bounds, num_envs: int, seed: int) -> dict[str, np.ndarray]:
    """Per environment, the values of the groups turned on, by name: (num_envs,)
    or (num_envs, k) arrays. Groups turned off draw nothing. Environments draw
    one after another, so an environment's values do not depend on how many
    there are."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown randomization groups {sorted(unknown)}")
    out = {}
    for index, group in enumerate(GROUPS):
        if group not in groups:
            continue
        rng = np.random.default_rng((seed, 2, index))
        if group == "camera":
            shift = np.asarray(bounds.side_cam_shift_m)
            turn = np.asarray(bounds.side_cam_turn_rad)
            poses = [
                (rng.uniform(-shift, shift), rng.uniform(-turn, turn))
                for _ in range(num_envs)
            ]
            out["side_cam_shift_m"] = np.array([p[0] for p in poses])
            out["side_cam_turn_rad"] = np.array([p[1] for p in poses])
        elif group == "light":
            room_lux = rng.uniform(*bounds.room_lux)
            room_cct_k = rng.uniform(*bounds.room_cct_k)
            tubes = [
                (rng.uniform(*TUBE_EXPOSURE_EV), rng.uniform(*TUBE_CCT_K))
                for _ in range(num_envs)
            ]
            out["tube_exposure_ev"] = np.array([t[0] for t in tubes])
            out["tube_cct_k"] = np.array([t[1] for t in tubes])
            out["room_lux"] = np.full(num_envs, room_lux)
            out["room_cct_k"] = np.full(num_envs, room_cct_k)
        else:
            limit = np.radians(ARM_START_DEG)
            out["arm_start_rad"] = np.array(
                [rng.uniform(-limit, limit, 5) for _ in range(num_envs)]
            )
    return out
