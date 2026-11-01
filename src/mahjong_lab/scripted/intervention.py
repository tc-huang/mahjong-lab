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

"""Simulated DAgger on the tray task: when the scripted policy takes an
episode over from a learned one, and how the episodes it then completes are
written, as mahjong_lab.recorder lays a recorded episode out, so that
src/data/isaaclab_to_lerobot.py converts them as it does a recording.

The learned policy acts until one of four rules fires; from then on the
scripted policy (scripted.takeover) acts until the episode ends:

- wrong_tile: the grasp point comes down, nearest a tile other than the
  target, within WRONG_ACROSS_M of its center across and WRONG_ABOVE_M
  above it, before any finger reaches it. pi0.5 at 30K steps went down on
  another tile in 30 of its 33 pushes, 5 mm from that tile's center at the
  median (experiments/mahjong/v1_pi05_tray07_twos_detour_30k_zh_hant.md).
- turned: the grasp point comes down on the target, within
  TURNED_ACROSS_M of its center across and TURNED_ABOVE_M above it, with
  the jaws' closing axis more than TURNED_RAD off the target's 22 mm side
  as seen from above. Held so, the tile's 29 mm length lies across the 28
  mm pocket. The split pi0.5 at 30K came down so in 24 of its 84 tray
  episodes, about 80 degrees off at the grasp and already so 30 steps
  before it, and none of them succeeded
  (experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md).
- stall: the target has not been picked up STALL_STEPS into the episode,
  leaving the scripted policy the time its picks and places take.
- misplace: the target, held, comes down near the pocket, its bottom below
  the tray's top plus PLACE_ABOVE_M, where lowering it on would rest it on
  the rim: its footprint is not within the pocket's outline. pi0.5 left 11
  of its 12 lifted time-outs wedged on the rim.

Only what the scripted policy did is written, from the step it took over:
the learned policy's own steps are what it would do anyway, and many of
them are the mistakes. Only episodes the task judges successful are
written. This is HG-DAgger's choice (Kelly et al., 2019), the expert's
interventions aggregated, rather than DAgger's labeling of every state the
learner visits, which would need a plan from every step.

All positions are in the scene's frame, the environment's origin taken off.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from mahjong_lab.tasks.common.spec import OUTCOMES

WRONG_ACROSS_M = 0.015
"""How near another tile's center, across, the grasp point has to come for
the policy to be going for it: half the tile's length, so the point is over
its face."""
WRONG_ABOVE_M = 0.03
"""How far above that tile's center the grasp point may be: the fingers'
tips reach the face about 9 mm above it, and the pick approaches from
PICK_HOVER, 40 mm, along the fingers, so this is partway down, before any
contact."""
STALL_STEPS = 270
"""9 s: the scripted policy's picks and places took 6.9 to 9.6 s on PhysX,
plus the 1 s dwell, of the episode's 20 s."""
PLACE_ABOVE_M = 0.005
"""How far above the tray's top the held tile's bottom may still be when
the misplace rule judges where it is going."""
PLACE_NEAR_M = 0.03
"""How near the pocket's center, across, the held tile has to be for the
misplace rule to apply: the pocket's half length and some."""
TURNED_ACROSS_M = 0.015
"""How near the target's center, across, the grasp point has to come for
the turned rule to judge the jaws: over the target's face."""
TURNED_ABOVE_M = WRONG_ABOVE_M
"""How far above the target's center: partway down, before any contact."""
TURNED_RAD = math.radians(45)
"""How far the jaws may be off the target's 22 mm side: square grasps came
down about 10 degrees off, turned ones about 80."""
RULES = ("wrong_tile", "turned", "stall", "misplace")


@dataclass(frozen=True)
class Scene:
    """What the rules read of one environment at one step."""

    grasp: np.ndarray
    """(3,): the grasp point."""
    tiles: np.ndarray
    """(tiles, 3): the centers of the tiles on the pad, the target first."""
    lifted: bool
    """Whether the target has been picked up (the task's lift_m)."""
    held: bool
    """Whether the target is within the task's held_m of the grasp point."""
    bottom_z: float
    """The target's lowest corner's height."""
    to_pocket: float
    """The target's center's distance from the pocket's, across [m]."""
    fits: bool
    """Whether the target's footprint lies within the pocket's outline."""
    jaws_yaw: float = 0.0
    """The jaws' closing axis, the gripper's x, on the table [rad]."""
    target_yaw: float = 0.0
    """The target's x, its 22 mm side, on the table [rad]."""


def wrong_tile(scene: Scene) -> int | None:
    """The tile, by index on the pad, the grasp point is coming down on,
    if another than the target; None if none."""
    across = np.hypot(*(scene.tiles[:, :2] - scene.grasp[:2]).T)
    nearest = int(np.argmin(across))
    if nearest == 0 or across[nearest] > WRONG_ACROSS_M:
        return None
    if scene.grasp[2] - scene.tiles[nearest, 2] > WRONG_ABOVE_M:
        return None
    return nearest


def turned(scene: Scene) -> bool:
    """Whether the grasp point is coming down on the target with the jaws
    a quarter turn off its 22 mm side, either way round."""
    target = scene.tiles[0]
    across = math.hypot(*(target[:2] - scene.grasp[:2]))
    if across > TURNED_ACROSS_M or scene.grasp[2] - target[2] > TURNED_ABOVE_M:
        return False
    off = abs((scene.jaws_yaw - scene.target_yaw + math.pi / 2) % math.pi - math.pi / 2)
    return off > TURNED_RAD


def misplacing(scene: Scene, tray_top_z: float) -> bool:
    """Whether the held target is coming down near the pocket where it would
    rest on the rim."""
    return (
        scene.lifted
        and scene.held
        and scene.to_pocket <= PLACE_NEAR_M
        and scene.bottom_z <= tray_top_z + PLACE_ABOVE_M
        and not scene.fits
    )


def rule(scene: Scene, step: int, tray_top_z: float) -> str | None:
    """The rule that takes the episode over at step, which counts from 0,
    if any."""
    if not scene.lifted and wrong_tile(scene) is not None:
        return "wrong_tile"
    if not scene.lifted and turned(scene):
        return "turned"
    if not scene.lifted and step >= STALL_STEPS:
        return "stall"
    if misplacing(scene, tray_top_z):
        return "misplace"
    return None


@dataclass
class Takeover:
    """One environment's steps since the scripted policy took over."""

    rule: str
    step: int
    """The episode's step it took over at."""
    target: int
    """The target's face, as an index into the file's instructions."""
    episode: tuple[int, int, int]
    """(seed, environment, episode), as the layout's stream numbers it."""
    joint_pos: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    images: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def add(self, joint_pos: np.ndarray, images: dict[str, np.ndarray], action):
        """One step: the observation the action was taken on, and the
        action, the servo goals sent."""
        # Copies: a view would keep the whole batch's frames alive.
        self.joint_pos.append(np.array(joint_pos, np.float32))
        self.actions.append(np.array(action, np.float32))
        for name, frame in images.items():
            self.images.setdefault(name, []).append(np.array(frame, np.uint8))


class DemoWriter:
    """Episodes into HDF5 files of up to per_file episodes each,
    <stem>_<n>.hdf5, laid out as Isaac Lab's recorders lay out
    mahjong_lab.recorder's: data/demo_<k> with obs/joint_pos, obs/<camera>,
    actions and target, its success attribute, and data's env_args."""

    def __init__(self, out_dir: Path, stem: str, env_args: dict, per_file: int):
        self.out_dir, self.stem = out_dir, stem
        self.env_args = env_args
        self.per_file = per_file
        self.files = 0
        self.in_file = 0
        self.file: h5py.File | None = None
        out_dir.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self.out_dir / f"{self.stem}_{self.files:04d}.hdf5"

    def write(
        self, episode: Takeover, success: bool = True, outcome: str | None = None
    ) -> Path | None:
        """Write episode, judged success, with the task's outcome, one of
        OUTCOMES, if given, as a recording holds it; returns the file just
        filled and closed, if any."""
        if self.file is None:
            self.file = h5py.File(self.path, "w")
            started = self.file.create_group("data")
            started.attrs["env_args"] = json.dumps(self.env_args)
            started.attrs["total"] = 0
        file = self.file
        data = file["data"]
        demo = data.create_group(f"demo_{self.in_file}")
        demo.attrs["success"] = success
        demo.attrs["takeover_rule"] = episode.rule
        demo.attrs["takeover_step"] = episode.step
        demo.attrs["num_samples"] = len(episode.actions)
        demo["actions"] = np.stack(episode.actions)
        demo["obs/joint_pos"] = np.stack(episode.joint_pos)
        for name, frames in episode.images.items():
            stacked = np.stack(frames)
            demo.create_dataset(
                f"obs/{name}",
                data=stacked,
                chunks=(min(32, len(stacked)), *stacked.shape[1:]),
            )
        demo["target"] = np.array([episode.target], np.int64)
        demo["episode"] = np.array(episode.episode, np.int64)
        if outcome is not None:
            demo["outcome"] = np.array([OUTCOMES.index(outcome)], np.int64)
        data.attrs["total"] = int(data.attrs["total"]) + len(episode.actions)
        self.in_file += 1
        file.flush()
        if self.in_file < self.per_file:
            return None
        return self.close()

    def close(self) -> Path | None:
        """Close the file being written, if any; returns it."""
        if self.file is None:
            return None
        path = Path(self.file.filename)
        self.file.close()
        self.file = None
        self.in_file = 0
        self.files += 1
        return path
