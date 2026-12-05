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

"""Serve a reach task, or with --task tray a tray task, with --task stand a
stand task, with --task rack or stand_rack a rack task, to lerobot-eval over
WebSocket, to evaluate a policy.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m mahjong_lab.scripts.serve --num-tiles 7 --num-envs 42 \\
        --lerobot-eval <pretrained_model> --n-episodes 126 \\
        --physics isaacsim_physx --device cuda:0
    python -m mahjong_lab.scripts.serve --task tray --faces red --num-envs 25 \\
        --lerobot-eval <pretrained_model> --n-episodes 100

lerobot-eval runs in the repository's uv environment, as LeRobot does not
install into Isaac Lab's, and drives the task through
mahjong_lab.lerobot_plugin: each client step is one control step. The task is
served in LeRobot's conventions (mahjong_lab.lerobot_sim): the action the six
joints' absolute targets and the observation their positions (agent_pos), in
the SO-101 follower's dataset units, and front_cam and gripper_cam (pixels).
The task's own reset lays each episode out and its terminations end it; an
ended environment then stays frozen until the batch resets. Without
--lerobot-eval, the server waits for a lerobot-eval started elsewhere, e.g.
on the host of a Docker container that serves with --host 0.0.0.0.

Episodes draw from episode_rng(--seed, environment, episode), --seed being
1,000,000 or more for evaluation. With --stratify, environment i's target is
the task's i % F-th face, of its F (42, or those of --faces): each reset,
the batch, moves every environment on to its next episode whose target is
that face, so with a multiple of F environments a batch holds every face
alike. --face-offset N makes it the (i + N) % F-th face, so servers of one
environment each, at seeds of their own, share the faces out between them
(scripts/eval/newton_parallel.py). --first-batch skips that many batches,
to resume. --faces names a set in FACE_SETS, whose task lays out one tile
of each of its faces.

--start-offset-deg starts each episode's arm off its rest pose by up to
that much per joint, as record.py's does, drawn from the episode's own
stream. With --task tray, --arm-shift-mm, --arm-turn-deg, --cam-shift-mm,
--cam-turn-deg, --tray-shift-mm and --tray-turn-deg move the arm's base,
front_cam and the tray per episode, as record.py's do, to evaluate a policy
against them. --target-radius, with a tray, stand or rack task, lays the targets
out only that far from the pan axis [m], as record.py's does, to evaluate
a policy on the range its demonstrations took.

--action-ema smooths the policy's actions before the task takes them, each
step's target alpha of the new action and the rest the last target's.

--full-length drops the success termination, so an episode runs to the time
limit unless it pushes a tile or dwells on another: a policy that settles on
the target and then drifts off shows in its point_sequence. is_success is
then whether the tip has held over the target's face for the task's dwell
so far.

render, which lerobot-eval's videos take every step, gives front_cam at
half size: the videos are for people, and the full frames double the
transfer.

--renderer mirabilis renders the cameras with mirabilis, Metal's ray
tracing on Apple Silicon (runtime.render_with_mirabilis), instead of the
engine's renderer, in --mirabilis-quality's tier: newton, the default,
draws the frames Newton's renderer does, over a hundred times faster. It
renders an engine without Kit (runtime.KITLESS), on a Mac, from
mirabilis' environment, which has Isaac Lab and runs it natively, once websockets is
installed into it:

    PYTHONPATH=src <mirabilis>/.venv/bin/python -m mahjong_lab.scripts.serve \\
        --task tray --faces twos --num-envs 2 --physics newton_mjwarp \\
        --device cpu --renderer mirabilis

high and mac, for trying out: they add soft shadows, the dome light and
the USD materials, but whether that brings the frames nearer the RTX ones
the policies were trained on is not known, so they change what a policy
sees. mac denoises and upscales over frames, so each frame depends on the
ones before and a reset's first frames are noisier.

--viz names Isaac Lab visualizers to watch the run in, as Isaac Lab's CLI's
--viz does: --viz viser serves a 3D view at http://localhost:8080, which
the CPU image (docker/) lights as the stage is lit. It
shows the physics, not what the policy sees, which is the cameras' frames.
Its sidebar adds environment 0's task, preset views and camera frames, and
its target tile is marked, in Viser only (mahjong_lab.viser_view).

--settle-steps N holds each batch's arms where the reset starts them for N
control steps before the policy's first observation, so RTX's temporal
antialiasing lets go of the last episode's tiles: a reset's first frames
still show them, for about 10 steps, however often they are rendered again
(src/mahjong_lab/docs/recording.md, "Ghosts at the start"). record.py
--skip-frames records the datasets' first frame likewise. The episode's time limit grows by them, so
the policy has as many steps as without.

--trace-every N, with --task tray, keeps, per batch, every step's joint
positions and actions in radians and which environments still run, and every
N-th step's camera frames, in <eval output>/trace/batch<batch>.npz: what the
policy saw and did where an episode stalls, to set beside the training
frames.

--record-dir DIR records every evaluated episode, the failed ones in
episodes_failed.hdf5 beside DIR/episodes.hdf5, laid out and described as
record.py's files are (mahjong_lab.recorder), with the policy and how it
was served in their env_args' eval: src/data/isaaclab_to_lerobot.py
--include-failed makes them a dataset whose scene.* features let an
episode be analysed or rendered again, --skip-frames dropping the
--settle-steps held at each start. What runs on in an ended environment
until the batch resets is never recorded (recorder.KeptRecorderManager).
Each environment's episode holds its frames on the CPU until it ends.

Each episode's outcome goes to <eval output>/episodes.jsonl, with where the
fixed jaw's tip was: its distance to the target face's center, its height
above the face, the tile it ended nearest, and how fast the joints turned
over the last second; the longest it held over the target's face and how
exactly; and which tile it pointed at, step by step. A tray episode's says
how far it got: how near the grasp point came to the target's center, how
long the target was in the hand and how high it rose, how near the pocket it
came and whether it sat in it, and where it ended. A rack episode's says
the same of the rack's stop slot, where the target is to sit, and how it
sat at the end against the rack's judge: its gap to the stop, its height
off the groove's floor, its lean and its face's turn. A stand episode's says
the same of the stand spot, and how many steps the target stood there as the
stand task's judge has it.

A StandRack episode's row also says when its subtask, as
data.subtask_stages' SubtaskTracker reads it from the commanded gripper and
the target's pose, first became each of the five (subtask_steps, -1 for one
never reached) and which it ended on. --subtasks oracle gives the policy
that subtask as each step's task, e.g. "pick up the standing tile", as a
FineART-VLA checkpoint trained on data.subtask_annotations' subtasks takes
it; --subtasks predict gives it the task and starts
scripts/eval/lerobot_eval_subtasks.py in place of lerobot-eval, for the
policy to predict each chunk's subtask itself, logged to <eval
output>/subtasks.jsonl. A FineART-VLA checkpoint needs one of the two: it
never trained to act on the whole task.
"""

import _thread
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import numpy as np
import torch

from data.lerobot_format import GRIPPER, to_lerobot_units
from data.subtask_stages import SUBTASKS, SubtaskTracker, tile_name, up_tilt_deg
from mahjong_lab.lerobot_sim import DESCRIPTION_KEY, LeRobotSimEnv
from mahjong_lab.remote.server import EnvServer
from mahjong_lab.runtime import (
    KITLESS,
    MIRABILIS_QUALITIES,
    PHYSICS,
    outcome,
    reach_cfg,
    session,
    task_cfg,
)
from mahjong_lab.scripts.variation_args import add_variation_args, variation
from mahjong_lab.tasks.common.spec import FACE_SETS
from mahjong_lab.tasks.tray.variation import STILL
from mahjong_lab.viser_view import CAMERAS, ServeView, viser_server

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CALLS = ("task_description", "task", "_max_episode_steps", "render")
ATTRS = ("task_description", "task", "_max_episode_steps")
REPO = Path(__file__).resolve().parents[3]
EVAL_SEED = 1_000_000
POINT_ACROSS_MM = 20.0
POINT_ABOVE_MM = (-5.0, 50.0)
"""The tip points at the tile nearest it across when it is this close across
to its center, about half the face's diagonal, and this high above its
face: which tile the policy chose, however still or exact."""
SETTLED_STEPS = 15
"""Steps in a row, 0.5 s, pointing at one tile that count as settling on it."""
RACKS = {"rack": "Rack", "stand_rack": "StandRack"}
"""--task's rack tasks and the kind each is (tasks.rack.config.so101)."""
SUBTASK_MODES = ("none", "oracle", "predict")
"""--subtasks: the task as the prompt, the tracker's subtask, or the task
for the policy to predict its subtask from."""


def mm(value) -> float | None:
    """value rounded to a tenth, None if it is not finite."""
    return None if not np.isfinite(value) else round(float(value), 1)


class ReachVectorEnv:
    """A reach env as a vector env in the simulator's units, radians, that
    lerobot_sim_server serves in LeRobot's."""

    def __init__(
        self,
        env: "ManagerBasedRLEnv",
        *,
        stratify: bool,
        first_batch: int,
        log: Path | None,
        action_ema: float | None = None,
        trace_every: int = 0,
        settle_steps: int = 0,
        face_offset: int = 0,
    ):
        from isaaclab.managers import SceneEntityCfg

        from mahjong_lab.assets import SO101_JOINTS
        from mahjong_lab.faces import faces
        from mahjong_lab.tasks.common.mdp.events import episode_term
        from mahjong_lab.tasks.common.spec import CONTROL_HZ
        from mahjong_lab.tasks.reach.mdp.terminations import GRIPPER

        self.env = env
        self.num_envs = env.num_envs
        self.device = env.device
        self.term = episode_term(env)
        self.faces = [f.id for f in faces()]
        self.stratify = stratify
        self.face_offset = face_offset
        self.batch = first_batch
        self.log = log
        self.action_ema = action_ema
        self.trace_every = trace_every
        self.settle_steps = settle_steps
        self.trace: dict | None = None
        self.trace_dir = Path()
        self.last_target: torch.Tensor | None = None
        self.fps = CONTROL_HZ
        # Rounded: Isaac Lab's step count rounds up, and a limit grown by the
        # settle's steps may not fall on one.
        self.max_steps = round(env.max_episode_length_s * CONTROL_HZ) - settle_steps
        self.joint_names = list(SO101_JOINTS)
        self.robot = SceneEntityCfg(
            "robot",
            joint_names=self.joint_names,
            body_names=[GRIPPER],
            preserve_order=True,
        )
        self.robot.resolve(env.scene)
        self._setup_metrics()
        tiles = env.scene["tiles"]
        self.body_face = [name.rsplit("_", 1)[0] for name in tiles.body_names]
        # Episode indices per environment whose target is its face.
        self.matches: list[list[int]] = [[] for _ in range(self.num_envs)]
        self.searched = [0] * self.num_envs

        robot = env.scene["robot"]
        limits = robot.data.joint_pos_limits.torch[0, self.robot.joint_ids]
        self.joint_range = limits.cpu().numpy().astype(np.float32)
        camera = env.scene[CAMERAS[0]].cfg
        self.metadata = {"render_fps": self.fps}
        self.single_observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
                "pixels": gym.spaces.Dict(
                    {
                        name: gym.spaces.Box(
                            0, 255, (camera.height, camera.width, 3), np.uint8
                        )
                        for name in CAMERAS
                    }
                ),
            }
        )
        self.single_action_space = gym.spaces.Box(
            self.joint_range[:, 0], self.joint_range[:, 1], dtype=np.float32
        )
        self.instructions = [""] * self.num_envs
        self.targets = [""] * self.num_envs
        self.frames: dict[str, np.ndarray] = {}
        self.view: ServeView | None = None
        self.active = np.zeros(self.num_envs, bool)
        self.elapsed = 0
        self.episode_rows: list[list[int]] = []
        self.diag: dict[str, np.ndarray] = {}
        self.speeds = np.zeros((self.fps, self.num_envs), np.float32)

    def _setup_metrics(self) -> None:
        """What the episodes' diagnostics need of the scene."""
        from mahjong_lab.layout import read_layout
        from mahjong_lab.tasks.reach.spec import ReachSpec

        layout = read_layout()
        spec = self.term.spec
        assert isinstance(spec, ReachSpec)
        self.tip_in_gripper = torch.tensor(
            layout.fixed_jaw_tip_in_gripper, device=self.device
        )
        self.half_thickness = layout.tile_size[2] / 2
        self.half_face = (layout.tile_size[0] / 2, layout.tile_size[1] / 2)
        self.band = spec.height_band_m
        self.dwell_steps = spec.dwell_steps

    def _episode_index(self, env_id: int, batch: int) -> int:
        """The batch-th episode of env_id whose target is its face."""
        from mahjong_lab.tasks.common.sampling import episode_rng

        drawn = self.term.sampler.faces
        want = drawn[(env_id + self.face_offset) % len(drawn)]
        found = self.matches[env_id]
        while len(found) <= batch:
            k = self.searched[env_id]
            rng = episode_rng(self.term.seed, env_id, k)
            if self.term.sampler.sample(rng).target.face_id == want:
                found.append(k)
            self.searched[env_id] = k + 1
        return found[batch]

    def _observe(self, obs) -> dict:
        q = obs["policy"].cpu().numpy().astype(np.float32)
        for name in CAMERAS:
            self.frames[name] = (
                obs["images"][name][..., :3].cpu().numpy().astype(np.uint8)
            )
        if self.view is not None:
            if self.elapsed == 0:
                self.view.show_task(self.instructions[0], self.targets[0], self.batch)
            tiles, body = self.env.scene["tiles"], self.term.on_pad[0, 0]
            self.view.show(
                self.frames,
                tiles.data.body_link_pos_w.torch[0, body].cpu().numpy(),
                tiles.data.body_link_quat_w.torch[0, body].cpu().numpy(),
            )
        return {"agent_pos": q, "pixels": dict(self.frames)}

    def _show_outcome(self, done: np.ndarray) -> None:
        """How environment 0's episode ended, if it ended this step."""
        if self.view is not None and self.active[0] and done[0]:
            self.view.show_outcome(outcome(self.env, 0))

    def _kept(self):
        """The env's KeptRecorderManager, with --record-dir, else None."""
        from mahjong_lab.recorder import KeptRecorderManager

        manager = self.env.recorder_manager
        return manager if isinstance(manager, KeptRecorderManager) else None

    def _reset_env(self):
        """Reset the batch: what ran on in ended environments is not kept,
        and every new episode is, from its first step."""
        if (kept := self._kept()) is not None:
            kept.keep_all(False)
        obs, _ = self.env.reset()
        if kept is not None:
            kept.keep_all(True)
        return obs

    def _drop(self, env_ids: np.ndarray) -> None:
        """Keep nothing more of env_ids, whose episodes ended and were
        exported; Isaac Lab has started their next ones."""
        if (kept := self._kept()) is not None:
            kept.drop(env_ids.tolist())

    def _settle(self, obs):
        """obs after settle_steps steps holding every arm where it is."""
        robot = self.env.scene["robot"]
        hold = robot.data.joint_pos.torch[:, self.robot.joint_ids].clone()
        for _ in range(self.settle_steps):
            obs, _, terminated, truncated, _ = self.env.step(hold)
            if (terminated | truncated).any():
                raise RuntimeError("an episode ended while its arm settled")
        return obs

    def _tip_metrics(self) -> dict[str, np.ndarray]:
        """Where the tip is over each tile on the pad, the target first."""
        from isaaclab.utils.math import matrix_from_quat, quat_apply

        robot, tiles = self.env.scene["robot"], self.env.scene["tiles"]
        gripper = self.robot.body_ids[0]
        pos = robot.data.body_link_pos_w.torch[:, gripper]
        quat = robot.data.body_link_quat_w.torch[:, gripper]
        tip = pos + quat_apply(quat, self.tip_in_gripper.expand_as(pos))
        on_pad = self.term.on_pad
        tile_pos = torch.gather(
            tiles.data.body_link_pos_w.torch, 1, on_pad[..., None].expand(-1, -1, 3)
        )
        tile_quat = torch.gather(
            tiles.data.body_link_quat_w.torch, 1, on_pad[..., None].expand(-1, -1, 4)
        )
        rot = matrix_from_quat(tile_quat)
        local = torch.einsum("...ji,...j->...i", rot, tip[:, None, :] - tile_pos)
        horizontal = local[..., :2].norm(dim=-1)
        nearest = horizontal.argmin(dim=1)
        rows = torch.arange(self.num_envs, device=self.device)
        joint_speed = robot.data.joint_vel.torch[:, self.robot.joint_ids].abs()
        speed = joint_speed.amax(dim=1)
        height = local[:, 0, 2] - self.half_thickness
        on_face = torch.cat([local[:, 0, :2], height[:, None]], dim=1)
        over = (
            (local[:, 0, 0].abs() <= self.half_face[0])
            & (local[:, 0, 1].abs() <= self.half_face[1])
            & (height >= self.band[0])
            & (height <= self.band[1])
        )
        return {
            "over": over.cpu().numpy(),
            # Across the face from its center, and up from it.
            "on_face_mm": (on_face * 1000).cpu().numpy(),
            "target_mm": (horizontal[:, 0] * 1000).cpu().numpy(),
            "height_mm": ((local[:, 0, 2] - self.half_thickness) * 1000).cpu().numpy(),
            "nearest_slot": nearest.cpu().numpy(),
            "nearest_body": on_pad[rows, nearest].cpu().numpy(),
            "nearest_mm": (horizontal[rows, nearest] * 1000).cpu().numpy(),
            "nearest_height_mm": (
                (local[rows, nearest, 2] - self.half_thickness) * 1000
            )
            .cpu()
            .numpy(),
            "speed": speed.cpu().numpy(),
        }

    def reset(self, seed=None, options=None):
        if self.stratify:
            for env_id in range(self.num_envs):
                self.term.episodes[env_id] = self._episode_index(env_id, self.batch)
        # As step() is: the terms' buffers it makes may not change outside.
        with torch.inference_mode():
            obs = self._reset_env()
            obs = self._settle(obs)
        self.batch += 1
        self.instructions = list(self.term.instructions)
        # Isaac Lab resets an environment within the step that ends it, so
        # what is reported of an episode is kept here.
        self.targets = [self.faces[i] for i in self.term.target_face.tolist()]
        self.episode_rows = self.env.extras["episode"].cpu().tolist()
        self.active[:] = True
        self.last_target = None
        self.elapsed = 0
        self.speeds[:] = 0
        metrics = self._tip_metrics()
        # The tiles' poses update with the first step, so no minimum yet.
        self.diag = dict(metrics, min_target_mm=np.full(self.num_envs, np.inf))
        self.run: list[list[np.ndarray]] = [[] for _ in range(self.num_envs)]
        self.best_run: list[list[np.ndarray]] = [[] for _ in range(self.num_envs)]
        on_pad = self.term.on_pad.cpu().numpy()
        self.slot_faces = [[self.body_face[b] for b in row] for row in on_pad]
        self.pointed = np.zeros(on_pad.shape, int)
        self.point_slot = np.full(self.num_envs, -1)
        self.point_run = np.zeros(self.num_envs, int)
        self.point_target_best = np.zeros(self.num_envs, int)
        self.first_settled = np.full(self.num_envs, -1)
        self.point_sequence: list[list[list[int]]] = [[] for _ in range(self.num_envs)]
        return self._observe(obs), {}

    def step(self, action):
        target = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if self.action_ema is not None and self.last_target is not None:
            target = self.action_ema * target + (1 - self.action_ema) * self.last_target
        self.last_target = target
        with torch.inference_mode():
            obs, _, terminated, truncated, _ = self.env.step(target)
        manager = self.env.termination_manager
        terminated = terminated.cpu().numpy().astype(bool)
        truncated = truncated.cpu().numpy().astype(bool)
        done = terminated | truncated
        self.elapsed += 1
        # Isaac Lab has already reset the environments that ended, so their
        # metrics stay those of the step before.
        metrics = self._tip_metrics()
        going = self.active & ~done
        for key, value in metrics.items():
            self.diag[key][going] = value[going]
        self.diag["min_target_mm"][going] = np.minimum(
            self.diag["min_target_mm"][going], metrics["target_mm"][going]
        )
        self.speeds[self.elapsed % self.fps, going] = metrics["speed"][going]
        for e in np.flatnonzero(going):
            if not metrics["over"][e]:
                self.run[e] = []
                continue
            self.run[e].append(metrics["on_face_mm"][e])
            if len(self.run[e]) > len(self.best_run[e]):
                self.best_run[e] = self.run[e]
        self._point(metrics, going)
        if "success" in manager.active_terms:
            success = manager.get_term("success").cpu().numpy().astype(bool)
        else:
            success = np.array([len(run) >= self.dwell_steps for run in self.best_run])
        for env_id in np.flatnonzero(self.active & done):
            self._write(int(env_id), outcome(self.env, int(env_id)))
        self._show_outcome(done)
        self._drop(np.flatnonzero(self.active & done))
        self.active &= ~done
        return (
            self._observe(obs),
            np.zeros(self.num_envs, np.float32),
            terminated,
            truncated,
            {"is_success": success},
        )

    def _point(self, metrics: dict[str, np.ndarray], going: np.ndarray) -> None:
        """Count the steps the tip points at each tile, the runs on the
        target and the first tile it settles on."""
        low, high = POINT_ABOVE_MM
        pointing = (
            (metrics["nearest_mm"] <= POINT_ACROSS_MM)
            & (metrics["nearest_height_mm"] >= low)
            & (metrics["nearest_height_mm"] <= high)
        )
        slot = np.where(pointing, metrics["nearest_slot"], -1)
        for e in np.flatnonzero(going):
            sequence = self.point_sequence[e]
            if sequence and sequence[-1][0] == slot[e]:
                sequence[-1][1] += 1
            else:
                sequence.append([int(slot[e]), 1])
            if slot[e] >= 0:
                self.pointed[e, slot[e]] += 1
            same = slot[e] >= 0 and slot[e] == self.point_slot[e]
            self.point_run[e] = self.point_run[e] + 1 if same else int(slot[e] >= 0)
            self.point_slot[e] = slot[e]
            if slot[e] == 0:
                self.point_target_best[e] = max(
                    self.point_target_best[e], self.point_run[e]
                )
            if self.first_settled[e] < 0 and self.point_run[e] >= SETTLED_STEPS:
                self.first_settled[e] = slot[e]

    def _write(self, env_id: int, how: str) -> None:
        target = self.targets[env_id]
        nearest = self.body_face[int(self.diag["nearest_body"][env_id])]
        row = {
            "batch": self.batch - 1,
            "episode": self.episode_rows[env_id],
            "target": target,
            "instruction": self.instructions[env_id],
            "outcome": how,
            "steps": self.elapsed,
            "min_target_mm": round(float(self.diag["min_target_mm"][env_id]), 1),
            "final_target_mm": round(float(self.diag["target_mm"][env_id]), 1),
            "final_height_mm": round(float(self.diag["height_mm"][env_id]), 1),
            "nearest_is_target": int(self.diag["nearest_slot"][env_id]) == 0,
            "nearest_face": nearest,
            "nearest_mm": round(float(self.diag["nearest_mm"][env_id]), 1),
            "max_speed_last_s": round(float(self.speeds[:, env_id].max()), 3),
            **self._held(env_id),
            "pointed_steps": {
                face: int(n)
                for face, n in zip(self.slot_faces[env_id], self.pointed[env_id])
                if n
            },
            "most_pointed_face": (
                self.slot_faces[env_id][int(self.pointed[env_id].argmax())]
                if self.pointed[env_id].any()
                else None
            ),
            "first_settled_face": (
                self.slot_faces[env_id][int(self.first_settled[env_id])]
                if self.first_settled[env_id] >= 0
                else None
            ),
            "longest_point_target_steps": int(self.point_target_best[env_id]),
            # The pad's faces, the target first, for chance.
            "faces": self.slot_faces[env_id],
            # Runs of the tile pointed at, None for none, step by step.
            "point_sequence": [
                [self.slot_faces[env_id][slot] if slot >= 0 else None, steps]
                for slot, steps in self.point_sequence[env_id]
            ],
        }
        print(f"[serve] {json.dumps(row)}")
        if self.log is not None:
            with self.log.open("a") as f:
                f.write(json.dumps(row) + "\n")

    def _held(self, env_id: int) -> dict:
        """The longest run over the target's face: how long, where the tip
        was on average, and how far it strayed from there."""
        run = np.asarray(self.best_run[env_id]).reshape(-1, 3)
        if not len(run):
            return {"longest_over_steps": 0}
        mean = run.mean(axis=0)
        return {
            "longest_over_steps": len(run),
            "held_from_center_mm": round(float(np.linalg.norm(mean[:2])), 1),
            "held_height_mm": round(float(mean[2]), 1),
            "held_spread_mm": round(float(np.linalg.norm(run - mean, axis=1).max()), 1),
        }

    def call(self, name, *args, **kwargs):
        if name == "render":
            return tuple(self.frames[CAMERAS[0]][:, ::2, ::2])
        return self.get_attr(name)

    def get_attr(self, name):
        if name in ("task_description", "task"):
            return tuple(self.instructions)
        if name == "_max_episode_steps":
            return (self.max_steps,) * self.num_envs
        raise AttributeError(name)

    def close(self):
        """main() closes the Isaac Lab env."""
        self._flush_trace()

    def _start_trace(self, obs) -> None:
        if not self.trace_every or self.log is None:
            return
        self._flush_trace()
        self.trace_dir = self.log.parent / "trace"
        self.trace = {
            "batch": self.batch - 1,
            "episodes": np.asarray(self.episode_rows),
            "instructions": np.asarray(self.instructions),
            "joint_range": self.joint_range,
            "states": [obs["policy"].cpu().numpy()],
            "actions": [],
            "active": [self.active.copy()],
            "frame_steps": [],
            "frames": {name: [] for name in CAMERAS},
        }
        self._trace_frames(self.trace, 0)

    def _trace_frames(self, trace: dict, step: int) -> None:
        trace["frame_steps"].append(step)
        for name in CAMERAS:
            trace["frames"][name].append(self.frames[name].copy())

    def _trace_step(self, action: torch.Tensor, obs) -> None:
        if self.trace is None:
            return
        self.trace["actions"].append(action.cpu().numpy())
        self.trace["states"].append(obs["policy"].cpu().numpy())
        self.trace["active"].append(self.active.copy())
        if self.elapsed % self.trace_every == 0:
            self._trace_frames(self.trace, self.elapsed)
        if not self.active.any():
            self._flush_trace()

    def _flush_trace(self) -> None:
        if self.trace is None:
            return
        trace, self.trace = self.trace, None
        arrays = {
            "episodes": trace["episodes"],
            "instructions": trace["instructions"],
            "joint_range": trace["joint_range"],
            "states": np.stack(trace["states"]),
            "actions": np.stack(trace["actions"]),
            "active": np.stack(trace["active"]),
            "frame_steps": np.asarray(trace["frame_steps"]),
        }
        for name, frames in trace["frames"].items():
            arrays[name] = np.stack(frames)
        self.trace_dir.mkdir(exist_ok=True)
        np.savez_compressed(self.trace_dir / f"batch{trace['batch']:03d}.npz", **arrays)


class TrayVectorEnv(ReachVectorEnv):
    """A tray env as ReachVectorEnv is one, its episodes logged by how far
    the policy got with the target."""

    def _setup_metrics(self) -> None:
        from isaaclab.managers import SceneEntityCfg

        from mahjong_lab.layout import read_grasp, read_layout
        from mahjong_lab.tasks.tray.spec import tray_spec

        cfg = self.env.cfg
        self.spec = tray_spec(cfg.num_tiles, cfg.faces)
        self.in_hand_mm = self.spec.in_hand_m * 1000
        self.lift_mm = self.spec.lift_m * 1000
        self.layout = read_layout()
        self.grasp_point = torch.tensor(
            read_grasp().grasp_point_in_gripper, device=self.device
        )
        self.gripper = SceneEntityCfg("robot", body_names=["gripper"])
        self.gripper.resolve(self.env.scene)
        self.gripper_joint = self.joint_names.index("gripper")
        self.pocket_xy = torch.tensor(self.layout.tray.pose.pos[:2], device=self.device)

    def _metrics(self) -> dict[str, np.ndarray]:
        from isaaclab.utils.math import matrix_from_quat, quat_apply

        from mahjong_lab.tasks.tray.pose import moving_tray_poses
        from mahjong_lab.tasks.tray.success import in_pocket, seated

        robot, tiles = self.env.scene["robot"], self.env.scene["tiles"]
        origins = self.env.scene.env_origins
        body = self.gripper.body_ids[0]
        pos = robot.data.body_link_pos_w.torch[:, body]
        quat = robot.data.body_link_quat_w.torch[:, body]
        grasp = pos + quat_apply(quat, self.grasp_point.expand_as(pos)) - origins
        target = self.term.on_pad[:, 0]
        rows = torch.arange(self.num_envs, device=self.device)
        tile_pos = tiles.data.body_link_pos_w.torch[rows, target] - origins
        tile_rot = matrix_from_quat(tiles.data.body_link_quat_w.torch[rows, target])
        laid_face = self.term.laid_corners[:, 0].mean(dim=1) - origins
        laid_z = laid_face[:, 2] - self.layout.tile_size[2] / 2
        size, tray = self.layout.tile_size, self.layout.tray
        tilt = torch.rad2deg(torch.arccos(tile_rot[:, 2, 2].clamp(-1.0, 1.0)))
        joints = robot.data.joint_pos.torch[:, self.robot.joint_ids]
        grip = joints[:, self.gripper_joint]
        tray_pos, tray_rot = moving_tray_poses(self.env)
        pocket_xy = self.pocket_xy if tray_pos is None else tray_pos[:, :2]
        values = {
            "grasp_mm": (grasp - tile_pos).norm(dim=1) * 1000,
            "lift_mm": (tile_pos[:, 2] - laid_z) * 1000,
            "pocket_mm": (tile_pos[:, :2] - pocket_xy).norm(dim=1) * 1000,
            "tilt_deg": tilt,
            "gripper_rad": grip,
            "in_pocket": in_pocket(tile_pos, tile_rot, size, tray, tray_pos, tray_rot),
            "seated": seated(tile_pos, tile_rot, size, tray, tray_pos, tray_rot),
        }
        return {k: v.cpu().numpy() for k, v in values.items()}

    def _start_episodes(self) -> None:
        m = self._metrics()
        n = self.num_envs
        self.last = m
        self.diag = {
            "min_grasp_mm": np.full(n, np.inf),
            "max_lift_mm": np.zeros(n),
            "in_hand_steps": np.zeros(n, int),
            "min_pocket_mm_lifted": np.full(n, np.inf),
            "in_pocket_steps": np.zeros(n, int),
            "seated_steps": np.zeros(n, int),
            "first_in_hand_step": np.full(n, -1),
        }

    def _track(self, going: np.ndarray) -> None:
        m = self._metrics()
        d = self.diag
        for key in m:
            self.last[key][going] = m[key][going]
        d["min_grasp_mm"][going] = np.minimum(d["min_grasp_mm"], m["grasp_mm"])[going]
        d["max_lift_mm"][going] = np.maximum(d["max_lift_mm"], m["lift_mm"])[going]
        in_hand = m["grasp_mm"] <= self.in_hand_mm
        d["in_hand_steps"][going & in_hand] += 1
        first = going & in_hand & (d["first_in_hand_step"] < 0)
        d["first_in_hand_step"][first] = self.elapsed
        lifted = m["lift_mm"] >= self.lift_mm
        d["min_pocket_mm_lifted"][going & lifted] = np.minimum(
            d["min_pocket_mm_lifted"], m["pocket_mm"]
        )[going & lifted]
        d["in_pocket_steps"][going & m["in_pocket"]] += 1
        d["seated_steps"][going & m["seated"]] += 1

    def reset(self, seed=None, options=None):
        if self.stratify:
            for env_id in range(self.num_envs):
                self.term.episodes[env_id] = self._episode_index(env_id, self.batch)
        with torch.inference_mode():
            obs = self._reset_env()
            obs = self._settle(obs)
        self.batch += 1
        self.instructions = list(self.term.instructions)
        self.targets = [self.faces[i] for i in self.term.target_face.tolist()]
        self.episode_rows = self.env.extras["episode"].cpu().tolist()
        self.active[:] = True
        self.last_target = None
        self.elapsed = 0
        self._start_episodes()
        observed = self._observe(obs)
        self._start_trace(obs)
        return observed, {}

    def step(self, action):
        target = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if self.action_ema is not None and self.last_target is not None:
            target = self.action_ema * target + (1 - self.action_ema) * self.last_target
        self.last_target = target
        with torch.inference_mode():
            obs, _, terminated, truncated, _ = self.env.step(target)
        terminated = terminated.cpu().numpy().astype(bool)
        truncated = truncated.cpu().numpy().astype(bool)
        done = terminated | truncated
        self.elapsed += 1
        # As the reach env's: the ended environments are already reset.
        self._track(self.active & ~done)
        manager = self.env.termination_manager
        success = manager.get_term("success").cpu().numpy().astype(bool)
        for env_id in np.flatnonzero(self.active & done):
            self._write(int(env_id), outcome(self.env, int(env_id)))
        self._show_outcome(done)
        self._drop(np.flatnonzero(self.active & done))
        self.active &= ~done
        observed = self._observe(obs)
        self._trace_step(target, obs)
        return (
            observed,
            np.zeros(self.num_envs, np.float32),
            terminated,
            truncated,
            {"is_success": success},
        )

    def _write(self, env_id: int, how: str) -> None:
        row = self._row(env_id, how)
        print(f"[serve] {json.dumps(row)}")
        if self.log is not None:
            with self.log.open("a") as f:
                f.write(json.dumps(row) + "\n")

    def _row(self, env_id: int, how: str) -> dict:
        """The episode's row in episodes.jsonl."""
        d, last = self.diag, self.last
        row = {
            "batch": self.batch - 1,
            "episode": self.episode_rows[env_id],
            "target": self.targets[env_id],
            "instruction": self.instructions[env_id],
            "outcome": how,
            "steps": self.elapsed,
            "min_grasp_mm": mm(d["min_grasp_mm"][env_id]),
            "in_hand_steps": int(d["in_hand_steps"][env_id]),
            "first_in_hand_step": int(d["first_in_hand_step"][env_id]),
            "max_lift_mm": mm(d["max_lift_mm"][env_id]),
            "min_pocket_mm_lifted": mm(d["min_pocket_mm_lifted"][env_id]),
            "in_pocket_steps": int(d["in_pocket_steps"][env_id]),
            "seated_steps": int(d["seated_steps"][env_id]),
            "final_grasp_mm": mm(last["grasp_mm"][env_id]),
            "final_lift_mm": mm(last["lift_mm"][env_id]),
            "final_pocket_mm": mm(last["pocket_mm"][env_id]),
            "final_tilt_deg": mm(last["tilt_deg"][env_id]),
            "final_gripper_rad": round(float(last["gripper_rad"][env_id]), 3),
            "final_in_pocket": bool(last["in_pocket"][env_id]),
        }
        return row


class StandVectorEnv(TrayVectorEnv):
    """A stand env, its episodes logged as the tray's, the pocket being the
    stand spot and the grasp the nearer of the stand grasp's held center and
    the tray grasp's point, as stand_outcome judges; the row says how long
    the target stood there."""

    def _setup_metrics(self) -> None:
        from isaaclab.managers import SceneEntityCfg

        from mahjong_lab.layout import read_grasp, read_layout, read_stand
        from mahjong_lab.tasks.stand.spec import StandSpec
        from mahjong_lab.tasks.stand.success import Spot

        spec = self.term.spec
        assert isinstance(spec, StandSpec)
        self.stand_spec = spec
        self.in_hand_mm = spec.in_hand_m * 1000
        self.lift_mm = spec.lift_m * 1000
        self.layout = read_layout()
        stand = read_stand()
        pan = self.layout.pan_axis_xy
        spot = (pan[0] + spec.spot_from_pan_m[0], pan[1] + spec.spot_from_pan_m[1])
        self.spot = Spot(
            xy=spot,
            pan_xy=pan,
            floor_z=self.layout.table_top_z,
            room=stand.keep_out,
        )
        self.held = torch.tensor(
            [stand.held_center_in_gripper, read_grasp().grasp_point_in_gripper],
            device=self.device,
        )
        self.gripper = SceneEntityCfg("robot", body_names=["gripper"])
        self.gripper.resolve(self.env.scene)
        self.gripper_joint = self.joint_names.index("gripper")
        self.pocket_xy = torch.tensor(spot, device=self.device)

    def _metrics(self) -> dict[str, np.ndarray]:
        from isaaclab.utils.math import matrix_from_quat

        from mahjong_lab.tasks.common.mdp.state import body_points, laid_target
        from mahjong_lab.tasks.stand.success import either_end, standing

        robot, tiles = self.env.scene["robot"], self.env.scene["tiles"]
        origins = self.env.scene.env_origins
        held = body_points(self.env, self.gripper, self.held) - origins[:, None]
        target = self.term.on_pad[:, 0]
        rows = torch.arange(self.num_envs, device=self.device)
        tile_pos = tiles.data.body_link_pos_w.torch[rows, target] - origins
        tile_rot = matrix_from_quat(tiles.data.body_link_quat_w.torch[rows, target])
        size = self.layout.tile_size
        laid_z = laid_target(self.term, size)[:, 2] - origins[:, 2]
        upright = either_end(tile_rot) if self.stand_spec.either_end_up else tile_rot
        spot_mm = (tile_pos[:, :2] - self.pocket_xy).norm(dim=1) * 1000
        joints = robot.data.joint_pos.torch[:, self.robot.joint_ids]
        values = {
            "grasp_mm": (tile_pos[:, None] - held).norm(dim=-1).amin(dim=1) * 1000,
            "lift_mm": (tile_pos[:, 2] - laid_z) * 1000,
            "pocket_mm": spot_mm,
            # The glyph's up off the vertical, on whichever end counts.
            "tilt_deg": torch.rad2deg(torch.arccos(upright[:, 2, 1].clamp(-1.0, 1.0))),
            "gripper_rad": joints[:, self.gripper_joint],
            "in_pocket": spot_mm <= self.stand_spec.max_position_error_m * 1000,
            "seated": standing(self.stand_spec, size, self.spot, tile_pos, tile_rot),
        }
        return {k: v.cpu().numpy() for k, v in values.items()}

    def _row(self, env_id: int, how: str) -> dict:
        row = {
            key.replace("pocket", "spot"): value
            for key, value in super()._row(env_id, how).items()
        }
        row["standing_steps"] = row.pop("seated_steps")
        return row


class RackVectorEnv(TrayVectorEnv):
    """A rack env as EnvServer serves it, its episodes logged as the tray's,
    the pocket being the rack's stop slot, where a tile seated against the
    stop has its center, and the grasp the rack's top grasp's held center;
    the row adds how the target sat at the end."""

    def _setup_metrics(self) -> None:
        from isaaclab.managers import SceneEntityCfg

        from mahjong_lab.layout import read_layout, read_rack
        from mahjong_lab.tasks.rack.spec import rack_spec
        from mahjong_lab.tasks.rack.success import rotation

        cfg = self.env.cfg
        self.rack_spec = rack_spec(cfg.num_tiles, cfg.faces, cfg.start_standing)
        self.in_hand_mm = self.rack_spec.in_hand_m * 1000
        self.lift_mm = self.rack_spec.lift_m * 1000
        self.layout = read_layout()
        self.grasp_point = torch.tensor(
            read_rack().held_center_in_gripper, device=self.device
        )
        self.gripper = SceneEntityCfg("robot", body_names=["gripper"])
        self.gripper.resolve(self.env.scene)
        self.gripper_joint = self.joint_names.index("gripper")
        rack = self.layout.rack
        width, height, _ = self.layout.tile_size
        (x0, z0), (ax, az) = rack.floor_origin_xz, rack.floor_along_xz
        nx, nz = rack.floor_normal_xz
        across = rack.groove_width / 2
        slot = np.array(
            [
                x0 + across * ax + height / 2 * nx,
                rack.stop_face_y - width / 2,
                z0 + across * az + height / 2 * nz,
            ]
        )
        slot = np.array(rack.pose.pos) + rotation(rack.pose.rot).numpy() @ slot
        self.pocket_xy = torch.tensor(slot[:2], dtype=torch.float32, device=self.device)
        # A Rack task's target starts standing: its subtasks are not these.
        self.tracker = None if cfg.start_standing else SubtaskTracker(self.num_envs)
        self.subtasks = "none"
        self.names = [""] * self.num_envs

    def _metrics(self) -> dict[str, np.ndarray]:
        from isaaclab.utils.math import matrix_from_quat, quat_apply

        from mahjong_lab.tasks.rack.success import seat, seated
        from mahjong_lab.tasks.stand.success import either_end

        robot, tiles = self.env.scene["robot"], self.env.scene["tiles"]
        origins = self.env.scene.env_origins
        body = self.gripper.body_ids[0]
        pos = robot.data.body_link_pos_w.torch[:, body]
        quat = robot.data.body_link_quat_w.torch[:, body]
        grasp = pos + quat_apply(quat, self.grasp_point.expand_as(pos)) - origins
        target = self.term.on_pad[:, 0]
        rows = torch.arange(self.num_envs, device=self.device)
        tile_pos = tiles.data.body_link_pos_w.torch[rows, target] - origins
        tile_quat = tiles.data.body_link_quat_w.torch[rows, target]
        tile_rot = matrix_from_quat(tile_quat)
        # Isaac Lab's quaternions are wxyz; up_tilt_deg takes xyzw.
        up_tilt = up_tilt_deg(tile_quat[:, [1, 2, 3, 0]].cpu().numpy())
        start_z = self.term.start_pos[:, 2] - origins[:, 2]
        size, rack = self.layout.tile_size, self.layout.rack
        if self.rack_spec.either_end_up:
            tile_rot = either_end(tile_rot)
        at = seat(rack, size, tile_pos, tile_rot)
        half = size[2] / 2
        in_groove = (
            (at.across >= half - self.rack_spec.groove_slack_m)
            & (at.across <= rack.groove_width - half + self.rack_spec.groove_slack_m)
            & (at.height_error.abs() <= self.rack_spec.seat_height_tolerance_m)
        )
        joints = robot.data.joint_pos.torch[:, self.robot.joint_ids]
        values = {
            "grasp_mm": (grasp - tile_pos).norm(dim=1) * 1000,
            "lift_mm": (tile_pos[:, 2] - start_z) * 1000,
            "pocket_mm": (tile_pos[:, :2] - self.pocket_xy).norm(dim=1) * 1000,
            # From standing: the glyph's up off the vertical.
            "tilt_deg": torch.rad2deg(torch.arccos(tile_rot[:, 2, 1].clamp(-1.0, 1.0))),
            "gripper_rad": joints[:, self.gripper_joint],
            "in_pocket": in_groove,
            "seated": seated(self.rack_spec, size, rack, tile_pos, tile_rot),
            "stop_gap_mm": at.stop_gap * 1000,
            "height_error_mm": at.height_error * 1000,
            "lean_error_deg": at.lean_error,
            "face_error_deg": at.face_error,
            "tile_y_m": tile_pos[:, 1],
            "tile_z_m": tile_pos[:, 2],
        }
        out = {k: v.cpu().numpy() for k, v in values.items()}
        out["up_tilt_deg"] = up_tilt
        return out

    def _start_episodes(self) -> None:
        super()._start_episodes()
        if self.tracker is None:
            return
        self.tracker.reset()
        self.names = [tile_name(i) for i in self.instructions]
        steps = np.full((self.num_envs, len(SUBTASKS)), -1)
        steps[:, 0] = 0
        self.diag["subtask_steps"] = steps

    def _track(self, going: np.ndarray) -> None:
        super()._track(going)
        if self.tracker is None or self.last_target is None:
            return
        commanded = self.last_target.cpu().numpy()
        gripper = to_lerobot_units(commanded, self.joint_range[GRIPPER])[:, GRIPPER]
        m = self.last
        stage = self.tracker.update(
            gripper, m["tile_z_m"], m["tile_y_m"], m["up_tilt_deg"], going
        )
        steps = self.diag["subtask_steps"]
        rows = np.arange(self.num_envs)
        first = going & (steps[rows, stage] < 0)
        steps[first, stage[first]] = self.elapsed

    def get_attr(self, name):
        if name in ("task_description", "task") and self.subtasks == "oracle":
            assert self.tracker is not None
            return tuple(self.tracker.texts(self.names))
        return super().get_attr(name)

    def _row(self, env_id: int, how: str) -> dict:
        row = {
            key.replace("pocket", "slot"): value
            for key, value in super()._row(env_id, how).items()
        }
        row["final_in_groove"] = row.pop("final_in_slot")
        row["in_groove_steps"] = row.pop("in_slot_steps")
        for key in (
            "stop_gap_mm",
            "height_error_mm",
            "lean_error_deg",
            "face_error_deg",
        ):
            row[f"final_{key}"] = mm(self.last[key][env_id])
        if self.tracker is not None:
            row["subtasks"] = self.subtasks
            row["subtask_steps"] = self.diag["subtask_steps"][env_id].tolist()
            row["final_subtask"] = int(self.tracker.stage[env_id])
        return row


def record_episodes(env: "ManagerBasedRLEnv", args, mirabilis: str | None) -> None:
    """Have env record its evaluated episodes to --record-dir's files, laid
    out and described as record.py's are, the policy and how it was served
    in their env_args' eval."""
    from mahjong_lab.recorder import KeptRecorderManager, recorder_cfg
    from mahjong_lab.scripts.record import RecordOptions, describe_chunk_files

    args.record_dir.mkdir(parents=True, exist_ok=True)
    path = args.record_dir / "episodes.hdf5"
    env.recorder_manager = KeptRecorderManager(recorder_cfg(path), env)
    options = RecordOptions(
        task=args.task,
        faces=args.faces,
        start_offset_deg=args.start_offset_deg,
        target_radius=args.target_radius,
        variation=variation(args),
        mirabilis=mirabilis,
    )
    describe_chunk_files(env, args.num_tiles, args.physics, options)
    described = env.cfg.get_ep_meta
    served = {
        "policy": str(args.lerobot_eval) if args.lerobot_eval else None,
        "settle_steps": args.settle_steps,
        "stratify": args.stratify,
        "first_batch": args.first_batch,
    }
    env.cfg.get_ep_meta = lambda: described() | {"eval": served}


def lerobot_sim_server(vector: ReachVectorEnv, task: str, physics: str) -> EnvServer:
    """A server of vector to lerobot-eval, in LeRobot's conventions and
    describing them."""
    served = LeRobotSimEnv(vector)
    return EnvServer(
        served,
        calls=CALLS,
        attrs=ATTRS,
        extra={"task": task, "physics": physics, DESCRIPTION_KEY: served.description},
    )


def acts_on_subtasks(checkpoint: Path) -> bool:
    """Whether the checkpoint's policy is one trained to act on a subtask
    prompt, FineART-VLA."""
    config = checkpoint / "config.json"
    return config.is_file() and json.loads(config.read_text()).get("type") == (
        "fineart_vla"
    )


def start_lerobot_eval(args, task: str) -> subprocess.Popen:
    """lerobot-eval of args.lerobot_eval against this server, in the
    repository's uv environment."""
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    entry = (
        ["python", "scripts/eval/lerobot_eval_subtasks.py"]
        if args.subtasks == "predict"
        else ["lerobot-eval"]
    )
    command = [
        uv, "run", "--frozen", "--no-dev", *entry,
        f"--policy.path={args.lerobot_eval}",
        "--env.discover_packages_path=mahjong_lab.lerobot_plugin",
        "--env.type=mahjong",
        f"--env.task={task}",
        f"--env.cameras=[{','.join(CAMERAS)}]",
        f"--env.url=ws://127.0.0.1:{args.port}",
        # The first uv sync and a pod's first Kit start each take minutes.
        "--env.connect_timeout_s=1800",
        "--env.report_every=300",
        f"--eval.batch_size={args.num_envs}",
        f"--eval.n_episodes={args.n_episodes}",
        f"--output_dir={args.eval_output_dir}",
        *args.eval_arg,
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    if args.subtasks == "predict":
        env["SUBTASK_LOG"] = str(args.eval_output_dir / "subtasks.jsonl")
    print(f"[serve] starting {' '.join(command)}")
    return subprocess.Popen(command, cwd=REPO, env=env)


def stop_serving_when_done(
    client: subprocess.Popen, serving: threading.Event, done: threading.Event
) -> None:
    """Stop the server once it serves if the client has exited without ending
    its session, so the job does not wait forever."""

    def watch():
        client.wait()
        time.sleep(5)
        while not done.is_set():
            if serving.is_set():
                print(f"[serve] lerobot-eval exited with {client.returncode}")
                _thread.interrupt_main()
                return
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()


def main() -> None:
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=("reach", "tray", "stand", *RACKS), default="reach"
    )
    parser.add_argument(
        "--num-tiles",
        type=int,
        default=None,
        help="reach only; tray, stand and rack: by --faces",
    )
    parser.add_argument("--num-envs", type=int, default=42)
    parser.add_argument("--faces", choices=FACE_SETS, default=None)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument(
        "--stratify", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--face-offset", type=int, default=0, metavar="N")
    parser.add_argument("--first-batch", type=int, default=0)
    parser.add_argument("--start-offset-deg", type=float, default=0.0)
    parser.add_argument(
        "--target-radius",
        type=float,
        default=None,
        metavar="M",
        help="tray, stand and rack: lay targets out to this far from the pan axis",
    )
    add_variation_args(parser)
    parser.add_argument("--action-ema", type=float, default=None, metavar="ALPHA")
    parser.add_argument("--full-length", action="store_true")
    parser.add_argument("--trace-every", type=int, default=0, metavar="N")
    parser.add_argument("--settle-steps", type=int, default=0, metavar="N")
    parser.add_argument("--physics", choices=PHYSICS, default="isaacsim_physx")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--renderer", choices=("engine", "mirabilis"), default="engine")
    parser.add_argument(
        "--mirabilis-quality", choices=MIRABILIS_QUALITIES, default="newton"
    )
    parser.add_argument("--viz", default=None, metavar="NAMES")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--lerobot-eval", type=Path, default=None, metavar="CHECKPOINT")
    parser.add_argument("--n-episodes", type=int, default=42)
    parser.add_argument("--eval-output-dir", type=Path, default=None)
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=None,
        help="record each evaluated episode, failed ones too, as record.py's"
        " files: DIR/episodes.hdf5 and episodes_failed.hdf5",
    )
    parser.add_argument(
        "--subtasks",
        choices=SUBTASK_MODES,
        default="none",
        help="stand_rack: prompt the policy with the task, the tracker's subtask"
        " (oracle), or the subtask it predicts itself (predict)",
    )
    parser.add_argument(
        "--eval-arg",
        action="append",
        default=[],
        help="one more lerobot-eval argument, e.g. --eval-arg=--policy.n_action_steps=10",
    )
    args = parser.parse_args()

    from mahjong_lab.tasks.rack.config.so101 import TASKS as RACK_TASKS
    from mahjong_lab.tasks.rack.config.so101 import task_id as rack_task_id
    from mahjong_lab.tasks.reach.config.so101 import task_id
    from mahjong_lab.tasks.stand.config.so101 import TASKS as STAND_TASKS
    from mahjong_lab.tasks.stand.config.so101 import task_id as stand_task_id
    from mahjong_lab.tasks.tray.config.so101 import TASKS as TRAY_TASKS
    from mahjong_lab.tasks.tray.config.so101 import task_id as tray_task_id

    if args.trace_every and args.task != "tray":
        parser.error("--trace-every is the tray task's")
    if variation(args) != STILL and args.task != "tray":
        parser.error("the arm's, front_cam's and tray's moves are the tray task's")
    if args.target_radius is not None and args.task == "reach":
        parser.error("--target-radius is not the reach task's")
    if args.subtasks != "none" and args.task != "stand_rack":
        parser.error("--subtasks is the stand_rack task's")
    if args.subtasks == "predict" and args.lerobot_eval is None:
        parser.error("--subtasks predict runs its own lerobot-eval: --lerobot-eval")
    if (
        args.lerobot_eval
        and args.subtasks == "none"
        and acts_on_subtasks(args.lerobot_eval)
    ):
        parser.error(
            "a FineART-VLA checkpoint acts on a subtask: --subtasks oracle or predict"
        )
    if args.renderer == "mirabilis" and args.physics not in KITLESS:
        parser.error(f"--renderer mirabilis renders --physics {' or '.join(KITLESS)}")
    mirabilis = args.mirabilis_quality if args.renderer == "mirabilis" else None
    if args.task in RACKS:
        if args.full_length:
            parser.error("--full-length is the reach task's")
        kind = RACKS[args.task]
        args.faces = args.faces or "red"
        racks = [n for k, n, f in RACK_TASKS if k == kind and f == args.faces]
        if not racks:
            parser.error(f"no {kind} task lays out the {args.faces} set")
        args.num_tiles = racks[0]
        task = rack_task_id(kind, args.num_tiles, args.faces)
    elif args.task == "stand":
        if args.full_length:
            parser.error("--full-length is the reach task's")
        args.faces = args.faces or "red"
        stands = [n for n, f in STAND_TASKS if f == args.faces]
        if not stands:
            parser.error(f"no stand task lays out the {args.faces} set")
        args.num_tiles = stands[0]
        task = stand_task_id(args.num_tiles, args.faces)
    elif args.task == "tray":
        if args.full_length:
            parser.error("--full-length is the reach task's")
        args.faces = args.faces or TRAY_TASKS[0][1]
        tray = [n for n, f in TRAY_TASKS if f == args.faces]
        if not tray:
            parser.error(f"no tray task lays out the {args.faces} set")
        args.num_tiles = tray[0]
        task = tray_task_id(args.num_tiles, args.faces)
    elif args.num_tiles is None:
        parser.error("--num-tiles is required for the reach task")
    else:
        task = task_id(args.num_tiles, args.faces)
    if args.eval_output_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        args.eval_output_dir = REPO / "outputs/eval" / f"{task}_{stamp}"
    args.eval_output_dir.mkdir(parents=True, exist_ok=True)
    client = None
    serving, done = threading.Event(), threading.Event()
    if args.lerobot_eval:
        # Before Kit starts: its launch changes this process's environment.
        client = start_lerobot_eval(args, task)
        stop_serving_when_done(client, serving, done)

    mirabilis = args.mirabilis_quality if args.renderer == "mirabilis" else None
    with session(args.physics, args.device, viz=args.viz, mirabilis=mirabilis):
        from isaaclab.envs import ManagerBasedRLEnv

        if args.task == "tray":
            cfg = task_cfg(
                task,
                num_envs=args.num_envs,
                physics=args.physics,
                device=args.device,
                seed=args.seed,
                start_offset_deg=args.start_offset_deg,
                variation=variation(args),
                mirabilis=mirabilis,
            )
        elif args.task in RACKS or args.task == "stand":
            from mahjong_lab.scripted.grasp import VARY_SPREAD_M

            # The stand and rack datasets were recorded with --vary, whose
            # grasps the layout keeps room for.
            cfg = task_cfg(
                task,
                num_envs=args.num_envs,
                physics=args.physics,
                device=args.device,
                seed=args.seed,
                start_offset_deg=args.start_offset_deg,
                grasp_spread_m=VARY_SPREAD_M,
                mirabilis=mirabilis,
            )
        else:
            cfg = reach_cfg(
                args.num_tiles,
                num_envs=args.num_envs,
                physics=args.physics,
                device=args.device,
                seed=args.seed,
                faces=args.faces,
                start_offset_deg=args.start_offset_deg,
                mirabilis=mirabilis,
            )
        if args.target_radius is not None:
            cfg.target_radius_m = args.target_radius
        if args.full_length:
            cfg.terminations.success = None
        if args.settle_steps:
            from mahjong_lab.tasks.common.spec import CONTROL_HZ

            cfg.episode_length_s += args.settle_steps / CONTROL_HZ
        vector = {
            "tray": TrayVectorEnv,
            "stand": StandVectorEnv,
            **dict.fromkeys(RACKS, RackVectorEnv),
        }.get(args.task, ReachVectorEnv)
        with contextlib.closing(ManagerBasedRLEnv(cfg)) as env:
            if args.record_dir:
                record_episodes(env, args, mirabilis)
            served = vector(
                env,
                stratify=args.stratify,
                first_batch=args.first_batch,
                log=args.eval_output_dir / "episodes.jsonl",
                action_ema=args.action_ema,
                trace_every=args.trace_every,
                settle_steps=args.settle_steps,
                face_offset=args.face_offset,
            )
            if isinstance(served, RackVectorEnv):
                served.subtasks = args.subtasks
            if args.viz and (viewer := viser_server()) is not None:
                from mahjong_lab.layout import read_layout

                served.view = ServeView(viewer, env, read_layout().tile_size)
            seen = f", mirabilis {mirabilis}" if mirabilis else ""
            print(
                f"[serve] {task} on {args.physics}{seen}, {args.num_envs} environments"
            )
            server = lerobot_sim_server(served, task, args.physics)
            serving.set()
            with contextlib.suppress(KeyboardInterrupt):
                server.serve(args.host, args.port, once=True)
            done.set()
            if client is None:
                print(f"[serve] the client disconnected: {args.eval_output_dir}")
                return
            code = client.wait()
            print(f"[serve] lerobot-eval exited with {code}: {args.eval_output_dir}")
            # Kit's shutdown ends the process with 0 itself, so a failure has
            # to skip it to reach the job's status.
            if code:
                sys.stdout.flush()
                os._exit(code)


if __name__ == "__main__":
    main()
