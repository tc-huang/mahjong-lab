"""Collect simulated DAgger episodes on the tray task: serve it to
lerobot-eval as serve.py does, a learned policy acting, and have the
scripted policy take an episode over when mahjong_lab.scripted.dagger's rules say
(scripted.takeover); write what the scripted policy did in the episodes the
task judges successful, from the step it took over, as record.py writes a
recording, and with --root convert each file into a LeRobot dataset as it
fills, as record.py does.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m mahjong_lab.tools.dagger --faces twos --num-envs 14 \\
        --lerobot-eval <pretrained_model> --n-episodes 840 --seed 2000000 \\
        --start-offset-deg 5 --detour \\
        --out dataset/mahjong_v1_hdf5/tray07_twos_dagger \\
        --root dataset/mahjong_v1/tray07_twos_dagger \\
        --eval-arg=--policy.n_action_steps=10 --eval-arg=--policy.compile_model=false

--seed draws the layouts: keep it apart from the recordings' (record.py's
--seed and up) and the evaluations' (serve.py's 1,000,000). --detour has
the scripted policy approach its hovers as the detour recording's does;
--vary and the arm's, front_cam's and tray's moves (--arm-shift-mm,
--arm-turn-deg, --cam-shift-mm, --cam-turn-deg, --tray-shift-mm,
--tray-turn-deg) as record.py's.
lerobot-eval's own output, videos and eval_info.json, goes to
--eval-output-dir, and the learned policy's episodes, as serve.py logs them,
to its episodes.jsonl; each taken over is logged as a [dagger] line in
dagger.jsonl beside it.

--record-policy records the learned policy instead, nothing taken over:
every episode whole, its own observations and actions from the reset, failed
ones too, each HDF5 demo's success and outcome attributes saying how it
ended, the first RECORD_SKIP frames dropped as record.py drops them, none
with --settle-steps, serve.py's, which lets them settle before the policy's
first; each episode's row in dagger.jsonl names its index in the dataset. An
evaluation's episodes as a dataset, to watch or to learn from.

The takeover writes nothing serve.py's evaluations read, and serve.py is
left as it is: an evaluation is as before.
"""

import argparse
import contextlib
import io
import json
import math
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from mahjong_lab.scripted.dagger import RULES, DemoWriter, Episode, Scene, rule
from mahjong_lab.tasks.common.spec import FACE_SETS
from mahjong_lab.tools.runtime import PHYSICS, session, task_cfg
from mahjong_lab.tools.serve import (
    ATTRS,
    CALLS,
    REPO,
    TrayVectorEnv,
    start_lerobot_eval,
    stop_serving_when_done,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

RECORD_SKIP = 10
"""Frames dropped at the start of a recorded episode: RTX's temporal
antialiasing still shows the last episode's tiles for about that long
(record.py)."""
FILE_EPISODES = 25
"""Episodes per HDF5 file, as record.py's chunks of 25: each episode's
frames, uncompressed, take about 0.5 GB."""


class DaggerVectorEnv(TrayVectorEnv):
    """A tray env as serve.py serves it, the scripted policy taking its
    episodes over by mahjong_lab.scripted.dagger's rules."""

    def __init__(
        self,
        env: "ManagerBasedRLEnv",
        *,
        writer: DemoWriter,
        on_file,
        detour: bool,
        log: Path,
        vary: bool = False,
        record_policy: bool = False,
        **kwargs,
    ):
        from mahjong_lab.scripted.bridge import coulomb
        from mahjong_lab.scripted.takeover import TakeoverPolicy

        super().__init__(env, log=log, **kwargs)
        self.expert = TakeoverPolicy(
            self.layout, self.num_envs, coulomb(env), detour, vary
        )
        self.writer = writer
        self.on_file = on_file
        self.record_policy = record_policy
        self.written = 0
        self.dagger_log = log.with_name("dagger.jsonl")
        tray = self.layout.tray
        self.tray_top_z = tray.pose.pos[2] + tray.size[2]
        self.taken: list[Episode | None] = [None] * self.num_envs
        self.tried = np.zeros(self.num_envs, bool)
        self.how: list[str | None] = [None] * self.num_envs
        self.joint_pos = np.zeros((self.num_envs, 6), np.float32)
        self.counts: defaultdict[str, float] = defaultdict(float)

    def _observe(self, obs) -> dict:
        observed = super()._observe(obs)
        self.joint_pos = observed["agent_pos"].copy()
        return observed

    def reset(self, seed=None, options=None):
        for e in range(self.num_envs):
            self.expert.release(e)
        self.taken = [None] * self.num_envs
        self.tried[:] = False
        self.how = [None] * self.num_envs
        result = super().reset(seed, options)
        if self.record_policy:
            for e in range(self.num_envs):
                seed_, env_id, episode = self.episode_rows[e]
                self.taken[e] = Episode(
                    rule="policy",
                    step=0,
                    target=int(self.term.target_face[e]),
                    episode=(seed_, env_id, episode),
                )
        return result

    def _scenes(self) -> list[Scene]:
        """What the rules read of every environment, before this step."""
        from isaaclab.utils.math import matrix_from_quat, quat_apply

        from mahjong_lab.tasks.tray.pose import moving_tray_poses
        from mahjong_lab.tasks.tray.success import in_pocket

        robot, tiles = self.env.scene["robot"], self.env.scene["tiles"]
        origins = self.env.scene.env_origins
        body = self.gripper.body_ids[0]
        pos = robot.data.body_link_pos_w.torch[:, body]
        quat = robot.data.body_link_quat_w.torch[:, body]
        grasp = pos + quat_apply(quat, self.grasp_point.expand_as(pos)) - origins
        on_pad = self.term.on_pad
        tile_pos = (
            torch.gather(
                tiles.data.body_link_pos_w.torch, 1, on_pad[..., None].expand(-1, -1, 3)
            )
            - origins[:, None]
        )
        target_quat = torch.gather(
            tiles.data.body_link_quat_w.torch, 1, on_pad[:, :1, None].expand(-1, -1, 4)
        )[:, 0]
        rot = matrix_from_quat(target_quat)
        target = tile_pos[:, 0]
        jaws = quat_apply(
            quat, torch.tensor([1.0, 0.0, 0.0], device=quat.device).expand_as(pos)
        )
        jaws_yaw = torch.atan2(jaws[:, 1], jaws[:, 0]).cpu().numpy()
        target_yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0]).cpu().numpy()
        size, tray = self.layout.tile_size, self.layout.tray
        signs = torch.tensor(
            [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
            dtype=target.dtype,
            device=target.device,
        )
        corners = signs * target.new_tensor(size) / 2
        bottom = (target[:, None] + torch.einsum("eij,kj->eki", rot, corners))[
            ..., 2
        ].amin(dim=1)
        tray_pos, tray_rot = moving_tray_poses(self.env)
        pocket_xy = self.pocket_xy if tray_pos is None else tray_pos[:, :2]
        fits = in_pocket(target, rot, size, tray, tray_pos, tray_rot)
        held = (target - grasp).norm(dim=1) <= self.spec.held_m
        to_pocket = (target[:, :2] - pocket_xy).norm(dim=1)
        lifted = self.diag["max_lift_mm"] >= self.spec.lift_m * 1000
        grasp_np, tiles_np = grasp.cpu().numpy(), tile_pos.cpu().numpy()
        bottom_np, fits_np = bottom.cpu().numpy(), fits.cpu().numpy()
        held_np, pocket_np = held.cpu().numpy(), to_pocket.cpu().numpy()
        return [
            Scene(
                grasp=grasp_np[e],
                tiles=tiles_np[e],
                lifted=bool(lifted[e]),
                held=bool(held_np[e]),
                bottom_z=float(bottom_np[e]),
                to_pocket=float(pocket_np[e]),
                fits=bool(fits_np[e]),
                jaws_yaw=float(jaws_yaw[e]),
                target_yaw=float(target_yaw[e]),
            )
            for e in range(self.num_envs)
        ]

    def _take_over(self, e: int, how: str) -> bool:
        """Plan the scripted policy's takeover of environment e by rule how;
        whether it could."""
        from mahjong_lab.scripted import tray_bridge
        from mahjong_lab.scripted.bridge import joint_positions

        seed, env_id, episode = self.episode_rows[e]
        rng = np.random.default_rng([seed, env_id, episode, self.elapsed])
        start = joint_positions(self.env, [e])[0]
        tray_bridge.sync_frames(self.env, self.layout, self.expert, [e])
        began = time.perf_counter()
        if how == "misplace":
            local, turn = tray_bridge.in_hand(self.env, self.layout, [e])
            plan = self.expert.take_over_place(e, rng, start, local[0], float(turn[0]))
        else:
            centers, _, yaws = tray_bridge.targets(self.env, self.layout, [e])
            plan = self.expert.take_over_pick(e, rng, start, centers[0], float(yaws[0]))
        self.counts[f"{how}_planning_s"] += time.perf_counter() - began
        if plan is None:
            self.counts[f"{how}_unplanned"] += 1
            return False
        self.taken[e] = Episode(
            rule=how,
            step=self.elapsed,
            target=int(self.term.target_face[e]),
            episode=(seed, env_id, episode),
        )
        self.counts[f"{how}_taken"] += 1
        return True

    def step(self, action):
        from mahjong_lab.scripted import tray_bridge

        action = np.array(action, dtype=np.float32)
        if self.record_policy:
            for e in np.flatnonzero(self.active):
                taken = self.taken[e]
                assert taken is not None
                images = {name: self.frames[name][e] for name in self.frames}
                taken.add(self.joint_pos[e], images, action[e])
            was = self.active.copy()
            result = super().step(action)
            for e in np.flatnonzero(was & ~self.active):
                self._end(int(e))
            return result
        scenes = self._scenes()
        for e in np.flatnonzero(self.active & ~self.tried):
            how = rule(scenes[e], self.elapsed, self.tray_top_z)
            if how is not None:
                self.tried[e] = True
                self._take_over(int(e), how)
        ids = [int(e) for e in np.flatnonzero(self.active) if self.taken[e]]
        if ids:
            tray_bridge.place(self.env, self.layout, self.expert)
            goals = self.expert.act_for(ids)
            for row, e in enumerate(ids):
                taken = self.taken[e]
                assert taken is not None
                images = {name: self.frames[name][e] for name in self.frames}
                taken.add(self.joint_pos[e], images, goals[row])
                action[e] = goals[row]
        was = self.active.copy()
        result = super().step(action)
        for e in np.flatnonzero(was & ~self.active):
            self._end(int(e))
        return result

    def _write(self, env_id: int, how: str) -> None:
        self.how[env_id] = how
        super()._write(env_id, how)

    def _end(self, e: int) -> None:
        """Write environment e's episode if the scripted policy took it over
        and it succeeded; forget it either way."""
        taken, how = self.taken[e], self.how[e]
        self.taken[e] = None
        self.expert.release(e)
        if taken is None:
            return
        self.counts[f"{taken.rule}_{how}"] += 1
        row = {
            "episode": list(taken.episode),
            "rule": taken.rule,
            "step": taken.step,
            "steps_taken": len(taken.actions),
            "outcome": how,
        }
        if self.record_policy:
            row["dataset_episode"] = self.written
            self.written += 1
        print(f"[dagger] {json.dumps(row)}")
        with self.dagger_log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if how != "success" and not self.record_policy:
            return
        filled = self.writer.write(taken, success=how == "success", outcome=how)
        if filled is not None:
            self.on_file(filled)

    def summary(self) -> dict:
        return {
            rule_name: {
                key.removeprefix(f"{rule_name}_"): round(value, 1)
                for key, value in self.counts.items()
                if key.startswith(f"{rule_name}_")
            }
            for rule_name in RULES
        }


def main() -> None:
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", choices=FACE_SETS, default=None)
    parser.add_argument("--num-envs", type=int, default=14)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--stratify", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--first-batch", type=int, default=0)
    parser.add_argument("--start-offset-deg", type=float, default=0.0)
    parser.add_argument("--detour", action="store_true")
    parser.add_argument("--vary", action="store_true")
    parser.add_argument("--arm-shift-mm", type=float, default=0.0)
    parser.add_argument("--arm-turn-deg", type=float, default=0.0)
    parser.add_argument("--cam-shift-mm", type=float, default=0.0)
    parser.add_argument("--cam-turn-deg", type=float, default=0.0)
    parser.add_argument("--tray-shift-mm", type=float, default=0.0)
    parser.add_argument("--tray-turn-deg", type=float, default=0.0)
    parser.add_argument("--record-policy", action="store_true")
    parser.add_argument("--settle-steps", type=int, default=0, metavar="N")
    parser.add_argument("--physics", choices=PHYSICS, default="isaacsim_physx")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--lerobot-eval", type=Path, required=True, metavar="CHECKPOINT"
    )
    parser.add_argument("--n-episodes", type=int, required=True)
    parser.add_argument("--eval-output-dir", type=Path, default=None)
    parser.add_argument("--eval-arg", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True, help="HDF5 files' directory")
    parser.add_argument("--root", type=Path, default=None, help="LeRobot dataset")
    args = parser.parse_args()

    from mahjong_lab.recording import file_args
    from mahjong_lab.tasks.tray.config.so101 import TASKS as TRAY_TASKS
    from mahjong_lab.tasks.tray.config.so101 import task_id as tray_task_id
    from mahjong_lab.tasks.tray.instruction import instruction as tray_instruction
    from mahjong_lab.tools.record import Conversion

    args.faces = args.faces or TRAY_TASKS[0][1]
    tray = [n for n, f in TRAY_TASKS if f == args.faces]
    if not tray:
        parser.error(f"no tray task lays out the {args.faces} set")
    args.num_tiles = tray[0]
    task = tray_task_id(args.num_tiles, args.faces)
    if args.eval_output_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        args.eval_output_dir = REPO / "outputs/eval" / f"{task}_dagger_{stamp}"
    args.eval_output_dir.mkdir(parents=True, exist_ok=True)
    out = args.out.resolve()
    serving, done = threading.Event(), threading.Event()
    # Before Kit starts: its launch changes this process's environment.
    client = start_lerobot_eval(args, task)
    stop_serving_when_done(client, serving, done)

    from mahjong_lab.remote.server import EnvServer

    conversions: list[Conversion] = []

    def convert(path: Path) -> None:
        print(f"[dagger] filled {path}")
        if args.root is None:
            return
        if conversions:
            conversions[-1].wait()
        root = args.root.resolve()
        # A takeover starts mid-episode, with nothing of a reset's left on
        # screen; a recorded episode starts at the reset.
        skip = RECORD_SKIP if args.record_policy and not args.settle_steps else 0
        conversions.append(
            Conversion(
                path,
                root,
                f"local/{root.name}",
                0,
                skip,
                include_failed=args.record_policy,
            )
        )

    with session(args.physics, args.device):
        from isaaclab.envs import ManagerBasedRLEnv

        cfg = task_cfg(
            task,
            num_envs=args.num_envs,
            physics=args.physics,
            device=args.device,
            seed=args.seed,
            start_offset_deg=args.start_offset_deg,
            arm_shift_m=args.arm_shift_mm / 1000,
            arm_turn_rad=math.radians(args.arm_turn_deg),
            vary=args.vary,
            cam_shift_m=args.cam_shift_mm / 1000,
            cam_turn_rad=math.radians(args.cam_turn_deg),
            tray_shift_m=args.tray_shift_mm / 1000,
            tray_turn_rad=math.radians(args.tray_turn_deg),
        )
        if args.settle_steps:
            from mahjong_lab.tasks.common.spec import CONTROL_HZ

            cfg.episode_length_s += args.settle_steps / CONTROL_HZ
        with contextlib.closing(ManagerBasedRLEnv(cfg)) as env:
            extra = {
                "detour": args.detour,
                "vary": args.vary,
                "arm_pose_range": cfg.arm_pose_range,
                "front_cam_jitter": cfg.front_cam_jitter,
                "tray_pose_range": cfg.tray_pose_range,
                "settle_steps": args.settle_steps,
                "dagger": {
                    "policy": str(args.lerobot_eval),
                    "eval_args": args.eval_arg,
                    "seed": args.seed,
                },
            }
            writer = DemoWriter(
                out,
                f"seed{args.seed}",
                file_args(env, args.physics, False, tray_instruction, extra),
                FILE_EPISODES,
            )
            served = DaggerVectorEnv(
                env,
                writer=writer,
                on_file=convert,
                detour=args.detour,
                vary=args.vary,
                stratify=args.stratify,
                first_batch=args.first_batch,
                log=args.eval_output_dir / "episodes.jsonl",
                record_policy=args.record_policy,
                settle_steps=args.settle_steps,
            )
            print(f"[dagger] {task} on {args.physics}, {args.num_envs} environments")
            server = EnvServer(
                served,
                calls=CALLS,
                attrs=ATTRS,
                extra={
                    "task": task,
                    "physics": args.physics,
                    "instruction": None,
                    "joint_names": served.joint_names,
                    "joint_range": served.joint_range.tolist(),
                    "fps": served.fps,
                },
            )
            serving.set()
            with contextlib.suppress(KeyboardInterrupt):
                server.serve(args.host, args.port, once=True)
            done.set()
            last = writer.close()
            if last is not None:
                convert(last)
            summary = served.summary()
            print(f"[dagger] {json.dumps(summary)}")
            (args.eval_output_dir / "dagger_summary.json").write_text(
                json.dumps(summary, indent=2)
            )
            for conversion in conversions[-1:]:
                conversion.wait()
            code = client.wait()
            print(f"[dagger] lerobot-eval exited with {code}: {args.eval_output_dir}")
            if code:
                sys.stdout.flush()
                os._exit(code)


if __name__ == "__main__":
    main()
