"""Record scripted rack episodes as per-frame rigid body poses, for replay.

Runs rack.py's scripted policy headless, the same way its
--headless mode does, and saves every body's world pose at --fps to one .npz
per episode in --out: `labels` (the bodies' prim paths), `poses` (frames x
bodies x 7, px py pz qx qy qz qw, as Newton's body_q), `fps`, `ok` and the
scene path. Newton simulates; scripts/replay/build_replay_stage.py turns the
recordings into an animated USD for rendering elsewhere.
"""

import argparse
from pathlib import Path

import numpy as np
import warp as wp

from env.lightbox.newton.rack import TASKS, RackEpisode
from env.lightbox.newton.scene import FRAME_DT, Sim, open_scene
from env.paths import ROOT

# Hold the finished scene this long after the policy is done.
TAIL_SECONDS = 1.5


def record(run, max_seconds, every):
    frames = [run.sim.state.body_q.numpy().copy()]
    steps = 0
    try:
        while not run.policy.done and steps < max_seconds / FRAME_DT:
            run.step()
            steps += 1
            if steps % every == 0:
                frames.append(run.sim.state.body_q.numpy().copy())
    except RuntimeError as error:
        run.policy.phase = f"error: {error}"
    for i in range(round(TAIL_SECONDS / FRAME_DT)):
        run.sim.step()
        if (i + 1) % every == 0:
            frames.append(run.sim.state.body_q.numpy().copy())
    return np.stack(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASKS), default="sequence")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    every = round(1 / FRAME_DT / args.fps)
    assert every * args.fps * FRAME_DT == 1, "--fps must divide the 60 Hz frame rate"
    wp.init()
    wp.set_device("cpu")
    scene, key, max_seconds = TASKS[args.task][:3]
    stage = open_scene(path=scene)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for episode in range(args.episodes):
        run = RackEpisode(stage, Sim(stage), key)
        run.reset(run.sample_tiles(rng))
        poses = record(run, max_seconds, every)
        ok, _ = run.result()
        path = args.out / f"{args.task}_seed{args.seed}_ep{episode}.npz"
        np.savez_compressed(
            path,
            labels=np.array(run.sim.model.body_label),
            poses=poses.astype(np.float32),
            fps=args.fps,
            ok=ok,
            scene=str(scene.relative_to(ROOT)),
        )
        print(
            f"episode {episode}: ok={ok} {len(poses)} frames "
            f"({len(poses) / args.fps:.1f} s) phase={run.policy.phase} -> {path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
