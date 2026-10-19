# Mahjong simulation environment v1

English | [繁體中文](README_zh_hant.md)

> [!NOTE]
> v1 replaces the Reach tasks of [`src/env/lightbox`](../lightbox/README.md)
> (v0 below). v1 has passed its acceptance checks locally, and v0 will be
> removed in a separate commit. This README is the overview; every decision
> and where it came from is in the files under [`docs/`](#documents).

The SO-101 handles mahjong tiles in the light box as an instruction says:
it stops over the named tile (Reach), picks it up and seats it in a tray
(Tray), stands it up (Stand), or stands it up and then puts it in a rack
(Rack). Layouts, observations and success checks
live in Isaac Lab tasks, with PhysX or Newton MuJoCo-Warp as the physics
engine, and a scripted policy produces the demonstrations.

## Tasks at a glance

The four tasks share one light box scene, one layout sampler and the same
observations (six joint angles, `front_cam`, `gripper_cam`), at a 30 Hz
control rate.

| Task  | Task ID                                                                                                                                                                                                        | Instruction                                         | Time limit                      | Success                                                                               |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------- |
| Reach | `Mahjong-Reach{N}-SO101-v1` (N = 1 to 17), plus the face-set versions `Reach7V0Faces`, `Reach7TwosFaces`, `Reach5SharedFaces`                                                                                  | `Point at the {name} tile.`                         | 10 s                            | the fixed jaw's tip held -1 to 10 mm above the target's face, 1 s                     |
| Tray  | `Mahjong-Tray7TwosFaces-SO101-v1`, `Mahjong-Tray1RedFaces-SO101-v1`                                                                                                                                            | `Pick up the {name} tile and place it in the tray.` | 20 s                            | the tile flat in the pocket and released, 1 s                                         |
| Stand | `Mahjong-Stand7TwosFaces-SO101-v1`                                                                                                                                                                             | `Stand the {name} tile up.`                         | 45 s                            | the tile standing at the stand point, glyph toward the arm, out of hand, 1 s          |
| Rack  | `Mahjong-StandRack7TwosFaces-SO101-v1`, `Mahjong-StandRack1RedFaces-SO101-v1`; starting with the tile already standing at the stand point, `Mahjong-Rack7TwosFaces-SO101-v1`, `Mahjong-Rack1RedFaces-SO101-v1` | `Put the {name} tile in the rack.`                  | 70 s; 25 s from the stand point | the tile in the rack's slot against the stop, glyph toward `front_cam`, released, 1 s |

An episode fails if it moves another tile more than 1 mm, settles on the
wrong tile (Reach), drops the tile on the way (Tray, Stand, Rack), or runs out of
time. Each task's full definition is in the [documents](#documents).

## Status

| Item                                        | Status                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Stages 1 to 11                              | done; checked in the local Docker image (Newton MuJoCo-Warp, CPU), see [Acceptance results](docs/implementation.md#acceptance-results)                                                                                                                                                                                                                                                     |
| PhysX (Isaac Sim)                           | passed at stage 13.5 on a cloud A40: the tests and `smoke.py` pass as they do on Newton, see [Acceptance results](docs/implementation.md#acceptance-results)                                                                                                                                                                                                                               |
| GPU performance                             | not measured yet; the number of tiles per face waits on it                                                                                                                                                                                                                                                                                                                                 |
| Scripted policy                             | passes on Newton and PhysX after the stage 19 fix: all 136 episodes over 17 values of N succeed (119/136 on PhysX before the fix), see [Acceptance results](docs/implementation.md#acceptance-results)                                                                                                                                                                                     |
| Recording                                   | stages 21 to 26 done, checked end to end on local Newton and cloud PhysX, see [Recording](docs/recording.md)                                                                                                                                                                                                                                                                               |
| Tray task                                   | stages 31 to 47: the Tray7TwosFaces and Tray1RedFaces tasks, their scripted policy and recording; 128/128 on PhysX with targets over the whole pad; datasets [`mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos) and [`mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red), see [Recording](docs/recording.md) |
| Stand task                                  | 2026-10-12: the Stand7TwosFaces task and its scripted policy; targets over the whole pad at any yaw, 78/80 on local Newton; PhysX and recording not done yet, see [Stand task](docs/stand.md)                                                                                                                                                                                              |
| `top_cam`, evaluation, domain randomization | not started, see [Open questions](docs/implementation.md#open-questions)                                                                                                                                                                                                                                                                                                                   |
| v0                                          | still in `src/env/lightbox`, to be removed in another commit                                                                                                                                                                                                                                                                                                                               |

## Usage

### Running a task

Install this project into Isaac Lab's Python environment. Only the `env`
package goes in, leaving Isaac Lab's dependencies alone; Isaac Lab's CLI finds
the tasks through the `isaaclab.tasks` entry point. Without CUDA locally, use
the image from [`docker/isaaclab-newton-cpu`](../../../docker/isaaclab-newton-cpu/README.md)
(`docker build -t isaaclab3-newton-cpu:c9f9e22 docker/isaaclab-newton-cpu`),
with Isaac Lab in `/opt/IsaacLab`.

```bash
uv pip install --python /opt/IsaacLab/.venv/bin/python --no-deps -e .
isaaclab list_envs   # Mahjong-Reach1-SO101-v1 to Mahjong-Reach17-SO101-v1
isaaclab zero_agent --task Mahjong-Reach5-SO101-v1 --num_envs 2 --device cpu physics=newton_mjwarp
```

Without `physics=`, the default PhysX runs, which needs Isaac Sim. From code:

```python
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import env.mahjong.tasks  # registers the tasks

cfg = load_cfg_from_registry("Mahjong-Reach5-SO101-v1", "env_cfg_entry_point")
cfg = resolve_presets(cfg, ("newton_mjwarp",))
cfg.scene.num_envs = 2
cfg.sim.device = "cpu"
env = ManagerBasedRLEnv(cfg)
obs, extras = env.reset()
```

`obs["policy"]` is the six joint angles, `obs["images"]` holds `front_cam`
and `gripper_cam`, and `obs["task"]` is the target face's index;
`extras["instruction"]` is each env's instruction. To see how an episode
ended, look up `success`, `pushed`, `wrong_tile` or `time_out` with
`env.termination_manager.get_term(name)`.

### Tools

| Use                                   | Command                                                                                                                                                                                                                                          | Environment  |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------ |
| Rebuild the scene assets              | `uv run scripts/mahjong/build_scene.py`, then `uv run scripts/mahjong/check_scene.py`                                                                                                                                                            | uv (PEP 723) |
| Check the arm clears the camera stand | `python -m env.mahjong.tools.check_stand`, about 17 minutes on 6 CPUs; exits 1 if a clearance is under 1 cm; rerun when the camera, pad, arm or planning changes                                                                                 | Isaac Lab    |
| Check the reachable radius            | `python -m env.mahjong.tools.check_reach`; when the pad or arm changes, remeasure with `--write assets/scenes/mahjong/reach.json`                                                                                                                | Isaac Lab    |
| Acceptance                            | `python -m env.mahjong.tools.smoke --envs 4`; for PhysX add `--physics isaacsim_physx --device cuda:0`                                                                                                                                           | Isaac Lab    |
| Scripted policy acceptance            | `python -m env.mahjong.tools.run_scripted --envs 4 --episodes 2`, with the same PhysX flags. Before recording, try it without rendering with the same `--faces`, `--start-offset-deg` and `--perturb`, and check how episodes end and `clear mm` | Isaac Lab    |
| Performance                           | `isaaclab benchmark runtime --task Mahjong-Reach17-SO101-v1 --device cpu physics=newton_mjwarp`                                                                                                                                                  | Isaac Lab    |
| Record a dataset                      | `python -m env.mahjong.tools.record --episodes 1000 --root dataset/mahjong_v1`, see [Recording](docs/recording.md)                                                                                                                               | Isaac Lab    |
| Check the grasp reach                 | `python -m env.mahjong.tools.check_grasp`; when the pad, tray, arm or grasp changes, remeasure with `--write assets/scenes/mahjong/grasp.json`, `--stride` sets the grid                                                                         | Isaac Lab    |
| Tray task acceptance                  | `python -m env.mahjong.tools.run_tray --envs 4 --episodes 2`; on Newton add `--pick-only`, as the place needs PhysX (`--physics isaacsim_physx --device cuda:0`)                                                                                 | Isaac Lab    |
| Check the stand points                | `python -m env.mahjong.tools.check_stand_tile`; when the stand points, pad, arm or standing motion change, remeasure with `--write assets/scenes/mahjong/stand.json`                                                                             | Isaac Lab    |
| Stand task acceptance                 | `python -m env.mahjong.tools.run_stand --envs 4 --episodes 2`, with the same PhysX flags                                                                                                                                                         | Isaac Lab    |

### Tests

The pure-logic tests run in the uv environment, and those that need Isaac
Lab skip themselves there; run those in Docker:

```bash
uv run pytest tests/test_mahjong_*.py
docker run --rm -v "$PWD":/work:ro -w /work --entrypoint bash isaaclab3-newton-cpu:c9f9e22 -c '
  uv pip install -q --python /opt/IsaacLab/.venv/bin/python --no-deps -e /work
  uv pip install -q --python /opt/IsaacLab/.venv/bin/python pytest
  /opt/IsaacLab/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_mahjong_*.py'
```

The tests that need Isaac Lab default to Newton MuJoCo-Warp on the CPU. With
Isaac Sim and a GPU, switch to PhysX:
`pytest tests/test_mahjong_*.py --physics isaacsim_physx --device cuda:0`.
Isaac Lab's `launch_simulation` starts Kit as needed, once for the whole test
process.

## Scope

| Item                 | Decision                                                                                                                                                                           |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tasks                | Reach, the [tray task](docs/tray.md) that seats a tile in a tray, the [stand task](docs/stand.md), and the [rack task](docs/rack.md) that stands a tile up and puts it in the rack |
| Simulator            | Isaac Lab only, with PhysX (`physics=isaacsim_physx`) or Newton MuJoCo-Warp (`physics=newton_mjwarp`) as the physics engine                                                        |
| Native Newton        | no longer maintained; the local CPU uses Isaac Lab's `newton_mjwarp` instead                                                                                                       |
| Isaac Lab            | stays at develop `c9f9e22c613c3646ba538352de46cbd170560770`                                                                                                                        |
| Recording            | Isaac Lab's HDF5 converted to LeRobot, one dataset per N, see [Recording](docs/recording.md)                                                                                       |
| Evaluation           | not yet, see [Open questions](docs/implementation.md#open-questions)                                                                                                               |
| Domain randomization | not yet                                                                                                                                                                            |
| Reward               | none                                                                                                                                                                               |

## Documents

| Document                                                      | Contents                                                                                                                        |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [Reach task and scene](docs/reach.md)                         | success and failure, layout, tile names, observations; the light box, camera framing, tile contact parameters                   |
| [Scripted policy](docs/scripted_policy.md)                    | how demonstrations are planned, hover perturbations (DART), and the servos' sag under gravity with its feedforward compensation |
| [Tray task](docs/tray.md)                                     | the pick and place, tilted grasps, corrective demonstrations (detour), DAgger in simulation, acceptance and limitations         |
| [Stand task](docs/stand.md)                                   | the stand point, laying flat and regrasping, tipping up and letting go, acceptance and limitations                              |
| [Rack task](docs/rack.md)                                     | the 7-slot rack and where it stands, the seated check, the sub-task starting at the stand point, the scripted policy's design   |
| [Recording](docs/recording.md)                                | recording from HDF5 to LeRobot, the public datasets, GPU memory and disk measurements                                           |
| [Code structure and parameter sources](docs/design.md)        | design principles, file layout, where every parameter comes from, Isaac Lab conventions, Python environments                    |
| [Implementation order and acceptance](docs/implementation.md) | the 53 stages and their checks, acceptance results on Newton and PhysX, open questions                                          |

The training and evaluation experiments run on this environment are in
[experiments/mahjong](../../../experiments/mahjong/README.md).
