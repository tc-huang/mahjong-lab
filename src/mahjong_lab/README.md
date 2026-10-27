# Mahjong simulation environment v1

English | [繁體中文](README_zh_hant.md)

> [!NOTE]
> v1 replaces the Reach tasks of [`archive/v0/src/env/lightbox`](../../archive/v0/src/env/lightbox/README.md)
> (v0 below). v1 has passed its acceptance checks locally, and v0 is
> archived in [`archive/v0`](../../archive/v0/README.md). This README is the overview; every decision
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

| Task  | Task ID                                                                                                                                                                                                        | Instruction                                         | Time limit                      | Success                                                                                             |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------------- |
| Reach | `Mahjong-Reach{N}-SO101-v1` (N = 1 to 17), plus the face-set versions `Reach7V0Faces`, `Reach7TwosFaces`, `Reach5SharedFaces`, `Reach1RedFaces`                                                                | `Point at the {name} tile.`                         | 10 s                            | the fixed jaw's tip held -1 to 10 mm above the target's face, 1 s                                   |
| Tray  | `Mahjong-Tray7TwosFaces-SO101-v1`, `Mahjong-Tray1RedFaces-SO101-v1`                                                                                                                                            | `Pick up the {name} tile and place it in the tray.` | 20 s                            | the tile flat in the pocket and released, 1 s                                                       |
| Stand | `Mahjong-Stand7TwosFaces-SO101-v1`, `Mahjong-Stand1RedFaces-SO101-v1`                                                                                                                                          | `Stand the {name} tile up.`                         | 45 s                            | the tile standing at the stand point, glyph toward the arm, out of hand, 1 s                        |
| Rack  | `Mahjong-StandRack7TwosFaces-SO101-v1`, `Mahjong-StandRack1RedFaces-SO101-v1`; starting with the tile already standing at the stand point, `Mahjong-Rack7TwosFaces-SO101-v1`, `Mahjong-Rack1RedFaces-SO101-v1` | `Put the {name} tile in the rack.`                  | 70 s; 25 s from the stand point | the tile in the rack's slot against the stop, glyph toward `front_cam` on either end, released, 1 s |

An episode fails if it moves a tile more than 1 mm (in Tray and Stand,
another tile than the target), settles on the wrong tile (Reach), drops the
tile on the way (Tray, Stand, Rack), or runs out of time. Each task's full
definition, success and failure, and how their scenes differ are in
[tasks](tasks/README.md), from the code.

## Status

| Item                 | Status                                                                                                                                                                                                                                                                                                                                                                                     |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Stages 1 to 11       | done; checked in the local Docker image (Newton MuJoCo-Warp, CPU), see [Acceptance results](docs/implementation.md#acceptance-results)                                                                                                                                                                                                                                                     |
| PhysX (Isaac Sim)    | passed at stage 13.5 on a cloud A40: the tests and `smoke.py` pass as they do on Newton, see [Acceptance results](docs/implementation.md#acceptance-results)                                                                                                                                                                                                                               |
| GPU performance      | measured on a cloud A40 while recording, see [Recording](docs/recording.md)                                                                                                                                                                                                                                                                                                                |
| Scripted policy      | passes on Newton and PhysX after the stage 19 fix: all 136 episodes over 17 values of N succeed (119/136 on PhysX before the fix), see [Acceptance results](docs/implementation.md#acceptance-results)                                                                                                                                                                                     |
| Recording            | stages 21 to 26 done, checked end to end on local Newton and cloud PhysX, see [Recording](docs/recording.md)                                                                                                                                                                                                                                                                               |
| Tray task            | stages 31 to 47: the Tray7TwosFaces and Tray1RedFaces tasks, their scripted policy and recording; 128/128 on PhysX with targets over the whole pad; datasets [`mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos) and [`mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red), see [Recording](docs/recording.md) |
| Stand task           | 2026-10-12: the Stand7TwosFaces task and its scripted policy; targets over the whole pad at any yaw, 78/80 on local Newton; 2026-10-20: Stand1RedFaces, the tray demonstrations' detour, vary and start-still options, and recording (`record.py --task stand`); 2026-10-26: a tile stands on either end; see [Stand task](docs/stand.md)                                                  |
| Rack task            | 2026-10-11 to 10-26: the StandRack and Rack tasks, their scripted policy and recording (`record.py --task stand_rack`, `--task rack`); datasets [`mahjong_v1_standrack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack07_twos) and others, see [Rack task](docs/rack.md)                                                                                            |
| Evaluation           | `tools/serve.py` serves the reach, tray, StandRack and Rack tasks to lerobot-eval (`lerobot_plugin/`, `remote/`), each face alike with `--stratify`                                                                                                                                                                                                                                        |
| Domain randomization | the tray task's arm, `front_cam` and tray moves (`tasks/tray/variation.py`); nothing else yet                                                                                                                                                                                                                                                                                              |
| `top_cam`            | not started, see [Open questions](docs/implementation.md#open-questions)                                                                                                                                                                                                                                                                                                                   |
| v0                   | archived in `archive/v0/`                                                                                                                                                                                                                                                                                                                                                                  |

## Usage

### Running a task

Install this project into Isaac Lab's Python environment. Only the
`mahjong_lab` package goes in, leaving Isaac Lab's dependencies alone; Isaac Lab's CLI finds
the tasks through the `isaaclab.tasks` entry point. Without CUDA locally, use
the image from [`docker/isaaclab-newton-cpu`](../../../docker/isaaclab-newton-cpu/README.md)
(`docker build -t isaaclab3-newton-cpu:v3.0.0 ../docker/isaaclab-newton-cpu`),
with Isaac Lab in `/opt/IsaacLab`.

```bash
uv pip install --python /opt/IsaacLab/.venv/bin/python --no-deps -e .
isaaclab list_envs   # 21 Mahjong-Reach, 2 Tray, 2 Stand, 2 StandRack and 2 Rack tasks
isaaclab zero_agent --task Mahjong-Reach5-SO101-v1 --num_envs 2 --device cpu physics=newton_mjwarp
```

Without `physics=`, the default PhysX runs, which needs Isaac Sim. From code:

```python
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import mahjong_lab.tasks  # registers the tasks

cfg = load_cfg_from_registry("Mahjong-Reach5-SO101-v1", "env_cfg_entry_point")
cfg = resolve_presets(cfg, ("newton_mjwarp",))
cfg.scene.num_envs = 2
cfg.sim.device = "cpu"
env = ManagerBasedRLEnv(cfg)
obs, extras = env.reset()
```

`obs["policy"]` is the six joint angles and `obs["images"]` holds
`front_cam` and `gripper_cam`; `extras["instruction"]` is each env's
instruction, the only place the policy learns the target. To see how an episode
ended, look up `success`, `pushed`, `wrong_tile` (Reach), `dropped` (Tray, Stand,
Rack) or `time_out` with
`env.termination_manager.get_term(name)`.

### Previewing a task in the browser

The image in [`docker/mahjong-newton-cpu`](../../../docker/mahjong-newton-cpu/Dockerfile)
adds this project to the CPU image, so Isaac Lab's CLI runs the tasks
directly. After building the CPU image, from `mahjong/`:

```bash
docker build -t mahjong-newton-cpu --build-context project=. ../docker/mahjong-newton-cpu
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro mahjong-newton-cpu isaaclab zero_agent --task Mahjong-Tray7TwosFaces-SO101-v1 --num_envs 1 --device cpu --viz viser presets=newton_mjwarp,newton_renderer
```

Then open http://localhost:8080; Ctrl+C stops it. The install is editable
and the mount replaces `/workspace`, so code changes need no rebuild; a
changed entry point in `pyproject.toml` does. The first start compiles Warp's
kernels, about 30 s; `-v isaaclab-cpu-cache:/root/.cache` keeps them between
runs.

The image's `sitecustomize.py` lights Viser's scene as the stage lights it,
as near Isaac Sim as a rasterizer gets:

- Viser's own lights, environment map and white background are off: Isaac
  Sim has only the stage's lights, and no dome light.
- Each `RectLight` on the stage becomes a rect area light of its size, pose,
  color temperature and luminance.
- Newton's colors reach Viser in the right color space (the black pad showed
  grey), and the tile faces have the white face's roughness, 0.16.

Where rasterizing cannot follow ray tracing, it approximates:

- A rect area light casts no shadow, so a quarter of its intensity moves to
  a shadow-casting spot light in its place.
- An ambient fill stands in for the light the white walls bounce (RTX's
  indirect diffuse).
- The exposure and fill match front_cam's RTX frame of the first evaluation
  episode: the box floor and the tiles' sides come within 5 of 255, the
  tiles' faces about 20 darker. The pad stays darker than RTX's, which
  reflects the white walls.

So judge layouts and motion there, and show it to people, but not what the
policy sees: that is the cameras' Newton renderer frames.

The camera starts inside the box, on the arm's left;
`-e VISER_EYE=x,y,z -e VISER_LOOKAT=x,y,z` moves it, in metres in the scene
frame, and `-e VISER_FOV_DEG=` sets its vertical field of view.

### Tools

| Use                                   | Command                                                                                                                                                                                                                                          | Environment  |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------ |
| Rebuild the scene assets              | `uv run scripts/mahjong/build_scene.py`, then `uv run scripts/mahjong/check_scene.py`                                                                                                                                                            | uv (PEP 723) |
| Check the arm clears the camera stand | `python -m mahjong_lab.tools.check_stand`, about 17 minutes on 6 CPUs; exits 1 if a clearance is under 1 cm; rerun when the camera, pad, arm or planning changes                                                                                 | Isaac Lab    |
| Check the reachable radius            | `python -m mahjong_lab.tools.check_reach`; when the pad or arm changes, remeasure with `--write assets/scenes/mahjong/reach.json`                                                                                                                | Isaac Lab    |
| Acceptance                            | `python -m mahjong_lab.tools.smoke --envs 4`; for PhysX add `--physics isaacsim_physx --device cuda:0`                                                                                                                                           | Isaac Lab    |
| Reach scripted policy acceptance      | `python -m mahjong_lab.tools.run_scripted --envs 4 --episodes 2`, with the same PhysX flags. Before recording, try it without rendering with the same `--faces`, `--start-offset-deg` and `--perturb`, and check how episodes end and `clear mm` | Isaac Lab    |
| Performance                           | `isaaclab benchmark runtime --task Mahjong-Reach17-SO101-v1 --device cpu physics=newton_mjwarp`                                                                                                                                                  | Isaac Lab    |
| Record a dataset                      | `python -m mahjong_lab.tools.record --num-tiles 7 --episodes 1000 --root dataset/mahjong_v1`, see [Recording](docs/recording.md)                                                                                                                 | Isaac Lab    |
| Check the grasp reach                 | `python -m mahjong_lab.tools.check_grasp`; when the pad, tray, arm or grasp changes, remeasure with `--write assets/scenes/mahjong/grasp.json`, `--stride` sets the grid                                                                         | Isaac Lab    |
| Tray task acceptance                  | `python -m mahjong_lab.tools.run_tray --envs 4 --episodes 2`; on Newton add `--pick-only`, as the place needs PhysX (`--physics isaacsim_physx --device cuda:0`)                                                                                 | Isaac Lab    |
| Check the stand points                | `python -m mahjong_lab.tools.check_stand_tile`; when the stand points, pad, arm or standing motion change, remeasure with `--write assets/scenes/mahjong/stand.json`                                                                             | Isaac Lab    |
| Stand task acceptance                 | `python -m mahjong_lab.tools.run_stand --envs 4 --episodes 2`, with the same PhysX flags                                                                                                                                                         | Isaac Lab    |
| Check the rack grasp                  | `python -m mahjong_lab.tools.check_rack`; when the rack, stand point, arm or rack policy changes, remeasure with `--write assets/scenes/mahjong/rack.json`                                                                                       | Isaac Lab    |
| Rack task acceptance                  | `python -m mahjong_lab.tools.run_rack --task rack --envs 4 --episodes 2`, `--task stand_rack` for StandRack, with the same PhysX flags                                                                                                           | Isaac Lab    |
| Evaluate a policy                     | `python -m mahjong_lab.tools.serve --task tray --faces red --lerobot-eval <pretrained_model> --n-episodes 100`, see [Evaluation in simulation](../../README.md#evaluation-in-simulation)                                                         | Isaac Lab    |
| Check the evaluated env               | `python -m mahjong_lab.tools.replay_tray <record.py's tray HDF5> --faces red`: replays the recorded episodes in the served env, which should succeed again                                                                                       | Isaac Lab    |
| Split a StandRack evaluation by route | `python -m mahjong_lab.tools.eval_routes outputs/eval/NAME --faces twos`, writing `routes.csv`                                                                                                                                                   | Isaac Lab    |
| Simulated DAgger                      | `python -m mahjong_lab.tools.dagger --faces twos --lerobot-eval <pretrained_model> ...`, on the tray task; see its docstring                                                                                                                     | Isaac Lab    |
| Capture front_cam frames              | `python -m mahjong_lab.tools.capture_faces --num-tiles 17 --out outputs/faces/front_cam.npz`, for `src/analysis/face_probe.py`                                                                                                                   | Isaac Lab    |
| Preview the tile set                  | `scripts/mahjong/view_tiles.sh` on the host, then http://localhost:8080; see [the tile set](../../assets/objects/mahjong/README.md#docker-newton-cpu-preview)                                                                                    |

### Tests

The pure-logic tests run in the uv environment, and those that need Isaac
Lab skip themselves there; run those in Docker. The scene references the
arm's generated files, which are not committed: build them once first, as in
[assets/robots/so_follower](../../assets/robots/so_follower/README.md), or
about 75 of those tests fail on the missing `webcam_mount_wrist.usdc`. They
take about 12 minutes on the CPU.

```bash
uv run assets/robots/so_follower/fetch_so_arm.py
uv run assets/robots/so_follower/build_so_follower.py
```

```bash
uv run pytest tests/test_mahjong_*.py
docker run --rm -v "$PWD":/work:ro -w /work --entrypoint bash isaaclab3-newton-cpu:v3.0.0 -c '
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
| Isaac Lab            | stays at `v3.0.0` (`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`)                                                                                                                     |
| Recording            | Isaac Lab's HDF5 converted to LeRobot, one dataset per N for Reach and per face set for the tray, stand and rack tasks, see [Recording](docs/recording.md)                         |
| Evaluation           | `tools/serve.py` to lerobot-eval over WebSocket                                                                                                                                    |
| Domain randomization | the tray task's scene moves only (`tasks/tray/variation.py`)                                                                                                                       |
| Reward               | none                                                                                                                                                                               |

## Documents

| Document                                                      | Contents                                                                                                                        |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [Tasks](tasks/README.md)                                      | each task's definition, success and failure, and how their scenes differ, from the code                                         |
| [Reach task and scene](docs/reach.md)                         | notes on the reach task's definition, tile names; the light box, camera framing, tile contact parameters                        |
| [Scripted policy](docs/scripted_policy.md)                    | how demonstrations are planned, hover perturbations (DART), and the servos' sag under gravity with its feedforward compensation |
| [Tray task](docs/tray.md)                                     | the pick and place, tilted grasps, corrective demonstrations (detour), DAgger in simulation, acceptance and limitations         |
| [Stand task](docs/stand.md)                                   | the stand point, laying flat and regrasping, tipping up and letting go, acceptance and limitations                              |
| [Rack task](docs/rack.md)                                     | the 7-slot rack and where it stands, the seated check, the sub-task starting at the stand point, the scripted policy's design   |
| [Recording](docs/recording.md)                                | recording from HDF5 to LeRobot, the public datasets, GPU memory and disk measurements                                           |
| [Code structure and parameter sources](docs/design.md)        | design principles, file layout, where every parameter comes from, Isaac Lab conventions, Python environments                    |
| [Implementation order and acceptance](docs/implementation.md) | the 53 stages and their checks, acceptance results on Newton and PhysX, open questions                                          |

The training and evaluation experiments run on this environment are in
[experiments/mahjong](../../experiments/mahjong/README.md).
