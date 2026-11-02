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

What each task has today. How it got there is in
[Implementation order and acceptance](docs/implementation.md) for the
first 53 stages and in each task's document after them; the datasets and
models by task ID are in the
[experiments index](../../experiments/mahjong/README.md#datasets-and-models-by-task).

| Task  | Scripted policy                                                                                                                                                                                                               | Datasets                                                                                                                           | Evaluation                                                                            |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Reach | 136/136 over the 17 values of N, on Newton and PhysX ([Acceptance results](docs/implementation.md#acceptance-results))                                                                                                        | per N or face set, plain and with hover perturbations (DART) ([Recording](docs/recording.md))                                      | `scripts/serve.py`                                                                    |
| Tray  | 128/128 on PhysX with targets over the whole pad; Newton checks the pick only, as the tile sinks through the tray there ([Tray acceptance results](docs/tray.md#tray-acceptance-results))                                     | per face set, plain and with each demonstration option (DART, detour, vary) and simulated DAgger                                   | `scripts/serve.py`, with the arm, `front_cam` and tray moved for domain randomization |
| Stand | 128/128 on PhysX for both face sets with the demonstration options (2026-10-22), 62/64 and 64/64 on Newton; a tile stands on either end since 2026-10-26 ([Stand acceptance results](docs/stand.md#stand-acceptance-results)) | none yet: the one recording stopped at its acceptance, before the PhysX fix ([Stand limitations](docs/stand.md#stand-limitations)) | not served                                                                            |
| Rack  | 125/128 to 128/128 on PhysX for Rack and StandRack, both face sets ([PhysX acceptance and datasets](docs/rack.md#physx-acceptance-and-datasets))                                                                              | all four tasks                                                                                                                     | `scripts/serve.py`                                                                    |

| Item                 | Status                                                                                                                          |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Engines              | Newton MuJoCo-Warp in the local CPU image, PhysX on cloud GPUs; the acceptance before recording and the recordings run on PhysX |
| GPU performance      | measured while recording, see [Recording](docs/recording.md) and each task's document                                           |
| Domain randomization | the tray task's arm, `front_cam` and tray moves (`tasks/tray/variation.py`); nothing else yet                                   |
| `top_cam`            | not started, see [Open questions](docs/implementation.md#open-questions)                                                        |
| v0                   | archived in `archive/v0/`                                                                                                       |

## Usage

### Running a task

Install this project into Isaac Lab's Python environment. Only the
`mahjong_lab` package goes in, leaving Isaac Lab's dependencies alone; Isaac Lab's CLI finds
the tasks through the `isaaclab.tasks` entry point. Without CUDA locally, use
the image from [`docker/Dockerfile`](../../docker/Dockerfile) (built in
[Previewing a task in the browser](#previewing-a-task-in-the-browser)),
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

The image in [`docker/Dockerfile`](../../docker/Dockerfile)
has Isaac Lab on CPU and this project, so Isaac Lab's CLI runs the tasks
directly. From the repository root:

```bash
docker build -t mahjong-newton-cpu -f docker/Dockerfile .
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

### Watching an evaluation live

![Viser during an evaluation: the arm over the outlined target tile, with the task, preset views and the policy's two camera frames in the sidebar](../../assets/media/mahjong_viser_eval.webp)

The best tray model so far,
[`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr)
at `step-030000` (57/84 on PhysX;
[record, in Chinese](../../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)),
on the first evaluation episode of Tray7TwosFaces in the CPU image, at
about step 220: the jaws over the target, the Two Characters. Download the
model as the record's reproduction does; the PaliGemma tokenizer must
already be in the Hub cache for `HF_HUB_OFFLINE=1`. Run the commands from the repository root.

```sh
docker run --rm -p 127.0.0.1:8765:8765 -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro \
  -v "$PWD/outputs":/workspace/outputs mahjong-newton-cpu \
  python -m mahjong_lab.scripts.serve --task tray --faces twos --num-envs 1 \
  --physics newton_mjwarp --device cpu --start-offset-deg 5 --settle-steps 10 \
  --host 0.0.0.0 --viz viser --eval-output-dir /workspace/outputs/eval/<run>
# In another terminal, on the host; then open http://localhost:8080
HF_HUB_OFFLINE=1 PYTHONPATH=src uv run lerobot-eval \
  --policy.path=outputs/hub/pi05_mahjong_v1_tray07_twos_vary_nodr/step-030000 \
  --policy.device=mps --policy.dtype=bfloat16 --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --env.discover_packages_path=mahjong_lab.lerobot_plugin --env.type=mahjong \
  --eval.batch_size=1 --eval.n_episodes=1 --output_dir=outputs/eval/<run>_policy
```

The view appears once `lerobot-eval` starts stepping. The 3D view is the
physics, lit as the stage is
([src/mahjong_lab](README.md#previewing-a-task-in-the-browser));
the sidebar adds, for environment 0
([`viser_view.py`](viser_view.py)):

- **Task**: the instruction, the target's face and the batch, and how the
  episode ended.
- **Views**: preset cameras: the arm's left (the start), behind the arm, over
  the pad, the tray, and `front_cam`'s own pose.
- **Policy cameras**: the `front_cam` and `gripper_cam` frames the policy
  gets, at half size and before its processors, up to 10 a second.
- The target tile outlined in orange under an arrow.

None of it is on the USD stage, so no camera sees it and the policy's
observations are unchanged. The episode runs up to 600 steps at about 1.75
steps a second on an M5 Max, so about 6 minutes. Its outcome here says
nothing of the model: this one timed out, as MuJoCo-Warp and Newton's
renderer are not what it was trained on. Leave **Reset Episode** and
**Pause Simulation** alone during an evaluation: they act on the
environment under `lerobot-eval`.

<details>
<summary>How the image was taken</summary>

The image is a headless Chromium screenshot taken while that ran, with
`scripts/media/record_page.py` from a container in the server's network
namespace ([recipe](https://github.com/tc-huang/isaac-lab-notes/blob/main/docker/isaaclab-newton-cpu/README.md#recording-the-gifs));
`REC_CLICKS` closes Chromium's software-WebGL notice:

```sh
REC_WIDTH=1600 REC_HEIGHT=1100 REC_CLICKS="288,81" docker run --rm \
  --network container:<serve container> -e REC_WIDTH -e REC_HEIGHT -e REC_CLICKS \
  -v "$PWD/scripts/media:/scripts:ro" -v "$PWD/outputs/recordings:/out" \
  mcr.microsoft.com/playwright/python:v1.58.0-noble bash -c '
    pip install -q --target /tmp/pw --break-system-packages playwright==1.58.0
    PYTHONPATH=/tmp/pw python3 /scripts/record_page.py http://localhost:8080 /out 15 1'
```

It is `outputs/recordings/still.png` resized to 1200 px wide as a WebP.

</details>

### Tools

| Use                                   | Command                                                                                                                                                                                                                                         | Environment  |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| Rebuild the scene assets              | `uv run scripts/mahjong/build_scene.py`, then `uv run scripts/mahjong/check_scene.py`                                                                                                                                                           | uv (PEP 723) |
| Check the arm clears the camera stand | `python -m mahjong_lab.scripts.check_camera_stand`, about 17 minutes on 6 CPUs; exits 1 if a clearance is under 1 cm; rerun when the camera, pad, arm or planning changes                                                                       | Isaac Lab    |
| Check the reachable radius            | `python -m mahjong_lab.scripts.check_reach`; when the pad or arm changes, remeasure with `--write assets/scenes/mahjong/reach.json`                                                                                                             | Isaac Lab    |
| Acceptance                            | `python -m mahjong_lab.scripts.smoke --envs 4`; for PhysX add `--physics isaacsim_physx --device cuda:0`                                                                                                                                        | Isaac Lab    |
| Reach scripted policy acceptance      | `python -m mahjong_lab.scripts.run_reach --envs 4 --episodes 2`, with the same PhysX flags. Before recording, try it without rendering with the same `--faces`, `--start-offset-deg` and `--perturb`, and check how episodes end and `clear mm` | Isaac Lab    |
| Performance                           | `isaaclab benchmark runtime --task Mahjong-Reach17-SO101-v1 --device cpu physics=newton_mjwarp`                                                                                                                                                 | Isaac Lab    |
| Record a dataset                      | `python -m mahjong_lab.scripts.record --faces twos --episodes 1000 --root dataset`, see [Recording](docs/recording.md)                                                                                                                          | Isaac Lab    |
| Check the grasp reach                 | `python -m mahjong_lab.scripts.check_grasp`; when the pad, tray, arm or grasp changes, remeasure with `--write assets/scenes/mahjong/grasp.json`, `--stride` sets the grid                                                                      | Isaac Lab    |
| Tray task acceptance                  | `python -m mahjong_lab.scripts.run_tray --envs 4 --episodes 2`; on Newton it judges the lifts alone (`--pick-only`), as the place needs PhysX (`--physics isaacsim_physx --device cuda:0`)                                                      | Isaac Lab    |
| Check the stand points                | `python -m mahjong_lab.scripts.check_stand_tile`; when the stand points, pad, arm or standing motion change, remeasure with `--write assets/scenes/mahjong/stand.json`                                                                          | Isaac Lab    |
| Stand task acceptance                 | `python -m mahjong_lab.scripts.run_stand --envs 4 --episodes 2`, with the same PhysX flags                                                                                                                                                      | Isaac Lab    |
| Check the rack grasp                  | `python -m mahjong_lab.scripts.check_rack`; when the rack, stand point, arm or rack policy changes, remeasure with `--write assets/scenes/mahjong/rack.json`                                                                                    | Isaac Lab    |
| Rack task acceptance                  | `python -m mahjong_lab.scripts.run_rack --task rack --envs 4 --episodes 2`, `--task stand_rack` for StandRack, with the same PhysX flags                                                                                                        | Isaac Lab    |
| Evaluate a policy                     | `python -m mahjong_lab.scripts.serve --task tray --faces red --lerobot-eval <pretrained_model> --n-episodes 100`, see [Evaluation in simulation](../../README.md#evaluation-in-simulation)                                                      | Isaac Lab    |
| Check the evaluated env               | `python -m mahjong_lab.scripts.replay_tray <record.py's tray HDF5> --faces red`: replays the recorded episodes in the served env, which should succeed again                                                                                    | Isaac Lab    |
| Split a StandRack evaluation by route | `python -m mahjong_lab.scripts.eval_routes outputs/eval/NAME --faces twos`, writing `routes.csv`                                                                                                                                                | Isaac Lab    |
| Simulated DAgger                      | `python -m mahjong_lab.scripts.dagger --faces twos --lerobot-eval <pretrained_model> ...`, on the tray task; see its docstring                                                                                                                  | Isaac Lab    |
| Capture front_cam frames              | `python -m mahjong_lab.scripts.capture_faces --num-tiles 17 --out outputs/faces/front_cam.npz`, for `scripts/analysis/face_probe.py`                                                                                                                | Isaac Lab    |
| Capture one scene to compare engines  | `python -m mahjong_lab.scripts.capture_scene --task tray --faces twos --out outputs/scenes/tray_physx.npz`, once per engine, then `scripts/analysis/compare_renders.py`                                                                             | Isaac Lab    |
| Render an episode again               | `python -m mahjong_lab.scripts.rerender scene.npz --out rerendered.npz`, from a file `src/data/export_scene.py` wrote, see [Recording](docs/recording.md)                                                                                       | Isaac Lab    |
| Preview the tile set                  | `scripts/mahjong/view_tiles.sh` on the host, then http://localhost:8080; see [the tile set](../../assets/objects/mahjong/README.md#docker-newton-cpu-preview)                                                                                   |

### Policy options

What is accepted is a set of policy options. Locally they go to a `run_*` tool; on vast.ai they go in `RECORD_ARGS`, written as the record job's are (`--task` names the task), so acceptance and recording use the same set. The options each task has:

| Task            | Local tool                         | `--perturb` | `--detour` | `--vary` | Start still (`record.py`'s `--skip-frames`) |
| --------------- | ---------------------------------- | ----------- | ---------- | -------- | --------------------------- |
| Reach           | `run_reach`                        | yes         | no         | no       | yes (`--start-still-steps`) |
| Tray            | `run_tray`                         | yes         | yes        | yes      | yes (`--start-still-steps`) |
| Stand           | `run_stand`                        | no          | yes        | yes      | yes (`--start-still-steps`) |
| Rack, StandRack | `run_rack --task rack\|stand_rack` | no          | yes        | yes      | yes (`--start-still-steps`) |

A flag a script lacks fails if passed. Every task has `--faces` and `--start-offset-deg`:

| Option               | Meaning                                                  | Can be                                 |
| -------------------- | -------------------------------------------------------- | -------------------------------------- |
| `--faces`            | the face set                                             | `twos` (seven tiles), `red` (one tile) |
| `--start-offset-deg` | how far the arm's start pose is offset, in degrees       | 0 by default                           |
| `--perturb`          | push the arm off its hovers and back                     | leave out for no pushes                |
| `--detour`           | at times approach the hovers off them, then back through | leave out to approach directly         |
| `--vary`             | draw each pick's grasp, hover and speed                  | leave out for the fixed values         |

`run_reach` also takes its tiles with `--num-tiles`: 7 for `twos`, 1 for `red`.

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
docker run --rm -v "$PWD":/work:ro -w /work --entrypoint bash mahjong-newton-cpu -c '
  uv pip install -q --python /opt/IsaacLab/.venv/bin/python --no-deps -e /work
  uv pip install -q --python /opt/IsaacLab/.venv/bin/python pytest
  /opt/IsaacLab/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_mahjong_*.py'
```

The tests that need Isaac Lab default to Newton MuJoCo-Warp on the CPU. With
Isaac Sim and a GPU, switch to PhysX:
`pytest tests/test_mahjong_*.py --physics isaacsim_physx --device cuda:0`.
Isaac Lab's `launch_simulation` starts Kit as needed, once for the whole test
process. `--physics ovphysx` runs PhysX without Kit, its cameras on OVRTX;
it needs Isaac Lab's `ov` extra and cannot share a process with Kit.

The tests marked `sim` build an env or plan whole episodes, 5 s or more each
on the CPU image, and skip unless `--run-sim` is given. Without it the CPU
image runs the others in about 2 minutes (129 s on 2026-10-29); with it, the
whole set takes about 23 minutes. Add `--run-sim` when a change touches a
task, a scripted policy or the recorder; a rename or any change that leaves
them alone needs only the default run. In the CPU image run only
`tests/test_mahjong_*.py`: the other test files need LeRobot or OpenCV, which
it lacks.

## Scope

| Item                 | Decision                                                                                                                                                                                                                                               |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Tasks                | Reach, the [tray task](docs/tray.md) that seats a tile in a tray, the [stand task](docs/stand.md), and the [rack task](docs/rack.md) that stands a tile up and puts it in the rack                                                                     |
| Simulator            | Isaac Lab only, with PhysX (`physics=isaacsim_physx`, the default), Newton MuJoCo-Warp (`physics=newton_mjwarp`), or OvPhysX, PhysX without Kit, with OVRTX for the cameras (`physics=ovphysx`; Isaac Lab marks it experimental) as the physics engine |
| Native Newton        | no longer maintained; the local CPU uses Isaac Lab's `newton_mjwarp` instead                                                                                                                                                                           |
| Isaac Lab            | stays at `v3.0.0` (`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`)                                                                                                                                                                                         |
| Recording            | Isaac Lab's HDF5 converted to LeRobot, one dataset per N for Reach and per face set for the tray, stand and rack tasks, see [Recording](docs/recording.md)                                                                                             |
| Evaluation           | `scripts/serve.py` to lerobot-eval over WebSocket                                                                                                                                                                                                      |
| Domain randomization | the tray task's scene moves only (`tasks/tray/variation.py`)                                                                                                                                                                                           |
| Reward               | none                                                                                                                                                                                                                                                   |

## Documents

| Document                                                      | Contents                                                                                                                        |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [Tasks](tasks/README.md)                                      | each task's definition, success and failure, and how their scenes differ, from the code                                         |
| [Reach task and scene](docs/reach.md)                         | notes on the reach task's definition, tile names; the light box, camera framing, tile contact parameters                        |
| [Scripted policies and experts](docs/scripted.md)             | the layers of `scripted/`, the two ways a policy plans, the experts tools drive, and where to start reading                     |
| [Reach scripted policy](docs/scripted_policy.md)              | how demonstrations are planned, hover perturbations (DART), and the servos' sag under gravity with its feedforward compensation |
| [Tray task](docs/tray.md)                                     | the pick and place, tilted grasps, corrective demonstrations (detour), DAgger in simulation, acceptance and limitations         |
| [Stand task](docs/stand.md)                                   | the stand point, laying flat and regrasping, tipping up and letting go, acceptance and limitations                              |
| [Rack task](docs/rack.md)                                     | the 7-slot rack and where it stands, the seated check, the sub-task starting at the stand point, the scripted policy's design   |
| [Recording](docs/recording.md)                                | recording from HDF5 to LeRobot, the public datasets, GPU memory and disk measurements                                           |
| [Code structure and parameter sources](docs/design.md)        | design principles, file layout, where every parameter comes from, Isaac Lab conventions, Python environments                    |
| [Implementation order and acceptance](docs/implementation.md) | the first 53 stages, through the tray's detour, and their checks, acceptance results on Newton and PhysX, open questions        |

The training and evaluation experiments run on this environment are in
[experiments/mahjong](../../experiments/mahjong/README.md).
