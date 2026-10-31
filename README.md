# mahjong

English | [繁體中文](README_zh_hant.md)

The SO-101 mahjong project: Isaac Lab tasks, scripted demonstrations, the
LeRobot datasets recorded from them, the policies trained on those, and the
tests on the real arm. The [top-level README](../README.md) sums up the
results; everything they came from is in this directory.

## Installation

The project uses two Python environments, because the pinned LeRobot and
Isaac Lab require different `numpy` versions (see
[Why two environments](#why-two-environments)):

| Environment                 | For                                                                 | Setup                                                          |
| --------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------- |
| uv project (this directory) | LeRobot: training, `lerobot-eval`, dataset conversion, the real arm | `uv sync`                                                      |
| Isaac Lab, local CPU        | tests and plumbing checks on Newton MuJoCo-Warp                     | the Docker images below                                        |
| Isaac Lab, vast.ai GPU      | recording, acceptance and evaluation on PhysX                       | the one-time setup in [cloud/vast](cloud/vast/README.md#setup) |

From this directory:

```sh
uv sync
uv run assets/robots/so_follower/fetch_so_arm.py        # the arm's upstream files, not committed
uv run assets/robots/so_follower/build_so_follower.py   # the arm's generated files the scene needs
uv run pytest
```

The local Isaac Lab environment is one CPU image, built from `docker/Dockerfile`,
with this project installed:

```sh
docker build -t mahjong-newton-cpu -f docker/Dockerfile .
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu isaaclab list_envs
```

The image carries Isaac Lab on CPU (the setup of
[`docker/isaaclab-newton-cpu`](../docker/isaaclab-newton-cpu/README.md), copied
here so this directory builds on its own) and this project's package, so
`isaaclab` finds the tasks. Source changes appear through the mounted checkout;
package metadata, dependencies, and image changes need a rebuild.
The vast.ai jobs need no installation: they put `src/` on the Python path.
In any other Isaac Lab environment, install only the `mahjong_lab` package:
`uv pip install --python <isaaclab python> --no-deps -e .`.

### Why two environments

LeRobot and Isaac Lab cannot be installed into the same Python environment:
LeRobot pins `numpy` below the version Isaac Lab ships with.

| Package | Pinned LeRobot requires | Isaac Lab venv (`v3.0.0`) |
| ------- | ----------------------- | ------------------------- |
| `numpy` | `>=2.0.0,<2.3.0`        | 2.5.1                     |

Checked 2026-10-31: the version is what the `v3.0.0` CPU image imports, and
the bound is the same in LeRobot's `pyproject.toml` at the pinned commit and
on its `main`.

The project therefore
keeps two environments and never imports one from the other: Isaac Lab's
runs the tasks, scripted policies and recording, and this uv project runs
LeRobot's dataset conversion and training. They pass files (recorded
episodes as HDF5), and for evaluation the task runs as a server in Isaac
Lab's environment while `lerobot-eval` drives it from this project through
`src/mahjong_lab/remote/`, sending tensors as safetensors over WebSocket.

## Tasks

The SO-101 handles mahjong tiles in the light box as an instruction says.
There are five tasks, each with a version of one tile, the Red Dragon
(`1RedFaces`), and one of seven tiles, the twos faces (`7TwosFaces`), where
the instruction names which one.

The seven tiles are the Two of each numbered suit, East Wind and the three
dragons; the one tile is the Red Dragon:

| Two Characters                                                                               | Two Dots                                                                         | Two Bamboo                                                                           | East Wind                                                                            | Red Dragon                                                                             | Green Dragon                                                                               | White Dragon                                                                               |
| -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| <img src="assets/objects/mahjong/textures/characters_2.png" alt="Two Characters" width="56"> | <img src="assets/objects/mahjong/textures/dots_2.png" alt="Two Dots" width="56"> | <img src="assets/objects/mahjong/textures/bamboo_2.png" alt="Two Bamboo" width="56"> | <img src="assets/objects/mahjong/textures/wind_east.png" alt="East Wind" width="56"> | <img src="assets/objects/mahjong/textures/dragon_red.png" alt="Red Dragon" width="56"> | <img src="assets/objects/mahjong/textures/dragon_green.png" alt="Green Dragon" width="56"> | <img src="assets/objects/mahjong/textures/dragon_white.png" alt="White Dragon" width="56"> |

| Task      | What the arm does                                              | Instruction                                         |
| --------- | -------------------------------------------------------------- | --------------------------------------------------- |
| Reach     | stops over the named tile                                      | `Point at the {name} tile.`                         |
| Tray      | picks the named tile up and seats it in the tray               | `Pick up the {name} tile and place it in the tray.` |
| Stand     | picks the named tile up and stands it                          | `Stand the {name} tile up.`                         |
| Rack      | puts a tile that already stands at the stand point in the rack | `Put the {name} tile in the rack.`                  |
| StandRack | stands the named tile up, then puts it in the rack             | `Put the {name} tile in the rack.`                  |

The published scripted demonstrations are in the Hub collection
[Mahjong v1 sim demonstrations](https://huggingface.co/collections/tc-huang-mahjong/mahjong-v1-sim-demonstrations);
the models trained on them are in
[experiments/mahjong](experiments/mahjong/README.md#datasets-and-models-by-task).
Each task's definition, success and failure are in
[tasks](src/mahjong_lab/tasks/README.md).

| Task ID                                | Tiles | Demonstrations                                                                                                                  | Episode 0: `front_cam` left, `gripper_cam` right                                                          |
| -------------------------------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `Mahjong-Reach1RedFaces-SO101-v1`      | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_reach01_ovphysx_perturb_off5_mirabilis-mac)               | <img src="assets/media/mahjong_v1_reach01_red.webp" alt="Reach, 1 tile: Red Dragon" width="320">          |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_reach07_twos_ovphysx_perturb_off5_mirabilis-mac)          | <img src="assets/media/mahjong_v1_reach07_twos.webp" alt="Reach, 7 tiles: East Wind" width="320">         |
| `Mahjong-Tray1RedFaces-SO101-v1`       | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray01_red_ovphysx_detour_vary_off5_mirabilis-mac)        | <img src="assets/media/mahjong_v1_tray01_red.webp" alt="Tray, 1 tile: Red Dragon" width="320">            |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_mirabilis-mac)       | <img src="assets/media/mahjong_v1_tray07_twos.webp" alt="Tray, 7 tiles: White Dragon" width="320">        |
| `Mahjong-Stand1RedFaces-SO101-v1`      | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand01_red_ovphysx_detour_vary_off5_mirabilis-mac)       | <img src="assets/media/mahjong_v1_stand01_red.webp" alt="Stand, 1 tile: Red Dragon" width="320">          |
| `Mahjong-Stand7TwosFaces-SO101-v1`     | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_mirabilis-mac)      | <img src="assets/media/mahjong_v1_stand07_twos.webp" alt="Stand, 7 tiles: East Wind" width="320">         |
| `Mahjong-Rack1RedFaces-SO101-v1`       | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac)        | <img src="assets/media/mahjong_v1_rack01_red.webp" alt="Rack, 1 tile: Red Dragon" width="320">            |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_rack07_twos_ovphysx_detour_vary_off5_mirabilis-mac)       | <img src="assets/media/mahjong_v1_rack07_twos.webp" alt="Rack, 7 tiles: East Wind" width="320">           |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac)  | <img src="assets/media/mahjong_v1_standrack01_red.webp" alt="StandRack, 1 tile: Red Dragon" width="320">  |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand_rack07_twos_ovphysx_detour_vary_off5_mirabilis-mac) | <img src="assets/media/mahjong_v1_standrack07_twos.webp" alt="StandRack, 7 tiles: East Wind" width="320"> |

## Camera calibration

The frames are rendered through lenses calibrated on the real cameras, so a
policy sees the field of view the real cameras give. Each camera is
calibrated once at 640 × 480 with a chessboard; the results are committed in
[`experiments/mahjong/results/camera_calib`](experiments/mahjong/results/camera_calib).

| Camera        | Real camera           | Calibrated                      | Simulated lens                        |
| ------------- | --------------------- | ------------------------------- | ------------------------------------- |
| `front_cam`   | Logitech C920         | vertical field of view 42.36°   | `assets/scenes/mahjong/layout.json`   |
| `gripper_cam` | Vinmooog 1080p webcam | horizontal field of view 41.25° | 3.6 mm focal length, 2.71 mm aperture |

The simulated lenses are pinhole: the real lenses' distortion and
off-centre principal point are not modelled. The real-robot rollout removes
them instead, by remapping each real frame through the simulated lens with
the same intrinsics ([Real-robot rollout](#real-robot-rollout)).

```sh
uv run scripts/real/calibrate_camera.py outputs/camera_calib/front_cam \
  --camera 0 --square-mm 20.0
```

Print the chessboard, A4 with 11 × 8 squares of 20 mm
([`calib.io_CHECKERBOARD_297x210_8x11_20.pdf`](experiments/mahjong/results/camera_calib/calib.io_CHECKERBOARD_297x210_8x11_20.pdf)), at 100 % scale on
something flat, and the same board serves the scene and camera steps of the
[rollout preparation](#preparation). Save 20 to 30 views of it; `q` calibrates and writes `intrinsics.json`
next to them. The procedure is in [scripts/real](scripts/real/README.md).
Calibrating is only needed for another camera or lens: the simulation reads
the committed values.

| A saved view                                                                                                                                                                    | The same view, corners detected                                                                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| <img src="experiments/mahjong/results/camera_calib/gripper_cam/019.png" alt="The chessboard as the gripper webcam sees it, one of the views saved for calibration" width="320"> | <img src="assets/media/mahjong_calibration_corners.webp" alt="The same view with the 70 detected inner corners drawn" width="320"> |

`calibrate_camera.py` draws the detected corners on each view before it is
saved. Left is a saved view, `gripper_cam/019.png`; right, the corners found
in it by the tool's own OpenCV calls, drawn again; 65 of the 66 saved views
detect.

<details>
<summary>Files</summary>

| File                                        | Role                                            |
| ------------------------------------------- | ----------------------------------------------- |
| `scripts/real/calibrate_camera.py`          | a webcam's intrinsics from chessboard views     |
| `assets/scenes/mahjong/layout.json`         | the simulated lenses and the cameras' placement |
| `experiments/mahjong/results/camera_calib/` | the calibrated intrinsics of both cameras       |

</details>

## Physics acceptance

A task's scripted policy is accepted before it records anything, on the
engine that will record it: it runs the task in several environments and
passes if all but 3 episodes succeed (`ACCEPT_MIN`) and none pushes a tile.

### Locally: Newton MuJoCo-Warp

The CPU image of [`docker/Dockerfile`](docker/Dockerfile)
(built in [Installation](#installation)) runs the policy on CPU. Newton's
contact differs from the engine that records, so this checks the code and the
plumbing, not the data.

```sh
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu \
  python -m mahjong_lab.scripts.run_tray --faces twos --envs 2 --episodes 2 \
  --start-offset-deg 5 --detour --vary --pick-only --physics newton_mjwarp --device cpu
```

What each part of the command is, and what it can be swapped for:

| Part                   | Meaning                                                                                                          | Can be                                                                           |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `run_tray`             | the task to accept                                                                                               | `run_reach`, `run_stand`, `run_rack --task rack\|stand_rack`; see the next table |
| `--faces`              | the face set                                                                                                     | `twos` (seven tiles), `red` (one tile)                                           |
| `--envs`, `--episodes` | parallel environments, and episodes run in each                                                                  | any positive integer                                                             |
| `--start-offset-deg`   | how far the arm's start pose is offset, in degrees                                                               | 0 by default                                                                     |
| `--detour`             | at times approach the hovers off them, then back through                                                         | leave out to approach directly                                                   |
| `--vary`               | draw each pick's grasp, hover and speed                                                                          | leave out for the fixed values                                                   |
| `--pick-only`          | judge the lifts alone; the tray task needs it on Newton, why is in [Tasks](src/mahjong_lab/tasks/README.md#tray) | only `run_tray` has it                                                           |
| `--physics`            | the physics engine                                                                                               | `newton_mjwarp` (default; the CPU image uses it), `isaacsim_physx`, `ovphysx`    |
| `--device`             | where it runs                                                                                                    | `cpu` (default)                                                                  |

Each task's module, and the options it has; a flag not listed is not in that script and fails if passed:

| Task            | Module                             | `--faces` / tiles                                         | Options                                          |
| --------------- | ---------------------------------- | --------------------------------------------------------- | ------------------------------------------------ |
| Reach           | `run_reach`                        | `--faces twos --num-tiles 7`, `--faces red --num-tiles 1` | `--perturb`                                      |
| Tray            | `run_tray`                         | `--faces twos`, `--faces red`                             | `--perturb`, `--detour`, `--vary`, `--pick-only` |
| Stand           | `run_stand`                        | `--faces twos`, `--faces red`                             | `--detour`, `--vary`                             |
| Rack, StandRack | `run_rack --task rack\|stand_rack` | `--faces twos`, `--faces red` (default)                   | `--detour`, `--vary`, `--start-still`            |

Each tool prints how the episodes ended and exits with 1 if one did not succeed.

### On vast.ai: ovphysx

The accept job runs the same tool on a rented GPU with `PHYSICS=ovphysx`,
which needs no Isaac Sim. Its `RECORD_ARGS` are the record job's, so the
acceptance it writes is the one the record job looks for by arguments, engine
and code, and refuses to record without unless `SKIP_ACCEPTANCE=1`:

- Reach: `--num-tiles <1|7> --faces <red|twos> --perturb --start-offset-deg 5`
- Tray, Stand, Rack, StandRack: `--task <tray|stand|rack|stand_rack> --faces <red|twos> --detour --vary --start-offset-deg 5`

```sh
uv run python cloud/vast/vast.py --state accept launch --commit <sha> \
  --task cloud/jobs/accept.yaml --env ACCEPT_EULA=Y --env PHYSICS=ovphysx \
  --env RECORD_ARGS="--task tray --faces twos --detour --vary --start-offset-deg 5" \
  --env HUB_DATASET=tc-huang-mahjong --yes
```

The host runs the code of `--commit`, so commit before launching. The job
writes `outputs/accept/<key>.json`: the policy, the engine, the code's commit,
the GPU and how the episodes ended. It also uploads the file to the Hub
dataset's `acceptance/`, where the record job on another host finds it.

<details>
<summary>Files</summary>

| File                                           | Role                                                                                                           |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `cloud/jobs/accept.py`, `accept.yaml`          | the acceptance as a vast.ai job, and its record                                                                |
| `src/mahjong_lab/scripts/run_*.py`, `smoke.py` | the scripted policy per task, and the resting arm's drift and constraint check                                 |
| `src/mahjong_lab/scripts/check_*.py`           | geometry checks of the reach, grasp, stand tile, rack and camera stand, writing `assets/scenes/mahjong/*.json` |
| `src/mahjong_lab/docs/implementation.md`       | every acceptance run, with its engine, date and cost                                                           |

</details>

## Data collection

The scripted policies record the demonstrations as HDF5 chunks; the uv
environment converts each chunk to a LeRobot dataset while the next one
records. The options, the public datasets and what recording costs are in
[Recording](src/mahjong_lab/docs/recording.md).

### Locally

On a Mac, ovphysx simulates on the CPU and [mirabilis](https://github.com/tc-huang/mirabilis)
renders the cameras with Metal's ray tracing; the datasets of the Hub
collection were recorded so, about 900 tray episodes an hour on an M5 Max.
From `mahjong/`, with the Python of an Isaac Lab that has the macOS
`ovphysx` runtime, and mirabilis' `mirabilis` and `isaaclab_mirabilis`
packages on `PYTHONPATH`:

```sh
PYTHONPATH=src:<mirabilis packages> <isaaclab python> -m mahjong_lab.scripts.record \
  --physics ovphysx --device cpu --renderer mirabilis --mirabilis-quality mac \
  --vcodec h264_videotoolbox --task tray --faces twos --detour --vary \
  --start-offset-deg 5 --skip-frames 10 --workers 2 --envs 8 --chunk 16 \
  --episodes 1000 --root dataset
```

`src/data/push_to_hub.py` puts the dataset on the Hugging Face Hub.

### On vast.ai

The record job records a policy that the accept job passed with the same
`RECORD_ARGS`, engine and code (see [Physics acceptance](#physics-acceptance)),
checks the dataset and pushes it to the Hub as it goes, and resumes after a
crash:

```sh
uv run python cloud/vast/vast.py --state rec launch --commit <sha> \
  --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y --env PHYSICS=ovphysx \
  --env RECORD_ARGS="--task tray --faces twos --detour --vary --start-offset-deg 5 \
    --episodes 1000 --chunk 25 --envs 16 --skip-frames 10 --root dataset" \
  --env HUB_DATASET=tc-huang-mahjong --yes
```

<details>
<summary>Files</summary>

| File                                                                            | Role                                                                                                                                                        |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/mahjong_lab/tasks/`                                                        | the reach, tray, stand and rack tasks: layout, observations, success and failure                                                                            |
| `src/mahjong_lab/scripted/`                                                     | the scripted policies that demonstrate them (`*_policy.py`), the experts that bind them to an env (`*_bridge.py`), and the hover pushes (`perturbation.py`) |
| `src/mahjong_lab/scripts/record.py`                                             | records episodes in chunks of HDF5 and starts their conversion                                                                                              |
| `src/mahjong_lab/recorder.py`                                                   | what an episode's HDF5 holds                                                                                                                                |
| `src/data/isaaclab_to_lerobot.py`                                               | converts the HDF5 to a LeRobot dataset, in the uv environment                                                                                               |
| `src/data/export_scene.py`, `src/mahjong_lab/scripts/rerender.py`               | render a dataset's episode again from its `scene.*` features, on any engine's renderer                                                                      |
| `src/data/check_dataset.py`                                                     | checks a dataset's episode count, video lengths and sampled frames before it is pushed                                                                      |
| `src/data/push_to_hub.py`                                                       | puts a dataset on the Hugging Face Hub                                                                                                                      |
| `src/mahjong_lab/scripts/dagger.py`, `src/mahjong_lab/scripted/intervention.py` | simulated DAgger on the tray task: the scripted policy takes over a learned one, and its takeovers are recorded                                             |
| `cloud/jobs/accept.yaml`, `record.yaml`, `dagger.yaml`                          | the acceptance, the recording, checked and pushed, and DAgger, as jobs vast.ai runs                                                                         |
| `cloud/vast/community.sh`                                                       | a job on a vast.ai community host                                                                                                                           |

</details>

## Training

Policies train with LeRobot in the uv environment: ACT, PI0, PI0.5, SmolVLA
and Multi-Task DiT go through `scripts/train_lerobot.sh`. Each run's
settings, cost and results are in [experiments/mahjong](experiments/mahjong/README.md).

### Locally

On a local dataset, on CPU or a Mac's MPS. PI0 and PI0.5 need an
`HF_TOKEN` whose account accepted the `google/paligemma-3b-pt-224` license.

```sh
DATASET_ROOT=dataset/<dataset> scripts/train_lerobot.sh act
```

### On vast.ai

The training job downloads the dataset from the Hub, pushes each checkpoint
to its model repo as `step-<n>` and `finish` waits for the last, checks the
push and destroys the instance. `train_act.yaml` trains ACT the same way.

```sh
uv run python cloud/vast/vast.py --state train launch --commit <sha> \
  --task cloud/jobs/train_pi05.yaml --env DATASET_REPO=<owner>/<dataset> \
  --env AMP=bf16 --env HUB_REPO=<owner>/<model> --yes
uv run python cloud/vast/vast.py --state train finish --repo <owner>/<model>
```

<details>
<summary>Files</summary>

| File                                                      | Role                                                                                          |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `scripts/train_lerobot.sh`                                | lerobot-train with this project's presets for ACT, PI0, PI0.5, SmolVLA and Multi-Task DiT     |
| `scripts/lerobot_train_mahjong.py`                        | split-camera checkpoint support and MPS training fixes; bf16 uses LeRobot's native option     |
| `src/models/split_camera.py`                              | the preprocessor step that shows pi0.5 `front_cam` as two crops                               |
| `src/data/global_quantiles.py`, `src/data/hover_dwell.py` | a dataset's quantile stats over all its frames; the hover anchors of perturbed demonstrations |
| `cloud/vast/vast.py`, `cloud/jobs/train_*.yaml`           | the training tasks on vast.ai                                                                 |

</details>

## Evaluation in simulation

`mahjong_lab.scripts.serve` runs a task in Isaac Lab's environment and
`lerobot-eval` from the uv environment against it over WebSocket; it writes
each episode's outcome to `outputs/eval/<task>_<time>/episodes.jsonl`, or to
`--eval-output-dir`. Evaluation seeds start at 1,000,000, apart from
recording's, and with `--stratify`, the default, every face is the target
equally often. The task is served in LeRobot's simulator conventions
([`lerobot_sim.py`](src/mahjong_lab/lerobot_sim.py)): the plugin refuses a
server that describes other ones. The options are in
[`serve.py`](src/mahjong_lab/scripts/serve.py)'s docstring.

### Locally

The [CPU image](src/mahjong_lab/README.md#previewing-a-task-in-the-browser)
serves a task on Newton MuJoCo-Warp to a policy in the uv environment; without
`--lerobot-eval`, `serve.py` waits for a `lerobot-eval` started on the host.
Newton's physics and renderer differ from what the datasets were recorded
on, so this checks a policy's plumbing, not its success rate. Two
environments take about 0.8 s a step. `--viz viser` shows the run live
([Watching an evaluation live](#watching-an-evaluation-live)).

```sh
docker run --rm -p 127.0.0.1:8765:8765 -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro \
  -v "$PWD/outputs":/workspace/outputs mahjong-newton-cpu \
  python -m mahjong_lab.scripts.serve --task tray --faces twos --num-envs 2 \
  --physics newton_mjwarp --device cpu --host 0.0.0.0 --viz viser \
  --eval-output-dir /workspace/outputs/eval/<run>
# In another terminal, on the host
PYTHONPATH=src uv run lerobot-eval --policy.path=<pretrained_model> --policy.device=mps \
  --env.discover_packages_path=mahjong_lab.lerobot_plugin --env.type=mahjong \
  --eval.batch_size=2 --eval.n_episodes=2 --output_dir=outputs/eval/<run>_policy
```

On a Mac, `--renderer mirabilis` renders the cameras with
[mirabilis](https://github.com/tc-huang/mirabilis) in place of Newton's
renderer, about 0.08 s a step. The server runs natively, in mirabilis'
environment, which has Isaac Lab but not `websockets`; `lerobot-eval` connects
as above.

```sh
uv pip install --python <mirabilis>/.venv/bin/python websockets==17.1
PYTHONPATH=src <mirabilis>/.venv/bin/python -m mahjong_lab.scripts.serve --task tray \
  --faces twos --num-envs 2 --physics newton_mjwarp --device cpu \
  --renderer mirabilis --eval-output-dir outputs/eval/<run>
```

`--mirabilis-quality high` and `mac` add soft shadows and the dome light for
a few milliseconds more a step; they are for trying out, and `mac` denoises over
frames, so a reset's first frames are noisier.

#### Watching an evaluation live

![Viser during an evaluation: the arm over the outlined target tile, with the task, preset views and the policy's two camera frames in the sidebar](assets/media/mahjong_viser_eval.webp)

The best tray model so far,
[`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr)
at `step-030000` (57/84 on PhysX;
[record, in Chinese](experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)),
on the first evaluation episode of Tray7TwosFaces in the CPU image, at
about step 220: the jaws over the target, the Two Characters. Download the
model as the record's reproduction does; the PaliGemma tokenizer must
already be in the Hub cache for `HF_HUB_OFFLINE=1`.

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
([src/mahjong_lab](src/mahjong_lab/README.md#previewing-a-task-in-the-browser));
the sidebar adds, for environment 0
([`viser_view.py`](src/mahjong_lab/viser_view.py)):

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
namespace ([recipe](../docker/isaaclab-newton-cpu/README.md#recording-the-gifs));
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

### On vast.ai

The eval job serves the task on the host and runs `lerobot-eval` against it,
several models or `n_action_steps` one after another, and copies the results
home to `outputs/eval/<name>`. It runs on a community host:

```sh
MACHINE=<machine id> cloud/vast/community.sh cloud/jobs/eval.yaml \
  PHYSICS=ovphysx REPO=<owner>/<model> REV=step-030000 NAME=<run> \
  SERVE_ARGS="--settle-steps 10"
# A Reach evaluation, with `TASK=reach`, is summarized by
uv run python -m analysis.reach_eval_summary outputs/eval/<run>/episodes.jsonl
```

<details>
<summary>Files</summary>

| File                                 | Role                                                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `src/mahjong_lab/scripts/serve.py`   | serves a task to lerobot-eval and writes `episodes.jsonl`                                                                            |
| `src/mahjong_lab/viser_view.py`      | what `--viz viser` adds to Viser: the task, preset views, the target tile marked, the policy's camera frames                         |
| `src/mahjong_lab/lerobot_plugin/`    | the task as the LeRobot environment `--env.type=mahjong` that lerobot-eval drives                                                    |
| `src/mahjong_lab/remote/`            | the WebSocket server and client between the two environments, and their wire format                                                  |
| `src/mahjong_lab/lerobot_sim.py`     | LeRobot's simulator conventions: the datasets' units, frozen ended episodes, and the plugin's check of a server against them         |
| `src/analysis/reach_eval_summary.py` | summarizes a reach evaluation's `episodes.jsonl`                                                                                     |
| `src/analysis/*_probe.py`            | offline probes of a trained policy: whether it reads its instruction, holds still, and so on; see [analysis](src/analysis/README.md) |
| `cloud/jobs/eval.yaml`               | models evaluated as a job, several models or `n_action_steps` one after another on one host                                          |

</details>

### Current models

How the ACT and pi0.5 models trained so far do in simulation; "not yet" marks what is not done. Results are successful / total episodes on seeds the training did not see, and the engine, demonstrations and steps differ per row, so compare through each record. Every task's datasets and models are in [experiments/mahjong](experiments/mahjong/README.md#datasets-and-models-by-task).

| Task                                   | ACT                                                                                                                                                                                               | pi0.5                                                                                                                                                                                                                                                                                                                                                                                   |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Mahjong-Reach1RedFaces-SO101-v1`      | not yet                                                                                                                                                                                           | not yet                                                                                                                                                                                                                                                                                                                                                                                 |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | not yet                                                                                                                                                                                           | 60/84 (71 %), 30K steps<br>[`pi05_mahjong_v1_reach07_twos_dart_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_twos_dart_30k)<br>[record](experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md)                                                                                                                                                                       |
| `Mahjong-Tray1RedFaces-SO101-v1`       | 31/50 (62 %), 200K steps<br>[`act_mahjong_v1_tray01_red_200k`](https://huggingface.co/tc-huang/act_mahjong_v1_tray01_red_200k)<br>[record](experiments/mahjong/v1_act_tray01_red_zh_hant.md)      | not yet                                                                                                                                                                                                                                                                                                                                                                                 |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | not yet                                                                                                                                                                                           | 57/84 (68 %), 30K steps<br>[`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr)<br>[record](experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)<br>with a round of DAgger, [`pi05_mahjong_v1_tray07_twos_split_dagger1`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_dagger1): 62/84 (74 %) |
| `Mahjong-Stand1RedFaces-SO101-v1`      | not yet                                                                                                                                                                                           | not yet                                                                                                                                                                                                                                                                                                                                                                                 |
| `Mahjong-Stand7TwosFaces-SO101-v1`     | not yet                                                                                                                                                                                           | not yet                                                                                                                                                                                                                                                                                                                                                                                 |
| `Mahjong-Rack1RedFaces-SO101-v1`       | 84/84 (100 %), 200K steps<br>[`act_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_rack01_red)<br>[record](experiments/mahjong/v1_act_rack01_red_zh_hant.md)               | 48/84 (57 %), 15K steps<br>[`pi05_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/pi05_mahjong_v1_rack01_red)<br>[record](experiments/mahjong/v1_pi05_rack01_red_zh_hant.md)                                                                                                                                                                                                    |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | not yet                                                                                                                                                                                           | not yet                                                                                                                                                                                                                                                                                                                                                                                 |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | 22/48 (46 %), 200K steps<br>[`act_mahjong_v1_standrack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_standrack01_red)<br>[record](experiments/mahjong/v1_act_standrack01_red_zh_hant.md) | not yet                                                                                                                                                                                                                                                                                                                                                                                 |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | not yet                                                                                                                                                                                           | 0/19, 20K steps<br>[`pi05_mahjong_v1_standrack07_twos`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_twos)<br>[record](experiments/mahjong/v1_pi05_standrack07_twos_zh_hant.md)                                                                                                                                                                                          |

## Real-robot rollout

### Hardware

| Item        | Details                                                                                                                                                          |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arms        | SO-100, one leader and one follower, both the 12 V version, with the servos' reduction gears left in. I bought them before the SO-101 came out, hence the SO-100 |
| Cameras     | a Vinmooog 1080p webcam on the gripper, and a Logitech C920 in the light box                                                                                     |
| Light box   | homemade from white PP boards, open at the front, with an Ulanzi tube light on top                                                                               |
| Workspace   | an A4 black foam pad, plus trays and a rack I designed                                                                                                           |
| 3D printing | a Bambu Lab A1 with standard PLA, for the trays, the rack and the camera mount                                                                                   |

The simulation models an SO-101; how far the real SO-100 differs is not yet
measured.

The tray and the rack print in Bambu Lab PLA Basic Black, flat on the bed, with
no supports:

| Tray                                                                                                                        | Rack                                                                                                                                             | Zero-pose jig                                                                                                                           | Wrist camera mount                                                                                                                                                                                |
| --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="assets/media/mahjong_tray_model.webp" alt="The tray: a pocket with finger reliefs in its long walls" width="200"> | <img src="assets/media/mahjong_rack7_model.webp" alt="The rack: a sloping groove with a low front lip, a back wall and an end stop" width="200"> | <img src="assets/robots/so_follower/media/zero_jig.jpg" alt="The SO-100 at its zero pose on the two stands" width="200">                |                                                                                                                                                                                                   |
| [`tray_rect_5x3mm.stl`](assets/objects/tray/tray_rect_5x3mm.stl), [`.3mf`](assets/objects/tray/tray_rect_5x3mm.3mf)         | [`rack7.stl`](assets/objects/rack/rack7.stl), seven slots                                                                                        | two stands, `zero_jig_rear.stl` and `zero_jig_front.stl`, written by [`build_zero_jig.py`](assets/robots/so_follower/build_zero_jig.py) | upstream's `Webcam_Mount_Wrist.stl`, in [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md) |
| [notes](assets/objects/tray/README.md)                                                                                      | [notes](assets/objects/rack/README.md)                                                                                                           | [notes](assets/robots/so_follower/docs/zero_pose_jig.md)                                                                                | [notes](assets/robots/so_follower/docs/wrist_camera.md)                                                                                                                                           |

### Preparation

Before the first rollout, in this order:

1. **Arm.** Hold the arm on the zero-pose jig and calibrate it so that
   LeRobot reads the simulator's angles, in place of `lerobot-calibrate`
   ([record](experiments/mahjong/real_robot_zh_hant.md#41-關節校正), Traditional Chinese only):

   ```sh
   uv run scripts/real/so_follower_home.py --port <port> --id so100_sim
   ```

2. **Scene.** Lay out the pad, tray and rack as
   `assets/scenes/mahjong/layout.json` places them in the light box. To check
   where the arm stands against the pad, touch the corners of the
   [checkerboard](experiments/mahjong/results/camera_calib/calib.io_CHECKERBOARD_297x210_8x11_20.pdf) laid on it with the fixed jaw's tip; `touch_pad.py` prints the
   move that puts the arm back:

   ```sh
   uv run scripts/real/touch_pad.py --port <port> --id so100_sim --margins-mm 45 40 28 28
   ```

3. **Cameras.** Calibrate both intrinsics once ([Camera calibration](#camera-calibration)),
   then line the real cameras up with the simulated ones
   ([scripts/real](scripts/real/README.md#comparing-the-real-cameras)):

   ```sh
   uv run scripts/real/locate_front_cam.py --camera 0 \
     --intrinsics experiments/mahjong/results/camera_calib/front_cam/intrinsics.json \
     --margins-mm 45 40 28 28
   uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
     --intrinsics experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
     --dataset <dataset> --episode 0 --frame 0
   ```

| Placing `front_cam`                                                                                                                                                                                                        | Checking `gripper_cam`, aligned                                                                                                                                                                                                                                        | Checking `gripper_cam`, not aligned                                                                                                                            |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="experiments/mahjong/results/locate_front_cam/20261010-160617_located.png" alt="locate_front_cam.py: the detected corners in red over the simulated ones in green, with the move that lines them up" width="320"> | <img src="experiments/mahjong/results/compare_camera/20261010-161515_gripper_cam_blend.png" alt="compare_camera.py: the real frame, remapped through the simulated lens, blended over the simulated frame, the jaws and the squares on top of each other" width="320"> | <img src="assets/media/mahjong_gripper_cam_misaligned.webp" alt="The same blend with the real frame shifted: the jaws and the squares show twice" width="320"> |

`locate_front_cam.py` prints how far to move and tilt the real camera so its
corners match the simulated ones. `compare_camera.py` blends the real frame,
remapped through the simulated lens, over the simulated one; aligned, the jaws
and the squares coincide. The third image is the aligned one with the real
frame shifted by hand (26 px right, 16 px down), to show what a loose mount
looks like; it is not a capture.

### Running a policy

The policies run on the real SO-100 from the computer it is plugged into, in
the uv environment; so far a Mac, on MPS.

`scripts/real/rollout_sim_lens.py` runs `lerobot-rollout` with each
camera's frames remapped into the simulated lens, and with `--sim-start`
starts every episode from the simulator's rest pose, which pi0.5 needs:

```sh
uv run scripts/real/rollout_sim_lens.py \
  --lens front_cam=experiments/mahjong/results/camera_calib/front_cam/intrinsics.json \
  --lens gripper_cam=experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json,rotate180 \
  --sim-start \
  --robot.type=so100_follower --robot.port=<port> --robot.id=so100_sim \
  --robot.cameras="{front_cam: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, gripper_cam: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, rotation: 180}}" \
  --policy.path=<checkpoint> --inference.type=sync --policy.n_action_steps=10 \
  --strategy.type=base --task="Point at the Two Dots tile." --duration=10
```

Every argument but `--lens` and `--sim-start` is `lerobot-rollout`'s; the
other options, RTC among them, are in the script's docstring. The real tests
so far, and what went wrong, are in
[experiments/mahjong](experiments/mahjong/README.md).

<details>
<summary>Files</summary>

| File                                                                                  | Role                                                                                   |
| ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `assets/robots/so_follower/build_zero_jig.py`                                         | the printed jig that holds the arm at the simulator's zero pose                        |
| `scripts/real/so_follower_zero_pose.py`, `so_follower_home.py`, `so_follower_read.py` | print the simulator's zero pose; calibrate the arm to it; read the arm's angles back   |
| `scripts/real/calibrate_camera.py`, `compare_camera.py`, `locate_front_cam.py`        | a webcam's intrinsics; the live frame over the simulated one; where `front_cam` stands |
| `scripts/real/touch_pad.py`, `hold_pose.py`                                           | where the arm stands against the pad; the arm held at a dataset frame's state          |
| `scripts/real/rollout_sim_lens.py`                                                    | the rollout                                                                            |
| `src/models/split_camera.py`, `src/data/lerobot_format.py`, `src/mahjong_lab/assets/` | what the rollout takes from `src/`: pi0.5's crops, the datasets' units, the rest pose  |
| `experiments/mahjong/real_robot_zh_hant.md`                                           | the calibration, camera and first rollout records (Traditional Chinese only)           |

</details>

## Layout

| Directory                                             | What                                                                                             |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `src/mahjong_lab/`                                    | the v1 mahjong tasks, scripted policies and recording, for Isaac Lab                             |
| `archive/v0/`                                         | v0, the first light box environment on Newton and Isaac Lab, archived and no longer run          |
| `src/mahjong_lab/remote/`, `src/data/`, `src/models/` | the LeRobot side: evaluation over WebSocket, dataset conversion, what the VLA policies are given |
| `src/analysis/`                                       | offline probes of trained policies, and evaluation summaries                                     |
| `src/vlabench/`                                       | evaluating LeRobot checkpoints on VLABench                                                       |
| `experiments/`                                        | experiment records: setup, results, cost and what went wrong; drafts not yet run in `todo/`      |
| `assets/`                                             | the arm, tiles, trays, rack and scenes as USD and STL                                            |
| `scripts/`                                            | asset builds, real-arm calibration and rollout, training wrappers                                |
| `cloud/`                                              | cloud GPUs for training, recording and evaluation, on vast.ai                                    |
| `docker/`                                             | the CPU Isaac Lab image with this project installed, for tests and plumbing checks               |
| `tests/`                                              | pytest; the tests that need Isaac Lab skip themselves outside it                                 |
