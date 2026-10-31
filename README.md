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

The local Isaac Lab environment is a CPU image with this project installed:

```sh
docker build -t isaaclab3-newton-cpu:v3.0.0 ../docker/isaaclab-newton-cpu
docker build -t mahjong-newton-cpu --build-context project=. ../docker/mahjong-newton-cpu
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu isaaclab list_envs
```

The image is based on [`docker/isaaclab-newton-cpu`](../docker/isaaclab-newton-cpu/README.md).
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
the instruction names which one:

| Task      | What the arm does                                              | Instruction                                         |
| --------- | -------------------------------------------------------------- | --------------------------------------------------- |
| Reach     | stops over the named tile                                      | `Point at the {name} tile.`                         |
| Tray      | picks the named tile up and seats it in the tray               | `Pick up the {name} tile and place it in the tray.` |
| Stand     | picks the named tile up and stands it                          | `Stand the {name} tile up.`                         |
| Rack      | puts a tile that already stands at the stand point in the rack | `Put the {name} tile in the rack.`                  |
| StandRack | stands the named tile up, then puts it in the rack             | `Put the {name} tile in the rack.`                  |

| Task      | 1 tile (Red Dragon)                                                                                      | 7 tiles (twos)                                                                                     |
| --------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Reach     |                                                                                                          | <img src="assets/media/mahjong_v1_reach07_twos.webp" alt="Reach, 7 tiles: East Wind" width="400">  |
| Tray      | <img src="assets/media/mahjong_v1_tray01_red.webp" alt="Tray, 1 tile: Red Dragon" width="400">           | <img src="assets/media/mahjong_v1_tray07_twos.webp" alt="Tray, 7 tiles: White Dragon" width="400"> |
| Stand     | <img src="assets/media/mahjong_v1_stand01_red.webp" alt="Stand, 1 tile: Red Dragon" width="400">         | <img src="assets/media/mahjong_v1_stand07_twos.webp" alt="Stand, 7 tiles: East Wind" width="400">  |
| Rack      | <img src="assets/media/mahjong_v1_rack01_red.webp" alt="Rack, 1 tile: Red Dragon" width="400">           | <img src="assets/media/mahjong_v1_rack07_twos.webp" alt="Rack, 7 tiles: East Wind" width="400">    |
| StandRack | <img src="assets/media/mahjong_v1_standrack01_red.webp" alt="StandRack, 1 tile: Red Dragon" width="400"> |                                                                                                    |

Episode 0 of each dataset in the collection: `front_cam` on the left, `gripper_cam` on the right, as the policy sees them, in real time.

The scripted demonstrations of all ten are in the Hub collection
[Mahjong v1 sim demonstrations](https://huggingface.co/collections/tc-huang-mahjong/mahjong-v1-sim-demonstrations);
the models trained on them are in
[experiments/mahjong](experiments/mahjong/README.md#datasets-and-models-by-task).
Each task's definition, success and failure are in
[tasks](src/mahjong_lab/tasks/README.md).

| Task      | Task ID                                | Tiles | Demonstrations                                                                                                                 |
| --------- | -------------------------------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------ |
| Reach     | `Mahjong-Reach1RedFaces-SO101-v1`      | 1     | none yet                                                                                                                       |
| Reach     | `Mahjong-Reach7TwosFaces-SO101-v1`     | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_reach07_twos_ovphysx_perturb_off5_mirabilis-mac)         |
| Tray      | `Mahjong-Tray1RedFaces-SO101-v1`       | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray01_red_ovphysx_detour_vary_off5_mirabilis-mac)       |
| Tray      | `Mahjong-Tray7TwosFaces-SO101-v1`      | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_mirabilis-mac)      |
| Stand     | `Mahjong-Stand1RedFaces-SO101-v1`      | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand01_red_ovphysx_detour_vary_off5_mirabilis-mac)      |
| Stand     | `Mahjong-Stand7TwosFaces-SO101-v1`     | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_mirabilis-mac)     |
| Rack      | `Mahjong-Rack1RedFaces-SO101-v1`       | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac)       |
| Rack      | `Mahjong-Rack7TwosFaces-SO101-v1`      | 7     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_rack07_twos_ovphysx_detour_vary_off5_mirabilis-mac)      |
| StandRack | `Mahjong-StandRack1RedFaces-SO101-v1`  | 1     | [Dataset](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac) |
| StandRack | `Mahjong-StandRack7TwosFaces-SO101-v1` | 7     |                                                                                                                                |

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

Save 20 to 30 views of the board; `q` calibrates and writes `intrinsics.json`
next to them. The procedure is in [scripts/real](scripts/real/README.md).
Calibrating is only needed for another camera or lens: the simulation reads
the committed values.

| A calibration view                                                                                                                                                              | Placing `front_cam`                                                                                                                                                                                                        | Checking `gripper_cam`                                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="experiments/mahjong/results/camera_calib/gripper_cam/030.png" alt="The chessboard as the gripper webcam sees it, one of the views saved for calibration" width="320"> | <img src="experiments/mahjong/results/locate_front_cam/20261010-160617_located.png" alt="locate_front_cam.py: the detected corners in red over the simulated ones in green, with the move that lines them up" width="320"> | <img src="experiments/mahjong/results/compare_camera/20261010-161515_gripper_cam_blend.png" alt="compare_camera.py: the real frame, remapped through the simulated lens, blended over the simulated frame" width="320"> |

`calibrate_camera.py` shows each view with its detected corners; `locate_front_cam.py`
prints how far to move and tilt the real `front_cam` so the corners match the
simulated ones; `compare_camera.py` blends the real frame, remapped through the
simulated lens, over the simulated frame.

Files:

| File                                                    | Role                                                            |
| ------------------------------------------------------- | --------------------------------------------------------------- |
| `scripts/real/calibrate_camera.py`                      | a webcam's intrinsics from chessboard views                     |
| `scripts/real/compare_camera.py`, `locate_front_cam.py` | the live frame over the simulated one; where `front_cam` stands |
| `assets/scenes/mahjong/layout.json`                     | the simulated lenses and the cameras' placement                 |
| `experiments/mahjong/results/camera_calib/`             | the calibrated intrinsics of both cameras                       |

## Physics acceptance

Before a scripted policy records anything, it is accepted on the physics
engine the dataset will be recorded on. The policy runs the task in many
environments and passes if all but 3 of its episodes succeed (`ACCEPT_MIN` sets the
minimum) and none pushes a tile. PhysX is the engine that counts: Newton
MuJoCo-Warp differs in contact and friction, so its runs check the code, not
the data.

Successful episodes over episodes run, one run of the accept job per task ID
with the same options. Cells stay empty until that run is done:

| Task ID                                | PhysX | Newton MuJoCo-Warp |
| -------------------------------------- | ----- | ------------------ |
| `Mahjong-Reach1RedFaces-SO101-v1`      |       |                    |
| `Mahjong-Reach7TwosFaces-SO101-v1`     |       |                    |
| `Mahjong-Tray1RedFaces-SO101-v1`       |       |                    |
| `Mahjong-Tray7TwosFaces-SO101-v1`      |       |                    |
| `Mahjong-Stand1RedFaces-SO101-v1`      |       |                    |
| `Mahjong-Stand7TwosFaces-SO101-v1`     |       |                    |
| `Mahjong-Rack1RedFaces-SO101-v1`       |       |                    |
| `Mahjong-Rack7TwosFaces-SO101-v1`      |       |                    |
| `Mahjong-StandRack1RedFaces-SO101-v1`  |       |                    |
| `Mahjong-StandRack7TwosFaces-SO101-v1` |       |                    |

Earlier runs, many on the superseded `Reach{N}` tasks, are in
[Acceptance results](src/mahjong_lab/docs/implementation.md#acceptance-results)
and each task's document.

### Locally

The CPU image of [`docker/mahjong-newton-cpu`](../docker/mahjong-newton-cpu/Dockerfile)
runs the scripted policy on Newton MuJoCo-Warp, which checks the code and
the plumbing, not the data. Build it as in
[src/mahjong_lab](src/mahjong_lab/README.md#previewing-a-task-in-the-browser),
then, from `mahjong/`:

```sh
# The tray task's policy; --pick-only judges the lifts alone, as the tile sinks through the tray on Newton
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu \
  python -m mahjong_lab.scripts.run_tray --faces twos --envs 2 --episodes 2 \
  --start-offset-deg 5 --detour --vary --pick-only --physics newton_mjwarp --device cpu
# The tests that run without Isaac Lab
uv run pytest
```

The other tasks take the same flags with their own tool: `run_reach.py`,
`run_stand.py`, and `run_rack.py --task rack` or `--task stand_rack`. Each
prints how the episodes ended and exits with 1 if one did not succeed.

### On vast.ai

The accept job runs the same tool on PhysX, on a rented GPU. Its
`RECORD_ARGS` are the record job's, so the acceptance it writes is the one
the record job looks for:

| Task ID                                | `RECORD_ARGS`                                                         |
| -------------------------------------- | --------------------------------------------------------------------- |
| `Mahjong-Reach1RedFaces-SO101-v1`      | `--num-tiles 1 --faces red --perturb --start-offset-deg 5`            |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | `--num-tiles 7 --faces twos --perturb --start-offset-deg 5`           |
| `Mahjong-Tray1RedFaces-SO101-v1`       | `--task tray --faces red --detour --vary --start-offset-deg 5`        |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | `--task tray --faces twos --detour --vary --start-offset-deg 5`       |
| `Mahjong-Stand1RedFaces-SO101-v1`      | `--task stand --faces red --detour --vary --start-offset-deg 5`       |
| `Mahjong-Stand7TwosFaces-SO101-v1`     | `--task stand --faces twos --detour --vary --start-offset-deg 5`      |
| `Mahjong-Rack1RedFaces-SO101-v1`       | `--task rack --faces red --detour --vary --start-offset-deg 5`        |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | `--task rack --faces twos --detour --vary --start-offset-deg 5`       |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | `--task stand_rack --faces red --detour --vary --start-offset-deg 5`  |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | `--task stand_rack --faces twos --detour --vary --start-offset-deg 5` |

```sh
uv run python cloud/vast/vast.py --state accept launch --commit <sha> \
  --task cloud/jobs/accept.yaml --env ACCEPT_EULA=Y \
  --env RECORD_ARGS="<RECORD_ARGS of the task>" \
  --env HUB_DATASET=tc-huang-mahjong --yes
# On a community host, with its results copied home to outputs/accept
MACHINE=<id> cloud/vast/community.sh cloud/jobs/accept.yaml \
  RECORD_ARGS="<RECORD_ARGS of the task>" HUB_DATASET=tc-huang-mahjong
```

`--env PHYSICS=newton_mjwarp` accepts on Newton instead. The code is the
`--commit`'s, so commit before launching; nothing uncommitted goes along,
and `community.sh` refuses a working tree with uncommitted changes.

The accept job writes `outputs/accept/<key>.json`: the policy, the engine,
the code's commit, the GPU and how the episodes ended. It also puts the file
in the Hub dataset's `acceptance/`. The record job looks for that file for
its own `RECORD_ARGS`, engine and code, and exits with 3 before recording
if there is none or it failed, unless `SKIP_ACCEPTANCE=1`. A StandRack
acceptance took 76 minutes on PhysX.

Smaller checks that run by themselves:

- `pytest` runs against an engine with `--physics isaacsim_physx --device cuda:0`
  in Isaac Lab's environment; the tests that need Isaac Lab skip themselves
  elsewhere.
- `python -m mahjong_lab.scripts.smoke` rests the arm at its rest pose and
  measures how far the tiles drift and how many contact constraints the engine
  uses against its limit.

Files:

| File                                           | Role                                                                                                           |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `cloud/jobs/accept.py`, `accept.yaml`          | the acceptance as a job on any platform, and its record                                                        |
| `src/mahjong_lab/scripts/run_*.py`, `smoke.py` | the scripted policy per task, and the resting arm's drift and constraint check                                 |
| `src/mahjong_lab/scripts/check_*.py`           | geometry checks of the reach, grasp, stand tile, rack and camera stand, writing `assets/scenes/mahjong/*.json` |
| `src/mahjong_lab/docs/implementation.md`       | every acceptance run, with its engine, date and cost                                                           |

## Data collection

The tasks' scripted policies record the demonstrations, on PhysX with a
GPU, as every dataset so far was. Isaac Lab's recorder writes HDF5 in
chunks, and with `--root` the uv environment converts each to a LeRobot
dataset while the next one records.

```sh
# Reach, 7 tiles of the twos faces, with the start offset and hover perturbations
python -m mahjong_lab.scripts.record --num-tiles 7 --faces twos --episodes 1000 \
  --start-offset-deg 5 --perturb --envs 20 --root dataset \
  --physics isaacsim_physx --device cuda:0
# The tray task, Tray7TwosFaces
python -m mahjong_lab.scripts.record --task tray --episodes 1000 --start-offset-deg 5 \
  --envs 20 --root dataset --physics isaacsim_physx --device cuda:0
```

The options, the public datasets and what recording costs are in
[Recording](src/mahjong_lab/docs/recording.md). On a rented GPU, record
with the accept job, then the record job ([jobs](cloud/jobs/README.md)),
which `cloud/vast/vast.py` launches, on a community host through
`cloud/vast/community.sh` ([vast](cloud/vast/README.md#running-a-job-on-a-community-host)).
`src/data/push_to_hub.py` puts a dataset on the Hugging Face Hub. On a Mac,
`--renderer mirabilis` renders the cameras with mirabilis, as for
[evaluation](#evaluation-in-simulation); MuJoCo-Warp's tray place fails, so
only the reach task records there.

Files:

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

## Training

Policies train with LeRobot in the uv environment, on a local dataset or one
from the Hub. ACT, PI0, PI0.5, SmolVLA and Multi-Task DiT go through
`scripts/train_lerobot.sh`.

```sh
# Locally
DATASET_ROOT=dataset/mahjong_v1/reach07_twos scripts/train_lerobot.sh act

# pi0.5 on a 96 GB vast.ai GPU, each checkpoint pushed to the Hub
uv run python cloud/vast/vast.py launch --commit <sha> --task cloud/jobs/train_pi05.yaml \
  --env DATASET=mahjong_v1_reach07_twos_dart \
  --env DATASET_REPO=tc-huang/mahjong_v1_reach07_twos_dart \
  --env AMP=bf16 \
  --env HUB_REPO=tc-huang/<model repo> --yes
```

The cloud tasks run on vast.ai with [`cloud/vast/vast.py`](cloud/vast/README.md).
Each run's settings, cost and results are in
[experiments/mahjong](experiments/mahjong/README.md).

Files:

| File                                                      | Role                                                                                          |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `scripts/train_lerobot.sh`                                | lerobot-train with this project's presets for ACT, PI0, PI0.5, SmolVLA and Multi-Task DiT     |
| `scripts/lerobot_train_mahjong.py`                        | split-camera checkpoint support and MPS training fixes; bf16 uses LeRobot's native option     |
| `src/models/split_camera.py`                              | the preprocessor step that shows pi0.5 `front_cam` as two crops                               |
| `src/data/global_quantiles.py`, `src/data/hover_dwell.py` | a dataset's quantile stats over all its frames; the hover anchors of perturbed demonstrations |
| `cloud/vast/vast.py`, `cloud/jobs/train_*.yaml`           | the training tasks on vast.ai                                                                 |

## Evaluation in simulation

`mahjong_lab.scripts.serve` runs a task in Isaac Lab's environment and
`lerobot-eval` from the uv environment against it over WebSocket; it starts
`lerobot-eval` itself and writes each episode's outcome to
`outputs/eval/<task>_<time>/episodes.jsonl`, or to `--eval-output-dir`.

```sh
# Reach, on a GPU pod: 7 tiles, 42 environments, 126 episodes
python -m mahjong_lab.scripts.serve --num-tiles 7 --num-envs 42 \
  --lerobot-eval <pretrained_model> --n-episodes 126 \
  --physics isaacsim_physx --device cuda:0
# The tray task with the lone red dragon
python -m mahjong_lab.scripts.serve --task tray --faces red --num-envs 25 \
  --lerobot-eval <pretrained_model> --n-episodes 100 \
  --physics isaacsim_physx --device cuda:0

uv run python -m analysis.reach_eval_summary outputs/eval/<run>/episodes.jsonl
```

Evaluation seeds start at 1,000,000, apart from recording's, and with
`--stratify`, the default, every face is the target equally often. The
options are in [`serve.py`](src/mahjong_lab/scripts/serve.py)'s docstring. A
model can also be evaluated by the eval job (`cloud/jobs/eval.yaml`), on a
vast.ai community host through `cloud/vast/community.sh`
([vast](cloud/vast/README.md#running-a-job-on-a-community-host)).

The task is served in LeRobot's conventions, as its simulator server
([huggingface/lerobot#4888](https://github.com/huggingface/lerobot/pull/4888))
serves a simulator: the joints observed and commanded in the SO-101
datasets' units, and an ended episode frozen until the batch resets
([`lerobot_sim.py`](src/mahjong_lab/lerobot_sim.py)). Before the rollout,
the plugin refuses a server that describes other conventions, such as one
from before them, which took radians.

On this machine, the CPU image
([src/mahjong_lab](src/mahjong_lab/README.md#previewing-a-task-in-the-browser))
serves a task to a policy in the uv environment: without `--lerobot-eval`,
`serve.py` waits for a `lerobot-eval` started on the host. MuJoCo-Warp and
Newton's renderer differ from the PhysX and RTX every dataset so far was
recorded on, so this checks a policy's plumbing, not its success rate; two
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

On a Mac, [mirabilis](https://github.com/tc-huang/mirabilis) can render the
cameras instead, with Metal's ray tracing: `--renderer mirabilis`. In its
default quality, `newton`, its frames are Newton's renderer's to the pixel,
and two environments take about 0.08 s a step instead of 0.8, rendering
having taken nine tenths of it. The physics is still MuJoCo-Warp, so this
too checks the plumbing only. The server runs natively, in mirabilis'
environment, which has Isaac Lab but not `websockets` (a `uv sync` there
removes it again); `lerobot-eval` connects as above.

```sh
uv pip install --python <mirabilis>/.venv/bin/python websockets==17.1
PYTHONPATH=src <mirabilis>/.venv/bin/python -m mahjong_lab.scripts.serve --task tray \
  --faces twos --num-envs 2 --physics newton_mjwarp --device cpu \
  --renderer mirabilis --eval-output-dir outputs/eval/<run>
```

`--mirabilis-quality high` and `mac` are for trying out. Both add soft
shadows, the dome light and the USD materials, for about 15 and 8 ms more
rendering a step than `newton` with two environments; how near that brings
the frames to the RTX ones the policies were trained on is not yet
measured. `mac` denoises and upscales over frames, so each frame depends
on the ones before, and a reset's first frames are noisier.

### Watching an evaluation live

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

Files:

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

## Hardware

| Item        | Details                                                                                                                                                          |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arms        | SO-100, one leader and one follower, both the 12 V version, with the servos' reduction gears left in. I bought them before the SO-101 came out, hence the SO-100 |
| Cameras     | a Vinmooog 1080p webcam on the gripper, and a Logitech C920 in the light box                                                                                     |
| Light box   | homemade from white PP boards, open at the front, with an Ulanzi tube light on top                                                                               |
| Workspace   | an A4 black foam pad, plus trays and a rack I designed                                                                                                           |
| 3D printing | a Bambu Lab A1 with standard PLA, for the trays, the rack and the camera mount                                                                                   |

The simulation models an SO-101; how far the real SO-100 differs is not yet
measured.

## Real-robot rollout

The policies run on the real SO-100 from the computer it is plugged into,
in the uv environment; so far a Mac, on MPS. Before the first rollout:

1. Calibrate the arm so that LeRobot reads the simulator's angles, with the
   arm on the zero jig, in place of `lerobot-calibrate`:
   `uv run scripts/real/so_follower_home.py --port <port> --id so100_sim`
   ([experiments/mahjong](experiments/mahjong/real_robot_zh_hant.md#41-關節校正), Traditional Chinese only).
2. Calibrate both cameras' intrinsics and set `front_cam` where the
   simulated one stands ([scripts/real](scripts/real/README.md#comparing-the-real-cameras)).

`scripts/real/rollout_sim_lens.py` then runs `lerobot-rollout` with each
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

Files:

| File                                                                                  | Role                                                                                   |
| ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `assets/robots/so_follower/build_zero_jig.py`                                         | the printed jig that holds the arm at the simulator's zero pose                        |
| `scripts/real/so_follower_zero_pose.py`, `so_follower_home.py`, `so_follower_read.py` | print the simulator's zero pose; calibrate the arm to it; read the arm's angles back   |
| `scripts/real/calibrate_camera.py`, `compare_camera.py`, `locate_front_cam.py`        | a webcam's intrinsics; the live frame over the simulated one; where `front_cam` stands |
| `scripts/real/touch_pad.py`, `hold_pose.py`                                           | where the arm stands against the pad; the arm held at a dataset frame's state          |
| `scripts/real/rollout_sim_lens.py`                                                    | the rollout                                                                            |
| `src/models/split_camera.py`, `src/data/lerobot_format.py`, `src/mahjong_lab/assets/` | what the rollout takes from `src/`: pi0.5's crops, the datasets' units, the rest pose  |
| `experiments/mahjong/real_robot_zh_hant.md`                                           | the calibration, camera and first rollout records (Traditional Chinese only)           |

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
| `tests/`                                              | pytest; the tests that need Isaac Lab skip themselves outside it                                 |

The Isaac Lab images and the Isaac Lab task on RunPod that the courses share
stay outside, in [`../docker`](../docker) and [`../skypilot/isaac`](../skypilot/isaac).
