# mahjong-lab

English | [繁體中文](README_zh_hant.md)

[![test](https://github.com/tc-huang/mahjong-lab/actions/workflows/test.yml/badge.svg)](https://github.com/tc-huang/mahjong-lab/actions/workflows/test.yml)

**An SO-100 arm, trained only on simulated demonstrations, picks the named
one of seven similar mahjong tiles and seats it in a tray with about 3 mm to
spare on each side.**

This repository is that project: the
tasks built in Isaac Lab, demonstrations recorded by scripted policies, ACT,
SmolVLA and pi0.5 trained on them with LeRobot, and the best checkpoint run on
a real SO-100. Most of the work went into finding out why a policy fails and
testing each fix against the one before it; the
[experiment records](experiments/mahjong/README.md) keep every run,
the failed ones and their cost included.

|                                                Reach7TwosFaces: point at the named tile                                                 |                                             Tray1RedFaces: seat the red dragon in the tray                                              |                                                      Tray7TwosFaces: seat the named tile in the tray                                                       |
| :-------------------------------------------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------: |
| ![The arm points at the East Wind tile among seven tiles, through front_cam and gripper_cam](assets/media/mahjong_v1_reach07_twos.webp) | ![The arm picks up the Red Dragon and seats it in the tray, through front_cam and gripper_cam](assets/media/mahjong_v1_tray01_red.webp) | ![The arm picks the White Dragon out of seven tiles and seats it in the tray, through front_cam and gripper_cam](assets/media/mahjong_v1_tray07_twos.webp) |

<sub>Scripted demonstrations, episode 0 of the datasets in the Hugging Face
collection [Mahjong v1 sim demonstrations](https://huggingface.co/collections/tc-huang-mahjong/mahjong-v1-sim-demonstrations):
`front_cam` on the left and `gripper_cam` on the right, as the policy sees them,
in real time. The tile artwork is CC BY-SA
4.0 ([attribution](assets/objects/mahjong/ARTWORK_NOTICE.md)). The
real-arm rollouts, failures included, are public as well:
[the 13 episodes of the best tray model](https://huggingface.co/spaces/lerobot/visualize_dataset?path=tc-huang/eval_real_mahjong_v1_tray07_twos_vary_nodr_n10).</sub>

## Results

Successes over episodes, with Wilson 95 % intervals. Simulation is closed
loop in Isaac Lab (PhysX, RTX rendering) on layouts training never saw.

| Task                                                    | Policy | Simulation                 | Real SO-100              |
| ------------------------------------------------------- | ------ | -------------------------- | ------------------------ |
| Reach7TwosFaces: point at the named one of 7 tiles      | pi0.5  | 60/84 (71 %, 61 to 80 %)   |                          |
| Tray1RedFaces: seat a lone red dragon in the tray       | ACT    | 31/50 (62 %, 48 to 74 %)   |                          |
| Tray7TwosFaces: pick the named one of 7, seat it        | pi0.5  | 57/84 (68 %, 57 to 77 %)   | 10/13 (77 %, 50 to 92 %) |
| Rack1RedFaces: put a standing red dragon in the rack    | ACT    | 84/84 (100 %, 96 to 100 %) |                          |
| StandRack1RedFaces: stand a lying tile up, then rack it | ACT    | 22/48 (46 %, 33 to 60 %)   |                          |
| StandRack7TwosFaces: the same, the named one of 7       | pi0.5  | 0/19, open                 |                          |

What these numbers do not yet show:

- Each comes from one training run; a second evaluation of the same model on
  the same layouts can differ by 3 or 4 episodes.
- The real-arm 10/13 is one target, the Two Dots, among seven tiles placed by
  hand in a different layout each episode, with each episode started from the
  simulator's start pose (`--sim-start`).

## What I found

1. **A start pose a few degrees off makes pi0.5 ignore the instruction.**
   pi0.5 writes the joint state into its prompt in 256 bins, and every
   simulated episode started from the same pose. On the real arm, 0.3 to 4.2°
   off, all 7 instructions predicted the same endpoint; swapping in the exact
   simulated state brought the instruction back, on the same real images.
   Recording with a 5° start offset and hover pushes took the shared faces
   under a 5° offset from 19/90 to 69/90.
   ([first real test](experiments/mahjong/v1_pi05_real_first_test_zh_hant.md),
   [twos data](experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md))
2. **Pauses in the demonstrations make the policy hover.** Every scripted move
   starts and ends at rest, so the 50-step chunks plan the descent after
   step 10, and replanning every 10 steps postpones it again each time.
   Closed-loop traces show that whether to descend depends almost only on the
   joint state, unchanged with the cameras blacked out; demonstrations that
   keep moving gave the first successes,
   22/84.
   ([hover push data](experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md),
   [DAgger model on the real arm](experiments/mahjong/v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md))
3. **Reading the tile is the bottleneck, down to the strokes.** A tile is
   about 18 pixels wide in pi0.5's 224 × 224 input, and the characters'
   numerals are right about as often as chance among three. Showing
   `front_cam` as two 224 crops, with 15K more training steps, cut wrong-tile
   grasps from 30 episodes to 5.
   ([what was learned](experiments/mahjong/README.md#what-was-learned))
4. **Bugs in the tools look like a bad policy.** LeRobot 0.6.1 averages
   per-episode quantiles, which clipped 20 to 30 % of the states at the
   edges; RTX showed the previous episode in the first frame; streaming video
   encoding dropped frames on a busy CPU. Each record shows how it was traced.
   ([quantile statistics](experiments/mahjong/v1_lerobot_quantile_stats_zh_hant.md))

The detailed records are in Traditional Chinese, each starting with its
conclusions; [the experiments page](experiments/mahjong/README.md)
summarizes them in English.

## Upstream contributions

From this project, merged into LeRobot:

- [huggingface/lerobot#5023](https://github.com/huggingface/lerobot/pull/5023):
  an opt-in fused Adam/AdamW flag; pi0.5 full fine-tuning takes 15.6 % less
  time per step.
- [huggingface/lerobot#5022](https://github.com/huggingface/lerobot/pull/5022):
  `VLABenchEnv` sent the task name, such as `select_fruit`, to the policy in
  place of VLABench's instruction.

| To read                                                                         | Where                                                                                    |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| the tasks, their scenes, scripted policies and recording                        | [src/mahjong_lab](src/mahjong_lab/README.md)                                             |
| every experiment, its result and cost, and why the tile faces are the hard part | [experiments/mahjong](experiments/mahjong/README.md)                                     |
| the datasets and models on the Hub, by task                                     | [datasets and models by task](experiments/mahjong/README.md#datasets-and-models-by-task) |
| the official pi0.5 on VLABench's mahjong tasks                                  | [experiments/vlabench](experiments/vlabench/README.md)                                   |
| the arms, cameras and light box                                                 | [hardware](#hardware)                                                                    |
| installing, recording, training and evaluating                                  | [Installation](#installation)                                                            |

## Workflow

Acceptance → recording → training → evaluation → real robot. Each step's
output is the next one's input:

| Step                                                  | What                                                                              | Output                                         | Where                                         |
| ----------------------------------------------------- | --------------------------------------------------------------------------------- | ---------------------------------------------- | --------------------------------------------- |
| [Physics acceptance](#physics-acceptance)             | the scripted policy runs the task on the engine to record on, to see it is steady | a JSON file in `outputs/accept/`               | locally on Newton as a check; vast.ai ovphysx |
| [Data collection](#data-collection)                   | record HDF5, convert it to a LeRobot dataset                                      | the dataset on the Hub                         | a Mac (ovphysx) or vast.ai                    |
| [Training](#training)                                 | train ACT, pi0.5 and others on the dataset                                        | the `step-<n>` checkpoints of a Hub model repo | locally on CPU or MPS; vast.ai                |
| [Evaluation in simulation](#evaluation-in-simulation) | `lerobot-eval` runs a checkpoint in simulation                                    | `episodes.jsonl`, the successful episodes      | locally on Newton; vast.ai                    |
| [Real-robot rollout](#real-robot-rollout)             | run a checkpoint on the real arm                                                  | the real-arm results                           | the computer the arm is plugged into          |

## Installation

What you need:

- uv. `uv sync` prepares Python 3.12, which `pyproject.toml` pins as `>=3.12,<3.13`.
- Docker, to build the local Newton CPU image. [`docker/Dockerfile`](docker/Dockerfile) is made for linux/arm64 hosts without CUDA, such as an Apple Silicon Mac; other platforms are not verified.
- macOS, to record locally: the local way in [Data collection](#data-collection) uses the macOS `ovphysx` runtime and mirabilis, which renders with Metal.
- No local GPU: the GPU work goes to the vast.ai jobs.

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
[`docker/isaaclab-newton-cpu`](https://github.com/tc-huang/isaac-lab-notes/blob/main/docker/isaaclab-newton-cpu/README.md), copied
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

Last verified on 2026-10-31: the version is what the `v3.0.0` CPU image
imports, and the `numpy` bound is the same in LeRobot's `pyproject.toml` at the
pinned commit and on its `main`.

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

## Current models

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

## Running jobs on vast.ai

Acceptance, recording, training and evaluation each have a vast.ai job, all started with the same `vast.py`; a job's own environment variables are in the vast.ai part of its section.

### Setup

Two tokens are needed; `vast.py` reads them from the shell, then from the repository root's `.env` (the SSH key and the rest are in [cloud/vast](cloud/vast/README.md#setup)):

- The vast.ai API key, in `~/.config/vastai/vast_api_key`, where `vastai set api-key` writes it.
- `HF_TOKEN`: reads and writes the Hub's datasets and models; for PI0 and PI0.5 the account must also have accepted the `google/paligemma-3b-pt-224` license.

### The host's environment

The host is prepared after it is rented; there is no image built ahead:

1. The container runs `vast.py`'s public base image `vastai/base-image:cuda-12.8.1-auto`, with `NVIDIA_DRIVER_CAPABILITIES=all` so the host exposes the graphics libraries RTX rendering uses.
2. The code of `--commit` is uploaded, `HEAD` if none is given; a working tree with uncommitted changes is refused, so commit before launching.
3. `cloud/jobs/setup_lab.sh` adds the system libraries Kit loads, checks that the NVIDIA driver is no older than `MIN_DRIVER` (580.95.05), installs uv and the arm's meshes, and puts Isaac Lab at the commit `ISAACLAB_REF`. `PHYSICS=ovphysx` runs no Kit, so Isaac Sim is not installed.

`vast.py` filters hosts by `MIN_DRIVER` before renting, and setup checks again on the host. The GPU needs RT cores (A40, L40, RTX 4090, RTX 5090, the RTX PRO series; A100 and H100 do not have them). By default it rents hosts in a verified data center; `--community` relaxes that, at about half the price, but the host's owner can see what the machine holds, so no secret goes there and the job is started with `cloud/vast/community.sh` (see [Evaluation in simulation](#evaluation-in-simulation)).

### Launching

```sh
uv run python cloud/vast/vast.py --state <name> launch \
  --gpus <GPU> ... --max-hours <hours> \
  --task cloud/jobs/<job>.yaml --env KEY=VALUE --yes
```

| Part                  | Meaning                                                                                                   | Can be                                                                                                                |
| --------------------- | --------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `--state <name>`      | this rental's record, in `outputs/vast/<name>.json`; one name per job so they do not overwrite each other | any name; by convention `accept` for acceptance, `rec` for recording, `train` for training                            |
| `launch`              | rent a host, upload the code and start the job                                                            | `finish --repo <owner>/<model>` (training; see [Training](#training)), `status`, `logs`, `offers`                     |
| `--gpus <GPU> ...`    | the GPUs to rent from, the cheapest offer first; required, so no expensive card is rented by default      | names in `vast.py`'s `GPU_NAMES` (RT cores, 24 GB or more); pi0.5 training needs `"RTX PRO 6000 S" "RTX PRO 6000 WS"` |
| `--max-hours <hours>` | when the watchdog stops the machine, so one left running does not keep billing; required                  | the job's time and a margin; see [cloud/vast](cloud/vast/README.md#time-and-cost)                                     |
| `--commit <sha>`      | the code the host runs                                                                                    | any committed version; `HEAD` if not given                                                                            |
| `--task`              | the job to run                                                                                            | `accept.yaml`, `record.yaml`, `train_act.yaml`, `train_pi05.yaml`, `eval.yaml`, `dagger.yaml` under `cloud/jobs/`     |
| `--env KEY=VALUE`     | an environment variable for the job, repeatable                                                           | each job's are in its section's table                                                                                 |
| `--yes`               | actually rent the host                                                                                    | leave out for a dry run, which writes the scripts it would upload to `outputs/vast/preview_*`                         |

The other flags (`--max-dph`, `--disk` and more) are in `vast.py launch --help`; what each job takes in time and money is in [cloud/vast](cloud/vast/README.md#time-and-cost).

## Physics acceptance

A task's scripted policy is accepted before it records, on the engine that will record it: it runs several episodes in each of several environments, to see whether it is steady enough.

It passes only if both hold:

1. The successful episodes are at least the total minus 3. The default is 16 environments × 8 episodes, 128 in all, so at least 125 must succeed (the threshold is `ACCEPT_MIN`'s default).
2. No episode pushes a tile other than the target.

The reach task is the exception: its tool does not tally successes, and it passes if the program ends normally (exit code 0). The local `run_*` tools are stricter: every episode must succeed, or they exit with 1.

|        | Locally                                        | On vast.ai                                                       |
| ------ | ---------------------------------------------- | ---------------------------------------------------------------- |
| Engine | Newton MuJoCo-Warp, on CPU                     | `ovphysx` (or `isaacsim_physx`), the engine that records         |
| Use    | checks the code and the plumbing, not the data | the real acceptance; the record job records only after it passed |
| Size   | your choice, e.g. 2 environments × 2 episodes  | 16 environments × 8 episodes by default                          |
| Result | printed; exits with 1 if an episode failed     | a JSON file in `outputs/accept/`                                 |

What is accepted is a set of policy options (`--faces`, `--detour`, `--vary` and so on): locally they go to a `run_*` tool, on vast.ai in `RECORD_ARGS`, written as the record job's are, so acceptance and recording use the same set. The options each task has are in [policy options](src/mahjong_lab/README.md#policy-options).

### Locally

The CPU image of [`docker/Dockerfile`](docker/Dockerfile) (built in [Installation](#installation)) runs the policy on CPU, on Newton MuJoCo-Warp. Newton's contact differs from the engine that records; the tray task judges only the lifts on Newton, why is in [Tasks](src/mahjong_lab/tasks/README.md#tray).

```sh
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu \
  python -m mahjong_lab.scripts.run_tray --faces twos --envs 2 --episodes 2 \
  --start-offset-deg 5 --detour --vary --physics newton_mjwarp
```

| Part                   | Meaning                                                                      | Can be                                                                                       |
| ---------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `run_tray`             | the task to accept                                                           | the other tasks' tools are in the [policy options](src/mahjong_lab/README.md#policy-options) |
| `--envs`, `--episodes` | parallel environments, and episodes run in each (their product is the total) | any positive integer                                                                         |
| `--physics`            | the physics engine                                                           | `newton_mjwarp` (default; the CPU image uses it), `isaacsim_physx`, `ovphysx`                |

### On vast.ai

The accept job runs the same tool on a rented GPU. How to launch and the tokens are in [Running jobs on vast.ai](#running-jobs-on-vastai).

```sh
uv run python cloud/vast/vast.py --state accept launch --gpus "RTX 4090" --max-hours 1.5 \
  --task cloud/jobs/accept.yaml --env ACCEPT_EULA=Y --env PHYSICS=ovphysx \
  --env RECORD_ARGS="--task tray --faces twos --detour --vary --start-offset-deg 5" --yes
```

| Variable                                | Meaning                                                                              | Can be                                                                                                                                                                     |
| --------------------------------------- | ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ACCEPT_EULA=Y`                         | accept the NVIDIA Isaac Sim license terms                                            | only `Y`                                                                                                                                                                   |
| `PHYSICS=ovphysx`                       | the engine to accept on, the same as the recording's                                 | `ovphysx`, `isaacsim_physx`                                                                                                                                                |
| `RECORD_ARGS`                           | the policy to accept, the [policy options](src/mahjong_lab/README.md#policy-options) | Reach: `--faces <red\|twos> --perturb --start-offset-deg 5`; the others: `--task <tray\|stand\|rack\|stand_rack> --faces <red\|twos> --detour --vary --start-offset-deg 5` |
| `ENVS`, `EPISODES` (not in the command) | environments, and episodes run in each                                               | 16 and 8 by default                                                                                                                                                        |

The job writes `outputs/accept/<task>_<faces>_<physics>.json`: the policy, the engine, the code's commit, the GPU and how the episodes ended; the result is also in the log.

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

The `record` options are given directly locally, and inside `RECORD_ARGS` on
vast.ai. `--faces`, `--detour`, `--vary`, `--start-offset-deg`, `--perturb`
and `--start-still` mean what they do in the [policy options of Physics acceptance](src/mahjong_lab/README.md#policy-options),
whose table says which tasks have which.

| Option          | Meaning                                                                                        | Can be                                                                  |
| --------------- | ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `--task`        | the task to record                                                                             | `reach` (default; add `--faces`), `tray`, `stand`, `rack`, `stand_rack` |
| `--episodes`    | the successful episodes to hold (required)                                                     | any positive integer                                                    |
| `--chunk`       | successful episodes per chunk; a chunk is one HDF5 file, and conversion and upload go by chunk | 100 by default                                                          |
| `--envs`        | environments simulated at once                                                                 | 4 by default                                                            |
| `--skip-frames` | frames dropped at each episode's start when converting to LeRobot                              | 0 by default; `--start-still` needs it                                  |
| `--root`        | the directory for the LeRobot datasets; without it only HDF5 is written and nothing converts   | any directory                                                           |

### Locally

On a Mac, ovphysx simulates on the CPU and [mirabilis](https://github.com/tc-huang/mirabilis)
renders the cameras with Metal's ray tracing; the datasets of the Hub
collection were recorded so, about 900 tray episodes an hour on an M5 Max.
From the repository root, with the Python of an Isaac Lab that has the macOS
`ovphysx` runtime, and mirabilis' `mirabilis` and `isaaclab_mirabilis`
packages on `PYTHONPATH`:

```sh
PYTHONPATH=src:<mirabilis packages> <isaaclab python> -m mahjong_lab.scripts.record \
  --physics ovphysx --renderer mirabilis --mirabilis-quality mac \
  --vcodec h264_videotoolbox --task tray --faces twos --detour --vary \
  --start-offset-deg 5 --skip-frames 10 --workers 2 --envs 8 --chunk 16 \
  --episodes 1000 --root dataset
```

The parts only a local run has:

| Part                                  | Meaning                                                                             | Can be                                            |
| ------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------- |
| `PYTHONPATH=src:<mirabilis packages>` | lets Python find `mahjong_lab` and mirabilis' two packages                          | as written                                        |
| `<isaaclab python>`                   | the Python of an Isaac Lab that has the macOS `ovphysx` runtime                     | your path                                         |
| `--physics ovphysx`                   | the physics engine (required, no default)                                           | `newton_mjwarp`, `isaacsim_physx`, `ovphysx`      |
| `--renderer mirabilis`                | what renders the cameras                                                            | `engine` (default, the engine's own), `mirabilis` |
| `--mirabilis-quality mac`             | mirabilis' quality                                                                  | `newton` (default), `high`, `mac`                 |
| `--vcodec h264_videotoolbox`          | the videos' encoder                                                                 | LeRobot's default, `libsvtav1`, if not given      |
| `--workers 2`                         | processes recording chunks at once, each with `--envs` environments; needs `--root` | 1 by default                                      |

`src/data/push_to_hub.py` puts the dataset on the Hugging Face Hub.

### On vast.ai

The record job checks the dataset and pushes it to the Hub as it records, and
resumes after a crash:

```sh
uv run python cloud/vast/vast.py --state rec launch --gpus "RTX 4090" --max-hours 3 \
  --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y --env PHYSICS=ovphysx \
  --env RECORD_ARGS="--task tray --faces twos --detour --vary --start-offset-deg 5 \
    --episodes 1000 --chunk 25 --envs 16 --skip-frames 10 --root dataset" \
  --env HUB_DATASET=tc-huang-mahjong --yes
```

The record job's environment variables; `vast.py`'s parts are in
[Running jobs on vast.ai](#running-jobs-on-vastai):

| Variable                       | Meaning                                                                                    | Can be                           |
| ------------------------------ | ------------------------------------------------------------------------------------------ | -------------------------------- |
| `ACCEPT_EULA=Y`                | accept the NVIDIA Isaac Sim license terms                                                  | only `Y`                         |
| `PHYSICS=ovphysx`              | the engine to record on, a local run's `--physics`; the same as the acceptance's           | `ovphysx`, `isaacsim_physx`      |
| `RECORD_ARGS`                  | the options of the table above                                                             | see the table above              |
| `HUB_DATASET=tc-huang-mahjong` | the Hub account the dataset is pushed to; its name follows `RECORD_ARGS` and `PHYSICS` too | your Hub account or organization |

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

The parameters, side by side:

| Parameter           | Locally                                                                                       | On vast.ai                                                                                                                   |
| ------------------- | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Dataset             | `DATASET_ROOT=dataset/<dataset>`: a local LeRobot dataset directory                           | `DATASET_REPO=<owner>/<dataset>`: downloaded from the Hub                                                                    |
| Policy              | the name last in the command: `act`, `pi0`, `pi05`, `smolvla`, `multi_task_dit`               | the `--task` yaml: `train_act.yaml`, `train_pi05.yaml`                                                                       |
| Precision           | `AMP=bf16`: LeRobot's native bf16 autocast and fused AdamW; the policy's default if not given | as locally                                                                                                                   |
| Output              | `OUTPUT_DIR`: `outputs/lerobot/<JOB_NAME>` by default, which must not exist yet               | `HUB_REPO=<owner>/<model>`: each checkpoint goes to the branch `step-<n>`; the name is `<policy>_<dataset name>[_<variant>]` |
| Other training args | after the policy name, overriding the presets                                                 | `TRAIN_ARGS`                                                                                                                 |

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
uv run python cloud/vast/vast.py --state train launch \
  --gpus "RTX PRO 6000 S" "RTX PRO 6000 WS" --max-hours 8 \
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

The parameters, side by side; locally they are the options of `serve` and
`lerobot-eval`, on vast.ai the eval job's environment variables:

| Parameter                      | Locally                                                                                                                               | On vast.ai                                                                                                          |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Task                           | `serve --task`                                                                                                                        | `TASK` (`tray` by default)                                                                                          |
| Faces                          | `serve --faces`                                                                                                                       | `FACES` (`twos` by default)                                                                                         |
| Environments                   | `serve --num-envs`, the same as `lerobot-eval --eval.batch_size`                                                                      | `ENVS` (14 by default)                                                                                              |
| Episodes                       | `lerobot-eval --eval.n_episodes`                                                                                                      | `EPISODES` (84 by default)                                                                                          |
| Model                          | `lerobot-eval --policy.path=<pretrained_model>`                                                                                       | `REPO=<owner>/<model>` and `REV=step-030000`; `REPO` may list `REPO@REV` models, comma-separated, evaluated in turn |
| Steps run of each action chunk | `lerobot-eval --policy.n_action_steps`                                                                                                | `N_ACTION_STEPS` (10 by default); may list numbers, comma-separated, evaluated in turn                              |
| Engine                         | `serve --physics`                                                                                                                     | `PHYSICS` (`isaacsim_physx` by default)                                                                             |
| Start offset                   | `serve --start-offset-deg` (0 by default)                                                                                             | fixed at 5 degrees                                                                                                  |
| Other `serve` options          | straight after `serve`, e.g. `--settle-steps 10`: hold the arms still for 10 steps after a reset, past the last episode's ghost tiles | `SERVE_ARGS="--settle-steps 10"`                                                                                    |
| Where the results go           | `serve --eval-output-dir` and `lerobot-eval --output_dir`                                                                             | `NAME`: written to `outputs/eval/<NAME>`                                                                            |

### Locally

The [CPU image](src/mahjong_lab/README.md#previewing-a-task-in-the-browser)
serves a task on Newton MuJoCo-Warp to a policy in the uv environment; without
`--lerobot-eval`, `serve.py` waits for a `lerobot-eval` started on the host.
Newton's physics and renderer differ from what the datasets were recorded
on, so this checks a policy's plumbing, not its success rate. Two
environments take about 0.8 s a step. `--viz viser` shows the run live
([Watching an evaluation live](src/mahjong_lab/README.md#watching-an-evaluation-live)).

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

The parts only a local run has:

| Part                                                                            | Meaning                                                                  | Can be                      |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | --------------------------- |
| `-p 127.0.0.1:8765:8765`                                                        | opens `serve`'s WebSocket port to `lerobot-eval` on the host             | as written                  |
| `-p 127.0.0.1:8080:8080`                                                        | Viser's web port                                                         | leave out without `--viz`   |
| `-v "$PWD":/workspace:ro`, `-v "$PWD/outputs":/workspace/outputs`               | the code mounted read-only, the results written to the host's `outputs/` | as written                  |
| `--physics newton_mjwarp --device cpu`                                          | the CPU image's engine and device                                        | as written                  |
| `--host 0.0.0.0`                                                                | lets `lerobot-eval` outside the container connect                        | `127.0.0.1` by default      |
| `--viz viser`                                                                   | a 3D view at `http://localhost:8080`                                     | without it there is no view |
| `--env.discover_packages_path=mahjong_lab.lerobot_plugin`, `--env.type=mahjong` | have `lerobot-eval` load and use this project's environment              | as written                  |
| `--policy.device=mps`                                                           | where the policy runs                                                    | `cpu`, `mps`, `cuda`        |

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

The parts that differ from a local run; `REPO`, `REV`, `NAME`, `PHYSICS` and
`SERVE_ARGS` are in the table above:

| Part                          | Meaning                                                                                              | Can be                                                                          |
| ----------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `MACHINE=<machine id>`        | the vast.ai community host to rent                                                                   | or `OFFER=<offer id>`                                                           |
| `cloud/vast/community.sh`     | runs the job on a community host that holds no secret, copies the results home and destroys the host | for `vast.py`'s own flow see [Running jobs on vast.ai](#running-jobs-on-vastai) |
| `cloud/jobs/eval.yaml`        | the job to run                                                                                       | `dagger.yaml` and the other jobs under `cloud/jobs/`                            |
| `analysis.reach_eval_summary` | summarizes a Reach evaluation's `episodes.jsonl`                                                     | only `TASK=reach` needs it                                                      |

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

```text
mahjong-lab/
├── src/
│   ├── mahjong_lab/   the v1 mahjong tasks, scripted policies and recording, for Isaac Lab
│   │   └── remote/    the WebSocket server, client and wire format of evaluation
│   ├── data/          dataset conversion
│   ├── models/        what the VLA policies are given
│   ├── analysis/      offline probes of trained policies, and evaluation summaries
│   └── vlabench/      evaluating LeRobot checkpoints on VLABench
├── archive/v0/        v0, the first light box environment, archived and no longer run
├── experiments/       experiment records; drafts not yet run in todo/
├── assets/            the arm, tiles, trays, rack and scenes as USD and STL
├── scripts/           asset builds, real-arm calibration and rollout, training wrappers
├── cloud/             cloud GPUs for training, recording and evaluation, on vast.ai
├── docker/            the CPU Isaac Lab image with this project installed
└── tests/             pytest; the tests that need Isaac Lab skip themselves outside it
```

## Where this came from

This repository was split out of
[hands-on-robot-learning](https://github.com/tc-huang/hands-on-robot-learning) on 2026-11-01, history included.
The commit hashes written in the experiment records, and in the Hub cards of
the datasets and models made before the split, are commits of that repository.

## Compute

Day-to-day work runs on a MacBook Pro (M5 Max, 128 GB of memory): code, 3D
assets, data, the real arm, and inference for policies that do not need CUDA.
With no NVIDIA GPU, simulation there runs on the CPU, slowly but enough to
try an idea. Training and high-quality rendering run on cloud GPUs rented
through SkyPilot, which picks a cheap machine within a price cap and deletes
it once idle, so nothing keeps billing.

## License

- The code is under the [Apache License 2.0](LICENSE).
- The mahjong tile artwork is adapted from Cangjie6's
  [Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg)
  under CC BY-SA 4.0, and the adapted artwork and files derived from it stay
  under CC BY-SA 4.0; see [ARTWORK_NOTICE.md](assets/objects/mahjong/ARTWORK_NOTICE.md).
  The datasets on the Hugging Face Hub, which render it, are CC BY-SA 4.0
  too.
- The SO-100 and SO-101 models come from TheRobotStudio's SO-ARM100 and
  newton-assets (Apache-2.0); they are downloaded by
  `assets/robots/so_follower/fetch_so_arm.py` and not redistributed
  here.
- Running Isaac Sim means accepting NVIDIA's license (`ACCEPT_EULA=Y`).
