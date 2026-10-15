# hands-on-robot-learning

English | [繁體中文](README_zh_hant.md)

**Not just robot learning, but learning with robots.**

Inspired by Andrej Karpathy's
[Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
series, this is a playground where I try out techniques and ideas that interest
me, rather than running commands that a guide has already written out.

Most of the work so far is one project: an SO-101 arm handling mahjong tiles
in a light box. I built the simulation in Isaac Lab, recorded demonstrations
with scripted policies, trained ACT, SmolVLA and pi0.5 on them, and took the
best checkpoint to a real SO-100.

|                                   ReachRandom: hover over the named tile                                   |                          TrayRound: seat the red dragon in the tray                           |                              RackTwo: stand two dragons in the rack                               |
| :--------------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------------: |
| ![The arm hovers over the 2 of characters among seven tiles](assets/media/mahjong_reach_random_isaac.webp) | ![The arm seats the red dragon in the round tray](assets/media/mahjong_tray_round_isaac.webp) | ![The arm stands the red and green dragons in the rack](assets/media/mahjong_rack_two_isaac.webp) |

<sub>Scripted demonstrations in Isaac Lab (PhysX, RTX rendering), from the
first light box environment; TrayRound plays 1.75 times and RackTwo 10 times
faster than simulated time. What the learned policies manage is in
[experiments/mahjong](experiments/mahjong/README.md).</sub>

## Results so far

- **Reach**: in simulation, pi0.5 stops over the named tile of seven in
  60/84 (71 %) unseen layouts, and keeps working with the start pose 5° off: 69/90 on
  the faces both datasets share, against 19/90 for the model trained before
  start offsets were added.
- **Tray**: in simulation, ACT seats a lone tile in a pocket with about 3 mm
  to spare on each side in 31/50 (62 %) episodes. With seven similar tiles to choose
  from, pi0.5 reaches 22/84 (26 %) after corrective demonstrations; its most
  common failure is grasping the wrong tile (30 of 62).
- **Real arm**: the first test on the SO-100 traced the failures to the
  joint state, not the images: the model read the instruction only from the
  exact simulated start pose. Starting from that pose, it went for the right
  tile in 3 of 3 episodes; what still failed was the tip knocking tiles, as
  the real faces sit 4 to 6 mm higher relative to the arm than in simulation.
- **Someone else's benchmark**: rerunning the official pi0.5 on VLABench's
  mahjong tasks reproduces the model card within sampling error.

How these compare with published numbers, and why the tile faces are the
hard part, is in
[experiments/mahjong](experiments/mahjong/README.md#against-published-results).

## What is here

| Part                  | What                                                                                                                                              | Where                                                                                                                                                                    |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Mahjong environment   | Isaac Lab tasks to point at, pick and place, or stand up a named tile; scripted policies that compensate the servos' sag; public LeRobot datasets | [src/env/mahjong](src/env/mahjong/README.md)                                                                                                                             |
| Mahjong experiments   | ACT, SmolVLA, pi0.5 and robomimic trained on those demonstrations, evaluated in simulation and on the real arm, with costs                        | [experiments/mahjong](experiments/mahjong/README.md)                                                                                                                     |
| VLABench reproduction | the official pi0.5 on VLABench's mahjong tasks, with the authors' pipeline                                                                        | [experiments/vlabench](experiments/vlabench/README.md)                                                                                                                   |
| Courses               | NVIDIA's Sim-to-Real SO-101 workshop redone with an SO-100, a Mac and cloud GPUs; Isaac Sim basics; Isaac Lab how-to guides on a CPU              | [sim-to-real-so-101](courses/sim-to-real-so-101/README.md), [isaac-sim-basics](courses/isaac-sim-basics/README.md), [isaac-lab-howto](courses/isaac-lab-howto/README.md) |
| Cloud tooling         | SkyPilot tasks; vast.ai and RunPod launchers for community hosts, run without the account's secrets; a CPU-only Isaac Lab image                   | [skypilot](skypilot/README.md), [vast](vast/README.md), [runpod](runpod/README.md), [docker](docker/isaaclab-newton-cpu/README.md)                                       |

## Robot and equipment

| Item        | Details                                                                                                                                                          |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arms        | SO-100, one leader and one follower, both the 12 V version, with the servos' reduction gears left in. I bought them before the SO-101 came out, hence the SO-100 |
| Cameras     | a Vinmooog 1080p webcam on the gripper, and a Logitech C920 in the light box                                                                                     |
| Light box   | homemade from white PP boards, open at the front, with an Ulanzi tube light on top                                                                               |
| Workspace   | an A4 black foam pad, plus trays and a rack I designed                                                                                                           |
| 3D printing | a Bambu Lab A1 with standard PLA, for the trays, the rack and the camera mount                                                                                   |

## Compute

**Local**: day-to-day work happens on a MacBook Pro (M5 Max, 128 GB of memory):
writing code, building 3D assets, processing data and operating the SO-100
arms. Inference runs locally too, as long as the policy does not require CUDA.
The Mac has no NVIDIA GPU, so local simulation runs on the CPU; it is slow, but
enough to try out an idea first.

**Cloud**: work that needs an NVIDIA GPU, such as high-quality rendering and
model training, runs on rented cloud GPUs. SkyPilot manages the rentals: given
the GPUs a task needs, a price cap and how long it may sit idle, it finds an
available, cheap machine and deletes it afterwards, so a forgotten machine never
keeps billing, and it is not tied to one cloud provider.

## Repository map

| Path                                                    | Contents                                                                                                           |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `src/env/mahjong/`                                      | the v1 mahjong tasks, scripted policies and recording, for Isaac Lab                                               |
| `src/env/lightbox/`                                     | v0, the first light box environment on Newton and Isaac Lab, to be retired                                         |
| `src/env/remote/`, `src/data/`, `src/train.py`, `conf/` | the LeRobot side: evaluation over WebSocket, dataset conversion, training                                          |
| `src/*_probe.py`, `src/reach_eval_summary.py`           | offline probes of trained policies, and evaluation summaries                                                       |
| `experiments/`                                          | experiment records: setup, results, cost and what went wrong                                                       |
| `assets/`                                               | the arm, tiles, trays, rack and scenes as USD and STL; upstream arm models are downloaded, not committed           |
| `scripts/`                                              | asset builds, real-arm calibration and rollout, training wrappers; see [scripts](scripts/README.md)                |
| `courses/`                                              | course work, each with its own environment                                                                         |
| `skypilot/`, `vast/`, `runpod/`, `docker/`              | cloud GPUs and container images                                                                                    |
| `tests/`                                                | pytest; the tests that need Isaac Lab skip themselves outside it                                                   |
| `third_party/`                                          | [lerobot-policy-robomimic](https://github.com/tc-huang/lerobot-policy-robomimic), a LeRobot plugin, as a submodule |

## Getting started

```sh
git clone --recurse-submodules https://github.com/tc-huang/hands-on-robot-learning.git
cd hands-on-robot-learning
uv sync
uv run pytest
```

The simulation runs in Isaac Lab's own environment. Without an NVIDIA GPU,
build the CPU-only image and run its smoke test; see
[docker/isaaclab-newton-cpu](docker/isaaclab-newton-cpu/README.md):

```sh
docker build -t isaaclab3-newton-cpu:c9f9e22 docker/isaaclab-newton-cpu
docker run --rm isaaclab3-newton-cpu:c9f9e22
```

For cloud GPUs, see [skypilot](skypilot/README.md#one-time-setup). Unless
noted otherwise, commands in this repository run from its root.

## LeRobot and Isaac Lab dependency conflict

LeRobot and Isaac Lab cannot be installed into the same Python environment:
LeRobot pins `torch` and `numpy` below the versions Isaac Lab ships with.

| Package | LeRobot 0.6.1 requires | Isaac Lab venv (`c9f9e22`) |
| ------- | ---------------------- | -------------------------- |
| `torch` | `>=2.7,<2.12.0`        | 2.12.0                     |
| `numpy` | `>=2.0.0,<2.3.0`       | 2.5.1                      |

Installing LeRobot with `--no-deps` might run, but untested, so a wrong
result could look like a policy that is just bad. The repository therefore
keeps two uv environments and never imports one from the other: Isaac Lab's
runs the tasks, scripted policies and recording, and the root project runs
LeRobot's dataset conversion and training. They pass files (recorded
episodes as HDF5), and for evaluation the task runs as a server in Isaac
Lab's environment while `lerobot-eval` drives it from the root project
through `src/env/remote/`, sending tensors as safetensors over WebSocket.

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
  `assets/robots/so_follower/fetch_so_arm.py` and not redistributed here.
- Running Isaac Sim means accepting NVIDIA's license (`ACCEPT_EULA=Y`).
