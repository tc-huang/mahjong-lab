# mahjong

English | [繁體中文](README_zh_hant.md)

The SO-101 mahjong project: Isaac Lab tasks, scripted demonstrations, the
LeRobot datasets recorded from them, the policies trained on those, and the
tests on the real arm. The [top-level README](../README.md) sums up the
results; everything they came from is in this directory.

## Running commands

This directory is its own uv project. Commands run from here unless noted
otherwise:

```sh
cd mahjong
uv sync
uv run pytest
```

The records and READMEs written before 2026-10-22 say "from the repository
root": that root is this directory now. Python module paths did not change,
so `python -m env.mahjong.tools.serve` and the like run as written, from
here.

## Layout

| Directory                                     | What                                                                                                               |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `src/env/mahjong/`                            | the v1 mahjong tasks, scripted policies and recording, for Isaac Lab                                               |
| `archive/v0/`                                 | v0, the first light box environment on Newton and Isaac Lab, archived and no longer run                            |
| `src/env/remote/`, `src/data/`, `src/models/` | the LeRobot side: evaluation over WebSocket, dataset conversion, policies                                          |
| `src/*_probe.py`, `src/reach_eval_summary.py` | offline probes of trained policies, and evaluation summaries                                                       |
| `experiments/`                                | experiment records: setup, results, cost and what went wrong                                                       |
| `assets/`                                     | the arm, tiles, trays, rack and scenes as USD and STL                                                              |
| `scripts/`                                    | asset builds, real-arm calibration and rollout, training wrappers                                                  |
| `cloud/`                                      | cloud GPUs for training, recording and evaluation, on SkyPilot, vast.ai and RunPod                                 |
| `tests/`                                      | pytest; the tests that need Isaac Lab skip themselves outside it                                                   |
| `third_party/`                                | [lerobot-policy-robomimic](https://github.com/tc-huang/lerobot-policy-robomimic), a LeRobot plugin, as a submodule |

The Isaac Lab images and the Isaac Lab task on RunPod that the courses share
stay outside, in [`../docker`](../docker) and [`../skypilot/isaac`](../skypilot/isaac).

## Installation

The project needs two Python environments, as LeRobot 0.6.1 and Isaac Lab
want different torch and numpy (see
[the dependency conflict](../README.md#lerobot-and-isaac-lab-dependency-conflict)):

| Environment                 | For                                                                 | Where                                                                                                                                                                                |
| --------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| this directory's uv project | LeRobot: training, `lerobot-eval`, dataset conversion, the real arm | `uv sync`                                                                                                                                                                            |
| Isaac Lab                   | the tasks, recording, the evaluation server                         | locally the CPU image of [`docker/isaaclab-newton-cpu`](../docker/isaaclab-newton-cpu/README.md); on a cloud GPU, [`cloud/skypilot`](cloud/skypilot/README.md#the-isaac-lab-cluster) |

```sh
git submodule update --init                             # third_party/, if cloned without --recurse-submodules
uv sync
uv run pytest
uv run assets/robots/so_follower/fetch_so_arm.py        # the arm's upstream files, not committed
uv run assets/robots/so_follower/build_so_follower.py   # the arm's generated files the scene needs
docker build -t isaaclab3-newton-cpu:c9f9e22 ../docker/isaaclab-newton-cpu
```

In Isaac Lab's environment, install only this project's `env` package, as
in [src/env/mahjong](src/env/mahjong/README.md#running-a-task):
`uv pip install --python /opt/IsaacLab/.venv/bin/python --no-deps -e .`.
`isaaclab list_envs` lists only the mahjong tasks when it runs from this
directory, since it reads the nearest `pyproject.toml`; from the repository
root it lists every task Isaac Lab has, and `--keyword Mahjong` narrows them.
Cloud GPUs need the one-time setup in
[cloud/skypilot](cloud/skypilot/README.md#one-time-setup).

## Data collection

The tasks' scripted policies record the demonstrations. Isaac Lab's
recorder writes HDF5, and the uv environment converts it to a LeRobot
dataset. Reach records on the CPU (Newton); the tray task only on PhysX,
with a GPU, as tiles sink through the tray on MuJoCo-Warp
([tray task](src/env/mahjong/docs/tray.md#tray-limitations)).

```sh
# In Isaac Lab's environment: one reach episode with one tile, as HDF5
python -m env.mahjong.tools.record --num-tiles 1 --episodes 1 --envs 1 --chunk 1 --out <dir>
# In the uv environment: to a LeRobot dataset
PYTHONPATH=src uv run python -m data.isaaclab_to_lerobot <dir>/reach01/seed0.hdf5 \
  --repo-id local/<name> --root dataset/<name>

# On a GPU, converted as it records, with the start offset and hover perturbations
python -m env.mahjong.tools.record --num-tiles 7 --faces twos --episodes 1000 \
  --start-offset-deg 5 --perturb --envs 20 --root dataset/mahjong_v1 \
  --physics isaacsim_physx --device cuda:0
```

The options, the public datasets and what recording costs are in
[Recording](src/env/mahjong/docs/recording.md). On a rented GPU, record on
the Isaac Lab cluster (`cloud/skypilot/isaaclab/lab.sh run -m env.mahjong.tools.record ...`)
or on a vast.ai community host with `cloud/vast/record_tray.sh`
([vast](cloud/vast/README.md#community-hosts)).
`src/data/push_to_hub.py` puts a dataset on the Hugging Face Hub.

## Training

Policies train with LeRobot in the uv environment, on a local dataset or one
from the Hub. ACT, PI0, PI0.5, SmolVLA and Multi-Task DiT go through
`scripts/train_lerobot.sh`; robomimic through `scripts/robomimic_reach.sh`.

```sh
# Locally
DATASET_ROOT=dataset/mahjong_v1/reach07_twos scripts/train_lerobot.sh act

# pi0.5 on a 96 GB cloud GPU, each checkpoint pushed to the Hub
cloud/skypilot/launch.sh -c pi05-twos -i 10 --down cloud/skypilot/train_pi05.yaml \
  --env DATASET=mahjong_v1_reach07_twos_dart \
  --env DATASET_REPO=tc-huang/mahjong_v1_reach07_twos_dart \
  --env CROP_SIDE_CAM=0 --env AMP=bf16 \
  --env HUB_REPO=tc-huang/<model repo>
```

`CROP_SIDE_CAM=0` is needed for the v1 datasets, which have no `side_cam`.
The cloud tasks, their GPUs and costs are in
[cloud/skypilot](cloud/skypilot/README.md#training-and-dev-boxes); the same
tasks run on vast.ai with [`cloud/vast/vast_train.py`](cloud/vast/README.md)
and on RunPod with [`cloud/runpod/runpod_train.py`](cloud/runpod/README.md).
Each run's settings, cost and results are in
[experiments/mahjong](experiments/mahjong/README.md).

## Evaluation in simulation

`env.mahjong.tools.serve` runs a task in Isaac Lab's environment and
`lerobot-eval` from the uv environment against it over WebSocket; it starts
`lerobot-eval` itself and writes each episode's outcome to
`outputs/eval/<task>_<time>/episodes.jsonl`, or to `--eval-output-dir`.

```sh
# Reach, on a GPU pod: 7 tiles, 42 environments, 126 episodes
python -m env.mahjong.tools.serve --num-tiles 7 --num-envs 42 \
  --lerobot-eval <pretrained_model> --n-episodes 126 \
  --physics isaacsim_physx --device cuda:0
# The tray task with the lone red dragon
python -m env.mahjong.tools.serve --task tray --faces red --num-envs 25 \
  --lerobot-eval <pretrained_model> --n-episodes 100 \
  --physics isaacsim_physx --device cuda:0

uv run python src/reach_eval_summary.py outputs/eval/<run>/episodes.jsonl
```

Evaluation seeds start at 1,000,000, apart from recording's, and with
`--stratify`, the default, every face is the target equally often. The
options are in [`serve.py`](src/env/mahjong/tools/serve.py)'s docstring. A
tray model can also be evaluated on a vast.ai community host with
`cloud/vast/eval_tray.sh` ([vast](cloud/vast/README.md#evaluating-a-tray-model-on-a-community-host)).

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
  --lens front_cam=outputs/camera_calib/front_cam/intrinsics.json \
  --lens gripper_cam=outputs/camera_calib/gripper_cam/intrinsics.json,rotate180 \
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

## Branches from before the move

On 2026-10-22 everything at the repository root that belongs to this project
moved here with the same relative paths; the from-scratch PushT work moved to
[`../scratch`](../scratch). Merging a branch that still has the old layout
moves the files of existing directories along, but leaves at their old paths
the files of directories the branch created. The `check-layout` pre-commit
hook then fails the merge commit and lists them; move each with `git mv`
under `mahjong/`.
