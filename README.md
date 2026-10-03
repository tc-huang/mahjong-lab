# hands-on-robot-learning

English | [繁體中文](README_zh_hant.md)

**Not just robot learning, but learning with robots.**

Inspired by Andrej Karpathy's
[Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
series, this is a playground where I try out techniques and ideas that interest
me, rather than running commands that a guide has already written out.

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

## Robot and equipment

| Item        | Details                                                                                                                                                          |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arms        | SO-100, one leader and one follower, both the 12 V version, with the servos' reduction gears left in. I bought them before the SO-101 came out, hence the SO-100 |
| Cameras     | a Vinmooog 1080p webcam on the gripper, and a Logitech C920 in the light box                                                                                     |
| Light box   | homemade from white PP boards, open at the front, with an Ulanzi tube light on top                                                                               |
| Workspace   | an A4 black foam pad, plus trays and a rack I designed                                                                                                           |
| 3D printing | a Bambu Lab A1 with standard PLA, for the trays, the rack and the camera mount                                                                                   |

## Repository map

The repository has four parts. They pass data files to each other but share
no Python imports, and each runs on its own interpreter.

`src/` is the import root for both policy training and the simulated
environments. `src/env/` holds one package per environment: `pusht/` wraps a
Gymnasium environment for training, while `lightbox/` and `mahjong/` are built
in this repository and run in Isaac Lab's Python.
`assets/` is split by kind instead: `robots/` (the arm), `objects/` (mahjong
tiles, trays, the rack, the side camera), `scenes/` (the light box) and
`media/` (GIFs shown in the READMEs).

| Part                 | Directories                                                                                   | Start with                                                                                                         | Runs on                                                                   |
| -------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| Policy training      | `src/`, `conf/`, `tests/`                                                                     | `src/train.py`, `scripts/train_lerobot.sh`                                                                         | The root uv project, Python 3.12                                          |
| Mahjong light box    | `src/env/lightbox/`, `src/env/mahjong/`, `assets/`, `scripts/`, `docker/isaaclab-newton-cpu/` | [src/env/lightbox](src/env/lightbox/README.md), [assets/scenes/lightbox](assets/scenes/lightbox/README.md)         | Several interpreters; see below                                           |
| Courses              | `courses/`                                                                                    | [sim-to-real-so-101](courses/sim-to-real-so-101/README.md), [isaac-sim-basics](courses/isaac-sim-basics/README.md) | Each subproject's own `pyproject.toml` or container; see its README       |
| Cloud infrastructure | `skypilot/`, `docker/isaac-lab/`, `.github/workflows/`                                        | [Test on cloud GPUs](#test-on-cloud-gpus-with-skypilot), [skypilot](skypilot/README.md)                            | The SkyPilot CLI from the root uv project; images build on GitHub Actions |

The mahjong light box code runs on these interpreters:

| Code                                                                         | Interpreter                                                                                                                                                                                        |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/env/lightbox/`, `src/env/mahjong/`                                      | Isaac Lab's venv, Python 3.12 (Isaac Lab requires `>=3.12,<3.13`), as `python -m env.<module>` with `PYTHONPATH=src`: the Docker image below on a CPU, `skypilot/isaaclab/lab.yaml` on a cloud GPU |
| `scripts/` files with a PEP 723 header, such as `lightbox/build_lightbox.py` | `uv run scripts/<folder>/<name>.py`, Python 3.13                                                                                                                                                   |
| `scripts/mahjong/*.py`, `scripts/lightbox/render_lightbox_blender.py`        | Blender's bundled Python, or an isolated Python 3.13 environment from `scripts/mahjong/requirements-mahjong.txt`; see [assets/objects/mahjong](assets/objects/mahjong/README.md)                   |
| `scripts/replay/render_replay_isaac_sim.py`                                  | Isaac Sim's `/isaac-sim/python.sh`, through `skypilot/render_replay.yaml`                                                                                                                          |

## Test locally with Docker (CPU, Newton)

Runs repository code inside the CPU-only Isaac Lab Newton image; no GPU or
Isaac Sim needed. See [docker/isaaclab-newton-cpu](docker/isaaclab-newton-cpu/README.md)
for details. Run every command from the repository root.

```sh
docker build -t isaaclab3-newton-cpu:c9f9e22 docker/isaaclab-newton-cpu
```

Run a repository script in the image. The repository is mounted read-only at
`/workspace`; replace the script path with your own. This example launches a
Warp kernel on the CPU:

```sh
docker run --rm --cpus 2 --memory 4g \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python docker/isaaclab-newton-cpu/warp_cpu_check.py
```

For a script that serves a viser viewer, publish the port and open
<http://localhost:8080>:

```sh
docker run --rm -it --cpus 2 --memory 4g -p 127.0.0.1:8080:8080 \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python path/to/your_script.py
```

Notes:

- The image runs Python 3.12, the version `pyproject.toml` pins to match Isaac
  Lab, but with its own packages; results apply to the image runtime only.
- The first run compiles Warp kernels for up to two minutes; the
  `isaaclab-cpu-cache` volume keeps them for later runs.

## Test on cloud GPUs with SkyPilot

Launches on RunPod, capped at $1/hour ($1.50 for PI0). The tasks also list
vast.ai GPUs, but Vast does not work with SkyPilot 0.13: those candidates fail
before any machine is created, and the launch fails over to RunPod. Do not
upgrade `vastai-sdk` to 1.x, which can rent any GPU past the price cap; see
[skypilot/isaac/README.md](skypilot/isaac/README.md). Clusters tear down after
they go idle. Run every command from the repository root.

Set up SkyPilot once:

```sh
uv sync
source .venv/bin/activate
sky check vast runpod
```

Run the unit tests locally before launching:

```sh
uv run pytest
```

### Train an experiment

`EXP` selects `conf/experiment/<EXP>.yaml`. `.env` must define
`WANDB_API_KEY`. See [skypilot/README.md](skypilot/README.md) and
[conf/experiment/README.md](conf/experiment/README.md).

```sh
sky launch --secret-file .env --env EXP=E001-R001 -r skypilot/train.yaml
```

### Train LeRobot ACT or PI0 on the SO-101 dataset

`scripts/train_lerobot.sh` runs `lerobot-train` on the local LeRobot dataset in
`dataset/so101_pick_place_sim` (written by `src/data/sim_to_lerobot.py`).
Flags after the policy name override the presets in the script. Checkpoints go
to `outputs/lerobot/<job name>/checkpoints/`.

```sh
scripts/train_lerobot.sh act
scripts/train_lerobot.sh act --steps=2 --batch_size=2 --num_workers=0  # smoke test
scripts/train_lerobot.sh pi0 --wandb.enable=true
```

Local runs log to wandb only with `--wandb.enable=true`, which needs a one-time
`uv run wandb login`.

PI0 fine-tunes `lerobot/pi0_base` (14 GB download, Gemma license) and loads
its tokenizer from the gated `google/paligemma-3b-pt-224`: accept that license
on Hugging Face and set `HF_TOKEN`. The preset needs a 48 GB GPU; on 24 GB, add
`--policy.train_expert_only=true` or lower `--batch_size`.

> [!NOTE]
> Only ACT has been run so far, as the two-step smoke test above. The PI0
> preset passes `lerobot-train` argument parsing but has not trained yet, and
> batch 32 fitting in 48 GB is an estimate. Start with a short run such as
> `--steps=500` before a full one.

Resume a run from its last checkpoint:

```sh
uv run lerobot-train --resume=true \
  --config_path=outputs/lerobot/<job name>/checkpoints/last/pretrained_model/train_config.json
```

On cloud GPUs, the dataset is uploaded through `file_mounts`, and the last
checkpoint is uploaded to wandb as the artifact `lerobot/<job name>`. The
tasks need `WANDB_API_KEY`, plus `HF_TOKEN` for PI0. Extra flags go through
`TRAIN_ARGS`, and `DATASET` picks another directory under `dataset/`.

```sh
sky launch --secret-file .env -r skypilot/train_act.yaml
sky launch --secret-file .env --env DATASET=mahjong_isaac/tray_round -r skypilot/train_act.yaml
sky launch --secret-file .env --env TRAIN_ARGS="--steps=10000" -r skypilot/train_pi0.yaml
```

`--secret-file .env` sends every key in `.env` to the pod, the GHCR token for
the Isaac Lab tasks too. To send only the wandb key, take it from the
`uv run wandb login` credentials in `~/.netrc` and pass `--secret` instead:

```sh
export WANDB_API_KEY=$(uv run python -c \
  "import netrc; print(netrc.netrc().authenticators('api.wandb.ai')[2])")
sky launch --secret WANDB_API_KEY -r skypilot/train_act.yaml
```

Clusters tear down after they go idle, so the wandb artifact is the only copy
of a cloud checkpoint. It holds the whole last checkpoint, `pretrained_model`
and `training_state`, so a download can be run or resumed like a local one.
Download it with the job name printed in the run log (also the wandb run
name):

```sh
uv run wandb artifact get --root outputs/lerobot/<job name>/checkpoints/last \
  <wandb entity>/lerobot/<job name>:latest
```

### Run your own code on a dev cluster

`skypilot/dev.yaml` provisions a GPU box, syncs the repository, and runs
`uv sync`, but runs nothing else. It tears down after 30 idle minutes; an open
SSH session counts as activity.

```sh
sky launch -c dev skypilot/dev.yaml
sky exec dev -- uv run python path/to/your_script.py
```

Each `sky exec` re-syncs the working tree first. The sync never deletes remote
files, so remove stale outputs by hand. Other useful commands:

```sh
ssh dev           # interactive shell; the code is in ~/sky_workdir
sky status        # list clusters
sky down dev      # tear down now
```

## LeRobot and Isaac Lab dependency conflict

LeRobot and Isaac Lab cannot be installed into the same Python environment:
LeRobot pins `torch` and `numpy` below the versions Isaac Lab ships with.

| Package | LeRobot 0.6.1 requires | Isaac Lab venv (`c9f9e22`) |
| ------- | ---------------------- | -------------------------- |
| `torch` | `>=2.7,<2.12.0`        | 2.12.0                     |
| `numpy` | `>=2.0.0,<2.3.0`       | 2.5.1                      |

The requirements come from LeRobot 0.6.1's package metadata, and the
installed versions from the CPU image `isaaclab3-newton-cpu:c9f9e22`. The
cloud pod installs Isaac Lab at the same commit, but its versions have not
been checked. Installing LeRobot with `--no-deps` might run, but it would
run untested, so a wrong result could look like a policy that is just bad.

The repository therefore keeps two environments and never imports one from
the other:

| Environment                                            | Holds                        | Runs                                                                             |
| ------------------------------------------------------ | ---------------------------- | -------------------------------------------------------------------------------- |
| Isaac Lab's venv (`/opt/IsaacLab/.venv`, `~/IsaacLab`) | Isaac Sim, Isaac Lab, Newton | `src/env/lightbox/`: the tasks, scripted policies, recording                     |
| The root uv project (`.venv`)                          | LeRobot, its PyTorch         | `src/data/`, `src/train.py`: converting recordings to LeRobot datasets, training |

The two pass files: Isaac Lab writes episodes (`.npz` or HDF5), and the uv
project converts them, which is why `skypilot/isaaclab/lab.sh convert` runs
on the pod in the uv project rather than in Isaac Lab's venv. Evaluating a
trained policy in Isaac Lab needs the two to run together:
`env.lightbox.isaaclab.serve` runs the task as a server in Isaac Lab's venv,
and `lerobot-eval` drives it from the uv project through `src/env/remote/`,
which passes tensors as safetensors over WebSocket, without pickle, so neither
side depends on the other's packages. See
[Evaluating a LeRobot policy](src/env/lightbox/README.md#evaluating-a-lerobot-policy).

## Mahjong

The SO-101 handles mahjong tiles in the light box: it seats a tile in a tray,
stands it up, and sets tiles in a rack. The same scenes have two simulations:
the Newton one runs the scripted policies on Newton directly, and the Isaac Lab
one registers the same tasks as gym tasks. Commands and details are in
[src/env/lightbox](src/env/lightbox/README.md).

### Simulation environments

| Environment | Code                         | Physics                                               | Runs on                                                               | Used for                                                           |
| ----------- | ---------------------------- | ----------------------------------------------------- | --------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Newton      | `src/env/lightbox/newton/`   | Newton's MuJoCo solver, on the CPU                    | Docker on the Mac                                                     | scripted policies, the Viser viewer, recording LeRobot datasets    |
| Isaac Lab   | `src/env/lightbox/isaaclab/` | PhysX, or Newton's MuJoCo-Warp (picked by `physics=`) | Docker on the Mac (Newton, CPU), or a SkyPilot cloud GPU (PhysX, RTX) | gym tasks, parallel environments, the Newton policies in Isaac Lab |

Both share the scenes in `assets/scenes/lightbox/` and the layout in
`lab/layout.json`, and Isaac Lab's scripted runner reuses the Newton policies.

### Tasks

From easier to harder. An episode ends when its success check passes or its
time runs out. There are no rewards yet. The reach tasks hover the closed
jaws over one tile without grasping it, to test telling the tiles apart.

| Task        | Isaac Lab task id              | Goal                                                       | Scene                           | Time | Success check     | Newton scripted policy        |
| ----------- | ------------------------------ | ---------------------------------------------------------- | ------------------------------- | ---- | ----------------- | ----------------------------- |
| ReachSingle | `Mahjong-ReachSingle-SO101-v0` | hover over the 2 of dots, alone on the pad                 | `scene_reach_single.usda`       | 15 s | `tile_reached()`  | `reach --task single`         |
| ReachFixed  | `Mahjong-ReachFixed-SO101-v0`  | of seven tiles, hover over the 2 of dots                   | `scene_reach.usda`              | 15 s | `tile_reached()`  | `reach --task fixed`          |
| ReachRandom | `Mahjong-ReachRandom-SO101-v0` | of seven tiles, hover over the one the instruction names   | `scene_reach.usda`              | 15 s | `tile_reached()`  | `reach --task random`         |
| TrayRound   | `Mahjong-TrayRound-SO101-v0`   | seat the red dragon in the round tray, at any yaw          | `scene.usda`, tray `round_5mm`  | 20 s | `tile_seated()`   | `pick_place --tray round_5mm` |
| TrayRect    | `Mahjong-TrayRect-SO101-v0`    | seat the red dragon in the tile-shaped tray, turned to fit | `scene.usda`, tray `rect_5x3mm` | 20 s | `tile_seated()`   | `pick_place`                  |
| Stand       | `Mahjong-Stand-SO101-v0`       | stand the red dragon up, glyph facing the arm              | `scene_stand.usda`              | 30 s | `tile_standing()` | `stand_tile`                  |
| RackOne     | `Mahjong-RackOne-SO101-v0`     | set the red dragon in the rack against the stop            | `scene_rack_one.usda`           | 50 s | `tiles_in_rack()` | `rack --task rack_one`        |
| RackTwo     | `Mahjong-RackTwo-SO101-v0`     | set the red dragon, then the green dragon, in the rack     | `scene_rack.usda`               | 90 s | `tiles_in_rack()` | `rack`                        |

Tasks set aside for now are in `src/env/lightbox/isaaclab/shelved/` and are
registered only when that package is imported; they need the tiles' faces
read:

| Task     | Isaac Lab task id           | Goal                                                    | Scene                 | Time  | Newton scripted policy |
| -------- | --------------------------- | ------------------------------------------------------- | --------------------- | ----- | ---------------------- |
| Pick     | `Mahjong-Pick-SO101-v0`     | of five tiles, set only the 2 of characters in the rack | `scene_pick.usda`     | 60 s  | `rack --task pick`     |
| Sequence | `Mahjong-Sequence-SO101-v0` | set the 1, 2 and 3 of characters in the rack in order   | `scene_sequence.usda` | 130 s | `rack --task sequence` |

Newton also has `hand`, which stands the red and green dragons up side by side
on the pad (`scene_hand.usda`); it has no Isaac Lab task.

Until 2026-10-02 the ids carried a level, and so did the dataset folders
(`l3a_tray_round`, now `tray_round`). Runs from before then, such as
`act_20261001_192334`'s training config, its wandb run and the folders in
`outputs/eval/`, use those names: `Mahjong-L3a-TrayRound` and
`Mahjong-Reach-Single`, for example, are now `Mahjong-TrayRound` and
`Mahjong-ReachSingle`. The old L3a, L3b, L4, L5 and L6 are TrayRound,
TrayRect, Stand, RackOne and RackTwo; L7 and L8 are Pick and Sequence.

### Results

The same scripted policies on two simulations, both through the Newton physics
engine but with different solvers underneath: our own simulation
(`src/env/lightbox/newton/`) on MuJoCo C, and Isaac Lab's `newton_mjwarp` on
MuJoCo-Warp. Both run in the local CPU image at seed 0, with the arm's STS3215
servo model. Each cell is successful episodes over episodes run.

| Task      | Own simulation (Newton + MuJoCo C) | Isaac Lab (Newton + MuJoCo-Warp) |
| --------- | ---------------------------------- | -------------------------------- |
| TrayRound | 100/100                            | 0/4 (all 4 failed)               |
| TrayRect  | 100/100                            | 0/4 (all 4 failed)               |
| Stand     | 100/100                            | 0/4 (all 4 failed)               |
| RackOne   | 100/100                            | 0/4 (all 4 failed)               |
| RackTwo   | 99/100                             | 0/4 (all 4 failed)               |

- Our own simulation runs 100 episodes per task
  (`scripts/newton/benchmark_newton_tasks.sh`), the tile placed at random each time.
- Isaac Lab runs 4 parallel environments, one episode each, hence 4 episodes.
  Every task failed all 4 the same way: once the jaws touch a tile resting in
  the tray or on the pad, MuJoCo-Warp lets it sink through, so more episodes
  would not change the result. The investigation so far is in
  [the notes](src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md).

One episode of each in our own simulation's viewer, recorded with
`scripts/media/record_newton_view.sh` from its "Isaac Lab" view, the Kit viewport's
camera, and played 1.75 times faster in simulated time for TrayRound and
TrayRect, 5 times for Stand, 6 times for RackOne and 10 times for RackTwo:

| TrayRound                                                                                 | TrayRect                                                                                   |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| ![TrayRound: the red dragon into the round tray](assets/media/mahjong_tray_round.webp)    | ![TrayRect: the red dragon into the tile-shaped tray](assets/media/mahjong_tray_rect.webp) |
| **Stand**                                                                                 | **RackOne**                                                                                |
| ![Stand: the red dragon stood up](assets/media/mahjong_stand.webp)                        | ![RackOne: the red dragon set in the rack](assets/media/mahjong_rack_one.webp)             |
| **RackTwo**                                                                               |                                                                                            |
| ![RackTwo: the red and green dragons set in the rack](assets/media/mahjong_rack_two.webp) |                                                                                            |

> [!NOTE]
> On PhysX the Isaac Lab tasks have not been run since they became the set
> above.

### Dataset recording

Each task's 60 successful episodes, recorded in Isaac Lab (PhysX, RTX
rendering) and converted to a LeRobot v3 dataset in
`dataset/mahjong_isaac/<name>/` (`dataset/` is not in git). Run on
2026-10-02 on a RunPod A40 (48 GB of VRAM, 7.65 CPU cores) through SkyPilot:

```sh
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
  --task <id> --num_envs <envs> --episodes 60 --root dataset/mahjong_isaac/<name> \
  --example_hdf5 dataset/mahjong_isaac/examples/<name>.hdf5 --no-hdf5_compression
```

`record_dataset.py` runs `scripted.py --hdf5_file` batch after batch, a seed
each. Isaac Lab's recorders (`ActionStateRecorderManagerCfg`) write each batch
to HDF5, and `src/data/isaaclab_to_lerobot.py` appends it to the LeRobot
dataset in the repository's uv environment (30 fps, `side_cam` and
`gripper_cam` at 640×480) while the next batch records; the HDF5 is deleted
once converted. One episode per task is kept as an example HDF5 (Isaac
Lab's layout, gzipped) in `dataset/mahjong_isaac/examples/`.

| Task      | Envs   | Batches | Succeeded / recorded | Total time | Raw HDF5 per batch    | LeRobot dataset                     | Example HDF5 |
| --------- | ------ | ------- | -------------------- | ---------- | --------------------- | ----------------------------------- | ------------ |
| TrayRound | 20, 10 | 4       | 70/70                | 30.7 min   | about 22 GB (20 envs) | 120 MB (60 episodes, 14,672 frames) | 224 MB       |
| TrayRect  | 20, 10 | 4       | 70/70                | 30.4 min   | about 22 GB (20 envs) | 117 MB (60 episodes, 14,672 frames) | 223 MB       |
| Stand     | 8      | 8       | 64/64                | 68.4 min   | about 19 GB           | 212 MB (60 episodes, 28,038 frames) | 375 MB       |
| RackOne   | 5      | 13      | 62/65                | 109.9 min  | 11 to 17 GB           | 358 MB (60 episodes, 42,846 frames) | 508 MB       |

- The total time runs from `record_dataset.py`'s first batch until its last
  batch is converted, without provisioning or downloading. A batch of 20
  environments takes about 7.5 minutes: about 390 s of simulation, 25 s of
  export and 25 s of Kit start-up. Stand and RackOne batches take about 7 to 9
  minutes.
- TrayRound and TrayRect were first recorded for 50 episodes, in 3 batches of
  20 environments, the third batch's 10 extra successes left out of the
  dataset; with the target raised to 60, one more batch of 10 environments at
  seed 3 topped them up. Successes past 60 (4 in Stand, 2 in RackOne) are left
  out too.
- RackOne's 3 failed episodes are not in the dataset; why they failed has not
  been looked into.
- RackTwo was not recorded this time: its episodes are the longest and take the
  most GPU memory per environment, so it would run about 3 environments at a
  time, for an estimated 4 hours or more.
- The pod ran about 5 hours from provisioning (pilot included) to teardown,
  at $0.49 an hour for the A40: about $2.50.
- GPU memory sets the number of environments: the recorders keep every step's
  frames on the GPU until the episodes end, about 0.125 GB per environment per
  simulated second. TrayRound at 20 environments peaked at 35.3 GB with the
  GPU 97% busy, so more environments would add little.
- Wall time per environment per simulated second: 5.3 s at 2 environments,
  3.3 s at 4 and 2.1 s at 20.
- The raw HDF5 is uncompressed (`--no-hdf5_compression`): Isaac Lab's default
  gzip runs on one core at about 70 MB/s, over 4 minutes for 20 episodes,
  against about 25 s uncompressed, for files about five times larger that are
  deleted once converted. The example files are gzipped.

Preview an episode, its two cameras and the joint state and action over time,
in the Rerun viewer. On macOS torchcodec finds no FFmpeg it supports and
prints a traceback before LeRobot falls back on PyAV; the frames still load.

```sh
uv run lerobot-dataset-viz --repo-id local/tray_round \
  --root dataset/mahjong_isaac/tray_round --episode-index 0
```

### Training

ACT, trained on the TrayRound dataset with `skypilot/train_act.yaml` on
2026-10-02 on a RunPod RTX PRO 4500 Blackwell (32 GB of VRAM) through
SkyPilot. It keeps the ACT preset of `scripts/train_lerobot.sh` (ResNet-18
backbone, 100-step chunks, batch 8) but stops at 50,000 steps:

```sh
sky launch -c act-mahjong --secret WANDB_API_KEY \
  --env DATASET=mahjong_isaac/tray_round --env TRAIN_ARGS="--steps=50000" \
  -i 30 --down skypilot/train_act.yaml
```

| Task      | Policy | Batch | Steps  | Epochs | Speed                       | Training time | Cluster time | Cost        | Final loss            |
| --------- | ------ | ----- | ------ | ------ | --------------------------- | ------------- | ------------ | ----------- | --------------------- |
| TrayRound | ACT    | 8     | 50,000 | 32.6   | 11.4 steps/s (91 samples/s) | 73.0 min      | 81.5 min     | about $0.98 | 0.044 (L1 loss 0.042) |

- Training time runs from the first step to the last checkpoint. Cluster time
  adds about 5.5 minutes before it (provisioning, syncing the workdir and
  dataset, `uv sync`) and about 3 minutes after it (wandb upload, download,
  teardown). Cost is cluster time at RunPod's $0.72 per hour.
- The GPU is the bottleneck: a step spends 0.085 s updating and 0.001 s
  loading data (8 workers, torchcodec decoding the AV1 videos), with the GPU
  90% busy and 3.7 GB of its 32 GB in use. A larger `--batch_size` would
  likely raise samples per second, but ACT's learning rate is set for batch 8,
  so it has not been tried.
- The loss is the training loss; the success rate is under
  [Evaluation](#evaluation).
- Checkpoints are about 600 MB each (about 200 MB `pretrained_model`, 400 MB
  `training_state`), saved every 20,000 steps and at the end. `-i 30` keeps
  the cluster up for 30 idle minutes instead of 5, long enough to download
  the last one (1 min 49 s) before tearing it down:

  ```sh
  rsync -a act-mahjong:sky_workdir/outputs/lerobot/<job name>/checkpoints/050000 \
    outputs/lerobot/<job name>/checkpoints/
  sky down act-mahjong
  ```

  This run's wandb artifact holds only `pretrained_model`; the tasks now
  upload `training_state` too.

### Evaluation

The checkpoint, rolled out on 2026-10-02 in the Isaac Lab task its dataset
was recorded in (PhysX, RTX) with `skypilot/isaaclab/lab.sh eval`, seats the
tile in 5 of 50 TrayRound episodes (10 %) with ACT's temporal ensembling. It
reaches the tile but grasps imprecisely: the jaws land on top of it or push
it aside. The evaluation itself matches the recording: replaying the
dataset's own actions through the same server, from the layouts they were
recorded on, succeeds in all 50 episodes the policy was trained on, so the
failures are the policy's.

```sh
skypilot/isaaclab/lab.sh eval \
  outputs/lerobot/<job name>/checkpoints/last/pretrained_model \
  Mahjong-TrayRound-SO101-v0 --viz none --num_envs 25 --n_episodes 50 \
  --eval_arg=--policy.n_action_steps=1 --eval_arg=--policy.temporal_ensemble_coeff=0.01
```

| Action chunks                                    | GPU  | Episodes | Succeeded | Time   |
| ------------------------------------------------ | ---- | -------- | --------- | ------ |
| ACT's default: plans 100 steps (3.3 s) at a time | A40  | 10       | 0         | 10 min |
| Temporal ensembling, every step                  | L40S | 50       | 5 (10 %)  | 21 min |

The time is the rollout's, without the cluster's start. The commands, where
the time per step goes on the A40 and the L40S, the recorded viewport clips
and what is not tested yet are in
[src/env/lightbox](src/env/lightbox/README.md#on-a-cloud-gpu).

### Related files

| Kind             | Path                                                                               | Contents                                                                                                                     |
| ---------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Mahjong tiles    | [`assets/objects/mahjong/`](assets/objects/mahjong/README.md)                      | USD of the 42 faces and the 144-tile set; the scenes use `red_zhong.usdc` and the tiles in `tiles/`                          |
| Trays            | `assets/objects/tray/`                                                             | STL and USD of the tile-shaped (`rect_5x3mm`) and round (`round_5mm`) trays                                                  |
| Rack             | `assets/objects/rack/`                                                             | STL and USD of the mahjong rack                                                                                              |
| Scenes           | [`assets/scenes/lightbox/`](assets/scenes/lightbox/README.md)                      | the light box, the foam pad, and the scene USD of each task above                                                            |
| Isaac Lab assets | `assets/scenes/lightbox/lab/`                                                      | wrappers of the static scenes (`env_open`, `env_rack`), the tiles and the trays, and `layout.json` per task                  |
| Build scripts    | [`scripts/`](scripts/README.md)                                                    | `mahjong/rebuild_mahjong.py` (tiles), `lightbox/build_trays.py`, `lightbox/build_rack.py`, `lightbox/build_lightbox.py`      |
| Isaac Lab tasks  | `src/env/lightbox/isaaclab/`                                                       | `__init__.py` registers them, `env_cfg.py` configures them, `terminations.py` checks success, `layout.py` reads the layout   |
| Isaac Lab tools  | `src/env/lightbox/isaaclab/`                                                       | `scripted.py` runs the scripted policies and records video or datasets; `smoke.py` and `check_kinematics.py` check the scene |
| Newton           | `src/env/lightbox/newton/`                                                         | `scene.py` (scene and viewer), the scripted policies, and `record_*.py` for recording                                        |
| Data conversion  | `src/data/sim_to_lerobot.py`                                                       | turns recorded npz episodes into a LeRobot dataset                                                                           |
| Bring-up notes   | [`src/env/lightbox/notes/`](src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) | how the Isaac Lab tasks were brought up, the problems hit and their fixes (in Traditional Chinese)                           |
