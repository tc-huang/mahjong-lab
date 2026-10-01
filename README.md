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

| Code                                                                   | Interpreter                                                                                                                                                                                        |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/env/lightbox/`, `src/env/mahjong/`                                | Isaac Lab's venv, Python 3.12 (Isaac Lab requires `>=3.12,<3.13`), as `python -m env.<module>` with `PYTHONPATH=src`: the Docker image below on a CPU, `skypilot/isaaclab/lab.yaml` on a cloud GPU |
| `scripts/` files with a PEP 723 header, such as `build_lightbox.py`    | `uv run scripts/<name>.py`, Python 3.13                                                                                                                                                            |
| The other `scripts/*mahjong*.py`, `scripts/render_lightbox_blender.py` | Blender's bundled Python, or an isolated Python 3.13 environment from `scripts/requirements-mahjong.txt`; see [assets/objects/mahjong](assets/objects/mahjong/README.md)                           |
| `scripts/render_replay_isaac_sim.py`                                   | Isaac Sim's `/isaac-sim/python.sh`, through `skypilot/render_replay.yaml`                                                                                                                          |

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
checkpoint is uploaded to wandb as the artifact `lerobot/<job name>`. `.env`
must define `WANDB_API_KEY`, plus `HF_TOKEN` for PI0. Extra flags go through
`TRAIN_ARGS`.

```sh
sky launch --secret-file .env -r skypilot/train_act.yaml
sky launch --secret-file .env --env TRAIN_ARGS="--steps=10000" -r skypilot/train_pi0.yaml
```

Clusters tear down after they go idle, so the wandb artifact is the only copy
of a cloud checkpoint. Download it with the job name printed in the run log
(also the wandb run name), then load it like a local checkpoint:

```sh
uv run wandb artifact get --root outputs/lerobot/<job name>/pretrained_model \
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
