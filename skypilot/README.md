# skypilot

English | [繁體中文](README_zh_hant.md)

SkyPilot tasks for cloud GPUs, launched from the repository root with the
SkyPilot CLI of the root uv project. Set it up once as in
[Test on cloud GPUs](../README.md#test-on-cloud-gpus-with-skypilot). Launch the
training tasks with `skypilot/launch.sh`: it passes, by name with `--secret`,
only the keys a task lists under `secrets:` with the value `null`, each taken
from the shell, else from `.env` at the repository root, else, for
`WANDB_API_KEY`, from the `uv run wandb login` entry in `~/.netrc`. Do not use
`--secret-file .env` for them: it sends every key in `.env`, and with the
Isaac Lab image's `SKYPILOT_DOCKER_PASSWORD` there SkyPilot asks for the
registry server and user too and refuses to launch. `isaaclab/lab.sh` still
launches the Isaac Lab tasks with `--secret-file .env`. `launch.sh` also
refuses a task that would upload more than 200 MB (`LAUNCH_MAX_UPLOAD_MB`)
from this machine through `file_mounts`: a 0.9 GB dataset took over 45
minutes from a home connection while the cluster billed. Put the data on the
Hugging Face Hub for the task to download, or set `ALLOW_UPLOAD=1`. Every
task tears its cluster down after it goes idle.

Only RunPod works today. Some tasks also list vast.ai GPUs, but Vast does not
work with SkyPilot 0.13, so those candidates fail and the launch fails over to
RunPod; see [isaac](isaac/README.md#limits). A training task can run on vast.ai
as it is without SkyPilot; see [vast](../vast/README.md).

## Training and dev boxes (root uv project)

These sync the repository as the workdir and run `uv sync` on a stock VM.
Their Vast candidates (RTX 3090/4090/5090, L40S and more) fail over as above.

| Task              | Runs                                                                     | RunPod GPUs                          | Cap/hour | Idle stop | `.env`                      | Guide                                                                           |
| ----------------- | ------------------------------------------------------------------------ | ------------------------------------ | -------- | --------- | --------------------------- | ------------------------------------------------------------------------------- |
| `train.yaml`      | `src/train.py +experiment=$EXP`                                          | RTX PRO 4500                         | $1.00    | 5 min     | `WANDB_API_KEY`             | [Train an experiment](../README.md#train-an-experiment)                         |
| `train_act.yaml`  | `scripts/train_lerobot.sh act` on `dataset/$DATASET` (default SO-101)    | as `train.yaml`                      | $1.00    | 5 min     | `WANDB_API_KEY`             | [Train ACT or PI0](../README.md#train-lerobot-act-or-pi0-on-the-so-101-dataset) |
| `train_pi0.yaml`  | `scripts/train_lerobot.sh pi0` on `dataset/$DATASET` (default SO-101)    | 48 GB: RTX A6000, RTX 6000 Ada, L40S | $1.50    | 5 min     | `WANDB_API_KEY`, `HF_TOKEN` | [Train ACT or PI0](../README.md#train-lerobot-act-or-pi0-on-the-so-101-dataset) |
| `train_pi05.yaml` | `scripts/train_lerobot.sh pi05` on `dataset/$DATASET`, pushed to the Hub | 96 GB: RTX PRO 6000                  | $2.50    | 10 min    | `WANDB_API_KEY`, `HF_TOKEN` | [Train pi0.5](#train-pi05)                                                      |
| `dev.yaml`        | nothing; drive it with `sky exec dev` or `ssh dev`                       | as `train.yaml`                      | $1.00    | 30 min    | none                        | [Dev cluster](../README.md#run-your-own-code-on-a-dev-cluster)                  |

`EXP` picks `conf/experiment/<EXP>.yaml`. It has no default, so a launch
without it fails before any VM is provisioned:

```
skypilot/launch.sh --env EXP=E001-R001 -r skypilot/train.yaml
```

### Train pi0.5

`train_pi05.yaml` fine-tunes pi0.5 from `lerobot/pi05_base`: the vision
encoder frozen, the language model and action expert trained in float32,
compiled, batch 16 for 12,000 steps on an RTX PRO 6000 (96 GB), about 4.6
hours and $10. Its setup downloads `pi05_base` (or, with `BASE_REPO` and
`BASE_REVISION`, a checkpoint another run pushed, to train on from) and the
dataset `DATASET_REPO` from the Hub, failing if either takes over 15
minutes, then adds a step to the `policy_preprocessor.json` that crops
`side_cam` to the pad, so training,
evaluation and the instruction probe all see the same crop. Each checkpoint's
`pretrained_model` is pushed, once saved, to the private repo `HUB_REPO` on
the branch `step-<step>`, the last one also to `main`; an empty `HUB_REPO`
pushes nothing. The run and its evaluation are recorded in
[experiments/mahjong](../experiments/mahjong/README_zh_hant.md#23-pi05-的完整流程).

```sh
skypilot/launch.sh -c pi05-reach -i 10 --down skypilot/train_pi05.yaml \
  --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k
```

## Isaac Sim and Isaac Lab (private image)

These run on a private copy of NVIDIA's Isaac Lab image, built from
[docker/isaac-lab](../docker/isaac-lab/README.md), on RunPod only. They need
`--env ACCEPT_EULA=Y` to accept the Isaac Sim license, and
`SKYPILOT_DOCKER_PASSWORD` in `.env` is a read-only GHCR token for pulling the
image. `setup` refuses hosts with an old NVIDIA driver or without NVIDIA's
graphics libraries.

| Task                 | Runs                                                                                 | Image       | RunPod GPUs                        | Cap/hour | Idle stop | `.env`                                      | Guide                                             |
| -------------------- | ------------------------------------------------------------------------------------ | ----------- | ---------------------------------- | -------- | --------- | ------------------------------------------- | ------------------------------------------------- |
| `isaac/task.yaml`    | Isaac Lab 2.3.2's own RSL-RL training, Isaac Sim 5.1                                 | `2.3.2`     | RTX 5090, RTX PRO 4500, L40S       | $1.20    | 10 min    | `SKYPILOT_DOCKER_PASSWORD`, `WANDB_API_KEY` | [isaac](isaac/README.md)                          |
| `isaaclab/lab.yaml`  | this repository's light box tasks on Isaac Lab `c9f9e22`, through `lab.sh`           | `3.0.0-rc1` | A40, RTX A6000, RTX 6000 Ada, L40S | $1.00    | 20 min    | `SKYPILOT_DOCKER_PASSWORD`                  | [src/env/lightbox](../src/env/lightbox/README.md) |
| `render_replay.yaml` | `scripts/replay/render_replay_isaac_sim.py` on a bundle from `build_replay_stage.py` | `3.0.0-rc1` | as `isaaclab/lab.yaml`             | $1.00    | 20 min    | `SKYPILOT_DOCKER_PASSWORD`                  | the comments at the top of the file               |

`isaac/` and `isaaclab/` differ in where Isaac Lab comes from. `isaac/` runs
the Isaac Lab 2.3.2 that ships in the image, at `/workspace/isaaclab`.
`isaaclab/` uses the 3.0 image only for its system libraries, and installs
Isaac Lab at the commit `docker/isaaclab-newton-cpu` also pins, so the light
box tasks run the same on a CPU and here.

`isaac/gui.sh` starts a localhost-only VNC display on the cluster and runs an
app on it. `isaac/README.md` and `courses/isaac-sim-basics/` use it;
`isaaclab/lab.sh gui` runs a SkyPilot job on the display `lab.yaml` starts.
