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
RunPod; see [isaac](isaac/README.md#limits).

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

`VLABENCH_TASK` trains instead on the episodes of VLABench's own fine-tuning
dataset whose instruction contains it, as close as LeRobot gets to the
authors' openpi config `pi05_ft_vlabench_primitive`. Setup builds the dataset
with `scripts/vlabench/finetune_dataset.py` (those episodes' videos,
LeRobot's feature names, the frame ranges the dataset's episode table gets
wrong, and the normalization stats of `VLABench/pi05-primitive-10task`); the
preprocessor writes the prompt without the state and augments the images as
openpi does (`src/models/openpi_processors.py`); and training predicts
10-step chunks of actions relative to the state, the gripper absolute, with
openpi's weight decay and the shape of its learning-rate schedule. 5,800
steps of 16 see as many mahjong samples as the authors' 30,000 steps of 32
over ten tasks. Its checkpoints load only with `src/` on `PYTHONPATH`.

```sh
skypilot/launch.sh -c pi05-vlabench -i 10 --down skypilot/train_pi05.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env CROP_SIDE_CAM=0 --env TRAIN_ARGS="--steps=5800 --save_freq=2900" \
  --env HUB_REPO=tc-huang/<model repo>
```

## VLABench evaluation (authors' pipeline)

`vlabench_eval.yaml` evaluates an official VLABench checkpoint the way its
model card does: the policy server of the authors' openpi fork, and its
`examples/vlabench/eval.py` on the fixed episodes of VLABench's evaluation
tracks. It does not use the root uv project; setup builds the fork's own uv
environment and the eval client's Python 3.10 one, at the commits pinned in
the task. The defaults are `VLABench/pi05-primitive-10task` on the five
mahjong cells (`select_mahjong` on tracks 1, 2, 4 and 6,
`select_unique_type_mahjong` on track 3), 50 episodes each. No secrets.

```sh
# set up, then a 2-episode smoke run of one cell
skypilot/launch.sh -c vlabench -i 15 --down skypilot/vlabench_eval.yaml \
  --env N_EPISODE=2 --env CELLS=track_1_in_distribution:select_mahjong
# every cell, 50 episodes each; skips setup
sky exec vlabench skypilot/vlabench_eval.yaml
rsync -a vlabench:sky_workdir/outputs/vlabench/ outputs/vlabench/
sky down vlabench
```

Each run writes `outputs/vlabench/<checkpoint>_<UTC time>/`: `run.json` (the
pins, the GPU and the MuJoCo backend), the server's and each cell's logs,
VLABench's `metrics.json` and `detail_info.json` per track and task, one video
per episode, and `summary.md`, which lists each cell's successes, the episodes
kept and a Wilson interval. VLABench drops an episode that crashes from the
success rate, so a cell can keep fewer than 50.

Where the authors' instructions do not work as written, the task departs from
them, each noted in its comments: the fork's submodules are not fetched, the
eval client's unpinned packages resolve as of 2025-11-11 (the checkpoints'
release), PyOpenGL stays at 3.1.7, and one request warms the server up before
the first episode. The job fails if any cell's `eval.py` fails. Setup stops if
MuJoCo cannot render with EGL on the host, as the authors run it;
`--env ALLOW_OSMESA=1` renders on the CPU instead. VLABench's assets come from
Google Drive through `gdown`, which can refuse when the file has been
downloaded too often; relaunching later is the fix. The runs so far are
recorded in [experiments/vlabench](../experiments/vlabench/README_zh_hant.md).

`LEROBOT_POLICY` (with `LEROBOT_REVISION`) evaluates a LeRobot checkpoint
from the Hub with the same `eval.py` and episodes:
`src/openpi_server.py` serves it over the fork's websocket protocol, so its
success rates compare with the official checkpoint's. It needs
`--secret HF_TOKEN` for PaliGemma's gated tokenizer. Run 3 cells at a time
(`--env PARALLEL=3`) on a 50 GB pod.

```sh
HF_TOKEN=... skypilot/launch.sh -c vlabench -i 15 --down \
  skypilot/vlabench_eval.yaml --secret HF_TOKEN \
  --env LEROBOT_POLICY=tc-huang/pi05_vlabench_mahjong \
  --env LEROBOT_REVISION=<commit> --env PARALLEL=3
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
