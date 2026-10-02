# skypilot

English | [繁體中文](README_zh_hant.md)

SkyPilot tasks for cloud GPUs, launched from the repository root with the
SkyPilot CLI of the root uv project. Set it up once as in
[Test on cloud GPUs](../README.md#test-on-cloud-gpus-with-skypilot). Every task
reads its secrets from `.env` at the repository root through
`--secret-file .env`, and tears its cluster down after it goes idle.

Only RunPod works today. Some tasks also list vast.ai GPUs, but Vast does not
work with SkyPilot 0.13, so those candidates fail and the launch fails over to
RunPod; see [isaac](isaac/README.md#limits).

## Training and dev boxes (root uv project)

These sync the repository as the workdir and run `uv sync` on a stock VM.
Their Vast candidates (RTX 3090/4090/5090, L40S and more) fail over as above.

| Task             | Runs                                                                  | RunPod GPUs                          | Cap/hour | Idle stop | `.env`                      | Guide                                                                           |
| ---------------- | --------------------------------------------------------------------- | ------------------------------------ | -------- | --------- | --------------------------- | ------------------------------------------------------------------------------- |
| `train.yaml`     | `src/train.py +experiment=$EXP`                                       | RTX PRO 4500                         | $1.00    | 5 min     | `WANDB_API_KEY`             | [Train an experiment](../README.md#train-an-experiment)                         |
| `train_act.yaml` | `scripts/train_lerobot.sh act` on `dataset/$DATASET` (default SO-101) | as `train.yaml`                      | $1.00    | 5 min     | `WANDB_API_KEY`             | [Train ACT or PI0](../README.md#train-lerobot-act-or-pi0-on-the-so-101-dataset) |
| `train_pi0.yaml` | `scripts/train_lerobot.sh pi0` on `dataset/$DATASET` (default SO-101) | 48 GB: RTX A6000, RTX 6000 Ada, L40S | $1.50    | 5 min     | `WANDB_API_KEY`, `HF_TOKEN` | [Train ACT or PI0](../README.md#train-lerobot-act-or-pi0-on-the-so-101-dataset) |
| `dev.yaml`       | nothing; drive it with `sky exec dev` or `ssh dev`                    | as `train.yaml`                      | $1.00    | 30 min    | none                        | [Dev cluster](../README.md#run-your-own-code-on-a-dev-cluster)                  |

`EXP` picks `conf/experiment/<EXP>.yaml`. It has no default, so a launch
without it fails before any VM is provisioned:

```
sky launch --secret-file .env --env EXP=E001-R001 -r skypilot/train.yaml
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
