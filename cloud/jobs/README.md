# jobs

English | [繁體中文](README_zh_hant.md)

What runs on a cloud GPU host, whichever platform rents it. A job is a
SkyPilot task yaml (`envs`, `secrets`, `setup`, `run`) and the scripts its
`run` calls; the platforms' launchers run the same yaml:

| Platform            | Launcher                                              |
| ------------------- | ----------------------------------------------------- |
| RunPod secure cloud | [`cloud/skypilot/launch.sh`](../skypilot/README.md)   |
| vast.ai             | [`cloud/vast/vast_train.py`](../vast/README.md)       |
| RunPod community    | [`cloud/runpod/runpod_train.py`](../runpod/README.md) |

A job takes its inputs from its `envs` only, and keeps what it makes off
the host as it goes: a training job pushes each checkpoint to the Hub as it
is saved (`hub_checkpoints.py`), so a host lost mid-run loses at most the
checkpoint being written.

| Job               | What it does                                                    |
| ----------------- | --------------------------------------------------------------- |
| `train_act.yaml`  | trains ACT on a Hub dataset with `scripts/train_lerobot.sh act` |
| `train_pi05.yaml` | fine-tunes pi0.5 from `lerobot/pi05_base` on a Hub dataset      |

| Script               | Used by                                                             |
| -------------------- | ------------------------------------------------------------------- |
| `hub_checkpoints.py` | the training jobs: runs the training, pushing each checkpoint saved |

PI0, SmolVLA and the VLABench tasks stay in [`cloud/skypilot`](../skypilot/README.md).
