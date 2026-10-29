# jobs

English | [繁體中文](README_zh_hant.md)

What runs on a cloud GPU host, whichever platform rents it. A job is a
SkyPilot task yaml (`envs`, `secrets`, `setup`, `run`) and the scripts its
`run` calls; the platforms' launchers run the same yaml:

| Platform            | Launcher                                                                                 |
| ------------------- | ---------------------------------------------------------------------------------------- |
| RunPod secure cloud | [`cloud/skypilot/launch.sh`](../skypilot/README.md)                                      |
| vast.ai             | [`cloud/vast/vast.py`](../vast/README.md); a community host's, `cloud/vast/community.sh` |
| RunPod community    | [`cloud/runpod/runpod.py`](../runpod/README.md)                                          |

A job takes its inputs from its `envs` only, and keeps what it makes off
the host as it goes: a training job pushes each checkpoint to the Hub as it
is saved (`hub_checkpoints.py`), so a host lost mid-run loses at most the
checkpoint being written.

A job runs committed code only. Each launcher sends a commit's files,
`git archive` of it, and sets `GIT_COMMIT` to its full SHA; `launch.sh` and
`community.sh` refuse a working tree with uncommitted changes, as they send
HEAD. The accept, record, eval, dagger and training jobs stop before
anything else without that commit (`git_commit.py`, exit code 8 in the
Isaac Lab jobs), and name it in what they make: the acceptance record,
`run.json` beside an evaluation's or a DAgger collection's results, with its seed, each checkpoint's Hub commit
message and pi0.5's card. The test job, which checks the code, needs none.

A checkpoint carries `training_seeds.json`, the seeds its training
episodes drew from (`src/data/training_seeds.py`), and the eval and dagger
jobs stop with exit code 10 before a run from one of them, which would lay
scenes out the model was shown; `run.json` records whether it overlaps,
null for a model without the file.

The jobs are peers: none runs another. The record job records only a
policy the accept job passed, finding its record by the same `RECORD_ARGS`,
`PHYSICS` and code; the training jobs train on a Hub dataset.

| Job               | What it does                                                                                                                       |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `accept.yaml`     | accepts the scripted policy `RECORD_ARGS` record with, on `PHYSICS`                                                                |
| `record.yaml`     | records `RECORD_ARGS`' dataset once accepted, checks it and pushes it to `HUB_DATASET`                                             |
| `eval.yaml`       | evaluates Hub checkpoints on `TASK`, several models or `N_ACTION_STEPS` in turn; `RECORD=1` records the episodes too, as a dataset |
| `dagger.yaml`     | collects simulated DAgger takeovers on the tray task                                                                               |
| `test.yaml`       | runs the Isaac Lab tests with `--run-sim` on `PHYSICS` on a GPU                                                                    |
| `train_act.yaml`  | trains ACT on a Hub dataset with `scripts/train_lerobot.sh act`                                                                    |
| `train_pi05.yaml` | fine-tunes pi0.5 from `lerobot/pi05_base` on a Hub dataset                                                                         |

The Isaac Lab jobs (all but training) set up and run alike, each with its
own yaml; `tests/test_jobs.py` keeps their hosts' setup equal to one
another's and to `cloud/skypilot/isaaclab/lab.yaml`'s. Their scripts take
`DEVICE` (`cuda:0` by default), so that, like `accept.py` and `test.py`,
they also run in the CPU image.

| Script                 | Used by                                                                        |
| ---------------------- | ------------------------------------------------------------------------------ |
| `setup_lab.sh`         | every Isaac Lab job's setup and `lab.yaml`'s: Kit's libraries, uv, Isaac Lab   |
| `run_lab.sh`           | every Isaac Lab job's run: runs its script with Isaac Lab's Python             |
| `policy_options.py`    | `accept.py` and `record.py`: the policy `RECORD_ARGS` record with, and its key |
| `policy_checkpoint.py` | `eval.py` and `dagger.py`: a Hub checkpoint, downloaded once                   |
| `git_commit.py`        | the Isaac Lab jobs but test: the code's commit, or exit 8                      |
| `hub_checkpoints.py`   | the training jobs: runs the training, pushing each checkpoint saved            |

PI0, SmolVLA and the VLABench tasks stay in [`cloud/skypilot`](../skypilot/README.md).
