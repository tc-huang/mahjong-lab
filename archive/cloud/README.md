# archive/cloud

English | [繁體中文](README_zh_hant.md)

The cloud launchers that jobs no longer run through, archived on
2026-11-01. The jobs run on vast.ai with
[`cloud/vast/vast.py`](../../cloud/README.md), on secure-cloud or
community hosts. Files are kept as
they were, for the experiment records that name them; nothing here runs
from `main`, and ruff, pre-commit and pytest skip it.

A file that was at `cloud/<path>` is now at `archive/cloud/<path>`. Paths
inside the files still name `cloud/`: to run one as it ran, check out the
commit before this archive.

| Path                       | Was                                                                                       | Last on a real host | Replaced by                                         |
| -------------------------- | ----------------------------------------------------------------------------------------- | ------------------- | --------------------------------------------------- |
| `skypilot/`                | SkyPilot tasks and `launch.sh` for RunPod's secure cloud; PI0, SmolVLA and VLABench tasks | 2026-10-13          | `cloud/vast/vast.py` with the `cloud/jobs` yamls    |
| `skypilot/isaaclab/lab.sh` | the dev cluster's `up`, `run` and `gui`                                                   | not recorded        | `cloud/vast/community.sh cloud/jobs/lab.yaml`       |
| `runpod/runpod.py`         | the training tasks on RunPod's community cloud, through its GraphQL API                   | 2026-10-14          | `cloud/vast/vast.py --community`                    |
| `vast/community.sh`        | a job on a community host, from renting to results at home                                | 2026-10-30          | `cloud/vast/vast.py --community --follow`           |
| `vast/legacy/`             | vast.ai host scripts for acceptance, evaluation, DAgger and recording                     | see its section     | the `cloud/jobs` jobs and `cloud/vast/community.sh` |
| `../tests/test_runpod.py`  | `runpod.py`'s offline tests                                                               |                     |                                                     |

`cloud/skypilot/isaaclab/lab.yaml` was not archived: `vast.py` still
runs it, so it moved to `cloud/jobs/lab.yaml`. SkyPilot itself is no longer
a dependency: run these tasks again with SkyPilot installed on its own,
e.g. `uvx --from 'skypilot[runpod]' sky`. `scripts/vlabench/` stays in
use, reading runs of `skypilot/vlabench_eval.yaml`.

## The vast.ai legacy scripts

`vast/legacy/` holds the scripts the jobs of `cloud/jobs` and `vast.py --follow` took the place of, kept for what they record and for the experiment records that name them. To run one as a record does, check out the last commit with it directly in `cloud/vast/`: `ccd177e` for the first six below, `da94574` for the last four.

| Script               | What it did                                                                                              | Taken over by                                                                    |
| -------------------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `record_tray.sh`     | a recording's acceptance, recording, checks and push, on vast.ai                                         | `cloud/jobs/accept.yaml`, then `cloud/jobs/record.yaml`                          |
| `eval_tray.sh`       | ran a host script on a community host and brought its results home                                       | `cloud/vast/vast.py --follow`, with any job or `lab.yaml`'s `CMD`                |
| `eval_tray.py`       | evaluated a tray model from the Hub                                                                      | `cloud/jobs/eval.yaml`, for any task                                             |
| `accept_tray.py`     | the tray policy's acceptance in two configs                                                              | `cloud/jobs/accept.yaml`, one config a run                                       |
| `accept_rack.py`     | the stand and rack policies' acceptance, traced or run twice                                             | `cloud/jobs/lab.yaml` with `CMD` running the `run_*` tool, run as often as asked |
| `dagger_tray.py`     | simulated DAgger on the tray task                                                                        | `cloud/jobs/dagger.yaml`                                                         |
| `eval_tray_many.py`  | evaluated several tray models on one host                                                                | `cloud/jobs/eval.yaml` with `REPO=a@rev,b@rev` and `TRACE=first`                 |
| `eval_tray_sweep.py` | evaluated one tray model at several `n_action_steps`                                                     | `cloud/jobs/eval.yaml` with `N_ACTION_STEPS=5,10` and `TRACE=none`               |
| `validate_tray.py`   | the checks before one tray recording: an acceptance with every option on, then three models' evaluations | the accept job, then the eval job, as below                                      |
| `merge_datasets.py`  | merged the recording and other datasets on the training host                                             | nothing yet: run it from `da94574`                                               |

`ovphysx_gates.py`, the gates of moving the cloud's physics to ovphysx, was archived on 2026-11-01 once that migration was done. To run it as it ran, check out `91661ad`, the last commit with it in `cloud/vast/`, and give it to `lab.yaml`'s `CMD`.

What they had learned went with them into the jobs: the OpenMP pools sized by the cores seen (`run_lab.sh`), the PhysX warnings filtered out, the acceptance's 128 episodes passing with 125 and none pushing a tile, the flags each `run_*` tool takes, the resume from the Hub and the push of what a failed recording finished (`record.py`), the page cache kept clear of the weights and ACT's missing `compile_model` (`job_common.py`, `eval.py`), DAgger's seed apart from the recordings', and, in `vast.py`, renting by machine as hosts renumber their offers, the polling of `DONE`, the copy tried again and its file count checked. The old accept scripts' `EPISODES` was a total split over the environments; the accept job's is each environment's.

The last four kept what follows:

- `eval_tray_many.py` kept each traced batch's first camera frames only, where a reset's leftover tiles show, and `eval_tray_sweep.py` none, so that the results came home in minutes: the eval job's `TRACE=first` and `TRACE=none`.
- `validate_tray.py` accepted the policy with everything the next recording might turn on: the start held still for 10 steps (record.py's `--skip-frames`), the arm's base moved up to 5 mm and 3°, `front_cam` 5 mm and 1°, the tray 5 mm and 3°, front_cam's frames kept to look at; then evaluated models on the first episodes with `--settle-steps 10`. As jobs: the accept job with `RECORD_ARGS="--start-still --skip-frames 10 --arm-shift-mm 5 --arm-turn-deg 3 --cam-shift-mm 5 --cam-turn-deg 1 --tray-shift-mm 5 --tray-turn-deg 3"`, which keeps the frames itself when front_cam moves, then the eval job with `SERVE_ARGS="--settle-steps 10" TRACE=first`.
- `merge_datasets.py` put a recording, downloaded from its Hub repo at a revision unless already in `~/datasets`, and directories on the host after it, into `~/datasets/OUT`, which the training job trains on instead of downloading one. A directory named twice was taken twice, its episodes weighed double in training's sampling, and the merged episode and frame counts were checked against the sum of the parts. It used LeRobot's `aggregate_datasets`.
