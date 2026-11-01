# archive/cloud

English | [繁體中文](README_zh_hant.md)

The cloud launchers that jobs no longer run through, archived on
2026-11-01. The jobs run on vast.ai with
[`cloud/vast/vast.py`](../../cloud/vast/README.md), on secure-cloud hosts
or, through `cloud/vast/community.sh`, on community ones. Files are kept as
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
| `vast/legacy/`             | vast.ai host scripts for acceptance, evaluation, DAgger and recording                     | see its section     | the `cloud/jobs` jobs and `cloud/vast/community.sh` |
| `../tests/test_runpod.py`  | `runpod.py`'s offline tests                                                               |                     |                                                     |

`cloud/skypilot/isaaclab/lab.yaml` was not archived: `community.sh` still
runs it, so it moved to `cloud/jobs/lab.yaml`. SkyPilot itself is no longer
a dependency: run these tasks again with SkyPilot installed on its own,
e.g. `uvx --from 'skypilot[runpod]' sky`. `scripts/vlabench/` stays in
use, reading runs of `skypilot/vlabench_eval.yaml`.

The vast.ai legacy scripts' last commits and what each did are in
[cloud/vast](../../cloud/vast/README.md#legacy-scripts-archivecloudvastlegacy).
