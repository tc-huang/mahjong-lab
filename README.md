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
| `src/env/lightbox/`                           | v0, the first light box environment on Newton and Isaac Lab, to be retired                                         |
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

## Isaac Lab

Install this project into Isaac Lab's environment from here, as in
[src/env/mahjong](src/env/mahjong/README.md#running-a-task). `isaaclab
list_envs` lists only the mahjong tasks when it runs from this directory,
since it reads the nearest `pyproject.toml`; from the repository root it
lists every task Isaac Lab has, and `--keyword Mahjong` narrows them.

## Branches from before the move

On 2026-10-22 everything at the repository root that belongs to this project
moved here with the same relative paths; the from-scratch PushT work moved to
[`../scratch`](../scratch). Merging a branch that still has the old layout
moves the files of existing directories along, but leaves at their old paths
the files of directories the branch created. The `check-layout` pre-commit
hook then fails the merge commit and lists them; move each with `git mv`
under `mahjong/`.
