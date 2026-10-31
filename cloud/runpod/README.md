# runpod

English | [繁體中文](README_zh_hant.md)

> **Frozen.** `runpod.py` last ran on a real pod on 2026-10-14; later
> changes, the organization's token (2026-10-29) and the 15-minute
> self-stop among them, ran only `tests/test_runpod.py`, which also fails
> when a change to the `vast.py` code it uses breaks it. Add no features
> here; before renting with it again, run a short job first, e.g.
> `cloud/jobs/test.yaml`, and date the run here.

Runs a SkyPilot training task on RunPod's community cloud without SkyPilot,
whose RunPod catalog holds only the secure cloud. `runpod.py` rents a
pod through RunPod's GraphQL API and runs the task yaml's `envs`, `setup`
and `run` as [vast](../vast/README.md)'s `vast.py` builds them, so the
training is the same as on SkyPilot.

## Setup

- RunPod's API key in `~/.runpod/config.toml`, where `runpodctl config`
  writes it.
- The SSH key is vast's: `~/.ssh/id_ed25519`, or `VAST_SSH_KEY`. Its public
  key goes to the pod as `PUBLIC_KEY`.
- The task's secrets come as vast's do, `HF_TOKEN` being `HF_TOKEN_JOBS`,
  the organization's token, which also opens the job's repos before the
  pod is rented ([jobs](../jobs/README.md#hub-repos-and-the-token)).
  Community hosts are run by individuals: leave the other secrets off with
  `--no-secret`.

## Usage

```bash
uv run python cloud/runpod/runpod.py offers      # GPUs with 90 GB or more, and their prices
uv run python cloud/runpod/runpod.py --state NAME launch --commit <sha> \
  --env DATASET_REPO=... --env HUB_REPO=tc-huang-mahjong/...    # scripts to outputs/runpod/preview_*
uv run python cloud/runpod/runpod.py --state NAME launch ... --yes   # rents it and starts
uv run python cloud/runpod/runpod.py --state NAME status | stop | terminate
uv run python cloud/runpod/runpod.py --state NAME exec '<command>' < input
```

- One RTX PRO 6000 Blackwell Server Edition, community cloud, image
  `runpod/base:0.7.0-cuda1281-ubuntu2404`, 40 GB container disk and a
  250 GB volume on `/workspace`. On 2026-10-14 it cost $1.69 an hour plus
  the disk, $1.73 in all, and trained pi0.5 at 1.59 steps a second.
- A stopped pod wipes its container disk and keeps its volume, so the work
  goes on the volume: `~/sky_workdir`, `~/datasets`, `~/pi05_base` and
  `~/.cache` are links into `/workspace`. The training log is
  `~/sky_workdir/train.log`; the run writes its exit code to
  `~/sky_workdir/DONE`.
- `--hold` uploads everything and starts nothing; `launch --resume` starts
  it, or reruns on the same pod after a fix is committed.

## Stopping and terminating

Nothing here terminates a pod: `terminate` does, by hand, once its results
are safe elsewhere, checked file by file. Two things stop it, keeping the
volume:

- A watchdog on this machine stops it after `--max-hours` (4.5 by default).
- The pod stops itself, should this machine lose its connection:
  `~/sky_workdir/self_stop.sh` stops it 15 minutes after `DONE`, or at
  `--max-hours`, with the key RunPod puts in each pod's environment. On
  2026-10-14 that key read its own pod through the GraphQL API, and
  `runpodctl get pod` with it was refused; its `podStop` has not yet run on a
  real pod, so the watchdog stays. Its log is `~/sky_workdir/self_stop.log`.
