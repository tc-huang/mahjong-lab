# vast

English | [繁體中文](README_zh_hant.md)

Runs a SkyPilot training task on vast.ai's secure cloud (verified data
centers) without SkyPilot, which cannot rent from vast.ai at 0.13 (see
[skypilot](../skypilot/README.md)). `vast_train.py` talks to vast.ai's REST
API and runs the task yaml's `envs`, `setup` and `run` as they are, so the
training is the same as on SkyPilot; SkyPilot's files are left alone.

## Setup

- vast.ai's API key in `~/.config/vastai/vast_api_key`, where the vastai
  CLI's `set api-key` writes it.
- The SSH key is `~/.ssh/id_ed25519`, or `VAST_SSH_KEY`. Its public key is
  attached to each instance once it is created: the key registered on the
  account alone (SkyPilot's RSA key) was refused.
- The task's secrets come from the shell, the repository's `.env` or, for
  `WANDB_API_KEY`, `~/.netrc`, as `skypilot/launch.sh` takes them.

## Usage

```bash
uv run python vast/vast_train.py offers          # the offers that pass the filters
uv run python vast/vast_train.py launch --commit <sha> \
  --env DATASET=... --env TRAIN_ARGS="..."       # prints the offer; scripts to outputs/vast/preview_*
uv run python vast/vast_train.py launch --commit <sha> --env ... --yes   # rents it and starts
uv run python vast/vast_train.py finish --repo <Hub model repo>          # waits, checks the push, destroys
uv run python vast/vast_train.py status | logs [N] | destroy
uv run python vast/vast_train.py exec '<command>' < input
uv run python vast/vast_train.py --state rec copy <dir> --to train <dest dir>
```

`--state NAME` keeps an instance's state in `outputs/vast/NAME.json`, so a
recording and a training instance can run at once.

- `--env` sets the task's `envs` as `sky launch --env` does, and refuses a
  key the task lacks.
- The code is `git archive` of the commit: nothing uncommitted goes along.
- Offers: one RTX PRO 6000 (96 GB), a data center, verified, reliability 0.98
  or more, driver 580.65 or later, at most $2.1 an hour, the cheapest first.
  Image `vastai/base-image:cuda-12.8.1-auto`, 220 GB of disk.
- A watchdog started with the instance stops it after `--max-hours`
  (2.5 by default) whatever else happens: the GPU is released and only
  the disk is billed, so a checkpoint or recording not yet pushed is kept.
  `--watchdog destroy` destroys it instead; on 2026-10-14 that default
  destroyed a training instance the credit guard had stopped, with its
  last checkpoint not yet pushed.
- `finish` destroys the instance once the run has succeeded and the Hub's
  `main` holds the weights, and leaves a failed run's instance up for a
  look, the watchdog still bounding it. After a fix is committed,
  `launch --resume --commit <new sha>` reruns on the same instance, whose
  setup then takes seconds.
- State, the watchdog's log and the end of the training log go to
  `outputs/vast/`.

## Community hosts

`--community` drops the data center and verification filters: hosts run by
individuals cost about half as much, but whoever runs one can read what the
instance holds. Nothing secret goes to them:

- `--no-secret NAME` leaves a task's secret out; the training task then
  needs `HUB_REPO=` (no pushes), `--wandb.enable=false` in `TRAIN_ARGS` and a
  public base checkpoint. PaliGemma's tokenizer, gated, loads from the Hub
  cache without a token: copy `~/.cache/huggingface/hub/models--google--paligemma-3b-pt-224`
  over (5 MB).
- `--image nvcr.io/nvidia/isaac-lab:3.0.0-rc1` runs
  `skypilot/isaaclab/lab.yaml` on NVIDIA's public image instead of the
  private copy, which needs the registry token. vast.ai's SSH mode replaces
  the image's entrypoint and logs in as root, and with
  `NVIDIA_DRIVER_CAPABILITIES=all` the host exposes the NVIDIA graphics and
  Vulkan libraries Isaac Sim renders with.
- `--run vast/record_tray.sh` records instead of the task's run: the tray
  policy's PhysX acceptance first, the recording only if it passes, then
  `hover_dwell.py --check`.
- `copy` moves the dataset from the recording instance to the training one,
  held with `--hold` until it arrives, over SSH with a key made for the
  copy, and compares both sides' files and sizes. The training task uses a
  dataset already in `~/datasets/$DATASET` instead of downloading it.
- Rank offers by what the whole run costs: some hosts charge $0.016 per GB
  downloaded, and Isaac Lab's image and Isaac Sim come to about 50 GB.
