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
```

- `--env` sets the task's `envs` as `sky launch --env` does, and refuses a
  key the task lacks.
- The code is `git archive` of the commit: nothing uncommitted goes along.
- Offers: one RTX PRO 6000 (96 GB), a data center, verified, reliability 0.98
  or more, driver 580.65 or later, at most $2.1 an hour, the cheapest first.
  Image `vastai/base-image:cuda-12.8.1-auto`, 220 GB of disk.
- A watchdog started with the instance destroys it after `--max-hours`
  (2.5 by default) whatever else happens.
- `finish` destroys the instance once the run has succeeded and the Hub's
  `main` holds the weights, and leaves a failed run's instance up for a
  look, the watchdog still bounding it. After a fix is committed,
  `launch --resume --commit <new sha>` reruns on the same instance, whose
  setup then takes seconds.
- State, the watchdog's log and the end of the training log go to
  `outputs/vast/`.
