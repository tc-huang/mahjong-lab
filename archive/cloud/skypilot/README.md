# skypilot

English | [繁體中文](README_zh_hant.md)

> **Frozen.** `launch.sh` and the tasks here last ran on a real host on
> 2026-10-13 (pi0.5's training on a RunPod RTX PRO 6000,
> [quantile stats](../../../experiments/mahjong/v1_lerobot_quantile_stats_zh_hant.md));
> jobs run on [vast](../../../cloud/vast/README.md) now, and later changes here ran
> only the offline tests. The task yaml format stays maintained:
> `cloud/jobs` and `isaaclab/lab.yaml`, which `vast.py` runs, are written
> in it. Add no features here; before launching with it again, run
> `cloud/jobs/test.yaml` once, and date the run here.

The mahjong project's SkyPilot tasks for cloud GPUs, launched from
the repository root with the SkyPilot CLI of its uv project. Set it up once as in
[One-time setup](#one-time-setup). Launch the
training tasks with `cloud/skypilot/launch.sh`: it passes, by name with `--secret`,
only the keys a task lists under `secrets:` with the value `null`, each taken
from the shell, else from `.env` (see [One-time setup](#one-time-setup)), else, for
`WANDB_API_KEY`, from the `uv run wandb login` entry in `~/.netrc`. Do not use
`--secret-file .env` for them: it sends every key in `.env`. `launch.sh` also
refuses a task that would upload more than 200 MB (`LAUNCH_MAX_UPLOAD_MB`)
from this machine through `file_mounts`: a 0.9 GB dataset took over 45
minutes from a home connection while the cluster billed. Put the data on the
Hugging Face Hub for the task to download, or set `ALLOW_UPLOAD=1`. It
syncs HEAD's files, from `git archive`, as the workdir rather than the
checkout, so `.skyignore` no longer decides what goes; it refuses a working
tree with uncommitted changes, untracked files among them, and passes
HEAD's SHA as `GIT_COMMIT`. Every
task tears its cluster down after it goes idle.

Only RunPod works today. Vast does not work with SkyPilot 0.13, and on
2026-10-12 it rented a far larger machine than the task asked for, so no task
lists Vast any more; see [isaac](https://github.com/tc-huang/isaac-lab-notes/blob/main/skypilot/isaac/README.md#limits). A training task can run on vast.ai
as it is without SkyPilot; see [vast](../../../cloud/vast/README.md). The tasks
that the courses share, such as the Isaac Lab image's own Isaac Lab 2.3.2,
are in [skypilot](https://github.com/tc-huang/isaac-lab-notes/blob/main/skypilot/README.md).

## One-time setup

```sh
uv sync
source .venv/bin/activate
sky check runpod
brew install --cask tigervnc-viewer   # only for the Isaac Lab GUI
uv run pytest                         # run the unit tests before launching
```

- `ACCEPT_EULA=Y` accepts the NVIDIA Isaac Sim license; without it the Isaac
  Lab setup fails.
- Clusters are deleted once idle, with their files; an open SSH session,
  the VNC tunnel included, counts as use.
- SkyPilot writes secrets in plain text into the setup script on the pod
  (`/tmp/sky_setup_*`); do not print or share that file.

## Training and dev boxes

These sync this directory as the workdir and run `uv sync` on a stock VM.

| Task                         | Runs                                                                                 | RunPod GPUs                          | Cap/hour | Idle stop | `.env`                      | Guide                                         |
| ---------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------ | -------- | --------- | --------------------------- | --------------------------------------------- |
| `cloud/jobs/train_act.yaml`  | `scripts/train_lerobot.sh act` on the Hub dataset `DATASET_REPO`                     | RTX PRO 4500                         | $1.00    | 5 min     | `HF_TOKEN`                  | [Train ACT or PI0](#train-lerobot-act-or-pi0) |
| `train_pi0.yaml`             | `scripts/train_lerobot.sh pi0` on the Hub dataset `DATASET_REPO`                     | 48 GB: RTX A6000, RTX 6000 Ada, L40S | $1.50    | 5 min     | `WANDB_API_KEY`, `HF_TOKEN` | [Train ACT or PI0](#train-lerobot-act-or-pi0) |
| `cloud/jobs/train_pi05.yaml` | `scripts/train_lerobot.sh pi05` on the Hub dataset `DATASET_REPO`, pushed to the Hub | 96 GB: RTX PRO 6000                  | $2.50    | 10 min    | `HF_TOKEN`                  | [Train pi0.5](#train-pi05)                    |
| `dev.yaml`                   | nothing; drive it with `sky exec dev` or `ssh dev`                                   | RTX PRO 4500                         | $1.00    | 30 min    | none                        | [Dev cluster](#dev-cluster)                   |

### Train LeRobot ACT or PI0

`scripts/train_lerobot.sh` runs `lerobot-train` on the local LeRobot dataset
that `DATASET_ROOT` names; it stops when none is set. Flags after the policy
name override the presets in the script. Checkpoints go to
`outputs/lerobot/<job name>/checkpoints/`.

```sh
export DATASET_ROOT=dataset/mahjong_v1/reach07_twos
scripts/train_lerobot.sh act
scripts/train_lerobot.sh act --steps=2 --batch_size=2 --num_workers=0  # smoke test
scripts/train_lerobot.sh pi0 --trackio.enable=true
```

Local runs use Trackio with `--trackio.enable=true`; the store is under
`outputs/lerobot/<job name>/trackio/`.

PI0 fine-tunes `lerobot/pi0_base` (14 GB download, Gemma license) and loads
its tokenizer from the gated `google/paligemma-3b-pt-224`: accept that license
on Hugging Face and set `HF_TOKEN`. The preset needs a 48 GB GPU; on 24 GB, add
`--policy.train_expert_only=true` or lower `--batch_size`.

> [!NOTE]
> The PI0 preset passes `lerobot-train` argument parsing but has not trained
> yet, and batch 32 fitting in 48 GB is an estimate. Start with a short run
> such as `--steps=500` before a full one.

Resume a run from its last checkpoint:

```sh
uv run lerobot-train --resume=true \
  --config_path=outputs/lerobot/<job name>/checkpoints/last/pretrained_model/train_config.json
```

On cloud GPUs, the pod downloads the Hub dataset `DATASET_REPO` to
`~/datasets/$DATASET`, and setup stops without either; a dataset only on this
machine goes to the Hub first (`src/data/push_to_hub.py`). `train_act.yaml`
needs only `HF_TOKEN`, the organization's token
([jobs](../../../cloud/jobs/README.md#hub-repos-and-the-token)): it logs to Trackio
and pushes the run beside each checkpoint of `HUB_REPO`, the last one's
`training_state` to `main`'s `training_state/` too. `train_pi0.yaml`
also needs `WANDB_API_KEY` to publish its last checkpoint and Trackio store
as the W&B artifact `lerobot/<job name>`. Extra
flags go through `TRAIN_ARGS`. The v1 ACT run is
recorded in
[experiments/mahjong](../../../experiments/mahjong/v1_act_tray01_red_zh_hant.md).

```sh
cloud/skypilot/launch.sh -r cloud/jobs/train_act.yaml \
  --env DATASET=tray01_red --env DATASET_REPO=tc-huang/mahjong_v1_tray01_red
cloud/skypilot/launch.sh --env TRAIN_ARGS="--steps=10000" -r cloud/skypilot/train_pi0.yaml \
  --env DATASET=tray01_red --env DATASET_REPO=tc-huang/mahjong_v1_tray01_red
```

Clusters tear down after they go idle, so for `train_pi0.yaml` the wandb
artifact is the only copy of a cloud checkpoint. It holds the whole last
checkpoint, `pretrained_model` and `training_state`, so a download can be
run or resumed like a local one. Download it with the job name printed in
the run log (also the wandb run name):

```sh
uv run wandb artifact get --root outputs/lerobot/<job name>/checkpoints/last \
  <wandb entity>/lerobot/<job name>:latest
```

### Train pi0.5

`train_pi05.yaml` fine-tunes pi0.5 from `lerobot/pi05_base`: the vision
encoder frozen, the language model and action expert trained in float32,
compiled, batch 16 for 12,000 steps on an RTX PRO 6000 (96 GB), about 4.6
hours and $10. Its setup downloads `pi05_base` (or, with `BASE_REPO` and
`BASE_REVISION`, a checkpoint another run pushed, to train on from) and the
dataset `DATASET_REPO` from the Hub, failing if either takes over 15
minutes, and edits its `policy_preprocessor.json`, which each checkpoint
carries, so training, evaluation and the instruction probe process alike;
`CROP_SIDE_CAM=1` adds a crop of `side_cam` to the pad, for v0's datasets,
the only ones with a `side_cam`. `DATASET` and `DATASET_REPO` are required. Each checkpoint's
`pretrained_model` is pushed, once saved, to the private repo `HUB_REPO` on
the branch `step-<step>`, the last one also to `main`; an empty `HUB_REPO`
pushes nothing. The run and its evaluation are recorded in
[experiments/mahjong](../../../experiments/mahjong/v0_pipeline_zh_hant.md#23-pi05-的完整流程).

```sh
cloud/skypilot/launch.sh -c pi05-tray -i 10 --down cloud/jobs/train_pi05.yaml \
  --env DATASET=mahjong_v1_tray07_twos \
  --env DATASET_REPO=tc-huang/mahjong_v1_tray07_twos \
  --env AMP=bf16 --env HUB_REPO=tc-huang/<model repo>
```

### Dev cluster

`cloud/skypilot/dev.yaml` provisions a GPU box, syncs the repository, and runs
`uv sync`, but runs nothing else. It tears down after 30 idle minutes; an open
SSH session counts as activity.

```sh
sky launch -c dev cloud/skypilot/dev.yaml
sky exec dev -- uv run python path/to/your_script.py
```

Each `sky exec` re-syncs the working tree first. The sync never deletes remote
files, so remove stale outputs by hand. Other useful commands:

```sh
ssh dev           # interactive shell; the code is in ~/sky_workdir
sky status        # list clusters
sky down dev      # tear down now
```

## VLABench evaluation (authors' pipeline)

`vlabench_eval.yaml` evaluates an official VLABench checkpoint the way its
model card does: the policy server of the authors' openpi fork, and its
`examples/vlabench/eval.py` on the fixed episodes of VLABench's evaluation
tracks. It does not use this uv project; setup builds the fork's own uv
environment and the eval client's Python 3.10 one, at the commits pinned in
the task. The defaults are `VLABench/pi05-primitive-10task` on the five
mahjong cells (`select_mahjong` on tracks 1, 2, 4 and 6,
`select_unique_type_mahjong` on track 3), 50 episodes each. No secrets.

```sh
# set up, then a 2-episode smoke run of one cell
cloud/skypilot/launch.sh -c vlabench -i 15 --down cloud/skypilot/vlabench_eval.yaml \
  --env N_EPISODE=2 --env CELLS=track_1_in_distribution:select_mahjong
# every cell, 50 episodes each; skips setup
sky exec vlabench cloud/skypilot/vlabench_eval.yaml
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
recorded in [experiments/vlabench](../../../experiments/vlabench/README_zh_hant.md).

`LEROBOT_POLICY` (with `LEROBOT_REVISION`) evaluates a LeRobot checkpoint
from the Hub with the same `eval.py` and episodes:
`src/vlabench/openpi_server.py` serves it over the fork's websocket protocol, so its
success rates compare with the official checkpoint's. It needs
`--secret HF_TOKEN` for PaliGemma's gated tokenizer. Run 3 cells at a time
(`--env PARALLEL=3`) on a 50 GB pod.

```sh
HF_TOKEN=... cloud/skypilot/launch.sh -c vlabench -i 15 --down \
  cloud/skypilot/vlabench_eval.yaml --secret HF_TOKEN \
  --env LEROBOT_POLICY=tc-huang/pi05_vlabench_mahjong \
  --env LEROBOT_REVISION=<commit> --env PARALLEL=3
```

### Train pi0.5 on VLABench's data

`vlabench_train.yaml` trains pi0.5 as `train_pi05.yaml` does, but on the
episodes of VLABench's own fine-tuning dataset whose instruction contains
`VLABENCH_TASK`, as close as LeRobot gets to the authors' openpi config
`pi05_ft_vlabench_primitive`. Setup builds the dataset with
`scripts/vlabench/finetune_dataset.py` (those episodes' videos, LeRobot's
feature names, the frame ranges the dataset's episode table gets wrong, and
the normalization stats of `VLABench/pi05-primitive-10task`); the preprocessor
writes the prompt without the state and augments the images as openpi does
(`src/models/openpi_processors.py`); and training predicts 10-step chunks of
actions relative to the state, the gripper absolute, with openpi's weight
decay and the shape of its learning-rate schedule. 5,800 steps of 16 see as
many mahjong samples as the authors' 30,000 steps of 32 over ten tasks. Its
checkpoints load only with `src/` on `PYTHONPATH`.

```sh
cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=5800 --save_freq=2900" \
  --env HUB_REPO=tc-huang/<model repo>
```

## Isaac Sim and Isaac Lab (RunPod)

These run on RunPod only. They need `--env ACCEPT_EULA=Y` to accept the Isaac
Sim license. `setup` refuses hosts with an old NVIDIA driver or without
NVIDIA's graphics libraries. `lab.sh` is frozen with the other
RunPod launchers: it no longer runs on a private copy of NVIDIA's image, as the
vast.ai jobs do not, and was not checked on RunPod's default image.

| Task                | Runs                                                                    | RunPod GPUs                        | Cap/hour | Idle stop | Guide                                              |
| ------------------- | ----------------------------------------------------------------------- | ---------------------------------- | -------- | --------- | -------------------------------------------------- |
| `isaaclab/lab.yaml` | this repository's mahjong tasks on Isaac Lab `v3.0.0`, through `lab.sh` | A40, RTX A6000, RTX 6000 Ada, L40S | $1.00    | 20 min    | [src/mahjong_lab](../../../src/mahjong_lab/README.md) |

`isaaclab/` installs Isaac Lab at the commit `docker/Dockerfile` also pins, so the
mahjong tasks run the same on a CPU and here. The Isaac Lab 2.3.2 that ships in
NVIDIA's image runs through [skypilot/isaac](https://github.com/tc-huang/isaac-lab-notes/blob/main/skypilot/isaac/README.md).

v0's replay renderer, `render_replay.yaml`, is archived in
[archive/v0/cloud/skypilot](../../v0/cloud/skypilot/render_replay.yaml).

`isaaclab/lab.sh gui` runs a SkyPilot job on the VNC display `lab.yaml`
starts, as `skypilot/isaac/gui.sh` does for the shared task.

### The Isaac Lab cluster

Start it, installing Isaac Lab and Isaac Sim at `v3.0.0`. `CMD=-V` makes
the launch only print the Python version instead of running `lab.yaml`'s
default `CMD`:

```sh
sky launch -c isaaclab --env ACCEPT_EULA=Y --env CMD=-V cloud/skypilot/isaaclab/lab.yaml
```

Run Python in Isaac Lab's uv project on the pod. Quote the whole command, and
give python's absolute path, as `~` would expand locally:

```sh
sky exec isaaclab "/root/IsaacLab/.venv/bin/python -c 'print(\"hello world\")'"
```

That does not sync the working tree. To run code from the repository, go
through the yaml: `sky exec` syncs first, then runs `python $CMD` from the
synced copy of this directory with `PYTHONPATH=src`; replace the path with your script:

```sh
sky exec isaaclab --env ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.yaml \
  --env "CMD=path/to/your_script.py"
```

Log in; this directory is in `~/sky_workdir` and Isaac Lab in `~/IsaacLab`:

```sh
ssh isaaclab
```

Stop. Ctrl+C on `sky launch` or `sky exec` only stops following the log, and
the job keeps running on the pod:

```sh
sky queue isaaclab      # list jobs
sky cancel isaaclab -a  # cancel all jobs, keep the pod
sky down isaaclab       # delete the pod and stop billing
sky status              # confirm nothing is left running
```

With no job and no SSH session for 20 minutes, the pod deletes itself.
`lab.sh` wraps the usual steps as subcommands (`up`, `run`, `viser`, `gui`, `vnc`,
`pull`, `push`, `down`); see the comments at the top of [`isaaclab/lab.sh`](isaaclab/lab.sh).

### VNC display

RunPod does not support UDP, so Isaac Sim's WebRTC streaming cannot work;
instead a localhost-only VNC server is reached through an SSH tunnel, with no
port opened to the outside.

`lab.yaml`'s setup has already started display `:1` on the pod with a random
VNC password. Everything below runs on the Mac, with no login to the pod and
no password to type.

Run with `DISPLAY=:1`, and the Isaac Sim window opens on the VNC display:

```sh
sky exec isaaclab --env ACCEPT_EULA=Y --env DISPLAY=:1 cloud/skypilot/isaaclab/lab.yaml \
  --env "CMD=path/to/your_script.py --viz kit"
```

`cloud/skypilot/isaaclab/lab.sh gui <python arguments>` is shorthand for the same.
The Kit window starts at the display's size. The first Kit start on a pod
compiles shaders, so the window takes 3 to 4 minutes to appear, and about 20
seconds after that. Ctrl+C only stops following the log, and the job keeps
running on the pod.

Open a background tunnel, fetch the password file and hand it to TigerVNC.
Tight with JPEG uses much less bandwidth than macOS's built-in Screen
Sharing; if it still stutters, lower `-QualityLevel` to 3:

```sh
ssh -fN -o ExitOnForwardFailure=yes -L 127.0.0.1:5901:localhost:5901 isaaclab
passwd_file=$(mktemp) && ssh isaaclab cat .vnc/passwd >"$passwd_file"
/Applications/TigerVNC.app/Contents/MacOS/vncviewer -AutoSelect=0 -PreferredEncoding=Tight \
  -QualityLevel=5 -CompressLevel=6 -RemoteResize=0 -passwd "$passwd_file" localhost:5901
rm -f "$passwd_file"
```

Close the tunnel when done; while it is open the pod does not delete itself:

```sh
pkill -f 'ssh -fN .*5901:localhost:5901'
```

## RunPod community cloud

> **Frozen.** `runpod.py` last ran on a real pod on 2026-10-14; later
> changes, the organization's token (2026-10-29) and the 15-minute
> self-stop among them, ran only `tests/test_runpod.py`, which also fails
> when a change to the `vast.py` code it uses breaks it. Add no features
> here; before renting with it again, run a short job first, e.g.
> `cloud/jobs/test.yaml`, and date the run here.

Runs a SkyPilot training task on RunPod's community cloud without SkyPilot,
whose RunPod catalog holds only the secure cloud. `runpod.py` rents a
pod through RunPod's GraphQL API and runs the task yaml's `envs`, `setup`
and `run` as [vast](../../../cloud/vast/README.md)'s `vast.py` builds them, so the
training is the same as on SkyPilot.

### Setup of runpod.py

- RunPod's API key in `~/.runpod/config.toml`, where `runpodctl config`
  writes it.
- The SSH key is vast's: `~/.ssh/id_ed25519`, or `VAST_SSH_KEY`. Its public
  key goes to the pod as `PUBLIC_KEY`.
- The task's secrets come as vast's do, `HF_TOKEN` being `HF_TOKEN_JOBS`,
  the organization's token, which also opens the job's repos before the
  pod is rented ([jobs](../../../cloud/jobs/README.md#hub-repos-and-the-token)).
  Community hosts are run by individuals: leave the other secrets off with
  `--no-secret`.

### Using runpod.py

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

### Stopping and terminating a pod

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
