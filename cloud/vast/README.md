# vast

English | [繁體中文](README_zh_hant.md)

Runs a SkyPilot task yaml, a job of [`cloud/jobs`](../jobs/README.md) or
another, on vast.ai's secure cloud (verified data centers) without SkyPilot, which cannot rent from vast.ai at 0.13 (see
[skypilot](../../archive/cloud/skypilot/README.md)). `vast.py` talks to vast.ai's REST
API and runs the task yaml's `envs`, `setup` and `run` as they are, so a
job runs as it did on SkyPilot, now archived.
On community hosts, with no secret on them, it also trains pushing with a
token for one repo, and runs the Isaac Lab jobs of
[`cloud/jobs`](../jobs/README.md) through `community.sh`; see
[Community hosts](#community-hosts) and
[Running a job on a community host](#running-a-job-on-a-community-host).

## Setup

- vast.ai's API key in `~/.config/vastai/vast_api_key`, where the vastai
  CLI's `set api-key` writes it; the CLI is not a dependency here, so
  write the file by hand if it is not installed.
- The SSH key is `~/.ssh/id_ed25519`, or `VAST_SSH_KEY`. Its public key is
  attached to each instance once it is created: the key registered on the
  account alone (SkyPilot's RSA key) was refused.
- The task's secrets come from the shell, the repository's `.env` or, for
  `WANDB_API_KEY`, `~/.netrc`.

## Usage

```bash
uv run python cloud/vast/vast.py offers --gpus <GPU> ...   # the offers that pass the filters
uv run python cloud/vast/vast.py launch --gpus <GPU> ... --max-hours <H> --commit <sha> \
  --env DATASET=... --env TRAIN_ARGS="..."       # prints the offer; scripts to outputs/vast/preview_*
uv run python cloud/vast/vast.py launch <the same arguments> --yes      # rents it and starts
uv run python cloud/vast/vast.py finish --repo <Hub model repo>          # waits, checks the push, destroys
uv run python cloud/vast/vast.py status | logs [N] | destroy
uv run python cloud/vast/vast.py exec '<command>' < input
uv run python cloud/vast/vast.py --state rec copy <dir> --to train <dest dir>
```

`--state NAME` keeps an instance's state in `outputs/vast/NAME.json`, so a
recording and a training instance can run at once.

- `--env` sets the task's `envs` as `sky launch --env` does, and refuses a
  key the task lacks.
- The code is `git archive` of the commit: nothing uncommitted goes along.
  Without `--commit` it is `HEAD`, and a working tree with uncommitted changes,
  untracked files among them, is refused.
  A commit from before 2026-10-23 pins a submodule, which goes at that
  commit, from its checkout here (`git submodule update --init` first):
  `git archive` leaves it empty, and `uv sync` fails on that commit's
  editable dependency on it. Later commits pin none.
  The arm's meshes that `fetch_so_arm.py` fetched here, which git does not
  hold, go with it, so lab.yaml's setup finds them up to date and makes no
  GitHub API calls: hosts sharing an IP had used up the anonymous limit.
- Offers: one GPU of `--gpus`, which has no default, so no RTX PRO 6000
  is rented unasked, and takes only the names in `GPU_NAMES`, as vast.ai
  spells them: RT cores and 24 GB or more (pi0.5's training needs an
  RTX PRO 6000's 96 GB), a data center, verified, reliability 0.98
  or more, a driver no older than the task's `MIN_DRIVER` env (lab.yaml's
  580.95) or else 580.65, at most $2.1 an hour, the cheapest first,
  and a host's listing lasting at least `--max-hours` and an hour more:
  vast.ai takes the instance back when the listing ends.
  Image `vastai/base-image:cuda-12.8.1-auto`, 220 GB of disk. Host
  memory of 64 GB, or for the record job what `RECORD_ARGS`' `--workers`
  take with a fifth more (`ram_floor`): stand_rack's 3 workers peaked at
  100 GB on 2026-10-30; `--ram` says otherwise.
- A watchdog started with the instance stops it after `--max-hours`
  (required, with no default) whatever else happens: the GPU is released and only
  the disk is billed, so a checkpoint or recording not yet pushed is kept.
  `--watchdog destroy` destroys it instead; on 2026-10-14 that default
  destroyed a training instance the credit guard had stopped, with its
  last checkpoint not yet pushed.
- `finish` destroys the instance once the run has succeeded and the Hub's
  `main` holds the weights, and leaves a failed run's instance up for a
  look, the watchdog still bounding it. After a fix is committed,
  `launch --resume --commit <new sha>` reruns on the same instance, whose
  setup then takes seconds.
- The instance also stops itself, whatever becomes of this machine:
  `--self-stop-minutes` after the run ends (15 by default, time to bring an
  evaluation's results home; `community.sh` gives 3 to a job that pushes
  all it makes, as a recording host stopped 45 minutes after it had billed
  40 of them idle on 2026-10-30), or at `--max-hours` (`self_stop.sh`, with the
  key vast.ai puts in each instance, `CONTAINER_API_KEY`,
  [docs](https://docs.vast.ai/guides/instances/docker-environment)). Its
  log is `~/self_stop.log` there; without the key it says so and leaves
  the stop to the watchdog.
- State, the watchdog's log and the end of the training log go to
  `outputs/vast/`.

## Community hosts

`--community` drops the data center and verification filters: hosts run by
individuals cost about half as much, but whoever runs one can read what the
instance holds. Nothing secret goes to them:

- `--no-secret NAME` leaves a task's secret out; the training task then
  needs `HUB_REPO=` (no pushes), `--trackio.enable=false` in `TRAIN_ARGS` and a
  public base checkpoint. PaliGemma's tokenizer, gated, loads from the Hub
  cache without a token: copy `~/.cache/huggingface/hub/models--google--paligemma-3b-pt-224`
  over (5 MB).
- A recording is two jobs: `cloud/jobs/accept.yaml` accepts the policy, and
  `cloud/jobs/record.yaml`, which does not check for it, records, runs `hover_dwell.py
--check` and `src/data/check_dataset.py` and, with `HUB_DATASET`, pushes
  to the Hub, from where a rerun on a new instance resumes, if the
  dataset's `meta/recording.json` shows it was recorded with the same
  arguments and data code and from earlier seeds. Its script,
  `cloud/jobs/record.py`, lists the exit codes, 3 to 8.
- `copy` moves the dataset from the recording instance to the training one,
  held with `--hold` until it arrives, over SSH with a key made for the
  copy, and compares both sides' files and sizes. The training task uses a
  dataset already in `~/datasets/$DATASET` instead of downloading it.
- Rank offers by what the whole run costs: some hosts charge $0.016 per GB
  downloaded, and the base image, Isaac Lab's packages and Isaac Sim's wheels
  came to about 50 GB when the jobs still ran on the private image.

### Pushing checkpoints: the organization's token

Training pushes checkpoints to the Hub, and the account-wide token must not
reach any host. Every launcher gives the host `HF_TOKEN_JOBS` from `.env` as
its `HF_TOKEN`, a fine-grained token of the `tc-huang-mahjong` organization
alone, and opens the job's repos with it before renting
([jobs](../jobs/README.md#hub-repos-and-the-token)):

```bash
uv run python cloud/vast/vast.py --state split launch --commit <sha> --community \
  --gpus "RTX PRO 6000 S" "RTX PRO 6000 WS" --max-dph 1.4 --disk 300 \
  --max-hours 8 --env HUB_REPO=tc-huang-mahjong/<model> --env BASE_REPO=lerobot/pi05_base \
  --env TRAIN_ARGS="--batch_size=12 ... --trackio.enable=false" --env ... --hold --yes
COPYFILE_DISABLE=1 tar -C ~/.cache/huggingface/hub -czf - models--google--paligemma-3b-pt-224 |
  uv run python cloud/vast/vast.py --state split exec \
    'mkdir -p ~/.cache/huggingface/hub && tar -xzf - -C ~/.cache/huggingface/hub'
uv run python cloud/vast/vast.py --state split launch --commit <sha> <the same arguments> --resume
uv run python cloud/vast/vast.py --state split finish --repo tc-huang-mahjong/<model>
```

- Check once the first checkpoint is on the Hub: if the token cannot push,
  none of the later checkpoints will reach it either.
- pi0.5 with three 224 images (front_cam split) runs out of memory at batch
  16 on 96 GB; batch 12 takes 91.7 GB.
- `--max-hours` has to cover the training and the uploads. With little
  credit, a loop here that reads it every 2 minutes stops (not destroys)
  the instance under a threshold, keeping its disk and checkpoints.
- These Hub training jobs need no W&B key: local Trackio logs are pushed
  beside each checkpoint.

## Running a job on a community host

`cloud/vast/community.sh` runs a job of `cloud/jobs`, or `lab.yaml` with
`CMD` naming a script, on a community host that holds no secret, and
brings its results home; the arguments after the yaml are its envs:

```bash
MACHINE=<machine id> GPUS=A40 cloud/vast/community.sh cloud/jobs/eval.yaml \
  REPO=tc-huang/pi05_mahjong_v1_tray07_twos_split_cont REV=step-030000 \
  NAME=pi05_split_cont_30k_vast
MACHINE=<machine id> cloud/vast/community.sh cloud/jobs/eval.yaml \
  REPO=<repo> REV=step-030000 N_ACTION_STEPS=5,10 TRACE=none NAME=<name>
MACHINE=<machine id> cloud/vast/community.sh cloud/jobs/lab.yaml \
  CMD="cloud/vast/ovphysx_gates.py <repo> <rev> twos 14 84 10 <name> --settle-steps 10"
```

- **Task**: the yaml itself, on `vast.py`'s public base image like any other
  job; `cloud/jobs/setup_lab.sh` installs the system libraries Kit loads that
  the base image lacks, and NVIDIA's Vulkan and EGL loader files. All the
  yaml's secrets stay off the host, `HF_TOKEN` too unless `HF_SECRET` names a
  token in `.env` scoped to the run's repository.
- **Tokenizer**: with `TOKENIZER=1`, the default for the eval and dagger
  jobs and `lab.yaml`, PaliGemma's goes from this machine's Hub cache into
  the host's.
- **Dropped connections**: the evaluation runs on the host in the
  background and writes `~/DONE` at its end; this polls over ssh every
  minute, so a dropped connection only pauses the polling. On 2026-10-16 a
  RunPod evaluation was taken down when such a drop was taken for its end.
- **Ending**: `FETCH` is copied home with retries, and the instance
  destroyed only once the file counts match; it defaults to
  `outputs/eval/NAME` for the eval and dagger jobs and `lab.yaml`,
  `outputs/accept` and `outputs/test/NAME` for the accept and test jobs,
  and nothing for the jobs that push to the Hub. The watchdog destroys the
  instance after `MAX_HOURS` (3 by default) whatever happens.
- **Options**: the eval job's `SERVE_ARGS` go to `serve.py` (e.g.
  `--action-ema 0.5`); `EARLY_STOP="28 2"` stops an evaluation once 28
  episodes have ended with at most 2 successes; `KEEP=1` keeps the
  instance; `ATTACH=1` watches a run already going. The code sent is
  HEAD's, so uncommitted changes, untracked files among them, are refused.
- **Time and cost**, of a tray evaluation: 15 to 25 minutes from renting to the first episode
  (the base image and Isaac Lab's install); 84 episodes in 20 minutes on an
  RTX PRO 5000, about 40 on an A40. The results, mostly traces, come to
  about 320 MB, and copying them home bills the instance meanwhile. A whole
  evaluation costs about $0.6 to $0.9.

## Choosing hosts

- **GPU**: Isaac Sim renders on RT cores (A40, L40, RTX 4090, RTX 5090, the
  RTX PRO line; not A100 or H100), with a driver of 580.95 or later, which
  `cloud/jobs/setup_lab.sh` checks.
- **Offer ids change**: some hosts renumber their offer every minute, and
  `launch --offer` answers "is gone". Look the offer up by machine id just
  before renting (`community.sh`'s `MACHINE=`).
- **Hosts that never start**: the GPU not attached to the container
  (`failed to inject CDI devices`, the instance stuck at created), or ssh
  refusing the key. Read `status_msg`, and destroy such an instance at once
  rather than waiting out `BOOT_MINUTES`. `launch` does so itself for a
  container running 5 minutes with ssh refused (`SSH_MINUTES`) and an
  instance with no status for 10 (`STATUS_MINUTES`): on 2026-10-23 three
  hosts refused ssh for 12 to 20 minutes and one showed no status for 20,
  where those that started answered within a minute.
- **Credit**: vast.ai stops an account's instances when its credit runs
  out. `launch` refuses an offer whose price over `--max-hours` is more
  than the credit left.
- **Environments**: `ENVS` sets how many run at once, for an evaluation
  and for DAgger's collection alike: a multiple of 7, as many per face,
  with the episodes a multiple of it. Measured:

  | GPU (memory)                            | Environments | GPU memory | Steps a second | Episodes a minute |
  | --------------------------------------- | ------------ | ---------- | -------------- | ----------------- |
  | RTX PRO 6000 WS (96 GB)                 | 14           | 30.3 GB    | 3.7            | about 3.5         |
  | RTX PRO 6000 WS (96 GB)                 | 28           | 37.8 GB    | 2.5            | about 5.1         |
  | A40, RTX 6000 Ada, RTX PRO 5000 (48 GB) | 14           | not read   | 1.5 to 3.2     | about 1.6 to 3.5  |

  The RTX PRO 6000 host had a 24-core Core Ultra 9 285K. 28 environments
  take about 7.5 GB more than 14 (about 0.54 GB each, the rest, about 22
  GB, pi0.5 and Isaac Sim), so 96 GB would hold over 100 by memory, untried.
  The GPU's utilization swings from 1 to 100% at either count: simulation,
  rendering and inference take turns, so the CPU and that sequence bound it,
  and twice the environments run about 1.45 times as fast. **But 28 did
  not hold**: in the sixth batch, about 140 episodes and 25 minutes in,
  Isaac Sim's Kit crashed (its crash reporter wrote a CUDA dump) and
  lerobot-eval ended with it; 14 have run to the end on an A40, an RTX 6000
  Ada, an RTX PRO 5000 and an RTX PRO 6000. Collect for long with 14. Read
  on 2026-10-17 during DAgger's collection.

- **CPU quota under the cores the container sees**: a host can show the
  container all its cores and cap it at a few of them. OpenMP sizes its
  thread pool by the cores it sees, and its idle threads spin through the
  quota, leaving the threads with the work a fraction of a core. Read
  `nproc` against `/sys/fs/cgroup/cpu/cpu.cfs_quota_us` over
  `cpu.cfs_period_us`, and `nr_throttled` in `cpu.stat` climbing with
  `nr_periods`. Seen on 2026-10-23 recording StandRack7TwosFaces on an
  RTX 4090 host (The Netherlands, AMD EPYC 7742): 255 cores shown, a quota
  of 30.6, each recording process 625 threads, the container throttled in
  every period, each process's main thread on about a quarter of a core.
  A chunk of 25 took about 1 hour 55 minutes (StandRack1RedFaces' took
  about 23): Kit's start 425 to 476 s against 16 to 22, planning 2,170 to
  2,683 s against 884 to 1,018, stepping 3,972 to 4,067 s against 277 to 392. `--env OMP_NUM_THREADS=4` brought each process to 362 threads, the
  throttling to none and the main thread to a whole core, and the next
  chunks ran as StandRack1RedFaces' had: planning 856 to 958 s, stepping
  293 to 316 s. The acceptance, without cameras, ran at its usual pace,
  76 minutes. `launch` prints the cores seen and the quota once ssh
  answers, and `cloud/jobs/run_lab.sh` sets `OMP_NUM_THREADS=4` unless
  told otherwise.
- **Network**: the code goes up, and the model and Isaac Sim come down; a
  host downloading at about 5 MB/s is not worth keeping, and an upload here
  of about 1 MB/s makes the code's upload take minutes.

## Time and cost

These are October 2026 runs on community hosts, and prices differ by host; `vast.py launch` prints the cost ceiling of `--max-hours` before renting, and without `--yes` it only previews and bills nothing.

| Job        | Size                                                   | Time                                                                                                         | Cost                                                                                     |
| ---------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| Acceptance | StandRack, the default 128 episodes (`isaacsim_physx`) | about 76 minutes                                                                                             | not recorded on its own; nor was any other task's                                        |
| Recording  | 1,000 episodes (RTX 4090, 3 workers × 16 environments) | Reach about 0.4 hours, tray 0.7, Rack 0.8, Stand 2.3, StandRack 3.2                                          | host $0.74 an hour, so about $0.3, 0.5, 0.6, 1.7, 2.4 (derived from the measured speeds) |
| Training   | pi0.5, 30K steps (RTX PRO 6000, 96 GB)                 | about 6 hours                                                                                                | about $9                                                                                 |
| Evaluation | tray, 84 episodes                                      | 15 to 25 minutes from renting to the first episode, then 20 minutes on an RTX PRO 5000 or about 40 on an A40 | $0.6 to $0.9                                                                             |

The recording speeds are in the [measurements](../../experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md), the training in the [tray pi0.5 record](../../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md), the evaluation under "Running a job on a community host" below. `ovphysx` installs no Isaac Sim, so setup takes about a minute; `isaacsim_physx` downloads it too, and starts much slower.

## Log

2026-10-13: pi0.5 with state noise, on an RTX PRO 6000 Server (Texas),
$1.736 an hour plus $0.08 of disk, 5,000 steps in 55 minutes, about $2.7
with the boot and two problems. See
[the experiment](../../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md).

2026-10-16: pi0.5 with front_cam split from `pi05_base`, 30,000 steps on a
community RTX PRO 6000 (South Korea), $1.399 an hour, batch 12, 1.47 steps
a second, 5 h 57 min for about $8.9, the checkpoints pushed with a token
that can write only their repo; about $1.4 more on three hosts that did not
start or were too slow. The same day, evaluations on community hosts: an
RTX PRO 5000 (Canada) about $0.83 with two fixes rerun, an A40 (UK) about
$0.93 with one run stopped midway. See
[the experiment](../../experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md).

## Legacy scripts: `archive/cloud/vast/legacy/`

The scripts the jobs of [`cloud/jobs`](../jobs/README.md) and
`cloud/vast/community.sh` took the place of, kept for what
they record and for the experiment records that name them, now in
`archive/cloud/vast/legacy/`. They are not run from there: their paths
inside still name `cloud/vast/`. To run one as
a record does, check out the last commit with it in `cloud/vast/`:
`784997e` for the first six below, `d81b444` for the last four.

| Script               | What it did                                                                                              | Taken over by                                                       |
| -------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `record_tray.sh`     | a recording's acceptance, recording, checks and push, on vast.ai                                         | `cloud/jobs/accept.yaml`, then `cloud/jobs/record.yaml`             |
| `eval_tray.sh`       | ran a host script on a community host and brought its results home                                       | `cloud/vast/community.sh`, which runs any job or `lab.yaml`'s `CMD` |
| `eval_tray.py`       | evaluated a tray model from the Hub                                                                      | `cloud/jobs/eval.yaml`, for any task                                |
| `accept_tray.py`     | the tray policy's acceptance in two configs                                                              | `cloud/jobs/accept.yaml`, one config a run                          |
| `accept_rack.py`     | the stand and rack policies' acceptance, traced or run twice                                             | `cloud/jobs/accept.yaml` with `ACCEPT_ARGS`, run as often as asked  |
| `dagger_tray.py`     | simulated DAgger on the tray task                                                                        | `cloud/jobs/dagger.yaml`                                            |
| `eval_tray_many.py`  | evaluated several tray models on one host                                                                | `cloud/jobs/eval.yaml` with `REPO=a@rev,b@rev` and `TRACE=first`    |
| `eval_tray_sweep.py` | evaluated one tray model at several `n_action_steps`                                                     | `cloud/jobs/eval.yaml` with `N_ACTION_STEPS=5,10` and `TRACE=none`  |
| `validate_tray.py`   | the checks before one tray recording: an acceptance with every option on, then three models' evaluations | the accept job, then the eval job, as below                         |
| `merge_datasets.py`  | merged the recording and other datasets on the training host                                             | nothing yet: run it from `d81b444`                                  |

What they had learned went with them into the jobs: the OpenMP pools sized
by the cores seen (`run_lab.sh`), the PhysX warnings filtered out, the
acceptance's 128 episodes passing with 125 and none pushing a tile, the
flags each `run_*` tool takes, the resume from the Hub and the push of what
a failed recording finished (`record.py`), the page cache kept clear of the
weights and ACT's missing `compile_model` (`policy_checkpoint.py`,
`eval.py`), DAgger's seed apart from the recordings', and, in
`community.sh`, renting by machine as hosts renumber their offers, the
gated tokenizer from this machine's cache, the polling of `DONE`, the copy
tried again and its file count checked. Two notes moved to the docs: the
old accept scripts' `EPISODES` was a total split over the environments,
the accept job's is each environment's; and a StandRack acceptance takes
about 76 minutes.

The last four kept what follows. `eval_tray_many.py` kept each traced
batch's first camera frames only, where a reset's leftover tiles show, and
`eval_tray_sweep.py` none, so that the results came home in minutes: the
eval job's `TRACE=first` and `TRACE=none`. `validate_tray.py` accepted the
policy with everything the next recording might turn on: the start held
still for 10 steps (record.py's `--skip-frames`), the arm's base moved up
to 5 mm and 3°, `front_cam` 5 mm and 1°, the tray 5 mm and 3°, front_cam's
frames kept to look at; then evaluated models on the first episodes with
`--settle-steps 10`. As jobs, the accept job with those `RECORD_ARGS`
(`--start-still --skip-frames 10 --arm-shift-mm 5 --arm-turn-deg 3
--cam-shift-mm 5 --cam-turn-deg 1 --tray-shift-mm 5 --tray-turn-deg 3`,
which keeps the frames itself when front_cam moves), then the eval job with
`SERVE_ARGS="--settle-steps 10" TRACE=first`. `merge_datasets.py` put a
recording, downloaded from its Hub repo at a revision unless already in
`~/datasets`, and directories on the host after it, into `~/datasets/OUT`,
which the training job trains on instead of downloading one; a directory
named twice was taken twice, its episodes weighed double in training's
sampling; and the merged episode and frame counts were checked against the
sum of the parts. It used LeRobot's `aggregate_datasets`.
