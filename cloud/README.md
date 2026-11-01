# Cloud GPU jobs

English | [繁體中文](README_zh_hant.md)

Everything that runs on a rented GPU: acceptance, recording, training, evaluation, DAgger and the simulation tests. A job is a task yaml in `cloud/jobs/`; `cloud/vast/` rents a vast.ai host and runs it.

| Path                          | Holds                                                                             |
| ----------------------------- | --------------------------------------------------------------------------------- |
| `cloud/jobs/`                 | the job yamls, and the scripts they run on the host                               |
| `cloud/vast/vast.py`          | the launcher's command line |
| `cloud/vast/launcher/`        | its work, a module a concern: `store`, `api`, `offers`, `package`, `train_args`, `host`, `launch`, `follow` |
| `outputs/vast/`               | instance state, the watchdog's log and the end of each training log               |

The yamls use SkyPilot's task format (`envs`, `secrets`, `setup`, `run`), but SkyPilot does not run them: version 0.13 cannot rent from vast.ai. `vast.py` calls vast.ai's REST API and runs the yaml's parts as they are, in `~/sky_workdir` on the host. The host is chosen by the flags below. The last run on a real host was on 2026-10-30, on a community host. The SkyPilot and RunPod launchers are in [`archive/cloud`](../archive/cloud/README.md).

## Setup

| What            | Where                                                    | Notes                                                                                                             |
| --------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| vast.ai API key | `~/.config/vastai/vast_api_key`                          | a file holding only the key; the `vastai` CLI's `set api-key` writes it too, but the CLI is not a dependency here |
| SSH key         | `~/.ssh/id_ed25519`, or `VAST_SSH_KEY`                   | its public key is attached to each new instance: the key registered on the account alone was refused              |
| Hub token       | `HF_TOKEN_JOBS`, in the shell or the repository's `.env` | see [Hub repos and the token](#hub-repos-and-the-token)                                                           |
| Other secrets | the shell, then `.env` | what the yaml's `secrets` names |

## Launching

```bash
# Print the offer it would rent and write its scripts to outputs/vast/preview_*; bills nothing.
uv run python cloud/vast/vast.py --state rec launch --gpus "RTX 4090" --max-hours 3 \
  --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y --env RECORD_ARGS="..."

# The same arguments and --yes: rent it and start.
uv run python cloud/vast/vast.py --state rec launch <the same arguments> --yes
```

| Command                          | What it does                                                                            |
| -------------------------------- | --------------------------------------------------------------------------------------- |
| `offers --gpus <GPU> ...`        | lists offers with their machine ids; also takes `--community`, `--max-dph` and `--disk` |
| `launch`                         | rents, uploads the code and starts the task                                             |
| `status`, `logs [N]`             | the instance's status and hours; the last `N` lines of its log                          |
| `follow`                         | stays with a run already going; see [Following a run](#following-a-run)                 |
| `finish --repo <Hub model repo>` | what `--follow` does for a training: waits for the run, checks the Hub's `main` holds the weights, then destroys |
| `stop`, `destroy`                | stops the instance, keeping its disk; destroys it                                       |
| `exec '<command>' < input`       | runs a command on the instance                                                          |

`--state NAME`, before the command, keeps the instance's state in `outputs/vast/NAME.json`, so several can run at once: use one name per instance, and the same name for every later command on it.

| `launch` flag                                          | Default                 | Meaning                                                                                                            |
| ------------------------------------------------------ | ----------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `--gpus <GPU> ...`                                     | required                | the GPUs to rent from; only `GPU_NAMES`, spelled as vast.ai does: RT cores and 24 GB or more                       |
| `--max-hours <H>`                                      | required                | when the instance is stopped, whatever else happens; also the cost ceiling printed before renting                  |
| `--task <yaml>`                                        | `train_pi05.yaml`       | the job                                                                                                            |
| `--env KEY=VALUE`                                      |                         | sets one of the task's `envs`; a key the task lacks is refused                                                     |
| `--commit <ref>`                                       | `HEAD`                  | the code to run; without it, a working tree with uncommitted or untracked files is refused                         |
| `--max-dph`, `--disk`                                  | $2.1 an hour, 220 GB    | the most to pay for the instance; its disk                                                                         |
| `--ram`, `--cpus`                                      | see below, 8            | the host memory in GB; the CPU cores                                                                               |
| `--min-driver`                                         | the task's `MIN_DRIVER` | the oldest NVIDIA driver; 580.65 for a task with none                                                              |
| `--community`                                          | off                     | rents from hosts run by individuals: read [Community hosts](#community-hosts) first                                |
| `--machine` | the cheapest | rents this machine's offer |
| `--no-secret`                                          |                         | leaves a task's secret off the host                                                                                |
| `--resume` | | runs on the instance already rented |
| `--follow`                                             | off                     | stays until the run ends, brings its results home and destroys the instance; a training first checks that `HUB_REPO`'s `main` holds the weights                                        |
| `-- <lerobot-train arguments>`                         |                         | for a training, after every other flag: more `lerobot-train` arguments, over the job's `TRAIN_DEFAULTS` and `train_lerobot.sh`'s presets; a `--key=value` given twice takes the last. The dry run lists every argument the host will run, with where each comes from |
| `--label`                                              | the task's name         | the instance's name in vast.ai's console                                                                           |
| `--watchdog`, `--self-stop-minutes`, `--min-down-mbps` | stop, 15, 20            | see [Safeguards](#safeguards)                                                                                      |

`--resume` still takes the required flags: pass the same arguments again. After a fix is committed, `launch <the same arguments> --commit <new sha> --resume` reruns on the same instance, whose setup then takes seconds.

### What gets uploaded

The code is `git archive` of the commit, whose full SHA becomes the task's `GIT_COMMIT`, and the task yaml is read as that commit has it. The arm's meshes, which `fetch_so_arm.py` fetched here and git does not hold, go with it, so setup finds them up to date and makes no GitHub API calls: hosts sharing an IP had used up the anonymous limit.

A commit from before 2026-10-23 pins a submodule that `git archive` leaves empty, so `uv sync` fails on it: to rerun one, use `vast.py` as of `6ca0e5d`.

### Which hosts are rented

| Filter      | Value                                                                                                                                                    |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU         | one GPU of `--gpus`                                                                                                                                      |
| Host        | a verified data center (vast.ai's secure cloud) unless `--community`; reliability 0.98 or more                                                           |
| Driver      | no older than `--min-driver`; `cloud/jobs/setup_lab.sh` checks again on the host                                                                         |
| Price       | at most `--max-dph`, the cheapest first                                                                                                                  |
| Listing     | lasting `--max-hours` and an hour more: vast.ai takes the instance back when the listing ends                                                            |
| Download    | listed at 1,000 Mb/s or more, 400 with `--community`                                                                                                     |
| Host memory | 64 GB, or for the record job what `RECORD_ARGS`' `--workers` take with a fifth more (`ram_floor`): stand_rack's 3 workers peaked at 100 GB on 2026-10-30 |
| Image       | `vastai/base-image:cuda-12.8.1-auto`, with `NVIDIA_DRIVER_CAPABILITIES=all`                                                                              |

vast.ai's listing keeps offers already taken, so a refused offer gives way to the next machine's, up to 4 machines.

### Safeguards

Each one bounds what a forgotten or broken instance can bill.

| Safeguard       | What it does                                                                                                                                                                                                                                                                                                                                                                                      |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Credit check    | refuses an offer whose price over `--max-hours` is more than the credit left: vast.ai stops an account's instances when its credit runs out                                                                                                                                                                                                                                                       |
| Bad-host checks | destroys a new instance whose container ran 5 minutes with ssh refused (`SSH_MINUTES`), that shows no status for 10 (`STATUS_MINUTES`), whose status reports an error for 3 (`ERROR_MINUTES`), or that downloads under `--min-down-mbps` (20 MB/s; 0 skips the test)                                                                                                                              |
| Watchdog        | a process on this machine stops the instance after `--max-hours`: the GPU is released and only the disk is billed, so a checkpoint or recording not yet pushed is kept. `--watchdog destroy` destroys it instead; on 2026-10-14 that, then the default, destroyed a training instance the credit guard had stopped, with its last checkpoint not yet pushed                                       |
| Self-stop       | the instance stops itself, whatever becomes of this machine: `--self-stop-minutes` after the run writes `DONE`, or at `--max-hours` (`self_stop.sh`, with the key vast.ai puts in each instance, `CONTAINER_API_KEY`, [docs](https://docs.vast.ai/guides/instances/docker-environment)). Its log is `~/self_stop.log` on the host; without the key it says so and leaves the stop to the watchdog |
| `finish`        | destroys the instance only once the run has succeeded and the Hub's `main` holds the weights; a failed run's instance stays up for a look, the watchdog still bounding it                                                                                                                                                                                                                         |
| API retries     | waits out a 429, a 502, 503 or 504 and a dropped connection, so that a watchdog does not exit on one and leave its instance billing. Renting retries a 429 only: the offer may have been rented before the reply was lost                                                                                                                                                                         |

The self-stop's default of 15 minutes leaves time to bring an evaluation's results home. A followed job with nothing to fetch gets 3, as it has pushed all it makes: on 2026-10-30 a recording host stopped 45 minutes after its end, about 40 of them billed idle.

## Following a run

`launch` ends once the task has started. With `--follow` it stays until the run ends, on either kind of host, and `vast.py --state <name> follow` does the same for a run already going.

| Step     | What happens                                                                                                                                                                                                                                                                                                   |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Progress | polls over ssh every minute and writes the job's log lines to `outputs/vast/<state>.log`. The task runs on the host in the background and writes `~/DONE` at its end, so a dropped connection only pauses the polling. On 2026-10-16 a RunPod evaluation was taken down when such a drop was taken for its end |
| Results  | copies `--fetch` home with retries, comparing the file counts. It defaults to `outputs/eval/NAME` for the eval and dagger jobs and `lab.yaml`, `outputs/accept` for accept, `outputs/test/NAME` for test, and nothing for the jobs that push to the Hub                                                        |
| Ending   | destroys the instance and exits 0                                                                                                                                                                                                                                                                              |
| Failure  | exits 1 and leaves the instance up: a failed run's for a look, one whose results did not all come home for you to retry. The self-stop and watchdog stop it, and its disk bills until you `destroy` it                                                                                                         |

`--early-stop MIN MOST` stops an evaluation once at least `MIN` episodes ended with at most `MOST` successes, e.g. `--early-stop 28 2`. `--keep` keeps the instance at the end and brings home only the logs, not `lerobot/` or `videos/`, for what is to run there next. The eval job's `SERVE_ARGS` go to `serve.py`, e.g. `--action-ema 0.5`.

## Jobs

The jobs are peers: none runs another. Each takes its inputs from its `envs` only, and keeps what it makes off the host as it goes, so a host lost mid-run loses little: a training job pushes each checkpoint as it is saved, and a recording pushes in stretches.

| Job               | What it does                                                                                                                       |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `accept.yaml`     | accepts the scripted policy `RECORD_ARGS` record with, on `PHYSICS`                                                                |
| `record.yaml`     | records `RECORD_ARGS`' dataset, checks it and pushes it to `HUB_DATASET`                                                           |
| `eval.yaml`       | evaluates Hub checkpoints on `TASK`, several models or `N_ACTION_STEPS` in turn; `RECORD=1` records the episodes too, as a dataset |
| `dagger.yaml`     | collects simulated DAgger takeovers on the tray task                                                                               |
| `test.yaml`       | runs the Isaac Lab tests with `--run-sim` on `PHYSICS` on a GPU                                                                    |
| `train_act.yaml`  | trains ACT on a Hub dataset with `scripts/train/train_lerobot.sh act`                                                                    |
| `train_pi05.yaml` | fine-tunes pi0.5 from `lerobot/pi05_base` on a Hub dataset                                                                         |
| `lab.yaml`        | not a job of its own: Isaac Lab on a host, running the script `CMD` names                                                          |

PI0, SmolVLA and the VLABench tasks are archived in [`archive/cloud/skypilot`](../archive/cloud/skypilot/README.md).

| Script                 | Used by                                                                            |
| ---------------------- | ---------------------------------------------------------------------------------- |
| `setup_lab.sh`         | every Isaac Lab job's setup and `lab.yaml`'s: Kit's libraries, uv, Isaac Lab       |
| `run_lab.sh`           | every Isaac Lab job's run: runs its script with Isaac Lab's Python                 |
| `policy_options.py`    | `accept.py`: the policy `RECORD_ARGS` record with, as the run\_\* tool's arguments |
| `train_common.sh`      | the training jobs' setup and run: their checks, their install, `fetch`             |
| `job_common.py`        | the job scripts: the code's commit, or exit 8; a Hub checkpoint, downloaded once; `run.json`, the seed check and the push of a run |
| `hub_repos.py`         | `vast.py`: opens the repos a job writes, before renting                            |
| `hub_checkpoints.py`   | the training jobs: runs the training, pushing each checkpoint saved                |

### Isaac Lab jobs

All but the training jobs set up and run alike. `tests/test_jobs.py` keeps their hosts' setup equal to one another's, and their driver and Isaac Lab versions to `lab.yaml`'s. They run on `vast.py`'s public base image; `setup_lab.sh` adds the system libraries Kit loads and NVIDIA's Vulkan and EGL loader files. `PHYSICS=ovphysx` installs no Isaac Sim, so setup takes about a minute; `isaacsim_physx` also downloads Isaac Sim, and starts much slower. Their scripts take `DEVICE` (`cuda:0` by default), so they also run in the CPU image.

### Traceability

**The code.** A job runs committed code only. The accept, record, eval, dagger and training jobs stop before anything else without `GIT_COMMIT`, and name it in what they make: the acceptance record, `run.json` beside an evaluation's or a DAgger collection's results with its seed, each checkpoint's Hub commit message and pi0.5's card. The test job, which checks the code, needs none.

**The seeds.** A checkpoint carries `training_seeds.json`, the seeds its training episodes drew from (`src/data/training_seeds.py`). The eval and dagger jobs stop before a run from one of them, which would lay out scenes the model was shown; `run.json` records whether it overlaps, null for a model without the file.

**The logs.** Training uses local Trackio and needs no tracking key: each checkpoint push includes a consistent snapshot of the run under the model repo's `trackio/` (`hub_checkpoints.py --logs`).

### Recording

`record.yaml` does not check that the policy was accepted: run `accept.yaml` first. It records, runs `src/data/hover_dwell.py --check` and `src/data/check_dataset.py` and, with `HUB_DATASET`, pushes in stretches. A rerun on a new instance resumes from the Hub, if the dataset's `meta/recording.json` shows it was recorded with the same arguments and data code and from earlier seeds. A crashed recording reruns and resumes, until `CRASH_RETRIES` (3) crashes in a row add no episode.

### Exit codes

| Code | Jobs                         | Meaning                                                         |
| ---- | ---------------------------- | --------------------------------------------------------------- |
| 4, 5 | record                       | a check failed                                                  |
| 6    | record                       | the push failed                                                 |
| 7    | record                       | `HUB_DATASET`'s copy could not be fetched                       |
| 8    | accept, record, eval, dagger | the code's commit is unknown                                    |
| 9    | record                       | `HUB_DATASET` is not `<owner>/<the dataset's name>`             |
| 10   | eval, dagger                 | the model trained on this run's seed                            |
| 11   | eval, dagger                 | a run's recorded episodes were not made a dataset or not pushed |

Any other code is the failing tool's own. The docstrings of `cloud/jobs/*.py` give the details.

## Hub repos and the token

Every job writes the Hub with `HF_TOKEN_JOBS`, kept in `.env`: a fine-grained token of the `tc-huang-mahjong` organization alone, which can open and write its repos and none of the account's. The account-wide token must not reach any host. `vast.py` gives `HF_TOKEN_JOBS` to the host as `HF_TOKEN` and, before renting, opens the repos the job writes with it and checks it can write each (`hub_repos.py`), so a wrong name or token stops the launch on this machine.

| Job      | Repos                                                                          |
| -------- | ------------------------------------------------------------------------------ |
| `record` | `HUB_DATASET` and its failed episodes' `<HUB_DATASET>_failed`                  |
| training | `HUB_REPO`                                                                     |
| `eval`   | with `RECORD=1` and `HUB_OWNER`, each evaluation's `<HUB_OWNER>/<model>_eval…` |
| `dagger` | with `HUB_OWNER`, the collection's `<HUB_OWNER>/<model>_dagger…`               |

- `HUB_DATASET` may name the owner alone, `HUB_DATASET=tc-huang-mahjong`, and is then given the dataset's name.
- A repo is opened public unless `HUB_PRIVATE=1`; one there already keeps its visibility.
- Reading PaliGemma's gated tokenizer, which pi0.5 needs, takes the token's permission to read the public gated repos the account can.

## Community hosts

`--community` drops the data center and verification filters. Hosts run by individuals cost about half as much, but **whoever runs one can read everything the instance holds, secrets included**. Decide what goes there:

The yaml's secrets go there as on any host, and every job that writes the Hub declares `HF_TOKEN`: the host then holds the organization's token, which can write all its repos. `--no-secret HF_TOKEN` leaves it out, for a job that needs no Hub access; pi0.5 cannot run that way, as it reads a gated tokenizer.

Rank offers by what the whole run costs: some hosts charge $0.016 per GB downloaded, and the base image, Isaac Lab's packages and Isaac Sim's wheels came to about 50 GB when the jobs still ran on a private image.

Find a host with `offers --community`, which prints each offer's machine id, then rent it with `--machine`: some hosts renumber their offers every minute. Everything else works as on a secure host, including [`--follow`](#following-a-run).

```bash
# Evaluate a model; the results come home to outputs/eval/<name>.
uv run python cloud/vast/vast.py --state eval launch --community --machine <machine id> \
  --gpus A40 --max-dph 1.2 --disk 150 --max-hours 3 --task cloud/jobs/eval.yaml --env ACCEPT_EULA=Y \
  --env REPO=<repo> --env REV=step-030000 --env NAME=<name> --follow --yes

# Several step counts, keeping no traces.
... --env REPO=<repo> --env REV=step-030000 --env N_ACTION_STEPS=5,10 --env TRACE=none --env NAME=<name> --follow --yes

# A script of your own, through lab.yaml.
... --task cloud/jobs/lab.yaml --env ACCEPT_EULA=Y \
  --env CMD="path/to/script.py <args>" --env NAME=<name> --follow --yes
```

### Resuming a training

A host that dies mid-run leaves each checkpoint's `pretrained_model` on the Hub, from which a run can start again, but with a new optimizer and schedule. For a run that carries on where it was, `train_pi05.yaml` and `train_act.yaml` take two envs:

- `RESUME_REPO=<owner>/<name>`: a private repo that also gets the newest checkpoint whole, optimizer, scheduler and random state included, under `checkpoints/<step>/`, the layout `lerobot-train --resume=true --config_path=<repo>` reads. `hub_checkpoints.py` pushes it beside the training, which does not wait for it, and only the newest one: an older one still unpushed when a newer is ready is skipped. It needs `HUB_REPO` and the checkpoint pushes on, and the repo is opened private before a host is rented.
- `RESUME=1`: setup downloads that checkpoint, and `lerobot-train` carries on from its step with its config in place of the presets.

After a host dies, launch the same arguments again, `-- ...` included, with `--env RESUME=1` and a new `--state` name. A resumed run is a new run: a new job name and Trackio run, and `HUB_REPO`'s `step-<step>` branches go on from the checkpoint's step.

- A checkpoint is about 42 GB for pi0.5, so a long `--save_freq` pushes fewer; every push stays in the repo's history, so its size grows.
- It resumes an interrupted run, not a finished one: LeRobot keeps the old schedule, whose learning rate stays at the minimum after the cosine ends (`docs/mahjong_pitfalls.md`). To train further, start a new run with `BASE_REPO` at the old model.
- Not yet run on a host: the pushes, the download and `lerobot-train`'s resume from it are covered by unit tests and a stub, not by a run.

### Training on a community host

`HF_TOKEN` on the host reads the gated tokenizer. `--follow` on a training waits for the run, checks that `HUB_REPO`'s `main` holds the weights and then destroys the instance, so it needs `HUB_REPO` (`finish --repo <HUB_REPO>` does the same for a run launched without it):

```bash
uv run python cloud/vast/vast.py --state split launch --commit <sha> --community \
  --gpus "RTX PRO 6000 S" "RTX PRO 6000 WS" --max-dph 1.4 --disk 300 \
  --max-hours 8 --env HUB_REPO=tc-huang-mahjong/<model> --env BASE_REPO=lerobot/pi05_base \
  --env ... --follow --yes -- --batch_size=12 ...
```

- Check once the first checkpoint is on the Hub: if the token cannot push, none of the later checkpoints will reach it either.
- pi0.5's default here is bf16 autocast over float32 weights with fused AdamW and gradient checkpointing off (`TRAIN_DEFAULTS`): 1.93 times as fast as float32 with checkpointing, and near 90 GB on a 96 GB card (`docs/mahjong_pitfalls.md`, not measured again since the default changed). For a smaller card or the split front_cam's third image, give `-- --policy.gradient_checkpointing=true`. In float32 with checkpointing (`AMP=` empty), batch 16 peaked at 72 GB; with three 224 images (front_cam split) batch 16 ran out of memory on 96 GB, and batch 12 took 91.7 GB.
- `--max-hours` has to cover the training and the uploads. With little credit, run a loop here that reads it every 2 minutes and stops (not destroys) the instance under a threshold, keeping its disk and checkpoints.
- With no token on the host (`--no-secret HF_TOKEN`), the gated PaliGemma tokenizer cannot be read, so pi0.5 cannot run that way.
- The training task uses a dataset already in `~/datasets/$DATASET` instead of downloading it, but datasets reach a host through the Hub.

## Choosing hosts

- **GPU**: Isaac Sim renders on RT cores (A40, L40, RTX 4090, RTX 5090, the RTX PRO line; not A100 or H100), with a driver of 580.95 or later.
- **Offer ids change**: some hosts renumber their offer every minute, so rent by machine id (`--machine`), whose offer is looked up just before renting.
- **Hosts that never start**: the GPU not attached to the container (`failed to inject CDI devices`, the instance stuck at created), or ssh refusing the key. Read `status_msg`, and destroy such an instance at once rather than waiting out `BOOT_MINUTES` (30). On 2026-10-23 three hosts refused ssh for 12 to 20 minutes and one showed no status for 20, where those that started answered within a minute; `launch` now destroys these itself ([Safeguards](#safeguards)).
- **Network**: the code goes up, and the model and Isaac Sim come down. A slow host is destroyed by `--min-down-mbps`: one fetched setup's packages at 1 MB/s, and an offer's listed bandwidth was no guide. An upload here of about 1 MB/s makes the code's upload take minutes.

### Environments at once

`ENVS` sets how many run at once, for an evaluation and for DAgger's collection alike: a multiple of 7, as many per face, with the episodes a multiple of it. Measured on 2026-10-17 during DAgger's collection:

| GPU (memory)                            | Environments | GPU memory | Steps a second | Episodes a minute |
| --------------------------------------- | ------------ | ---------- | -------------- | ----------------- |
| RTX PRO 6000 WS (96 GB)                 | 14           | 30.3 GB    | 3.7            | about 3.5         |
| RTX PRO 6000 WS (96 GB)                 | 28           | 37.8 GB    | 2.5            | about 5.1         |
| A40, RTX 6000 Ada, RTX PRO 5000 (48 GB) | 14           | not read   | 1.5 to 3.2     | about 1.6 to 3.5  |

**Collect for long with 14.** 28 did not hold: in the sixth batch, about 140 episodes and 25 minutes in, Isaac Sim's Kit crashed (its crash reporter wrote a CUDA dump) and lerobot-eval ended with it. 14 have run to the end on an A40, an RTX 6000 Ada, an RTX PRO 5000 and an RTX PRO 6000.

The RTX PRO 6000 host had a 24-core Core Ultra 9 285K. 28 environments take about 7.5 GB more than 14 (about 0.54 GB each, the rest, about 23 GB, pi0.5 and Isaac Sim), so 96 GB would hold over 100 by memory, untried. The GPU's utilization swings from 1 to 100% at either count: simulation, rendering and inference take turns, so the CPU and that sequence bound it, and twice the environments run about 1.45 times as fast.

### CPU quota under the cores the container sees

A host can show the container all its cores and cap it at a few of them. OpenMP sizes its thread pool by the cores it sees, and its idle threads spin through the quota, leaving the threads with the work a fraction of a core. `launch` prints the cores seen and the quota once ssh answers, and `cloud/jobs/run_lab.sh` sets `OMP_NUM_THREADS=4` unless told otherwise. To check by hand, read `nproc` against `/sys/fs/cgroup/cpu.max` (cgroup v1: `cpu/cpu.cfs_quota_us` over `cpu/cpu.cfs_period_us`), and `nr_throttled` in `cpu.stat` climbing with `nr_periods`.

Seen on 2026-10-23 recording StandRack7TwosFaces on an RTX 4090 host (The Netherlands, AMD EPYC 7742): 255 cores shown, a quota of 30.6, each recording process 625 threads, the container throttled in every period, each process's main thread on about a quarter of a core. `--env OMP_NUM_THREADS=4` brought each process to 362 threads, the throttling to none and the main thread to a whole core. The acceptance, without cameras, ran at its usual pace, 76 minutes.

| A chunk of 25 episodes | Throttled        | With `OMP_NUM_THREADS=4` | StandRack1RedFaces, for comparison |
| ---------------------- | ---------------- | ------------------------ | ---------------------------------- |
| Kit's start            | 425 to 476 s     |                          | 16 to 22 s                         |
| Planning               | 2,170 to 2,683 s | 856 to 958 s             | 884 to 1,018 s                     |
| Stepping               | 3,972 to 4,067 s | 293 to 316 s             | 277 to 392 s                       |
| In all                 | about 1 h 55 min |                          | about 23 min                       |

## Time and cost

October 2026 runs on community hosts; prices differ by host. `launch` prints the cost ceiling of `--max-hours` before renting.

| Job        | Size                                                   | Time                                                                                                         | Cost                                                                                     |
| ---------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| Acceptance | StandRack, the default 128 episodes (`isaacsim_physx`) | about 76 minutes                                                                                             | not recorded on its own; nor was any other task's                                        |
| Recording  | 1,000 episodes (RTX 4090, 3 workers × 16 environments) | Reach about 0.4 hours, tray 0.7, Rack 0.8, Stand 2.3, StandRack 3.2                                          | host $0.74 an hour, so about $0.3, 0.5, 0.6, 1.7, 2.4 (derived from the measured speeds) |
| Training   | pi0.5, 30K steps (RTX PRO 6000, 96 GB)                 | about 6 hours                                                                                                | about $9                                                                                 |
| Evaluation | tray, 84 episodes                                      | 15 to 25 minutes from renting to the first episode, then 20 minutes on an RTX PRO 5000 or about 40 on an A40 | $0.6 to $0.9                                                                             |

The recording speeds are in the [measurements](../experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md), the training in the [tray pi0.5 record](../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md). An evaluation's results, mostly traces, come to about 320 MB, and copying them home bills the instance meanwhile.

### Run log

- **2026-10-16**: pi0.5 with front_cam split from `pi05_base`, 30,000 steps on a community RTX PRO 6000 (South Korea), $1.399 an hour, batch 12, 1.47 steps a second, 5 h 57 min for about $8.9, the checkpoints pushed with a token that can write only their repo; about $1.4 more on three hosts that did not start or were too slow. The same day, evaluations on community hosts: an RTX PRO 5000 (Canada) about $0.83 with two fixes rerun, an A40 (UK) about $0.93 with one run stopped midway. See [the experiment](../experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md).
- **2026-10-13**: pi0.5 with state noise, on an RTX PRO 6000 Server (Texas), $1.736 an hour plus $0.08 of disk, 5,000 steps in 55 minutes, about $2.7 with the boot and two problems. See [the experiment](../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md).
