# Cloud GPU jobs

English | [繁體中文](README_zh_hant.md)

Everything that runs on a rented GPU: acceptance, recording, training, evaluation, DAgger and the simulation tests. A job is a task yaml in `cloud/jobs/`; `cloud/vast/` rents a vast.ai host and runs it.

| Path                   | Holds                                                                                                                    |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `cloud/jobs/`          | what a job does: its yaml, its `preflight` here, its scripts on the host; never calls vast.ai                            |
| `cloud/vast/vast.py`   | the launcher's command line                                                                                              |
| `cloud/vast/launcher/` | renting and running, knowing no job, a module a concern: `store`, `api`, `offers`, `package`, `host`, `launch`, `follow` |
| `outputs/vast/`        | instance state, the watchdog's log and the end of each run's log                                                         |
| [`HOSTS.md`](HOSTS.md) | choosing hosts, what they did, and what jobs took in time and money                                                      |

## A task

A task yaml says all the launcher knows of a job. `vast.py` calls vast.ai's REST API and runs its parts as they are, in `~/workdir` on the host; the host is chosen by the flags below. This layout has passed the offline tests only: the last job on a real host ran commit `1fada79`, on 2026-11-01. The SkyPilot and RunPod launchers are in [`archive/cloud`](../archive/cloud/README.md).

| Field       | Runs where | What it is                                                                                                                                                                                                                     |
| ----------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `envs`      |            | what the job takes; `--env` sets them, and refuses any other. `MIN_DRIVER`, if set, also filters the offers                                                                                                                    |
| `secrets`   |            | what goes to the host in `secrets.sh`                                                                                                                                                                                          |
| `preflight` | here       | before renting, with the envs: stops the launch if it fails, says what it found on stderr, prints `KEY=VALUE` lines of envs to set and `MIN_RAM_GB`. A dry run sets `PREFLIGHT_DRY=1`                                          |
| `setup`     | host       | then `run`, each in its own bash; `~/DONE` holds the exit code                                                                                                                                                                 |
| `results`   |            | where the results end up, which `--follow` holds the run to: `fetch`, a path to bring home; `hub`, a `repo`, `type` and `file` on the Hub's `main`; `optional: true` if an empty env means none. `$NAME` takes the env's value |

## Setup

| What            | Where                                                    | Notes                                                                                                             |
| --------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| vast.ai API key | `~/.config/vastai/vast_api_key`                          | a file holding only the key; the `vastai` CLI's `set api-key` writes it too, but the CLI is not a dependency here |
| SSH key         | `~/.ssh/id_ed25519`, or `VAST_SSH_KEY`                   | its public key is attached to each new instance: the key registered on the account alone was refused              |
| Hub token       | `HF_TOKEN_JOBS`, in the shell or the repository's `.env` | see [Hub repos and the token](#hub-repos-and-the-token)                                                           |
| GitHub token    | `GITHUB_TOKEN_JOBS` in the shell or `.env`               | optional: the host fetches the code from GitHub; see [What gets uploaded](#what-gets-uploaded)                    |
| Other secrets   | the shell, then `.env`                                   | what the yaml's `secrets` names                                                                                   |

## Launching

```bash
# Print the offer it would rent and write its scripts to outputs/vast/preview_*; bills nothing.
uv run python cloud/vast/vast.py --state rec launch --gpus "RTX 4090" --max-hours 3 \
  --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y --env RECORD_ARGS="..."

# The same arguments and --yes: rent it and start.
uv run python cloud/vast/vast.py --state rec launch <the same arguments> --yes
```

| Command                    | What it does                                                                            |
| -------------------------- | --------------------------------------------------------------------------------------- |
| `offers --gpus <GPU> ...`  | lists offers with their machine ids; also takes `--community`, `--max-dph` and `--disk` |
| `launch`                   | rents, uploads the code and starts the task                                             |
| `status`, `logs [N]`       | the instance's status and hours; the last `N` lines of its log                          |
| `follow`                   | stays with a run going, by its state; see [Following a run](#following-a-run)           |
| `stop`, `destroy`          | stops the instance, keeping its disk; destroys it                                       |
| `exec '<command>' < input` | runs a command on the instance                                                          |

`--state NAME`, before the command, keeps the instance's state in `outputs/vast/NAME.json`, so several can run at once: use one name per instance, and the same name for every later command on it.

| `launch` flag                   | Default                      | Meaning                                                                                                                                                                                                                                                                       |
| ------------------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--gpus <GPU> ...`              | required                     | the GPUs to rent from; only `GPU_NAMES`, spelled as vast.ai does: RT cores and 24 GB or more                                                                                                                                                                                  |
| `--max-hours <H>`               | required                     | when the instance is stopped, whatever else happens; also the cost ceiling printed before renting                                                                                                                                                                             |
| `--task <yaml>`                 | `train_pi05.yaml`            | the job                                                                                                                                                                                                                                                                       |
| `--env KEY=VALUE`               |                              | sets one of the task's `envs`; a key the task lacks is refused                                                                                                                                                                                                                |
| `--commit <ref>`                | `HEAD`                       | the code to run; without it, a working tree with uncommitted or untracked files is refused                                                                                                                                                                                    |
| `--max-dph`, `--disk`           | $2.1 an hour, 220 GB         | the most to pay for the instance; its disk                                                                                                                                                                                                                                    |
| `--ram`, `--cpus`               | see below, 8                 | the host memory in GB; the CPU cores                                                                                                                                                                                                                                          |
| `--cpu-exclude <regex>`         | Xeon E3, E5, E7 and X5000    | skips hosts whose CPU name matches; the default is the 2016-or-older Xeons, `''` skips none. `offers` shows each offer's CPU. A tray recording on an E5-2695 v4 ran 1.4 times slower than the bench's, a Stand one 1.6 times                                                  |
| `--max-traffic <usd>`           | none                         | skips hosts charging more a GB, up or down; a whole pi0.5 checkpoint is about 40 GB                                                                                                                                                                                           |
| `--num-gpus <n>`                | 1                            | rents a machine with n of the GPUs and sets the task's `NUM_GPUS`, so `train_lerobot.sh` launches n processes through torchrun (DDP; `-- --parallelism.dp_shard=<n>` shards with FSDP2, whose training state resumes only on a sharded run); host memory at least 24 GB a GPU |
| `--min-inet-mbps <mbps>`        | 1000, 400 with `--community` | the listed download floor; secure hosts at 400 Mb/s need it, since `--community` also admits individuals' hosts                                                                                                                                                               |
| `--community`                   | off                          | rents from hosts run by individuals: read [Community hosts](#community-hosts) first                                                                                                                                                                                           |
| `--machine`                     | the cheapest                 | rents this machine's offer                                                                                                                                                                                                                                                    |
| `--no-secret`                   |                              | leaves a task's secret off the host                                                                                                                                                                                                                                           |
| `--reuse-host`                  |                              | runs on the instance already rented                                                                                                                                                                                                                                           |
| `--follow`                      | off                          | stays until the run ends, checks its results and destroys the instance; refused if the envs its results name are empty                                                                                                                                                        |
| `-- <lerobot-train arguments>`  |                              | for a training, after every other flag: more `lerobot-train` arguments, over the job's `TRAIN_DEFAULTS` and `train_lerobot.sh`'s presets; a `--key=value` given twice takes the last. A dry run prints the full command the host will run                                     |
| `--watchdog`, `--min-down-mbps` | stop, 20                     | see [Safeguards](#safeguards)                                                                                                                                                                                                                                                 |

`--reuse-host` still takes the required flags: pass the same arguments again. After a fix is committed, `launch <the same arguments> --commit <new sha> --reuse-host` reruns on the same instance, whose setup then takes seconds. `--ram` overrides the task's preflight's `MIN_RAM_GB`. Run a commit from before tasks declared `results` with `vast.py` as of that commit; here, `--follow` on one needs `--fetch`, and a `lab.yaml` of then still expects `~/sky_workdir`.

### What gets uploaded

With `GITHUB_TOKEN_JOBS` set and the commit pushed, the host fetches the commit's tarball from GitHub itself, far faster than uploading from a home connection. The token is a fine-grained one reading this repository's contents alone; it reaches the host over ssh's stdin and is written to no file there, though a community host's owner could still catch it in memory, so give it a short expiry. Otherwise, or if the fetch fails, the code is uploaded as below.

The code is `git archive` of the commit, whose full SHA becomes the task's `GIT_COMMIT`, and the task yaml is read as that commit has it. The arm's meshes, which `fetch_so_arm.py` fetched here and git does not hold, go with it, so setup finds them up to date and makes no GitHub API calls: hosts sharing an IP had used up the anonymous limit.

A commit from before 2026-10-23 pins a submodule that `git archive` leaves empty, so `uv sync` fails on it: to rerun one, use `vast.py` as of `6ca0e5d`.

### Which hosts are rented

| Filter      | Value                                                                                                                                                                         |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU         | one GPU of `--gpus`                                                                                                                                                           |
| Host        | a verified data center (vast.ai's secure cloud) unless `--community`; reliability 0.98 or more                                                                                |
| Driver      | no older than the task's `MIN_DRIVER`, or 580.65 without one; `cloud/jobs/setup_lab.sh` checks again on the host                                                              |
| Price       | at most `--max-dph`, the cheapest first                                                                                                                                       |
| Listing     | lasting `--max-hours` and an hour more: vast.ai takes the instance back when the listing ends                                                                                 |
| Download    | listed at 1,000 Mb/s or more, 400 with `--community`, or `--min-inet-mbps`                                                                                                    |
| Host memory | 64 GB, or more if the task's preflight asks: for the record job what `RECORD_ARGS`' `--workers` take with a fifth more: stand_rack's 3 workers peaked at 100 GB on 2026-10-30 |
| Image       | `vastai/base-image:cuda-12.8.1-auto`, with `NVIDIA_DRIVER_CAPABILITIES=all`                                                                                                   |

vast.ai's listing keeps offers already taken, so a refused offer gives way to the next machine's, up to 4 machines.

### Safeguards

Each one bounds what a forgotten or broken instance can bill.

| Safeguard       | What it does                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Credit check    | refuses an offer whose price over `--max-hours` is more than the credit left: vast.ai stops an account's instances when its credit runs out                                                                                                                                                                                                                                                                                 |
| Bad-host checks | destroys a new instance whose container ran 5 minutes with ssh refused (`SSH_MINUTES`), that shows no status for 10 (`STATUS_MINUTES`), whose status reports an error for 3 (`ERROR_MINUTES`), or that downloads under `--min-down-mbps` (20 MB/s; 0 skips the test)                                                                                                                                                        |
| Watchdog        | a process on this machine stops the instance after `--max-hours`: the GPU is released and only the disk is billed, so a checkpoint or recording not yet pushed is kept. `--watchdog destroy` destroys it instead; on 2026-10-14 that, then the default, destroyed a training instance the credit guard had stopped, with its last checkpoint not yet pushed                                                                 |
| Self-stop       | the instance stops itself, whatever becomes of this machine: 15 minutes after the run writes `DONE`, 3 if followed with nothing to fetch, or at `--max-hours` (`self_stop.sh`, with the key vast.ai puts in each instance, `CONTAINER_API_KEY`, [docs](https://docs.vast.ai/guides/instances/docker-environment)). Its log is `~/self_stop.log` on the host; without the key it says so and leaves the stop to the watchdog |
| `--follow`      | destroys the instance only once the run has succeeded and its `results` are where they should be; otherwise it exits 1 and leaves the instance up for a look, the watchdog still bounding it                                                                                                                                                                                                                                |
| API retries     | waits out a 429, a 502, 503 or 504 and a dropped connection, so that a watchdog does not exit on one and leave its instance billing. Renting retries a 429 only: the offer may have been rented before the reply was lost                                                                                                                                                                                                   |

The self-stop's default of 15 minutes leaves time to bring an evaluation's results home. A followed job with nothing to fetch gets 3, as it has pushed all it makes: on 2026-10-30 a recording host stopped 45 minutes after its end, about 40 of them billed idle.

## Following a run

`launch` ends once the task has started. With `--follow` it stays until the run ends, on either kind of host, and `vast.py --state <name> follow` does the same for a run already going.

| Step     | What happens                                                                                                                                                                                                                                                                                                                                       |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Progress | polls over ssh every minute, writes the job's log lines to `outputs/vast/<state>.log` and repeats those it tags `[progress]`. The task runs on the host in the background and writes `~/DONE` at its end, so a dropped connection only pauses the polling. On 2026-10-16 a RunPod evaluation was taken down when such a drop was taken for its end |
| Results  | what the task's `results` say: copies `fetch`, or `--fetch`, home with retries, checking that every file arrived, and waits up to 5 minutes for `hub`'s file on the Hub's `main`                                                                                                                                                                   |
| Ending   | destroys the instance and exits 0                                                                                                                                                                                                                                                                                                                  |
| Failure  | exits 1 and leaves the instance as it is: a failed run's for a look, one whose results are not all there for you to retry, one already stopped. The self-stop and watchdog stop it, and its disk bills until you `destroy` it                                                                                                                      |

The eval job's `SERVE_ARGS` go to `serve.py`, e.g. `--action-ema 0.5`.

## Jobs

The jobs are peers: none runs another. Each takes its inputs from its `envs` only, and keeps what it makes off the host as it goes, so a host lost mid-run loses little: a training job pushes each checkpoint as it is saved, and a recording pushes in stretches.

| Job               | What it does                                                                                                                       |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `accept.yaml`     | accepts the scripted policy `RECORD_ARGS` record with, on `PHYSICS`                                                                |
| `record.yaml`     | records `RECORD_ARGS`' dataset, checks it and pushes it to `HUB_DATASET`                                                           |
| `eval.yaml`       | evaluates Hub checkpoints on `TASK`, several models or `N_ACTION_STEPS` in turn; `RECORD=1` records the episodes too, as a dataset |
| `dagger.yaml`     | collects simulated DAgger takeovers on the tray task                                                                               |
| `test.yaml`       | runs the Isaac Lab tests with `--run-sim` on `PHYSICS` on a GPU                                                                    |
| `train_act.yaml`  | trains ACT on a Hub dataset with `scripts/train/train_lerobot.sh act`                                                              |
| `train_pi05.yaml` | fine-tunes pi0.5 from `lerobot/pi05_base` on a Hub dataset                                                                         |
| `lab.yaml`        | not a job of its own: Isaac Lab on a host, running the script `CMD` names                                                          |

PI0, SmolVLA and the VLABench tasks are archived in [`archive/cloud/skypilot`](../archive/cloud/skypilot/README.md).

| Script               | Used by                                                                                                                                                       |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `setup_lab.sh`       | every Isaac Lab job's setup and `lab.yaml`'s: Kit's libraries, uv, Isaac Lab                                                                                  |
| `run_lab.sh`         | every Isaac Lab job's run: runs its script with Isaac Lab's Python                                                                                            |
| `policy_options.py`  | `accept.py`: the policy `RECORD_ARGS` record with, as the run\_\* tool's arguments                                                                            |
| `preflight.py`       | every job that writes the Hub, here before renting: its checks, `MIN_RAM_GB`, a training's full `lerobot-train` command, and through `hub_repos.py` its repos |
| `setup_train.sh`     | the training jobs' setup: uv, the system libraries, the environment, then `train.py setup`                                                                    |
| `train.py`           | the training jobs: what the training needs, then the training with its pushes                                                                                 |
| `train_card.py`      | `train.py`: pi0.5's Hub card and the Gemma notice                                                                                                             |
| `job_common.py`      | the job scripts: the code's commit, or exit 8; a Hub checkpoint, downloaded once; `run.json`, the seed check and the push of a run                            |
| `hub_repos.py`       | `preflight.py`: opens the repos a job writes, before renting                                                                                                  |
| `hub_checkpoints.py` | the training jobs: runs the training, pushing each checkpoint saved                                                                                           |

### Training jobs

`DATASET_REPO` names the Hub dataset, and `HUB_REPO`'s name is `<POLICY>_<DATASET>`, then `_<variant>` if any, for the datasets the model's runs make to be named after it (`mahjong_lab.dataset_names`). Each checkpoint's `pretrained_model` goes to the branch `step-<step>` of `HUB_REPO`, the last also to `main` if the training succeeded. pi0.5's pushes also carry the card and the `NOTICE` the Gemma Terms of Use (section 3.1) require, pi05_base being a Gemma model derivative. `train.py`'s docstring has the rest, including `GLOBAL_QUANTILES` and `SPLIT_FRONT_CAM`.

### Isaac Lab jobs

All but the training jobs set up and run alike. `tests/test_jobs.py` keeps their hosts' setup equal to one another's, and their driver and Isaac Lab versions to `lab.yaml`'s. They run on `vast.py`'s public base image; `setup_lab.sh` adds the system libraries Kit loads and NVIDIA's Vulkan and EGL loader files. `PHYSICS=ovphysx` installs no Isaac Sim, so setup takes about a minute; `isaacsim_physx` also downloads Isaac Sim, and starts much slower. Their scripts take `DEVICE` (`cuda:0` by default), so they also run in the CPU image.

### Traceability

**The code.** A job runs committed code only. The accept, record, eval, dagger and training jobs stop before anything else without `GIT_COMMIT`, and name it in what they make: the acceptance record, `run.json` beside an evaluation's or a DAgger collection's results with its seed, each checkpoint's Hub commit message and pi0.5's card. The test job, which checks the code, needs none.

**The seeds.** A checkpoint carries `training_seeds.json`, the seeds its training episodes drew from (`src/data/training_seeds.py`). The eval and dagger jobs stop before a run from one of them, which would lay out scenes the model was shown; `run.json` records whether it overlaps, null for a model without the file.

**The logs.** Training uses local Trackio and needs no tracking key: each checkpoint push includes a consistent snapshot of the run under the model repo's `trackio/` (`hub_checkpoints.py`).

### Recording

`record.yaml` does not check that the policy was accepted: run `accept.yaml` first. It records, runs `src/data/hover_dwell.py --check` and `src/data/check_dataset.py` and, with `HUB_DATASET`, pushes in stretches. A rerun on a new instance resumes from the Hub, if the dataset's `meta/recording.json` shows it was recorded with the same arguments and data code and from earlier seeds. A crashed recording reruns and resumes, until 3 crashes in a row add no episode.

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

Each saved checkpoint goes whole, optimizer, scheduler and random state included, to another repo, by default `<HUB_REPO>_resume`, public unless `HUB_PRIVATE=1` as the model is and with its `NOTICE`, while the training runs (`hub_checkpoints.py`). After a host dies or `--max-hours` stops it, launch the same arguments again, `-- ...` included, with `--env RESUME=1` and a new `--state` name; `RESUME_REPO=<owner>/<name>` names another repo and `RESUME_REPO=none` turns the pushes off.

- Only the newest checkpoint is kept, about 40 GB for pi0.5, and a private one counts against the organization's private storage. A long `--save_freq` pushes less; a push that fails is reported in the log and fails nothing. The last checkpoint goes too when the training ends, succeeded or not, so allow time for it in `--max-hours`.
- A resumed run is a new run: a new job name and Trackio run, and `HUB_REPO`'s `step-<step>` branches go on from the checkpoint's step.
- It resumes an interrupted run, not a finished one: LeRobot keeps the old schedule (`docs/mahjong_pitfalls.md`). To train further, start a new run with `BASE_REPO` at the old model, and a new `HUB_REPO`, as the steps count from 0 again.
- Pushing, downloading and resuming have only offline tests so far.

### Training on a community host

`HF_TOKEN` on the host reads the gated tokenizer. `--follow` on a training waits for the run, checks that `HUB_REPO`'s `main` holds the weights and then destroys the instance, so it needs `HUB_REPO` (`follow` does the same for a run launched without `--follow`):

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
- Datasets reach a host through the Hub: `DATASET_REPO` is required, and one already in `~/datasets/$DATASET`, as on a reused host, is not downloaded again. A dataset only on this machine goes to the Hub first (`src/data/push_to_hub.py`): the host pulls 0.9 GB in seconds, while uploading it from a home connection took over 45 minutes.
