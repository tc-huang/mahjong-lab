# VLABench mahjong tasks: reproducing the official pi0.5's success rate (2026-10-09)

English | [繁體中文](README_zh_hant.md)

Goal: rerun [`VLABench/pi05-primitive-10task`](https://huggingface.co/VLABench/pi05-primitive-10task)
on the five mahjong cells with the authors' own evaluation pipeline, and
compare it with the model card's Reference Results. Nothing is retrained. The
pipeline is [`skypilot/vlabench_eval.yaml`](../../skypilot/vlabench_eval.yaml);
see [skypilot](../../../skypilot/README.md#vlabench-evaluation-authors-pipeline)
for how to run it.

The mahjong demonstrations in the official LeRobot dataset can also be
browsed episode by episode; see
[Browsing the official dataset's mahjong episodes](#browsing-the-official-datasets-mahjong-episodes).

## Conclusion

**All five cells reproduce within sampling error.** No cell differs
significantly from the model card (Fisher's exact test, p from 0.19 to
1.00), and the five together are 0.172 against 0.216 (p = 0.25). Three cells
come out lower, though, and with about 45 episodes a cell there is no telling
whether that is systematic or luck.

| Track                          | Task                         | This run's SR (succeeded / counted) | Wilson 95%     | Crashes | Model card | Fisher p |
| ------------------------------ | ---------------------------- | ----------------------------------- | -------------- | ------- | ---------- | -------- |
| `track_1_in_distribution`      | `select_mahjong`             | 0.289 (13 / 45)                     | 0.177 to 0.434 | 5       | 0.38       | 0.39     |
| `track_2_cross_category`       | `select_mahjong`             | 0.261 (12 / 46)                     | 0.156 to 0.403 | 4       | 0.27       | 1.00     |
| `track_3_common_sense`         | `select_unique_type_mahjong` | 0.051 (2 / 39)                      | 0.014 to 0.169 | 11      | 0          | 0.19     |
| `track_4_semantic_instruction` | `select_mahjong`             | 0.111 (5 / 45)                      | 0.048 to 0.235 | 5       | 0.205      | 0.27     |
| `track_6_unseen_texture`       | `select_mahjong`             | 0.130 (6 / 46)                      | 0.061 to 0.257 | 4       | 0.217      | 0.29     |
| All five                       |                              | 0.172 (38 / 221)                    |                | 29      | 0.216      | 0.25     |

- The model card does not say how many episodes each cell counted; the
  Fisher test assumes 50 a cell, with SR × 50 rounded as the successes.
- The model card labels track 3 `select_mahjong`, but
  `track_3_common_sense.json` only has `select_unique_type_mahjong`, so that
  is what it is compared with. This is inferred from the track settings; the
  authors do not say.
- Each cell also has an intention score and a progress score (see
  [results](results/pi05-primitive-10task_20261009_050502/)); the model card
  lists only success rates, so they have nothing to compare with.

Possible reasons for the lower cells, none of them checked: different
hardware (the authors used 8 H100s, this run one A40, and flow matching's
sampling and numerics may differ); different package versions on the
evaluation side (see [Differences from the authors' pipeline](#differences-from-the-authors-pipeline));
or plain sampling error. Telling them apart would take a few reruns of the
same setup, or more than 50 episodes a cell, but the track settings hold only
50 episodes a cell.

## Failure analysis

What follows uses the intention and progress scores in `detail_info.json`,
plus the evaluation videos kept locally. The cuts were chosen after seeing
the results, so they are leads, not pre-registered tests.

### What the two scores mean, and where they come from

- **Progress score**: in the code (`PrimitiveTask.get_task_progress`),
  "grasped the target tile" and "the target tile is in the container" count
  half each, so 0, 0.5 and 1 mean not grasping the target, grasping it
  without putting it in the container, and success. The paper (the
  `docs/pdf/paper.pdf` in the repo, arXiv 2412.18194 v1) defines it
  differently: `PS = α · n_correct / N + (1 − α) · m_done / M`, α 0.2 by
  default. This run reports the code's version.
- **Intention score**: 1 if the gripper's end ever came within a threshold
  of the target tile's body position. The paper has no such score, and the
  threshold is not the paper's: `Evaluator` defaults to
  `intention_score_threshold = 0.1` (meters); the fork's `eval.py` declares
  0.2, but the line passing it to `Evaluator` is commented out, so it is
  10 cm in practice. The model card lists only success rates too.
- **Tile spacing and size**: in the track json, each episode's tiles stand
  in a row with neighboring centers exactly 0.07 m apart (checked in every
  episode of `track_1` and `track_4`; the generator is
  `start_point + i * 0.07`), which the paper does not mention. The tile mesh
  spans 1.8 × 1.45 × 1.2, `mahjong.xml` scales it by `scale="0.05 0.01 0.05"`,
  and the body's `euler="0 1.57 3.14"` stands it up: about 6 cm wide, 9 cm
  high and 1.45 cm thick (worked out from the files, not measured in the
  simulator). Neighboring tiles are thus only about 1 cm apart, and the
  10 cm threshold takes in the target and both its neighbors: an intention
  score of 1 does not mean the right tile was chosen.

### Where the failures happen

| Track                          | Counted | Near the target (within 10 cm) | Succeeded once near | Grasped the target once near | Into the container once grasped |
| ------------------------------ | ------- | ------------------------------ | ------------------- | ---------------------------- | ------------------------------- |
| `track_1_in_distribution`      | 45      | 32 (0.71)                      | 13/32 = 0.41        | 20/32 = 0.62                 | 13/20 = 0.65                    |
| `track_2_cross_category`       | 46      | 32 (0.70)                      | 12/32 = 0.38        | 16/32 = 0.50                 | 12/16 = 0.75                    |
| `track_3_common_sense`         | 39      | 21 (0.54)                      | 2/21 = 0.10         | 9/21 = 0.43                  | 2/9 = 0.22                      |
| `track_4_semantic_instruction` | 45      | 29 (0.64)                      | 5/29 = 0.17         | 14/29 = 0.48                 | 5/14 = 0.36                     |
| `track_6_unseen_texture`       | 46      | 29 (0.63)                      | 6/29 = 0.21         | 13/29 = 0.45                 | 6/13 = 0.46                     |

Track 1's 0.29 is roughly the three stages multiplied: 0.71 get near the
target, 0.62 of those grasp it, and 0.65 of those put it in the container.
The task is more than recognizing and grasping: the tile has to be picked up
and put in the container within 200 steps (20 seconds), and the authors'
source notes that the scripted expert does not succeed every time either.

The videos of track 1's failed episodes (the top-down camera, which is the
policy's `observation/image`) show four things: a dots tile carried to the
pad without counting as grasping the target (it looks like a neighbor was
taken, episode 1); the whole row knocked over face down (episodes 7 and 8);
and a move over the container with no tile in the jaws (episode 6).

### By the target's suit

The four `select_mahjong` tracks (1, 2, 4, 6) together. Which tile was
chosen is not recorded, so recognition can only be bounded between two
columns: grasping the target is a lower bound (a grasped target was surely
chosen), and getting near it reads high (neighbors count too).

| Suit       | Episodes | Near the target | Grasped the target (Wilson 95 %) | Succeeded    |
| ---------- | -------- | --------------- | -------------------------------- | ------------ |
| Characters | 65       | 31/65 = 0.48    | 16/65 = 0.25 (0.16 to 0.36)      | 7/65 = 0.11  |
| Dots       | 70       | 53/70 = 0.76    | 22/70 = 0.31 (0.22 to 0.43)      | 16/70 = 0.23 |
| Bamboo     | 47       | 38/47 = 0.81    | 25/47 = 0.53 (0.39 to 0.67)      | 13/47 = 0.28 |

Characters against dots and bamboo together, Fisher p: near < 0.001,
grasped 0.036, succeeded 0.032. With 6 or 7 tiles on the table, heading for
any tile at random puts the target or a neighbor within 10 cm about
3 / 6.5 ≈ 0.46 of the time; the characters' 0.48 is about that level, while
dots and bamboo are clearly above it.

This agrees with the images: with the top-down camera shrunk to pi0.5's
224 × 224, a tile is about 13 px wide. The dots and bamboo patterns still
tell apart, but the characters' Chinese numerals (the 1, 3, 5, 7 and 9 of
characters are among the 14 training tiles) have blurred. Each tile has
only 2 to 24 episodes, so only the broad picture holds: the 1 of dots 12/20
and the 6 of bamboo 9/11 grasp the target more often, and the 3 of dots
3/17, 9 of dots 4/18, 9 of characters 2/11 and 3 of characters 3/15 less.

Measuring recognition directly would take a wrapper around `Evaluator` that
records which tile the gripper first closes on, or stays over longest, in
each episode, and a rerun; that has not been done.

## Other models' mahjong success rates

The mahjong success rates each model card reports for itself, all on the
official tracks with 50 episodes a cell; only pi0.5's has been reproduced
here. This is what could be found on Hugging Face and AllenAI's
[VLA leaderboard](https://github.com/allenai/vla-evaluation-harness) on
2026-10-09.

| Model                                                                                                            | Training                                                            | T1                                          | T2    | T3        | T4        | T6        |
| ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------- | ----- | --------- | --------- | --------- |
| [Xiaomi-Robotics-1-VLABench](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-VLABench)                   | fine-tuned after in-house pretraining (100,000+ hours of real data) | 0.704 averaged over five tracks, none apart |       |           |           |           |
| [pi0-fast, delta chunk, two bridges](https://huggingface.co/VLABench/pi0-fast-primitive-deltachunk-w-two-bridge) | 10 primitive tasks plus ETC data, 100k steps                        | 0.72                                        | 0.51  | not given | not given | not given |
| [pi0-fast, delta chunk](https://huggingface.co/VLABench/pi0-fast-ft-primitive-10task-deltachunk)                 | 10 primitive tasks, 30k steps                                       | 0.52                                        | 0.25  | 0.02      | 0.50      | 0.36      |
| [pi0.5](https://huggingface.co/VLABench/pi05-primitive-10task)                                                   | 10 primitive tasks, 30k steps                                       | 0.38                                        | 0.27  | 0         | 0.205     | 0.217     |
| [pi0, 5 tasks](https://huggingface.co/VLABench/pi0-base-primitive)                                               | 5 select tasks                                                      | 0.326                                       | 0.049 | 0.091     | 0.021     | 0.306     |
| [pi0](https://huggingface.co/VLABench/pi0-primitive-10task)                                                      | 10 primitive tasks, 30k steps                                       | 0.25                                        | 0.02  | 0.125     | 0.12      | 0.02      |
| [pi0-fast, 5 tasks](https://huggingface.co/VLABench/pi0-fast-primitive)                                          | 5 select tasks                                                      | 0.25                                        | 0.143 | 0.064     | 0.146     | 0.319     |
| [pi0-fast, relative chunk](https://huggingface.co/VLABench/pi0-fast-primitive-10task)                            | 10 primitive tasks, 30k steps                                       | 0.24                                        | 0.10  | 0.02      | 0.12      | 0.18      |
| pi0.5, reproduced here                                                                                           |                                                                     | 0.289                                       | 0.261 | 0.051     | 0.111     | 0.130     |

T1 to T6 are `track_1_in_distribution`, `track_2_cross_category`,
`track_3_common_sense` (task `select_unique_type_mahjong`),
`track_4_semantic_instruction` and `track_6_unseen_texture`;
`track_5_cross_task` has no fixed episodes.

- **pi0.5 is not the best at mahjong**, not even among the authors' own
  models: pi0-fast goes from 0.24 to 0.52 on track 1 when relative chunks
  become delta chunks, and to 0.72 with two bridges' co-training on top,
  which echoes "Action representation matters" in the authors' README.
- Xiaomi gives only the average over tracks and does not say how track 3
  counts toward `select_mahjong`. Its intention scores have outliers
  (`select_chemistry_tube` 0.4 % and `select_toy` 10 %, against success
  rates of 80 % and 63 %), so it seems to compute the scores differently
  from VLABench; read it with caution.
- The training data and amount differ (Xiaomi pretrains on a lot; the two
  bridges model adds ETC data and runs 100k steps), so this is not a
  comparison of architectures alone.
- AllenAI's leaderboard only aggregates by track, not by task; X-VLA only
  publishes an overall 51.1.

### Relative chunk, delta chunk, two bridges

An action is the end effector's position (3), Euler angles (3) and gripper
(1). A chunk predicts the next several steps, and the authors' fork
(`src/openpi/transforms.py`) has two ways to represent its first 6
dimensions; the gripper stays absolute in both:

| Name                                     | Transform                                  | First 6 dimensions of step k                                        | Used by                                                                          |
| ---------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Relative chunk (the authors' "official") | `DeltaActions` / `AbsoluteActions`         | `a_k − s`: every step relative to the state when the chunk began    | `pi05_ft_vlabench_primitive` (the pi0.5 reproduced here), pi0, pi0-fast relative |
| Delta chunk (the authors' "aligned")     | `RLDSDeltaActions` / `RLDSAbsoluteActions` | `a_0 − s` for step 0, then `a_k − a_(k−1)`: step-to-step increments | the `*_aligned` configs, pi0-fast delta chunk, two bridges                       |

At inference a delta chunk is summed back onto the state to recover
absolute actions, with Euler angle differences wrapped into [−π, π]. The two
differ only in how the later steps of a chunk are represented: relative
values grow with the step, while delta steps are all small increments with a
tighter distribution.

**Two bridges** is not an outside dataset but the training method of
another of the authors' papers,
[Two Bridges, One Pathway (arXiv 2606.08520)](https://arxiv.org/abs/2606.08520).
It generates vision-language supervision from the same robot trajectories
(embodied trajectory-coupled, ETC) and brings a VLM to a VLA in stages:
Distribution Bridging adapts it to the visual semantics of robot scenes,
Objective Bridging moves it gradually to action prediction, and Retentive
Adaptation comes last. The checkpoint card says it co-trains on two ETC
data streams. Its config, `pifast_w_vlabench_delta_cotrain_eb`, is not on
the fork's public `main`, `pi05` or `rl` branches, so it cannot be retrained
from the card's commands for now; even serving it needs that config first.

The next thing worth checking on the same pipeline is pi0-fast's delta chunk
version: same authors, same fork and evaluation, with only `CKPT_REPO` and
`POLICY_CONFIG` changed. But its card names
`pi0_ft_vlabench_primitive_aligned`, whose model in the fork is pi0
(`pi0.Pi0Config`), while pi0-fast's is
`pifast_ft_vlabench_primitive_aligned`; which config matches the
checkpoint's parameters has to be checked first, and the card also names the
fork's `main` branch.

## Setup

| Item               | Value                                                                                                                                                        |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Checkpoint         | `VLABench/pi05-primitive-10task@f658a8b`, config `pi05_ft_vlabench_primitive`, downloading only `params/` and `assets/`                                      |
| Policy side        | [Shiduo-zh/openpi](https://github.com/Shiduo-zh/openpi) branch `pi05` at `788ef1f`, with the fork's own `uv.lock`, Python 3.11, `jax[cuda12]`                |
| Evaluation side    | [OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench) at `cf588fe`, the fork's `examples/vlabench/eval.py`, Python 3.10; versions in `client-freeze.txt` |
| Episodes           | each track's `configs/evaluation/tracks/<track>.json`, the first 50 a cell, `replan_steps=5`, at most 200 steps an episode                                   |
| Rendering          | MuJoCo 3.2.2, EGL                                                                                                                                            |
| Machine            | RunPod A40 (48 GB), 9 vCPUs, NVIDIA driver 570.195.03, Canada                                                                                                |
| Cells run together | 5 (`PARALLEL=5`), sharing one policy server; every step waits for the policy, so this does not affect the results                                            |

## Differences from the authors' pipeline

It departs from the authors' instructions only where following them did not
run; each departure is commented in the task.

| Difference                                                                           | Why                                                                                                                                                                                                                        |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The fork's submodules are not pulled                                                 | the commit `third_party/libero` points to is no longer on GitHub (`not our ref 46f03ef`); only the aloha and libero examples use them                                                                                      |
| The evaluation side uses `uv pip install -r`, not the README's `uv pip sync`         | `sync` leaves out dependencies the file does not list, and `gdown` lacks `beautifulsoup4`                                                                                                                                  |
| Unpinned evaluation packages resolve with `UV_EXCLUDE_NEWER=2025-11-11`              | the latest resolve installs transformers 5, which dropped the `AutoModelForVision2Seq` that VLABench imports; 2025-11-11 is when these checkpoints were published                                                          |
| `PyOpenGL` stays at the requirements' 3.1.7, not the VLABench Dockerfile's 3.1.0     | 3.1.0 has no `EGLDeviceEXT`, so MuJoCo cannot use EGL                                                                                                                                                                      |
| Two inference requests without keepalive warm up the server before the first episode | the server's first inference JIT-compiles, 47 to 51 seconds on the A40, past the 20-second keepalive timeout of `eval.py`'s websockets client, which drops the first episode; after warming up each call takes 0.2 seconds |

Crashes are handled as VLABench does: `Evaluator` leaves an episode that
raised out of the success rate. All 29 crashes this run were
`PhysicsError: mjWARN_BADQACC` (MuJoCo's accelerations diverging), and the
`Evaluator` source notes that "some episodes are unstable and lead to
crash"; the model card's SRs include values such as 0.25 and 0.217 that are
not k / 50, likely for the same reason. The crashed episodes (episode
numbers from 0):

| Track                          | Crashed episodes                         |
| ------------------------------ | ---------------------------------------- |
| `track_1_in_distribution`      | 13, 14, 26, 33, 40                       |
| `track_2_cross_category`       | 9, 11, 18, 33                            |
| `track_3_common_sense`         | 2, 4, 14, 15, 17, 27, 29, 30, 31, 35, 39 |
| `track_4_semantic_instruction` | 7, 27, 33, 36, 39                        |
| `track_6_unseen_texture`       | 5, 20, 27, 37                            |

## What was done

| Time (UTC+8)   | Step                          | Result                                                                                                                                                        |
| -------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 12:40 to 12:42 | Launch the cluster            | no GPUs in Australia; SkyPilot failed over to an A40 in Canada at $0.49 an hour                                                                               |
| 12:44          | Setup                         | failed: the fork's libero submodule points to a commit that does not exist                                                                                    |
| 12:46          | Setup                         | failed: PyOpenGL 3.1.0 has no `EGLDeviceEXT`; the host does have `libEGL_nvidia`                                                                              |
| 12:50          | Setup                         | failed: `gdown` lacks `bs4`                                                                                                                                   |
| 12:55          | 2-episode smoke run           | failed: transformers 5 has no `AutoModelForVision2Seq`                                                                                                        |
| 12:59          | 2-episode smoke run           | failed: the first inference's JIT compile ran past the keepalive timeout, and both episodes disconnected                                                      |
| 13:03          | 2-episode smoke run           | passed: 1 episode ran to the end (failed), 1 raised `PhysicsError`; the video shows the arm grasp a tile, move toward the plate and finally scatter the tiles |
| 13:05 to 13:58 | Five cells, 50 episodes each  | about a minute an episode, the five cells at once                                                                                                             |
| 14:00          | rsync the results, `sky down` | done                                                                                                                                                          |

## Cost

| Item  | Machine                   | Time                            | Cost        |
| ----- | ------------------------- | ------------------------------- | ----------- |
| Total | RunPod A40, $0.49 an hour | 12:42 to 14:00, about 1.3 hours | about $0.65 |

## Reproducing

```sh
# set up, then a 2-episode smoke run of one cell
skypilot/launch.sh -c vlabench -i 15 --down skypilot/vlabench_eval.yaml \
  --env N_EPISODE=2 --env CELLS=track_1_in_distribution:select_mahjong
# all five mahjong cells, 50 episodes each; skips setup
sky exec vlabench skypilot/vlabench_eval.yaml --env PARALLEL=5
rsync -a vlabench:sky_workdir/outputs/vlabench/ outputs/vlabench/
sky down vlabench
```

Results go to `outputs/vlabench/<checkpoint>_<UTC time>/`. This run's small
files (`run.json`, `summary.md`, `client-freeze.txt`, and each cell's
`metrics.json` and `detail_info.json`) are copied into
[results/pi05-primitive-10task_20261009_050502](results/pi05-primitive-10task_20261009_050502/).
The server's and cells' logs and every episode's video (222 videos, 354 MB,
four cameras tiled 2 × 2 at 960 × 960 and 10 fps) stay in the local
`outputs/`, outside version control.

## Browsing the official dataset's mahjong episodes

[`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video)
is the dataset the authors fine-tuned the checkpoint above on: 5,000
episodes at 10 fps with 3 cameras (`image`, `second_image`, `wrist_image`),
in LeRobot v3.0 format. 500 of the episodes are mahjong, all with
instructions like "Pick up the mahjong of <number> <man / pin / sou>", 14
tiles with 24 to 42 episodes each; their indices are scattered from 0 to
4,994.

**[mahjong_episodes.md](mahjong_episodes.md)** lists the 500 episodes by
instruction, each index linking to LeRobot's online dataset visualizer,
which opens that episode's three cameras and its state and action curves. A
script generates the list, with the dataset pinned at revision `9846a2f`:

```sh
uv run scripts/vlabench/mahjong_episodes.py
```

- The online visualizer works: the episode list, the instructions, the three
  cameras' videos and the state and action curves all load (checked on
  2026-10-09 in a foreground browser tab; a background tab, as automation
  uses, does not load the videos).
- A local fallback: `--episodes` downloads those episodes' videos, which
  LeRobot's `lerobot-dataset-viz` then opens. The dataset on the Hub lacks
  the codebase-version tag LeRobot wants, so it cannot load from the Hub with
  `--repo-id` alone; point `--root` at the downloaded folder. Episode 0 was
  checked to open.

  ```sh
  uv run scripts/vlabench/mahjong_episodes.py --episodes 32 55
  uv run lerobot-dataset-viz --repo-id VLABench/vlabench_primitive_ft_lerobot_video \
    --root outputs/vlabench/dataset --episode-index 32
  ```

  The first run downloads the metadata and frame tables (about 65 MB, no
  images); after that each episode downloads only the 3 video files it is in
  (about 1 MB each). `lerobot-dataset-viz` opens the Rerun viewer; with
  `--save 1 --output-dir <folder>` it saves an `.rrd` file instead (about
  75 MB an episode).

### No official data for the composite `play_mahjong`

Among the official public datasets, mahjong appears only as the primitive
`select_mahjong`:

| Dataset                                                                                                                        | Revision  | Episodes / instructions | Mahjong                                        |
| ------------------------------------------------------------------------------------------------------------------------------ | --------- | ----------------------- | ---------------------------------------------- |
| [`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video) | `9846a2f` | 5,000 / 128             | 14 `select_mahjong` instructions, 500 episodes |
| [`VLABench/vlabench_composite_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_composite_ft_lerobot_video) | `8ceba7d` | 5,977 / 167             | none                                           |
| [`lerobot/vlabench_unified`](https://huggingface.co/datasets/lerobot/vlabench_unified) (the two above merged)                  | `f61ad89` | 10,977 / 295            | the same 14 primitive instructions             |

The composite `play_mahjong`
(`VLABench/tasks/hierarchical_tasks/composite/play_mahjong.py`) is defined
in VLABench: a ready hand on the table plus 3 candidate tiles, with the fixed
instruction "Please select the winning hand.", succeeding when the jaws close
on the winning tile. But it has:

- No data: the instruction is not among the composite dataset's 167, and
  searching for tile, hand, pung, chow, game and the like finds no
  mahjong-related instruction either (in the `meta/tasks.parquet` of each
  revision above).
- No evaluation track: none of the five tracks' json has it, so it has no
  official success rate either.
- No scripted expert: it does not override `get_expert_skill_sequence`, and
  the composite tasks' default is meant for the `cls_1` and `cls_2` sorting
  tasks and does not fit, so the official trajectory script cannot record it
  as is.

LeRobot's `--env.type=vlabench` lists `play_mahjong`, so `lerobot-eval` can
run it on random layouts, but there is no training data and no reference
number. Demonstrations for it would need a scripted expert first (find the
winning tile, pick it up with `SkillLib.pick`), then VLABench's
`convert_to_lerobot.py`; that has not been done.

## Files added and changed

| File                                                  | Contents                                                                         |
| ----------------------------------------------------- | -------------------------------------------------------------------------------- |
| `skypilot/vlabench_eval.yaml`                         | the evaluation task                                                              |
| `skypilot/README.md`, `README_zh_hant.md`             | a new "VLABench evaluation" section                                              |
| `scripts/vlabench/mahjong_episodes.py`                | lists the official dataset's mahjong episodes, downloads chosen episodes' videos |
| `experiments/vlabench/README.md`, `README_zh_hant.md` | this record                                                                      |
| `experiments/vlabench/mahjong_episodes.md`            | the script-generated list of mahjong episodes                                    |
| `experiments/vlabench/results/...`                    | this run's small result files                                                    |
