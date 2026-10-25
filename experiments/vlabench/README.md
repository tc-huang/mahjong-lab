# VLABench mahjong tasks: reproducing the official pi0.5's success rate (2026-10-09)

English | [繁體中文](README_zh_hant.md)

Goal: rerun [`VLABench/pi05-primitive-10task`](https://huggingface.co/VLABench/pi05-primitive-10task)
on the five mahjong cells with the authors' own evaluation pipeline, and
compare it with the model card's Reference Results. Nothing is retrained. The
pipeline is [`cloud/skypilot/vlabench_eval.yaml`](../../cloud/skypilot/vlabench_eval.yaml);
see [skypilot](../../cloud/skypilot/README.md#vlabench-evaluation-authors-pipeline)
for how to run it.

The mahjong demonstrations in the official LeRobot dataset can also be
browsed episode by episode; see
[Browsing the official dataset's mahjong episodes](#browsing-the-official-datasets-mahjong-episodes).
A pi0.5 fine-tuned with LeRobot on the mahjong data alone, set up as the
authors' was, is in
[2026-10-09: fine-tuning pi0.5 on mahjong alone](#2026-10-09-fine-tuning-pi05-on-mahjong-alone-lerobot).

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
cloud/skypilot/launch.sh -c vlabench -i 15 --down cloud/skypilot/vlabench_eval.yaml \
  --env N_EPISODE=2 --env CELLS=track_1_in_distribution:select_mahjong
# all five mahjong cells, 50 episodes each; skips setup
sky exec vlabench cloud/skypilot/vlabench_eval.yaml --env PARALLEL=5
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

### Why only 14 kinds of tiles

`select_mahjong` lays out a row of 6 or 7 tiles each episode
(`num_objects=[6, 7]`, one picked at random): the target plus distractors, no
two alike, and the task is to pick the target up onto the placemat. Over the 50
episodes of the five evaluation tracks, 6 and 7 tiles come about half and half
(track 1: 29 episodes with 6, 21 with 7). The tiles are only the numbered ones
of the three suits, characters (`man`), dots (`pin`) and bamboo (`sou`), with
no honors, and only 14 of those 27 ever appear:

| The 14 used (`MAHJONGS[::2]`) | The 13 never used (`MAHJONGS[1::2]`) |
| ----------------------------- | ------------------------------------ |
| 1, 3, 5, 7, 9 man             | 2, 4, 6, 8 man                       |
| 1, 3, 5, 7, 9 pin             | 2, 4, 6, 8 pin                       |
| 2, 4, 6, 8 sou                | 1, 3, 5, 7, 9 sou                    |

This is not a choice about mahjong itself but a side effect of how VLABench
splits seen from unseen objects in general (VLABench `cf588fe`,
`VLABench/tasks/hierarchical_tasks/primitive/select_mahjong_series.py`):

```python
MAHJONGS = [(value, type) for value in VALUES for type in ["man", "sou", "pin"]]
...
super().__init__(task_name, num_objects, seen_object=MAHJONGS[::2], unseen_object=MAHJONGS[::2], **kwargs)
```

- The list runs over the numbers outside and the suits inside (1 man, 1 sou,
  1 pin, 2 man, ...), so the three tiles of the v-th number sit at 3(v-1),
  3(v-1)+1 and 3(v-1)+2. `[::2]` takes the even positions: for an odd v,
  3(v-1) is even, which takes man (+0) and pin (+2); for an even v only +1 is
  even, which takes sou.
- Every other task takes `[::2]` as seen and `[1::2]` as unseen
  (`select_painting`, `select_billiards`, snooker,
  `take_chemistry_experiment`, `play_math_game`, `cluster_series`). Only
  mahjong writes its unseen as `[::2]` too, so seen and unseen are the same 14.
- The assets are not why: `Mahjong`
  (`VLABench/tasks/components/specific_entities/mul_texture_entities.py`)
  lists textures for all 27. The line has read this way since the first public
  version (`4a55985`, 2024-12-25), and the git history does not explain it. It
  looks like a copy left unedited, but that is an inference; the authors have
  not said.

What follows from it:

- The other 13 tiles appear neither in the official training data nor in the
  five evaluation tracks. All five tracks' json were checked: they use exactly
  the tiles of the training data.
- For mahjong, `track_2_cross_category` tests no unseen tile; it differs from
  track 1 only in the episodes' layouts.
- `select_unique_type_mahjong` (track 3) draws from the same 14: one tile of
  the target suit, the rest from the other two suits. Its instruction is
  always "Put the unique type mahjong on the placemat", a task the training
  data does not have.
- This run's model and the official checkpoint have both learned only these
  14; whether they recognize a tile such as 2 man or 1 sou, the current
  evaluation cannot tell.

To reproduce (VLABench pinned at `cf588fe`):

```sh
git clone https://github.com/OpenMOSS/VLABench.git && git -C VLABench checkout cf588fe
python3 - <<'PY'
import collections, json
tracks = {"track_1_in_distribution": "select_mahjong", "track_2_cross_category": "select_mahjong",
          "track_3_common_sense": "select_unique_type_mahjong",
          "track_4_semantic_instruction": "select_mahjong", "track_6_unseen_texture": "select_mahjong"}
for track, task in tracks.items():
    episodes = json.load(open(f"VLABench/VLABench/configs/evaluation/tracks/{track}.json"))[task]
    tiles = [[f"{c['value']} {c['suite']}" for c in e["task"]["components"] if "suite" in c] for e in episodes]
    print(track, dict(collections.Counter(map(len, tiles))), len({t for ts in tiles for t in ts}), "kinds")
PY
```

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

## 2026-10-09: fine-tuning pi0.5 on mahjong alone (LeRobot)

Goal: train pi0.5 from `pi05_base` on **only the mahjong episodes of the
official dataset**, set up as close as possible to the authors' openpi config
`pi05_ft_vlabench_primitive`, and evaluate it on the mahjong tasks only. One
difference from the authors is kept on purpose: the data is mahjong alone
instead of ten tasks. The result should therefore not be expected to match the
model card; it answers what the same training recipe does when given only the
mahjong data.

Training uses LeRobot 0.6.1 rather than the authors' openpi fork, so that the
repository's LeRobot evaluation and analysis tools apply to the result. The
pipeline is
[`cloud/skypilot/vlabench_train.yaml`](../../cloud/skypilot/vlabench_train.yaml)
with `VLABENCH_TASK=mahjong`; see
[skypilot](../../cloud/skypilot/README.md#train-pi05-on-vlabenchs-data) for how
to run it. This run used the same steps as `VLABENCH_TASK` of
`cloud/skypilot/train_pi05.yaml`, before they became a task of their own.

### Setup, and why

The authors' setup comes from the fork's (`788ef1f`)
`src/openpi/training/config.py`, `transforms.py`, `models/model.py` and
`policies/vlabench_policy.py`, and from the model card and `norm_stats.json`
of the checkpoint `VLABench/pi05-primitive-10task@f658a8b`.

| Item               | Authors (openpi)                                                                                                                                                       | This run (LeRobot)                                                                                                                                                                                             | Why, and how it was checked                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Starting weights   | openpi's `pi05_base` (JAX)                                                                                                                                             | `lerobot/pi05_base`                                                                                                                                                                                            | the same weights, converted to PyTorch by LeRobot                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Data               | `vlabench/vlabench_ft_primitive`: ten tasks, 5,000 episodes                                                                                                            | the mahjong episodes of [`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video)@`9846a2f`: 500 episodes, 55,706 frames, 14 instructions | the same data the authors uploaded, at 480 × 480 with the original instructions. Not `lerobot/vlabench_unified`: it shrinks the images to 224 and puts `primitive: ` before each instruction, unlike the authors' inputs                                                                                                                                                                                                                                                        |
| Cameras            | `image`, `second_image` and `wrist_image`, in that order, into `base_0_rgb`, `left_wrist_0_rgb` and `right_wrist_0_rgb`, with `resize_with_pad` to 224                 | the same three cameras in the same order, with `resize_with_pad` to 224 inside PI05                                                                                                                            |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Prompt             | `discrete_state_input=False`: the instruction alone, `<bos>` + instruction + `\n`                                                                                      | a custom `OpenpiPromptProcessorStep`, in place of LeRobot's step that writes the discretized state into the prompt                                                                                             | LeRobot's pi05 always writes the state into the prompt, with no way to turn it off. The token ids match openpi's sentencepiece one for one                                                                                                                                                                                                                                                                                                                                      |
| State              | not fed to the model (pi0.5 has no state token, and the prompt leaves it out); used only to compute the delta actions                                                  | the same                                                                                                                                                                                                       |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Action             | 7 dimensions; the first 6 minus the current state, as deltas, the gripper absolute; 10 steps per prediction (`action_horizon=10`)                                      | `use_relative_actions=true`, `relative_exclude_joints=[gripper]`; `chunk_size=10`                                                                                                                              | deltas and normalization computed from the raw data independently match the batch the model receives to within 5e-6                                                                                                                                                                                                                                                                                                                                                             |
| Normalization      | quantiles (q01, q99), with stats over the delta actions of ten tasks                                                                                                   | the checkpoint's `norm_stats.json` as it is                                                                                                                                                                    | the dataset's own stats have no quantiles, and with relative actions LeRobot does not recompute the action stats: it would normalize the deltas with the absolute actions' stats                                                                                                                                                                                                                                                                                                |
| Image augmentation | augmax: the front camera randomly cropped to 95% and scaled back, and rotated by ±5°; `ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)` on all three cameras | a custom `OpenpiAugmentProcessorStep`, rewritten from augmax 0.4.1's source                                                                                                                                    | follows what the code does, not the parameter names: ColorJitter applies with probability 50% and shifts hue by ±0.1 by default, and augmax 0.4.1 computes the saturation but never writes it back, so saturation does not change. `second_image` sits in the `left_wrist` slot, whose key contains wrist, so it gets the color changes only. Against augmax: brightness, contrast and HSV within 3e-7, rotation within 6e-6. Applied only to batches with actions, in training |
| Frozen             | `--use-stop-gradient` (the model card says stop-gradient enabled): the prefix embeddings pass no gradient back, so neither SigLIP nor the word embeddings update       | `freeze_vision_encoder=true`                                                                                                                                                                                   | the word embeddings still update here; see the differences below. Stop-gradient is a command-line flag that the pinned commit's config does not show; this is inferred from the model card                                                                                                                                                                                                                                                                                      |
| Optimizer          | AdamW, β = (0.9, 0.95), eps 1e-8, weight decay 1e-10, gradients clipped to 1.0                                                                                         | the same; weight decay changed from LeRobot's default 0.01 to 1e-10                                                                                                                                            |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Learning rate      | peak 2.5e-5; 1,000 warmup steps; cosine down to 2.5e-6 at 30,000 steps                                                                                                 | the same parameters; for fewer than 30,000 steps LeRobot scales warmup and decay in proportion (warmup 193 at 5,800 steps)                                                                                     | the scaled curve has the same shape                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Batch and steps    | 32 × 30,000 steps = 960,000 samples (8 H100s); mahjong is 9.7% of them, about 93,000                                                                                   | 16 × 5,800 steps = 92,800 samples (1 RTX PRO 6000)                                                                                                                                                             | matches the **number of mahjong samples** (about 1.7 epochs). Copying the 30,000 steps would show the 500 episodes 17 times, inviting overfitting. Batch 32 does not fit one GPU (in an earlier try the backward after compile ran out of memory), and the two-GPU option was not taken                                                                                                                                                                                         |
| Precision          | `Pi0Config.dtype="bfloat16"`                                                                                                                                           | float32                                                                                                                                                                                                        | this repository found earlier that with bf16, LeRobot 0.6.1 stores the Gemma and action expert weights in bf16, which swallows most AdamW updates ([experiments/mahjong](../mahjong/v0_eval_reach_random_1k_zh_hant.md#2026-10-05pi05-跑-reachrandom1000-回合))                                                                                                                                                                                                                 |
| EMA                | `ema_decay=0.99`                                                                                                                                                       | none                                                                                                                                                                                                           | LeRobot 0.6.1 has no EMA                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Prompt length      | padded to 200 tokens                                                                                                                                                   | padded to 80                                                                                                                                                                                                   | the padding is masked out and changes no output; it only saves compute                                                                                                                                                                                                                                                                                                                                                                                                          |
| Inference          | `replan_steps=5`                                                                                                                                                       | `n_action_steps=5`                                                                                                                                                                                             | affects evaluation only                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

### Differences that remain from the authors' setup

In order of likely impact, none of them measured yet:

1. **Mahjong data alone**: the experiment's design. The authors train on ten
   tasks together; the other tasks' data may help mahjong, or get in its way.
2. **Batch 16 against 32**: the number of samples matches, but there are
   twice as many updates, each with noisier gradients.
3. **Precision**: openpi computes in bf16 (its parameters' precision was not
   confirmed); this run is in fp32 throughout.
4. **No EMA**: with few steps and a low final learning rate, likely a small
   effect.
5. **The word embeddings update**: the authors' stop-gradient stops them too,
   while LeRobot's `freeze_vision_encoder` freezes SigLIP only.
6. **Where the cosine starts**: optax starts decaying once warmup ends,
   LeRobot counts from step 0, so the curves differ slightly.
7. **Image format**: whether the authors' training read videos or images is
   unknown; this run reads the dataset's AV1 videos.

### The official dataset's episode table is wrong

In `meta/episodes` of `VLABench/vlabench_primitive_ft_lerobot_video`@`9846a2f`,
`dataset_from_index`, `dataset_to_index`, `data/chunk_index` and
`data/file_index` agree with the frame tables for episode 0 alone of the 5,000
(the data file positions are right for 21%). Each episode's length is right,
and so are the videos: of 72 spot-checked, 24 episodes × 3 cameras, every
video has as many frames as its episode has in the frame tables.

LeRobot's sampler takes frames by the episode table's ranges, so training on
the dataset as it is reads other episodes' states and actions.
`scripts/vlabench/finetune_dataset.py` rebuilds those four columns from the
frame tables. Whether the online visualizer is affected (the links in
[mahjong_episodes.md](mahjong_episodes.md) above) has not been checked.

### Checks

- `tests/test_openpi_processors.py`: the prompt, augmentation applied only in
  training, geometric changes only on the chosen camera, the HSV round trip,
  the brightness and contrast formulas, and loading back by class path after
  saving.
- Compared with augmax 0.4.1 itself (the version openpi's `uv.lock` pins, with
  the same wheel sha256); see the table above.
- A local smoke test: with no `pi05_base` weights here (16.6 GB), a pi05 of
  the same size with random weights, saved as a checkpoint, stood in for it,
  with the same processor edits as the yaml; `lerobot-train` ran 2 steps on MPS
  through `scripts/train_lerobot.sh` and passed. A hook then saved the batch
  the model receives, and the prompt, delta actions, normalization, gripper
  and augmentation were checked one by one.

### Run log

| Time (UTC+8)   | Step                                | Result                                                                                                                                                             |
| -------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 15:10 to 15:12 | Cluster up                          | no RTX PRO 6000 in Australia; SkyPilot moved to Canada                                                                                                             |
| 15:12 to 15:19 | setup                               | dataset built: 500 episodes, 55,706 frames; processors in order rename, batch, relative, normalize, openpi prompt, tokenizer, device, openpi augment               |
| 15:21 to 15:25 | 50-step smoke test                  | passed. The first step, with compile, took about 2 minutes, then 1.68 s a step; checkpoints save                                                                   |
| 15:25          | Card pushed                         | [tc-huang/pi05_vlabench_mahjong](https://huggingface.co/tc-huang/pi05_vlabench_mahjong) created as a public repo, with `README.md` (`license: gemma`) and `NOTICE` |
| 15:28 to 15:30 | Full training starts (`--no-setup`) | setup skipped; compile about 2 minutes                                                                                                                             |
| 15:30 to 18:17 | 5,800 steps                         | 2 h 47 min 8 s, 1.73 s a step on average (compile and checkpoints included); loss from 1.83 down to 0.31                                                           |
| 16:52 to 16:55 | `step-002900` uploaded              | in the background during training, about 3 minutes for the 16.6 GB of weights                                                                                      |
| 18:17 to 18:20 | `step-005800` and `main` uploaded   | done; `main` is step 5,800                                                                                                                                         |
| 18:32          | Cluster stops itself                | `down` after 10 idle minutes; fetching the logs over ssh at 18:26 restarted the idle timer                                                                         |

### Machine and resources

| Item                  | Value                                                                                                                                                                                                                                                                        |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Machine               | RunPod `1x_RTXPRO6000_SECURE`, Canada (CA-MTL), $2.49/hour                                                                                                                                                                                                                   |
| GPU                   | NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, driver 595.91.07                                                                                                                                                                                                   |
| CPUs and memory given | 14 vCPUs, 125 GB (as SkyPilot lists them; `nproc` and `free` in the container show the whole host's 224 cores and 1.7 TB)                                                                                                                                                    |
| GPU memory            | steady at 95.0 to 95.7 GB throughout training (peak 95,744 MiB), with only about 2 GB to spare. ReachRandom at the same batch 16 takes 72 GB: this run has one more camera, 256 more image tokens per sample. The input shapes are fixed, so the peak does not climb further |
| GPU utilization       | 93% averaged over samples every 30 seconds (the loading at the start and the uploads at the end included)                                                                                                                                                                    |
| Time per step         | 1.66 to 1.69 s (`updt_s`); 0.02 s reading data (`data_s`), so neither decoding the 480 × 480 AV1 videos nor augmentation is a bottleneck. The 2.2 s stretch around step 3,600 lines up in time with `step-002900`'s background upload                                        |
| Disk                  | 144 GB of 400 GB used: the dataset 1.3 GB, `pi05_base` 14 GB, 37 GB per checkpoint (the weights plus the fp32 AdamW state; one each for the smoke test, 2,900 and 5,800), the rest the uv environment                                                                        |
| Host memory           | peak not recorded; 158 GB in use at the end (the whole host's use, not just this pod's)                                                                                                                                                                                      |

### Loss

Averages over each 200 steps (LeRobot's log; `lr` is the 200 steps' average
too, so at step 200 it is 1.3e-5, from the warmup):

| Step  | loss  | grad norm | lr     |     | Step  | loss  | grad norm | lr     |
| ----- | ----- | --------- | ------ | --- | ----- | ----- | --------- | ------ |
| 200   | 1.834 | 10.14     | 1.3e-5 |     | 3,000 | 0.444 | 3.05      | 1.4e-5 |
| 400   | 0.767 | 5.45      | 2.5e-5 |     | 3,200 | 0.390 | 2.94      | 1.3e-5 |
| 600   | 0.740 | 5.43      | 2.5e-5 |     | 3,400 | 0.418 | 3.11      | 1.1e-5 |
| 800   | 0.653 | 5.93      | 2.4e-5 |     | 3,600 | 0.391 | 2.78      | 1.0e-5 |
| 1,000 | 0.722 | 5.12      | 2.4e-5 |     | 3,800 | 0.381 | 2.91      | 9.0e-6 |
| 1,200 | 0.577 | 3.40      | 2.3e-5 |     | 4,000 | 0.351 | 2.80      | 8.0e-6 |
| 1,400 | 0.529 | 4.30      | 2.2e-5 |     | 4,200 | 0.336 | 2.71      | 6.9e-6 |
| 1,600 | 0.484 | 3.30      | 2.1e-5 |     | 4,400 | 0.353 | 2.67      | 6.0e-6 |
| 1,800 | 0.455 | 4.09      | 2.1e-5 |     | 4,600 | 0.385 | 2.97      | 5.2e-6 |
| 2,000 | 0.463 | 2.98      | 2.0e-5 |     | 4,800 | 0.318 | 3.01      | 4.4e-6 |
| 2,200 | 0.487 | 3.62      | 1.8e-5 |     | 5,000 | 0.318 | 3.06      | 3.8e-6 |
| 2,400 | 0.448 | 2.78      | 1.7e-5 |     | 5,200 | 0.320 | 3.01      | 3.3e-6 |
| 2,600 | 0.406 | 3.08      | 1.6e-5 |     | 5,400 | 0.302 | 2.86      | 2.9e-6 |
| 2,800 | 0.387 | 3.23      | 1.5e-5 |     | 5,600 | 0.310 | 2.78      | 2.7e-6 |
|       |       |           |        |     | 5,800 | 0.314 | 3.14      | 2.5e-6 |

The last 1,000 steps stay roughly level at 0.30 to 0.32. The loss is flow
matching's error on normalized delta actions and does not compare directly
with losses on other data or under other normalizations; the evaluation is what
tells.

### Evaluation

`main` (`2f4e82f`) was evaluated with the authors' evaluator on the official
fixed episodes, the same setup the official checkpoint ran on that morning:
`cloud/skypilot/vlabench_eval.yaml` with `LEROBOT_POLICY`, where
`src/vlabench/openpi_server.py` serves the LeRobot checkpoint over openpi's websocket
protocol while `eval.py`, the `Evaluator` and the episodes stay the same, so
the numbers compare directly. As instructed, only the first three cells ran;
tracks 4 and 6 did not.

| Track                     | Task                         | This run's SR (successes / kept) | Wilson 95%     | Crashed | Official checkpoint (rerun that morning) |
| ------------------------- | ---------------------------- | -------------------------------- | -------------- | ------- | ---------------------------------------- |
| `track_1_in_distribution` | `select_mahjong`             | 0.023 (1 / 43)                   | 0.004 to 0.121 | 7       | 0.289 (13 / 45)                          |
| `track_2_cross_category`  | `select_mahjong`             | 0.020 (1 / 49)                   | 0.004 to 0.107 | 1       | 0.261 (12 / 46)                          |
| `track_3_common_sense`    | `select_unique_type_mahjong` | 0.020 (1 / 49)                   | 0.004 to 0.107 | 1       | 0.051 (2 / 39)                           |

| Track   | Model    | Mean intention score | Episodes with progress ≥ 0.5 | Mean steps |
| ------- | -------- | -------------------- | ---------------------------- | ---------- |
| track 1 | official | 0.71                 | 20 / 45                      | 170        |
| track 1 | this run | 0.30                 | 4 / 43                       | 198        |
| track 2 | official | 0.70                 | 16 / 46                      | 175        |
| track 2 | this run | 0.37                 | 3 / 49                       | 197        |
| track 3 | official | 0.54                 | 9 / 39                       | 193        |
| track 3 | this run | 0.29                 | 4 / 49                       | 200        |

**Conclusion: trained on mahjong data alone with the authors' setup, the model
succeeds about 2% of the time, far below the 26% to 29% of the official model
trained on ten tasks together.** Most episodes do not even pick a tile up
(progress 0), and how often it closes in on the right target (intention) is
about half the official model's. The result files are copied to
[results/pi05_vlabench_mahjong_20261009_110847](results/pi05_vlabench_mahjong_20261009_110847/);
the videos stay in the local `outputs/`.

#### Ruling out the pipeline

- Before the evaluation, the server was fed the frames of one training episode
  on the pod (episode 474, "Pick up the mahjong of 4 sou", every 10th frame,
  10 chunks) and compared with the demonstration's actions: the 10-step
  chunks' position error averages 1.12 cm (holding still would be 2.76 cm),
  and the gripper's open or closed agrees 100% of the time. The server's pre-
  and post-processing match training. This too was measured with a temporary
  script, whose logic is now in `src/vlabench/open_loop.py`.
- The client side (the state, the cameras, the prompt and how actions are
  executed) is the authors' own `eval.py`, exactly as the official checkpoint
  used it.
- The `AbsoluteActions` in the authors' config does not wrap the Euler angles
  back into [-π, π) (the other one, `RLDSAbsoluteActions`, does), and neither
  does LeRobot's `AbsoluteActionsProcessorStep`.

#### What the failures look like: the wrist flips

Side by side on the same episodes (track 1's episodes 0 and 12, where the
official model succeeds and this one fails), the two start out almost the same,
lowering the arm to the row of tiles and lining up on the target; after about
step 60, this run's arm suddenly flips over, the elbow bends back, and the arm
swings away and does not come back.

#### Why: the roll delta has two peaks

Step by step:

1. **How the angles are written.** VLABench's state and actions hold
   extrinsic xyz Euler angles, each limited to (-π, π]. ±π is the same place
   on the circle, yet the number jumps there from +3.14 to -3.14. With the
   gripper pointing down to pick up a tile, the roll sits right on this seam:
   in 100% of the mahjong episodes' states, the roll is within 0.3 rad of ±π.
2. **The delta gives one motion two answers.** The authors' `DeltaActions`
   sets the training target to the action's angle minus the current state's,
   with no handling of the seam. With the state's roll at +3.12 and the next
   at +3.13, the target is +0.01; with the state at +3.13 and the next at
   -3.12 (a turn of only 0.03 rad, but across the seam), the target is -6.25.
   The wrist is in almost the same place, yet one answer is 0 and the other
   -2π.
3. **The model cannot tell them apart.** Which one it is depends on which side
   of the seam the state falls, a difference of a few hundredths of a radian.
   And pi0.5 in this setup does not take the state in
   (`discrete_state_input=False`; the state only converts the deltas), so to
   the model this is truly random, and it can only learn a distribution of
   about 68% at 0 and 32% at ±2π.
4. **Normalization turns the targets into separate peaks.** The authors'
   stats put the roll delta's q01 and q99 at ±6.28, so after normalization 0
   maps to 0 and ±2π to ±1, with no data in between. The small turns that
   matter (0.03 rad) shrink to 0.005, losing resolution as well.
5. **Flow matching's samples can land between the peaks.** pi0.5's action head
   starts from Gaussian noise and follows the learned velocity field for 10
   steps to the target distribution. With a perfect field each sample would
   land on a peak, and which one would not matter, since 0 and ±2π added back
   to the state give the same pose. But the learned field is a smooth
   approximation, and samples near the boundary stop in between, at a delta of
   -3.1, say: added back to the state that gives 0.03, which tells the wrist
   to turn half a circle about the x axis.
6. **Once may be enough to flip, with no way back.** The authors' client turns
   the Euler angles into a quaternion for IK; with the pose half a turn off,
   the joint angles IK computes jump, and the whole arm flips over, often
   scattering the tiles. The evaluation replans every 5 steps, about 40 chunks
   an episode, so a single hit can fail it; once flipped, the arm is in a pose
   the training data never shows, and later predictions get less reliable.

**How often the data jumps** (`scripts/vlabench/roll_wrap.py`; the full table
is in [results/roll_wrap.md](results/roll_wrap.md)): the share of 10-step
chunks in which an angle's delta passes π:

| Task                  | Roll      | Pitch | Yaw       | State's roll within 0.3 rad of ±π |
| --------------------- | --------- | ----- | --------- | --------------------------------- |
| select_poker          | 58.8%     | 0%    | 0%        | 100%                              |
| **select_mahjong**    | **46.1%** | 0%    | **22.2%** | 100%                              |
| select_painting       | 42.1%     | 0%    | 0%        | 100%                              |
| select_chemistry_tube | 36.3%     | 0%    | 12.8%     | 100%                              |
| select_book           | 36.3%     | 0%    | 0.4%      | 69.2%                             |
| select_fruit          | 33.3%     | 0%    | 14.6%     | 100%                              |
| select_toy            | 32.0%     | 0%    | 0%        | 100%                              |
| select_drink          | 26.8%     | 0%    | 1.8%      | 58.1%                             |
| insert_flower         | 17.2%     | 0%    | 6.0%      | 70.1%                             |
| add_condiment         | 3.6%      | 0%    | 1.0%      | 19.7%                             |
| All                   | 29.7%     | 0%    | 6.1%      | 78.5%                             |

Mahjong's yaw also crosses the seam in 22.2% of chunks, a second angle with two
peaks; pitch is unaffected.

**Where the model's roll lands** (measured on the same pod after the
evaluation, over 24 training episodes of "Pick up the mahjong of 4 sou",
inferring every 5 frames, 502 chunks):

|                | Near 0 (< 0.5 rad) | Near ±2π (the same pose) | In between (another pose) | Chunks with at least one step in between |
| -------------- | ------------------ | ------------------------ | ------------------------- | ---------------------------------------- |
| Demonstrations | 68.1%              | 31.9%                    | 0%                        | 0%                                       |
| Model          | 66.5%              | 29.8%                    | 3.6%                      | 11.6%                                    |

The model gets the two peaks' shares right, but 3.6% of its steps and 11.6% of
its chunks land in between, where the demonstrations never do, and these are
frames it trained on. Roll is a clean measure: the demonstrations' roll never
turns more than 0.5 rad within a chunk, so in between always means another
pose. Yaw is not: the demonstrations' yaw can turn more than 0.5 rad within a
chunk to line up with a tile, so in between is not necessarily wrong.

These numbers come from a temporary script run after the evaluation. The same
logic is now `src/vlabench/open_loop.py` (adding pitch, yaw and angle errors
by distance around the circle), but **the tidied-up script has not yet run on
a real checkpoint**; see [Problems and open questions](#problems-and-open-questions).

The official checkpoint learns from the same two-peaked data without failing
this badly; its training volume (30,000 steps at batch 32, with all ten tasks
having such jumps to learn from) and EMA may explain it, which has not been
checked.

**A possible fix** (not done): wrap the roll, pitch and yaw deltas back into
(-π, π] in training. Added back to the state at inference they give the same
pose, so IK is unaffected; but this departs from the authors' setup. The
authors' own fork does this on another data path (`RLDSDeltaActions`,
`RLDSAbsoluteActions`), not in the `DeltaActions` that
`pi05_ft_vlabench_primitive` uses.

#### Problems during the evaluation, and their fixes

| Problem                                                                    | Cause                                                                                                                                                                                                                                    | Fix                                                                                                                                                                                 |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Setup failed: `FileNotFoundError: .../assets/obj/meshes/containers/basket` | `vlabench_eval.yaml` imported `VLABench.tasks` before downloading the assets, and the import lists the asset directories; the morning's cluster had presumably downloaded the assets before this check was added, so it did not hit this | moved the import check after the asset download                                                                                                                                     |
| The server failed to start: PaliGemma tokenizer 401                        | LeRobot's pi0.5 loads the gated `google/paligemma-3b-pt-224` tokenizer, while the evaluation task had needed no secret                                                                                                                   | pass `--secret HF_TOKEN` for a LeRobot checkpoint                                                                                                                                   |
| The first full evaluation killed by Ray for memory                         | I was running a check on the pod at the same time, loading a second copy of the model; the pod's limit is 50 GB                                                                                                                          | run checks and the evaluation separately                                                                                                                                            |
| The second (5 cells at once) killed again: 45.8 / 46.6 GB                  | the server's 6.4 GB, five `eval.py` at 3.5 to 4.7 GB each, plus the page cache of the 16.6 GB of weights, which Ray counts                                                                                                               | 3 cells at once; once they ran, `posix_fadvise(DONTNEED)` dropped the weights from the cache, taking 40 GB down to 24 GB. `vlabench_eval.yaml` now drops them once the server is up |
| Skipping tracks 4 and 6                                                    | as instructed                                                                                                                                                                                                                            | a loop on the pod ended their `eval.py` as soon as each started; the job is marked `FAILED` for it, which leaves the first three cells' results as they are                         |

#### The evaluation's machine and time

| Item        | Value                                                                                                                   |
| ----------- | ----------------------------------------------------------------------------------------------------------------------- |
| Machine     | RunPod A40 (48 GB), Canada, $0.49/hour; pod memory limit 50 GB                                                          |
| Server      | about 16.3 GB of GPU memory (fp32); about 0.5 s per inference (0.8 to 1.0 s for the first, warming up, with no compile) |
| Per episode | about 73 s with 3 cells at once                                                                                         |
| Time        | up at 18:28; the first three cells from 19:08 to 20:11; `sky down` at 20:21 after the roll check                        |

### Cost

| Item                               | Time                                                                                                                           | Cost       |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| Training: RTX PRO 6000, $2.49/hour | 15:12 to 18:32, about 3.3 hours (setup 7 minutes, smoke test 4 minutes, training 2.8 hours, uploads and idle about 20 minutes) | about $8.3 |
| Evaluation: A40, $0.49/hour        | 18:28 to 20:21, about 1.9 hours (two setups and two out-of-memory kills included)                                              | about $0.9 |
| Total                              |                                                                                                                                | about $9.2 |

### Reproducing

Everything runs from `mahjong/`, the repository's root when this was
recorded. `launch.sh` needs `WANDB_API_KEY` and `HF_TOKEN` (for an account
that has accepted PaliGemma's license and, to train, can write `HUB_REPO`).

**1. Training** (RTX PRO 6000, about 3 hours, about $8)

```sh
# smoke test: 50 steps, push only the card
cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=50 --save_freq=50" \
  --env HUB_REPO=tc-huang/pi05_vlabench_mahjong --env HUB_PRIVATE=0 --env HUB_UPLOAD_CKPTS=0
# full run on the same cluster, skipping setup
cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down --no-setup cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=5800 --save_freq=2900" \
  --env HUB_REPO=tc-huang/pi05_vlabench_mahjong --env HUB_PRIVATE=0
```

The model is public at
[tc-huang/pi05_vlabench_mahjong](https://huggingface.co/tc-huang/pi05_vlabench_mahjong).
`pi05_base` builds on PaliGemma and is a Model Derivative of Gemma; under
section 3.1 of the [Gemma Terms of Use](https://ai.google.dev/gemma/terms),
every push carries a `NOTICE` file, and the card is marked `license: gemma`
and links the terms and the Prohibited Use Policy. The evaluation used `main`
at commit `2f4e82f930f6348c4f96879c6c3f510f39a60cad`.

**2. Evaluating the first three cells** (A40, about 1.5 hours, about $1)

```sh
HF_TOKEN=... cloud/skypilot/launch.sh -c vlabench-lerobot -i 15 --down \
  cloud/skypilot/vlabench_eval.yaml --secret HF_TOKEN \
  --env LEROBOT_POLICY=tc-huang/pi05_vlabench_mahjong \
  --env LEROBOT_REVISION=2f4e82f930f6348c4f96879c6c3f510f39a60cad \
  --env PARALLEL=3 \
  --env CELLS="track_1_in_distribution:select_mahjong track_2_cross_category:select_mahjong track_3_common_sense:select_unique_type_mahjong"
rsync -a vlabench-lerobot:sky_workdir/outputs/vlabench/ outputs/vlabench/
```

This run in fact used the default five `CELLS` and ended tracks 4 and 6 on the
pod; listing only the first three cells in `CELLS` gives the same three.
Success has randomness in it (flow matching's noise, MuJoCo), so a rerun's
numbers vary within sampling error.

**3. Comparing the two evaluations** (local, free)

```sh
# success, intention, progress and steps per track
uv run scripts/vlabench/compare_runs.py \
  experiments/vlabench/results/pi05-primitive-10task_20261009_050502 \
  experiments/vlabench/results/pi05_vlabench_mahjong_20261009_110847
# the same episode from both runs, one row each (needs the videos in outputs/)
uv run scripts/vlabench/compare_runs.py \
  outputs/vlabench/pi05-primitive-10task_20261009_050502 \
  outputs/vlabench/pi05_vlabench_mahjong_20261009_110847 \
  --sheet track_1_in_distribution 0 --out episode0.png
```

**4. The jumps in the data** (local, free; the first run downloads the frame
tables, about 65 MB)

```sh
uv run scripts/vlabench/roll_wrap.py --out experiments/vlabench/results/roll_wrap.md
```

The result is deterministic: a rerun should give the same table.

**5. The model's open-loop check** (needs a GPU and the checkpoint, both of
which the evaluation cluster has after its setup)

```sh
# on the evaluation cluster, after its setup, with no evaluation running
ssh vlabench-lerobot
cd sky_workdir
export HF_TOKEN=...
PYTHONPATH=src uv run --no-dev --with msgpack python -m vlabench.open_loop \
  --policy tc-huang/pi05_vlabench_mahjong \
  --revision 2f4e82f930f6348c4f96879c6c3f510f39a60cad \
  --task "Pick up the mahjong of 4 sou" --out open_loop.json
```

Do not run it alongside an evaluation: loading another copy of the model runs
the 50 GB pod out of memory (see the table above). `--seed` fixes flow
matching's noise, so it should reproduce on the same GPU.

### Problems and open questions

| Problem                                                                                                                                                | Status                                                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The authors' `DeltaActions` does not handle the ±π seam of the Euler angles, so the training targets of the roll (and of mahjong's yaw) have two peaks | confirmed; this model predicts the roll between the peaks in 11.6% of chunks. The fix (wrapping the delta back into (-π, π]) is not done                                                                                                                                                                                                                            |
| Whether the official checkpoint suffers the same                                                                                                       | unknown. It is at only 29% on track 1 too; whether its failed episodes flip the same way has been neither watched nor measured. To measure it: run the same open-loop check against openpi's server                                                                                                                                                                 |
| `src/vlabench/open_loop.py` has not run on a real checkpoint                                                                                           | the open-loop numbers above come from the temporary script used during the evaluation (the same logic; the tidied script adds pitch, yaw and angle errors by distance around the circle). The tidied script has had its mechanics tested only, with a random-weight stand-in. Run it once on a GPU (about $0.5) and save the result as `results/.../open_loop.json` |
| In the official dataset's `9846a2f` episode table, the frame ranges and data file positions are wrong for every episode but 0                          | rebuilt from the frame tables in `finetune_dataset.py` for training. Whether the online visualizer's state and action curves are affected is unchecked                                                                                                                                                                                                              |
| `select_mahjong`'s seen and unseen are both `MAHJONGS[::2]`, using only 14 of the 27 tiles                                                             | confirmed (see [Why only 14 kinds of tiles](#why-only-14-kinds-of-tiles)); for mahjong `track_2_cross_category` tests no unseen tile, and how the other 13 tiles fare is unknown. Whether it is a slip, the authors have not said                                                                                                                                   |
| Before training, the roll and yaw were seen to span ±π, and the authors' stats put the roll delta at ±6.28                                             | at the time taken only as a note to watch the loss for, without assessing how much it would matter to a model trained on mahjong alone with little training, and without proposing a fix for the user to choose before training                                                                                                                                     |
| LeRobot 0.6.1's built-in `--env.type=vlabench`                                                                                                         | not used to evaluate: the prompt falls back to the task name `select_mahjong`, the camera order differs from the authors', `reset()` keeps the layout, and episodes run up to 500 steps instead of 200                                                                                                                                                              |
| `vlabench_eval.yaml`'s setup fails on a new pod                                                                                                        | fixed: the import check came before the asset download                                                                                                                                                                                                                                                                                                              |
| `pre-commit run --all-files` stops at `check-added-large-files`                                                                                        | cause not looked into, possibly the submodule; every changed file passed the hooks one by one                                                                                                                                                                                                                                                                       |

## Files added and changed

| File                                                                         | Contents                                                                                                          |
| ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `cloud/skypilot/vlabench_eval.yaml`                                          | the evaluation task                                                                                               |
| `cloud/skypilot/README.md`, `README_zh_hant.md`                              | a new "VLABench evaluation" section                                                                               |
| `scripts/vlabench/mahjong_episodes.py`                                       | lists the official dataset's mahjong episodes, downloads chosen episodes' videos                                  |
| `experiments/vlabench/README.md`, `README_zh_hant.md`                        | this record                                                                                                       |
| `experiments/vlabench/mahjong_episodes.md`                                   | the script-generated list of mahjong episodes                                                                     |
| `experiments/vlabench/results/...`                                           | this run's small result files                                                                                     |
| `cloud/skypilot/train_pi05.yaml`                                             | `HUB_PRIVATE` and Gemma's `NOTICE`; also `VLABENCH_TASK`, since moved to `vlabench_train.yaml`                    |
| `cloud/skypilot/vlabench_train.yaml`                                         | training as the authors set it up                                                                                 |
| `scripts/vlabench/finetune_dataset.py`                                       | builds a local LeRobot dataset of the mahjong subset, fixing the episode table and swapping in the authors' stats |
| `src/models/openpi_processors.py`, `tests/test_openpi_processors.py`         | openpi's prompt format and image augmentation as LeRobot processor steps                                          |
| `src/vlabench/openpi_server.py`                                              | serves a LeRobot checkpoint over openpi's websocket protocol, for the authors' `eval.py`                          |
| `scripts/vlabench/roll_wrap.py`, `experiments/vlabench/results/roll_wrap.md` | counts by task how often a delta crosses ±π, and the table it writes                                              |
| `scripts/vlabench/compare_runs.py`                                           | compares evaluation results, and draws one episode's frames side by side                                          |
| `src/vlabench/open_loop.py`                                                  | an open-loop check on training episodes through the same `Policy` the evaluation serves                           |
| `cloud/skypilot/vlabench_eval.yaml`                                          | `LEROBOT_POLICY` and `LEROBOT_REVISION`; the import check after the assets; dropping the weights' page cache      |
| `experiments/vlabench/results/pi05_vlabench_mahjong_...`                     | this evaluation's small result files                                                                              |
