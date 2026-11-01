# VLABench mahjong tasks

English | [繁體中文](vlabench_mahjong_zh_hant.md)

[VLABench](https://github.com/OpenMOSS/VLABench) (arXiv 2412.18194) is
someone else's benchmark that has mahjong tasks of its own. This page uses it
as an outside check on the mahjong work, with two questions: does the official
pi0.5 do on those tasks what its model card says, and what does the same
training recipe give on the mahjong data alone? The mahjong environment of
this repository does not depend on any of it.

**The authors** below are always VLABench's: the team behind the benchmark,
who also published the `VLABench/*` checkpoints and datasets on Hugging Face,
and the openpi fork their model card names
([Shiduo-zh/openpi](https://github.com/Shiduo-zh/openpi), branch `pi05`).

## Tasks and tracks

- `select_mahjong`: a row of 6 or 7 tiles, no two alike; pick the named tile
  up onto the placemat.
- `select_unique_type_mahjong`: pick the one tile of a suit.
- The model card reports tracks 1, 2, 3, 4 and 6. Tracks 1, 2, 4 and 6 are
  `select_mahjong` (in distribution, cross category, semantic instruction,
  unseen texture); track 3 (common sense) is `select_unique_type_mahjong`.
  The card labels track 3 `select_mahjong`, but the track's settings hold
  only `select_unique_type_mahjong`, so that is what is compared with.
- An episode counts as a success when the target tile ends up on the
  placemat. Each cell is the first 50 episodes of the track's fixed list, at
  most 200 steps each, replanning every 5 steps.

## Results

Successes over the episodes kept; VLABench's `Evaluator` leaves out an
episode that crashes (all crashes seen were MuJoCo `mjWARN_BADQACC`).

| Model                                            | Track 1         | Track 2         | Track 3        | Track 4        | Track 6        |
| ------------------------------------------------ | --------------- | --------------- | -------------- | -------------- | -------------- |
| `VLABench/pi05-primitive-10task`, its model card | 0.38            | 0.27            | 0              | 0.205          | 0.217          |
| `VLABench/pi05-primitive-10task`, rerun here     | 0.289 (13 / 45) | 0.261 (12 / 46) | 0.051 (2 / 39) | 0.111 (5 / 45) | 0.130 (6 / 46) |
| Wilson 95% of the rerun                          | 0.177 to 0.434  | 0.156 to 0.403  | 0.014 to 0.169 | 0.048 to 0.235 | 0.061 to 0.257 |
| pi0.5 fine-tuned here on mahjong alone           | 0.023 (1 / 43)  | 0.020 (1 / 49)  | 0.020 (1 / 49) | not run        | not run        |
| Wilson 95% of the fine-tuned model               | 0.004 to 0.121  | 0.004 to 0.107  | 0.004 to 0.107 | not run        | not run        |

- **The rerun matches the model card within sampling error.** No cell
  differs significantly (Fisher's exact test, p from 0.19 to 1.00), and all
  five together are 0.172 against 0.216 (p = 0.25). Three cells are lower,
  and with about 45 episodes a cell there is no telling whether that is
  systematic. The model card does not say how many episodes a cell counted;
  the test assumes 50.
- **Trained on mahjong alone, the model succeeds about 2% of the time**,
  against 26% to 29% for the official model trained on ten tasks. Most
  episodes do not pick a tile up, and its intention score (how often it
  closes in on the right target) is about half the official model's.
- Every number has one source: the `summary.md` and `metrics.json` under
  [`experiments/vlabench/results/`](../experiments/vlabench/results/)
  (`pi05-primitive-10task_20261009_050502` and
  `pi05_vlabench_mahjong_20261009_110847`).

## Findings

- **Only 14 of the 27 numbered tiles ever appear**, in the training data and
  in all five tracks alike. `select_mahjong` takes `MAHJONGS[::2]` as both
  its seen and its unseen tiles, so for mahjong track 2 tests no unseen tile.
  Whether it is a slip, the authors have not said.
- **The composite `play_mahjong` has no official data**: it is not among the
  composite dataset's 167 instructions, no track has it, and it has no
  scripted expert to record demonstrations with. LeRobot's
  `--env.type=vlabench` can run it, but there is no reference number.
- **The dataset's episode table is wrong** for every episode but the first
  (`VLABench/vlabench_primitive_ft_lerobot_video` at `9846a2f`: frame ranges
  and data file positions). Each episode's length and video are right.
  `scripts/vlabench/finetune_dataset.py` rebuilds the table from the frame
  tables for training.
- **The authors' `DeltaActions` ignores the ±π seam of the Euler angles.**
  The roll's training targets therefore have two peaks, near 0 and near
  ±2π. A delta crosses ±π in 46.1% of `select_mahjong` chunks for the roll
  and 22.2% for the yaw
  ([the counts](../experiments/vlabench/results/roll_wrap.md)). The
  mahjong-only model predicts between the peaks in 11.6% of chunks, and
  after about step 60 its wrist flips over and the arm swings away. This is
  the leading explanation for its 2%, not a controlled result: the fix
  (wrapping the delta back into (-π, π]) has not been tried.
- **The pipeline is not the cause**, as far as checked: fed the frames of a
  training episode, the server's 10-step chunks are 1.12 cm off the
  demonstration on average (holding still would be 2.76 cm) and the gripper
  agrees 100% of the time, and the client side is the authors' own
  `eval.py`.

## Open questions

- Whether the official checkpoint suffers the same seam problem is unknown.
  It is at only 29% on track 1 too, but its failures have been neither
  watched nor measured.
- The rerun is a single run of about 45 episodes a cell, so differences
  under about 0.2 are not resolved.
- Tracks 4 and 6 were not run for the fine-tuned model. Its `summary.md`
  lists them as 50 crashed because there is nothing to read, not because they
  crashed.
- The fine-tuned model differs from the authors' setup in more than the data
  (batch 16 against 32, fp32 against bf16, no EMA, word embeddings that
  still update); none of these has been measured on its own.
- `src/vlabench/open_loop.py` has had its mechanics tested only, with a
  random-weight stand-in, not run on a real checkpoint.

## Reproducing

Everything is pinned in each run's `run.json` and `client-freeze.txt`.

| Item            | Official checkpoint rerun                                     | Fine-tuned model                                                                                  |
| --------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Checkpoint      | `VLABench/pi05-primitive-10task@f658a8b`                      | `tc-huang/pi05_vlabench_mahjong@2f4e82f`                                                          |
| Policy side     | openpi fork at `788ef1f`, config `pi05_ft_vlabench_primitive` | `src/vlabench/openpi_server.py` serving the LeRobot checkpoint                                    |
| Evaluation side | VLABench at `cf588fe`, the fork's `examples/vlabench/eval.py` | the same                                                                                          |
| Packages        | `UV_EXCLUDE_NEWER=2025-11-11`                                 | the same                                                                                          |
| Training data   | not retrained                                                 | the 500 mahjong episodes of `VLABench/vlabench_primitive_ft_lerobot_video@9846a2f`, 55,706 frames |
| Machine         | RunPod A40, about 1.3 hours, about $0.65                      | training on an RTX PRO 6000 for about 3.3 hours, about $8.3; evaluation on an A40, about $0.9     |

```sh
# the rerun: all five mahjong cells, 50 episodes each (after the cluster is set up)
sky exec vlabench archive/cloud/skypilot/vlabench_eval.yaml --env PARALLEL=5
```

The setup, the departures from the authors' instructions and the training
command are in the records below. Results are not bit-exact across machines:
flow matching samples noise, and the authors used 8 H100s against one A40.

## Where things are

| What                                                         | Where                                                                                                                                        |
| ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| The three detailed records (English and Traditional Chinese) | [`experiments/vlabench/`](../experiments/vlabench/README.md): reproduction, the official dataset, and the fine-tuning                        |
| Raw results of the two runs                                  | [`experiments/vlabench/results/`](../experiments/vlabench/results/)                                                                          |
| The official dataset's mahjong episodes                      | [`experiments/vlabench/mahjong_episodes.md`](../experiments/vlabench/mahjong_episodes.md), written by `scripts/vlabench/mahjong_episodes.py` |
| Code                                                         | `src/vlabench/` (`openpi_server.py`, `open_loop.py`), `scripts/vlabench/`                                                                    |
| Cloud tasks                                                  | `archive/cloud/skypilot/vlabench_eval.yaml`, `archive/cloud/skypilot/vlabench_train.yaml`                                                    |
