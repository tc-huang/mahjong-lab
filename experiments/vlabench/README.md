# VLABench experiments

English | [繁體中文](README_zh_hant.md)

[VLABench](https://github.com/OpenMOSS/VLABench) is someone else's benchmark
that has mahjong tasks of its own: `select_mahjong` picks the named tile out
of a row, and `select_unique_type_mahjong` the one tile of a suit. These
records use it as an outside check on the mahjong work: does the official
pi0.5 do on those tasks what its model card says, and what does the same
training recipe give on the mahjong data alone? The code is in
`src/vlabench/`, `scripts/vlabench/` and `archive/cloud/skypilot/vlabench_*.yaml`;
nothing of the mahjong environment depends on it.

**The authors** in these records are always VLABench's: the team behind the
benchmark ([OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench), arXiv
2412.18194), who also published the `VLABench/*` checkpoints and datasets on
Hugging Face. Their pipeline, recipe and evaluator are those their model
cards and their openpi fork
([Shiduo-zh/openpi](https://github.com/Shiduo-zh/openpi)) use; the
[reproduction record](pi05_reproduce.md) spells the evaluation pipeline out.

## Records

| Record                                                         | Date       | Contents                                                                                                                |
| -------------------------------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------------------- |
| [Reproducing the official pi0.5](pi05_reproduce.md)            | 2026-10-09 | the official checkpoint on the five mahjong cells with the authors' pipeline, the failure analysis, other models' rates |
| [The official fine-tuning dataset](dataset.md)                 | 2026-10-09 | browsing its 500 mahjong episodes, why only 14 tiles appear, no data for `play_mahjong`                                 |
| [Fine-tuning pi0.5 on mahjong alone](pi05_mahjong_finetune.md) | 2026-10-09 | the authors' recipe with LeRobot on the mahjong episodes only, its evaluation and why its wrist flips                   |

## Results

Success rates on the official fixed episodes with the authors' evaluator,
successes over the episodes kept (VLABench drops an episode that crashes).

| Model                                                                                  | Track 1         | Track 2         | Track 3        | Track 4        | Track 6        | Record                                  |
| -------------------------------------------------------------------------------------- | --------------- | --------------- | -------------- | -------------- | -------------- | --------------------------------------- |
| `VLABench/pi05-primitive-10task`, its model card                                       | 0.38            | 0.27            | 0              | 0.205          | 0.217          |                                         |
| `VLABench/pi05-primitive-10task`, rerun here                                           | 0.289 (13 / 45) | 0.261 (12 / 46) | 0.051 (2 / 39) | 0.111 (5 / 45) | 0.130 (6 / 46) | [reproduction](pi05_reproduce.md)       |
| pi0.5 fine-tuned here on the mahjong episodes alone (`tc-huang/pi05_vlabench_mahjong`) | 0.023 (1 / 43)  | 0.020 (1 / 49)  | 0.020 (1 / 49) | not run        | not run        | [fine-tuning](pi05_mahjong_finetune.md) |

Tracks 1, 2, 4 and 6 are `select_mahjong`, track 3
`select_unique_type_mahjong`. The rerun matches the model card within
sampling error (all five cells together 0.172 against 0.216, p = 0.25).

## Findings

- **Only 14 of the 27 numbered tiles ever appear**, in the training data and
  in all five evaluation tracks alike: `select_mahjong` takes
  `MAHJONGS[::2]` as both its seen and its unseen tiles, so for mahjong
  `track_2_cross_category` tests no unseen tile
  ([dataset](dataset.md#why-only-14-kinds-of-tiles)).
- **The composite `play_mahjong` has no official data**
  ([dataset](dataset.md#no-official-data-for-the-composite-play_mahjong)).
- **The dataset's episode table is wrong** for every episode but the first,
  so LeRobot's sampler would read other episodes' frames;
  `scripts/vlabench/finetune_dataset.py` rebuilds it
  ([fine-tuning](pi05_mahjong_finetune.md#the-official-datasets-episode-table-is-wrong)).
- **The authors' `DeltaActions` ignores the ±π seam of the Euler angles**, so
  the roll's training targets have two peaks, near 0 and near ±2π; the
  mahjong-only model predicts between them in 11.6% of chunks, and its wrist
  flips over. Whether the official checkpoint suffers the same is unknown
  ([fine-tuning](pi05_mahjong_finetune.md#why-the-roll-delta-has-two-peaks)).

## Files added and changed

| File                                                                         | Contents                                                                                                          |
| ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `archive/cloud/skypilot/vlabench_eval.yaml`                                  | the evaluation task                                                                                               |
| `archive/cloud/skypilot/README.md`, `README_zh_hant.md`                      | a new "VLABench evaluation" section                                                                               |
| `scripts/vlabench/mahjong_episodes.py`                                       | lists the official dataset's mahjong episodes, downloads chosen episodes' videos                                  |
| `experiments/vlabench/*.md`                                                  | these records                                                                                                     |
| `experiments/vlabench/mahjong_episodes.md`                                   | the script-generated list of mahjong episodes                                                                     |
| `experiments/vlabench/results/...`                                           | this run's small result files                                                                                     |
| `cloud/jobs/train_pi05.yaml`                                                 | `HUB_PRIVATE` and Gemma's `NOTICE`; also `VLABENCH_TASK`, since moved to `vlabench_train.yaml`                    |
| `archive/cloud/skypilot/vlabench_train.yaml`                                 | training as the authors set it up                                                                                 |
| `scripts/vlabench/finetune_dataset.py`                                       | builds a local LeRobot dataset of the mahjong subset, fixing the episode table and swapping in the authors' stats |
| `src/models/openpi_processors.py`, `tests/test_openpi_processors.py`         | openpi's prompt format and image augmentation as LeRobot processor steps                                          |
| `src/vlabench/openpi_server.py`                                              | serves a LeRobot checkpoint over openpi's websocket protocol, for the authors' `eval.py`                          |
| `scripts/vlabench/roll_wrap.py`, `experiments/vlabench/results/roll_wrap.md` | counts by task how often a delta crosses ±π, and the table it writes                                              |
| `scripts/vlabench/compare_runs.py`                                           | compares evaluation results, and draws one episode's frames side by side                                          |
| `src/vlabench/open_loop.py`                                                  | an open-loop check on training episodes through the same `Policy` the evaluation serves                           |
| `archive/cloud/skypilot/vlabench_eval.yaml`                                  | `LEROBOT_POLICY` and `LEROBOT_REVISION`; the import check after the assets; dropping the weights' page cache      |
| `experiments/vlabench/results/pi05_vlabench_mahjong_...`                     | this evaluation's small result files                                                                              |
