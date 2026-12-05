# Mahjong experiments

English | [繁體中文](README_zh_hant.md)

An SO-101 arm (an SO-100 on the real bench) handles mahjong tiles in a light
box as an instruction says: it stops over the named tile (Reach), picks it
up and seats it in a tray (Tray), or stands it up and puts it in a rack
(Stand, Rack). These records ask two questions: can
off-the-shelf policies (ACT, SmolVLA, pi0.5, robomimic BC-RNN) learn the
tasks from demonstrations recorded in simulation, and where it fails, why?

- **v0** (2026-10-01 to 10-05): the light box scene in
  [`archive/v0/src/env/lightbox`](../../archive/v0/src/env/lightbox/README.md), 8 tasks using 7
  tile faces.
- **v1** (from 2026-10-07): the rewritten environment in
  [`src/mahjong_lab`](../../src/mahjong_lab/README.md), where the target can
  be any of the 42 faces, with a `front_cam` facing the arm and the tray,
  stand and rack tasks added.

Unless noted, evaluation is closed loop in Isaac Lab on seeds training
never saw, and results read as successful episodes over episodes run. The
early experiments used PhysX with RTX rendering; from 2026-11-02 the data
was recorded again and evaluated on ovphysx. The two do not compare
directly, so [Results](#results) lists them apart. A seed fixes the layout,
so models can be compared episode by episode. Training and evaluation run
on machines rented through SkyPilot, vast.ai or RunPod; every record lists
its cost, mostly between $1 and $20 per experiment.

The detailed records are in Traditional Chinese, and each starts with its
conclusions; this page summarizes them in English.

The commands and paths in a record are those of the day it was written; the
code has moved since, the probes into `scripts/analysis/` and v0 into
`archive/v0/` among others. To rerun one, check out the commit the record
names, as [Reproducing](#reproducing) does with a tag.

## Results

### ovphysx (from 2026-11-02)

These datasets were recorded on ovphysx and evaluated with
`PHYSICS=ovphysx`; `cloud/jobs/eval.yaml` still defaults to
`isaacsim_physx`, so a rerun has to set it. Only evaluations whose every
episode is a public dataset are listed: the dataset's
`meta/outcomes.jsonl` gives each episode's outcome and `meta/run.json` the
commit, checkpoint and full command, enough to rerun it; the records link
the datasets. The real-arm row was labeled by eye from each episode's last
frames, in
[`results/real_eval/tray07_ovphysx_30k/labels.jsonl`](results/real_eval/tray07_ovphysx_30k/labels.jsonl).

| Task                                                             | Policy, data                                                                            | Result                                                                                | Record                                                                  |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| v1 Tray7TwosFaces, the 1,000 episodes recorded again on ovphysx  | pi0.5, `front_cam` split into squares, 30K, `n_action_steps` 10 and 25                  | 55 of 84 (65 %) at 10, 53 of 84 (63 %) at 25                                          | [v1_pi05_tray07_ovphysx](v1_pi05_tray07_ovphysx_zh_hant.md)             |
| Real SO-100, Tray7TwosFaces                                      | the same 30K, `--sim-start`, 10 episodes per face                                       | **45 of 70 (64 %)**, Wilson 95 %: 53 to 75 %                                          | [v1_pi05_tray07_ovphysx_real](v1_pi05_tray07_ovphysx_real_zh_hant.md)   |
| v1 Reach7TwosFaces, the 1,000 episodes recorded again on ovphysx | pi0.5, 20K resumed to 30K, `n_action_steps` 10 and 25                                   | 30K: 20 of 84 at 10, 28 of 84 at 25; mostly stopping over the wrong tile              | [v1_pi05_reach07_ovphysx](v1_pi05_reach07_ovphysx_zh_hant.md)           |
| v1 StandRack7TwosFaces on ovphysx                                | pi0.5 on to 50K, `n_action_steps` 10 and 25                                             | 0 of 84 at both 10 and 25; no tile lifted above 20 mm                                 | [v1_pi05_standrack07_ovphysx](v1_pi05_standrack07_ovphysx_zh_hant.md)   |
| v1 Stand7TwosFaces on ovphysx                                    | pi0.5, `front_cam` split, 30K, `n_action_steps` 10 and 25                               | 21 of 84 (25 %) at 10, 32 of 84 (38 %) at 25                                          | [v1_ovphysx_rollouts_1122_zh_hant](v1_ovphysx_rollouts_1122_zh_hant.md) |
| v1 Rack7TwosFaces on ovphysx                                     | pi0.5, `front_cam` split, 30K, `n_action_steps` 10 and 25                               | 63 of 84 (75 %) at 10, 74 of 84 (88 %) at 25; every failure a time-out                | [v1_ovphysx_rollouts_1122_zh_hant](v1_ovphysx_rollouts_1122_zh_hant.md) |
| v1 Tray7TwosFaces on ovphysx                                     | pi0.5, `front_cam` not split, 30K, `n_action_steps` 10 and 25                           | 36 of 84 (43 %) at 10, 44 of 84 (52 %) at 25                                          | [v1_ovphysx_rollouts_1122_zh_hant](v1_ovphysx_rollouts_1122_zh_hant.md) |
| v1 five one-red-tile tasks on ovphysx                            | ACT, 200K, replanning every step with temporal ensembling; mirabilis rendering on a Mac | Reach1 80 of 84, Tray1 52 of 84, Rack1 84 of 84, Stand1 38 of 84, StandRack1 18 of 84 | [v1_ovphysx_rollouts_1122_zh_hant](v1_ovphysx_rollouts_1122_zh_hant.md) |

### PhysX and v0 (before ovphysx)

Evaluations from before the move to ovphysx ran on Isaac Lab's PhysX with
RTX rendering (v0 in a different lightbox scene). Most have no public
per-episode results, and none of these checkpoints has been evaluated on
ovphysx, so they do not compare directly with the section above.

| Task                                                                 | Policy, data                                                            | Result                                                                                                                                                               | Record                                                                                                             |
| -------------------------------------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| v0 ReachSingle: the 2 of dots alone on the pad                       | ACT, 100 demonstrations                                                 | 49/50 (98 %) at 10K steps                                                                                                                                            | [v0 eval: ACT and SmolVLA](v0_eval_act_smolvla_zh_hant.md)                                                         |
| v0 ReachRandom: one of 7 tiles, by instruction                       | SmolVLA, 100 demonstrations                                             | 2/50 (4 %); 4/50 (8 %) with two targets per layout; the model ignores the instruction                                                                                | [v0 eval: ACT and SmolVLA](v0_eval_act_smolvla_zh_hant.md)                                                         |
| v0 ReachRandom                                                       | pi0.5, 1,000 demonstrations                                             | 26/50 (52 %); the characters suit is worst                                                                                                                           | [v0 eval: ReachRandom, 1,000 episodes](v0_eval_reach_random_1k_zh_hant.md)                                         |
| v1 Reach7: target drawn from 42 faces                                | pi0.5, 1,000 demonstrations, 8K steps                                   | 0/42                                                                                                                                                                 | [v1_pi05_reach07](v1_pi05_reach07_zh_hant.md)                                                                      |
| v1 Reach7V0Faces: target among v0's 7 faces                          | robomimic BC-RNN, 40K steps                                             | 0/42, diverges in closed loop                                                                                                                                        | [v1_robomimic_reach07_v0](v1_robomimic_reach07_v0_zh_hant.md)                                                      |
| v1 Reach7V0Faces                                                     | pi0.5, then 10K more steps with SigLIP unfrozen                         | 29/42 (69 %)                                                                                                                                                         | [v1_pi05_reach07_v0faces](v1_pi05_reach07_v0faces_zh_hant.md)                                                      |
| Real SO-100, Reach the 2 of dots                                     | the same checkpoint, bf16 on a Mac                                      | with `--sim-start`, 3/3 headed for the 2 of dots; the characters' numerals right only 2/9                                                                            | [v1_pi05_real_first_test](v1_pi05_real_first_test_zh_hant.md)                                                      |
| v1 Reach7TwosFaces: data with start offsets and hover pushes         | pi0.5, 1,000 demonstrations, 30K steps                                  | 60/84 (71 %); with a 5° start offset, 69/90 on the shared faces against 19/90 for the older model                                                                    | [v1_pi05_reach07_twos_dart](v1_pi05_reach07_twos_dart_zh_hant.md)                                                  |
| v1 Tray1RedFaces: a lone red dragon                                  | ACT, 500 demonstrations, 200K steps                                     | 31/50 (62 %)                                                                                                                                                         | [v1_act_tray01_red](v1_act_tray01_red_zh_hant.md)                                                                  |
| v1 Tray7TwosFaces: pick the named one of 7 tiles                     | pi0.5, 1,000 demonstrations, 30K steps                                  | 4/84 (5 %)                                                                                                                                                           | [v1_pi05_tray07_twos](v1_pi05_tray07_twos_zh_hant.md)                                                              |
| v1 Tray7TwosFaces                                                    | pi0.5, data with hover pushes (DART)                                    | 0 for all four models: they stop over the tile and never go down                                                                                                     | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                                                    |
| v1 Tray7TwosFaces                                                    | pi0.5, corrective demonstrations without pauses (detour), from base     | 10/84 (12 %) at 15K, 22/84 (26 %) at 30K                                                                                                                             | [detour_base](v1_pi05_tray07_twos_detour_base_zh_hant.md), [detour_30k](v1_pi05_tray07_twos_detour_30k_zh_hant.md) |
| v1 Tray7TwosFaces                                                    | pi0.5, `front_cam` split in two halves, 15K more steps on a Mac         | 18/84 (21 %); wrong-tile grasps down from 30 to 5, but the right half is placed poorly                                                                               | [v1_pi05_tray07_twos_split_mac](v1_pi05_tray07_twos_split_mac_zh_hant.md)                                          |
| v1 Tray7TwosFaces                                                    | pi0.5, `front_cam` split, 30K from base on vast                         | 25/84 (30 %); grasps turned 90 degrees are the new main failure                                                                                                      | [v1_pi05_tray07_twos_split_vast](v1_pi05_tray07_twos_split_vast_zh_hant.md)                                        |
| v1 Tray7TwosFaces                                                    | the above, one round of DAgger and 10K more steps                       | 62/84 (74 %), 70/84 running 20 steps per replan; real arm 1 success in about 25, hovering and letting go                                                             | [split_dagger1_real](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md)                                            |
| v1 Tray7TwosFaces                                                    | pi0.5, varying demonstrations without pauses, the arm's base moved, 30K | 2/42 on the first 42 layouts, nearly all pushing tiles                                                                                                               | [v1_pi05_tray07_twos_vary](v1_pi05_tray07_twos_vary_zh_hant.md)                                                    |
| v1 Tray7TwosFaces                                                    | pi0.5, the same demonstrations without moving the base, 30K             | 57/84 (68 %); **10 of 13 on the real arm** (Wilson 95 %: 50 to 92 %)                                                                                                 | [v1_pi05_tray07_twos_vary_nodr](v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                                          |
| v1 Rack1RedFaces: put a standing red dragon in the rack              | pi0.5, 500 demonstrations, 15K                                          | 48/84 (57 %); every failure at the last step: held over the groove or let go short of it                                                                             | [v1_pi05_rack01_red](v1_pi05_rack01_red_zh_hant.md)                                                                |
| v1 Rack1RedFaces                                                     | ACT, 500 demonstrations, 200K, trained on a Mac                         | **84/84 (100 %)**; every tile let go in the groove and slid to the stop                                                                                              | [v1_act_rack01_red](v1_act_rack01_red_zh_hant.md)                                                                  |
| v1 StandRack1RedFaces: stand a lying red dragon, then rack it        | ACT, 500 demonstrations, 400K                                           | 22/48 (46 %) at 200K, 25 % at 100K, 38 % at 400K; picks the tile up more often with training, then drops it later                                                    | [v1_act_standrack01_red](v1_act_standrack01_red_zh_hant.md)                                                        |
| v1 StandRack7TwosFaces: stand the named one of 7 tiles, then rack it | pi0.5, 1,000 demonstrations, 20K                                        | 0 of 19; most push a neighboring tile on the way down or never reach the target; 0.36 passes over the data                                                           | [v1_pi05_standrack07_twos](v1_pi05_standrack07_twos_zh_hant.md)                                                    |
| v1 StandRack7TwosFaces, the 500 straight-standing episodes only      | pi0.5 from the tray model, the action expert alone, 30K on a Mac        | 0 of 14 (0 of the 6 in its range); it cannot tell which way a tile's glyph points, so turns the wrist the wrong way half the time; 4 faces barely differ upside down | [v1_pi05_standrack07_direct500_expert](v1_pi05_standrack07_direct500_expert_zh_hant.md)                            |

### Someone else's benchmark

| Task                                                 | Policy, data                                                                   | Result                                                                                                          | Record                                                       |
| ---------------------------------------------------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| VLABench `select_mahjong` (someone else's benchmark) | the official pi0.5 checkpoint, not retrained                                   | 38/221 (17.2 %) over five cells against the model card's 21.6 %, not significant (p = 0.25)                     | [experiments/vlabench](../vlabench/pi05_reproduce.md)        |
| VLABench `select_mahjong`                            | pi0.5 trained here on the official mahjong episodes alone, the authors' recipe | 1/43 (2 %) on track 1 against the official model's 13/45; the wrist flips over, from the ±π seam in the actions | [vlabench fine-tuning](../vlabench/pi05_mahjong_finetune.md) |

The scripted policies that produce the demonstrations, on v1: Reach 136/136
over 17 tile counts (Newton and PhysX); Tray 128/128 (PhysX, targets over
the whole pad); Stand 78/80 (Newton). See
[`src/mahjong_lab`](../../src/mahjong_lab/README.md).

## Datasets and models by task

This table holds the datasets recorded on PhysX, before the move to
ovphysx, and the models trained on them; the ovphysx datasets, models and
evaluation recordings are under `tc-huang-mahjong/`, linked from the records
in the [ovphysx rows](#ovphysx-from-2026-11-02). Every dataset recorded on a
v1 task and every model trained on it, all on the Hugging Face Hub under
`tc-huang/` and public unless marked private. Results
are successes over episodes in simulation, as under [Results](#results), at
the steps the record evaluated; a blank cell has nothing to put there yet.

| Task ID                                | Dataset                                                                                                                                                                                                                                                                                   | Model                                                                                                                              | Result in sim                   | Record                                                                                      |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------- |
| `Mahjong-Reach7-SO101-v1`              | [`mahjong_v1_reach07_1k`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_1k)                                                                                                                                                                                                 | [`pi05_mahjong_v1_reach07`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07)                                               | 0/42                            | [v1_pi05_reach07](v1_pi05_reach07_zh_hant.md)                                               |
| `Mahjong-Reach7V0Faces-SO101-v1`       | [`mahjong_v1_reach07_v0_1k`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_v0_1k)                                                                                                                                                                                           | [`pi05_mahjong_v1_reach07_v0faces`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_v0faces)                               | 19/42                           | [v1_pi05_reach07_v0faces](v1_pi05_reach07_v0faces_zh_hant.md)                               |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_reach07_v0faces_vision`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_v0faces_vision)                 | 29/42, SigLIP unfrozen          | [v1_pi05_reach07_v0faces](v1_pi05_reach07_v0faces_zh_hant.md)                               |
|                                        |                                                                                                                                                                                                                                                                                           | [`robomimic_bc_rnn_film_mahjong_reach07_v0`](https://huggingface.co/tc-huang/robomimic_bc_rnn_film_mahjong_reach07_v0) (private)   | 0/42                            | [v1_robomimic_reach07_v0](v1_robomimic_reach07_v0_zh_hant.md)                               |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | [`mahjong_v1_reach07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_twos_dart)                                                                                                                                                                                   | [`pi05_mahjong_v1_reach07_twos_dart`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_twos_dart)                           | 46/84 at 20K                    | [v1_pi05_reach07_twos_dart](v1_pi05_reach07_twos_dart_zh_hant.md)                           |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_reach07_twos_dart_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_twos_dart_30k)                   | 60/84 at 30K                    | [v1_pi05_reach07_twos_dart](v1_pi05_reach07_twos_dart_zh_hant.md)                           |
| `Mahjong-Tray1RedFaces-SO101-v1`       | [`mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)                                                                                                                                                                                                 | [`act_mahjong_v1_tray01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_tray01_red)                                           | 3/50 at 50K                     | [v1_act_tray01_red](v1_act_tray01_red_zh_hant.md)                                           |
|                                        |                                                                                                                                                                                                                                                                                           | [`act_mahjong_v1_tray01_red_200k`](https://huggingface.co/tc-huang/act_mahjong_v1_tray01_red_200k)                                 | 31/50 at 200K                   | [v1_act_tray01_red](v1_act_tray01_red_zh_hant.md)                                           |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | [`mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos)                                                                                                                                                                                               | [`pi05_mahjong_v1_tray07_twos_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_30k)                               | 4/84                            | [v1_pi05_tray07_twos](v1_pi05_tray07_twos_zh_hant.md)                                       |
|                                        | [`mahjong_v1_tray07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dart), with its `_part1` and `_part2`                                                                                                                                                     | [`pi05_mahjong_v1_tray07_twos_dart`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart)                             | 0/84                            | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_tray07_twos_dart_nodwell`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_nodwell)             | 0/28                            | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_tray07_twos_dart_nodwell_whole`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_nodwell_whole) | 0/28                            | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_tray07_twos_dart_noise`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_noise)                 | 0/28                            | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                                                                                                                                                           | [`multi_task_dit_mahjong_v1_tray07_twos_dart`](https://huggingface.co/tc-huang/multi_task_dit_mahjong_v1_tray07_twos_dart)         | 0/14                            | [v1_pi05_tray07_twos_detour_base](v1_pi05_tray07_twos_detour_base_zh_hant.md)               |
|                                        | [`mahjong_v1_tray07_twos_detour`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_detour)                                                                                                                                                                                 | [`pi05_mahjong_v1_tray07_twos_detour`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_detour)                         | 10/84 at 15K                    | [v1_pi05_tray07_twos_detour_base](v1_pi05_tray07_twos_detour_base_zh_hant.md)               |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_tray07_twos_detour_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_detour_30k)                 | 22/84 at 30K                    | [v1_pi05_tray07_twos_detour_30k](v1_pi05_tray07_twos_detour_30k_zh_hant.md)                 |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_tray07_twos_split_mac`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_mac)                   | 18/84                           | [v1_pi05_tray07_twos_split_mac](v1_pi05_tray07_twos_split_mac_zh_hant.md)                   |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_tray07_twos_split_cont`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_cont)                 | 25/84                           | [v1_pi05_tray07_twos_split_vast](v1_pi05_tray07_twos_split_vast_zh_hant.md)                 |
|                                        | [`mahjong_v1_tray07_twos_dagger1`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dagger1), with the detour data                                                                                                                                                         | [`pi05_mahjong_v1_tray07_twos_split_dagger1`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_dagger1)           | 62/84; 70/84 at 20 steps a plan | [v1_pi05_tray07_twos_split_dagger1_real](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md) |
|                                        | [`mahjong_v1_tray07_twos_split_dagger1_eval`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_split_dagger1_eval), its evaluation episodes                                                                                                                                |                                                                                                                                    |                                 | [v1_pi05_tray07_twos_split_vast](v1_pi05_tray07_twos_split_vast_zh_hant.md)                 |
|                                        | [`mahjong_v1_tray07_twos_vary`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_vary)                                                                                                                                                                                     | [`pi05_mahjong_v1_tray07_twos_vary`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary)                             | 2/42                            | [v1_pi05_tray07_twos_vary](v1_pi05_tray07_twos_vary_zh_hant.md)                             |
|                                        | [`mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_vary_nodr)                                                                                                                                                                           | [`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr)                   | 57/84; 10/13 on the real arm    | [v1_pi05_tray07_twos_vary_nodr](v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                   |
| `Mahjong-Stand7TwosFaces-SO101-v1`     |                                                                                                                                                                                                                                                                                           |                                                                                                                                    |                                 |                                                                                             |
| `Mahjong-Stand1RedFaces-SO101-v1`      | none yet; the Hub's `mahjong_v1_stand01_red` is empty, its recording having stopped at acceptance ([Stand limitations](../../src/mahjong_lab/docs/stand.md#stand-limitations)); for the ovphysx dataset and ACT model see [the recorded evaluations](v1_ovphysx_rollouts_1122_zh_hant.md) |                                                                                                                                    |                                 |                                                                                             |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | [`mahjong_v1_standrack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack01_red)                                                                                                                                                                                       | [`act_mahjong_v1_standrack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_standrack01_red)                                 | 22/48 at 200K                   | [v1_act_standrack01_red](v1_act_standrack01_red_zh_hant.md)                                 |
| `Mahjong-Rack1RedFaces-SO101-v1`       | [`mahjong_v1_rack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack01_red)                                                                                                                                                                                                 | [`act_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_rack01_red)                                           | 84/84 at 200K                   | [v1_act_rack01_red](v1_act_rack01_red_zh_hant.md)                                           |
|                                        |                                                                                                                                                                                                                                                                                           | [`pi05_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/pi05_mahjong_v1_rack01_red)                                         | 48/84 at 15K                    | [v1_pi05_rack01_red](v1_pi05_rack01_red_zh_hant.md)                                         |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | [`mahjong_v1_rack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack07_twos)                                                                                                                                                                                               |                                                                                                                                    |                                 |                                                                                             |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | [`mahjong_v1_standrack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack07_twos)                                                                                                                                                                                     | [`pi05_mahjong_v1_standrack07_twos`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_twos)                             | 0/19 at 20K                     | [v1_pi05_standrack07_twos](v1_pi05_standrack07_twos_zh_hant.md)                             |
|                                        | its 500 straight-standing episodes, not uploaded                                                                                                                                                                                                                                          | [`pi05_mahjong_v1_standrack07_direct500_expert`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_direct500_expert)     | 0/14 at 30K                     | [v1_pi05_standrack07_direct500_expert](v1_pi05_standrack07_direct500_expert_zh_hant.md)     |

Rollouts of these policies on the real SO-100 arm are public as well, as
`tc-huang/eval_real_mahjong_v1_*` (17 datasets, Apache-2.0, failed episodes
included). Which runs each one holds and how they went is in the records:
[first real test](v1_pi05_real_first_test_zh_hant.md#檔案),
[DAgger model on the real arm](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md#資料集),
[detour 30K](v1_pi05_tray07_twos_detour_30k_zh_hant.md#實機錄影10-14) and
[vary without DR](v1_pi05_tray07_twos_vary_nodr_zh_hant.md#實機測試).

## What was learned

1. **Reading the tiles is the main bottleneck, down to the strokes.** In
   pi0.5's 224 × 224 input a tile is about 18 pixels wide. The characters'
   numerals are hardest: the first tile settled on is right only 29 % to 42 %
   of the time in simulation and 2/9 on the real arm, about chance among
   three; VLABench's official model is also worst on characters. A linear
   probe on frozen SigLIP tells the characters apart 57 % to 78 % of the
   time, and 87 % to 95 % unfrozen. Splitting `front_cam` into two 224
   images lifts the offline ceiling on picking the target from 81 % to 93 %
   to 98 %, and cuts wrong-tile grasps in closed loop from 30 episodes to 5.
2. **A slightly different start pose makes the model ignore the
   instruction.** pi0.5 writes the joint state into its prompt in 256 bins,
   and every simulated episode started from the same pose, so the real arm,
   0.3 to 4.2° off, made all 7 instructions predict the same endpoint. With a 5°
   start offset and hover pushes in the recordings, the shared faces with a
   5° start offset went from 19/90 to 69/90.
3. **Corrective demonstrations must not pause.** DART-style pushes worked
   for Reach, but for grasping they taught the model to wait above the tile:
   closed-loop traces show that whether to go down depends almost only on
   the joint state, unchanged even with the camera images blacked out.
   Detours that keep moving gave the first successes, 22/84 at 30K.
4. **Bugs in the environment and tools look like a bad policy.** These
   experiments ran into RTX showing the previous episode in the first frame,
   LeRobot 0.6.1 averaging per-episode quantiles (fixed upstream, not in
   0.6.1), streaming video encoding dropping frames when the CPU was busy,
   and the evaluation server's second batch resetting badly. Each record
   shows how it was tracked down.
5. **Conclusions rest on paired comparisons, not averages alone.** Models
   are compared on the same layouts episode by episode (sign tests, Fisher
   tests), the headline results carry Wilson 95 % intervals
   ([README](../../README.md#results)), and where no difference
   can be told, the record says so.

## Against published results

The success rates here look lower than in papers mainly because the tasks
are hard in a different way: most public benchmarks use large, visually
distinct objects and evaluate from the training conditions, while here the
policy has to pick the right one of 7 similar tiles, each about 18 pixels
wide in its input (the red dragon and the 2 of characters are often
confused), and the tray pocket leaves only about 3 mm on each side of the
tile. The table lists the closest public numbers; the setups differ a lot,
so read them as orders of magnitude.

| Reference                      | Setup                                                              | Published result                                                                                                                                                         | How it relates                                                                                                                                                                             |
| ------------------------------ | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| ACT paper (ALOHA)              | bimanual, 50 human demonstrations per task (100 for Thread Velcro) | 6 real tasks: 4 at 84 % to 96 %, Prep Tape 64 %, Thread Velcro 20 %                                                                                                      | one object, no recognition; ACT here reaches 62 % on the single red dragon tray task (500 demonstrations)                                                                                  |
| SmolVLA paper, SO-100 real arm | 50 demonstrations per dataset, 10 trials per task                  | Pick-Place: ACT 70 %, pi0 100 %, SmolVLA 75 %; Sorting: ACT 25 %, pi0 45 %, SmolVLA 70 %                                                                                 | the same arm; large objects and only 10 trials. Tray7TwosFaces adds choosing one of 7 similar tiles                                                                                        |
| openpi, LIBERO                 | pi0.5 fine-tuned 30K steps on LIBERO                               | 96.85 % averaged over four suites                                                                                                                                        | a simulated benchmark with very distinct objects; v1 Reach is 71 % at 30K here                                                                                                             |
| VLABench `select_mahjong`      | pi0.5 fine-tuned by the benchmark's authors                        | 38 % on track 1 (model card), 28.9 % reproduced here; characters worst                                                                                                   | the closest public mahjong recognition task, stuck on the same suit                                                                                                                        |
| LIBERO-Plus, LIBERO-PRO        | perturbations added to LIBERO                                      | modest changes of camera viewpoint or robot initial state drop 95 % to below 30 %; models often ignore the instruction; above 90 % falls to 0 % in a generalized setting | matches two findings here: a start pose slightly off makes the model ignore the instruction (finding 2), and SmolVLA memorized positions on few layouts instead of reading the instruction |

- Source: [Zhao et al., ACT, RSS 2023 (arXiv 2304.13705)](https://arxiv.org/abs/2304.13705),
  reliability tier 1, a peer-reviewed paper; caveat: bimanual with human
  demonstrations, tasks unlike these.
- Source: Table 3 of [Shukor et al., SmolVLA (arXiv 2506.01844)](https://arxiv.org/abs/2506.01844),
  reliability tier 2, published by the Hugging Face team; caveat: only 10
  trials per task, with community datasets mixed into training.
- Source: [openpi's LIBERO README](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md),
  reliability tier 2, published by Physical Intelligence; caveat: a
  simulated benchmark, without confidence intervals.
- Source: [the VLABench/pi05-primitive-10task model card](https://huggingface.co/VLABench/pi05-primitive-10task),
  reliability tier 2, published by the benchmark's authors; caveat: it does
  not say how many episodes each cell counted; see
  [experiments/vlabench](../vlabench/pi05_reproduce.md) for the reproduction.
- Source: [LIBERO-Plus (arXiv 2510.13626)](https://arxiv.org/abs/2510.13626)
  and [LIBERO-PRO (arXiv 2510.03827)](https://arxiv.org/abs/2510.03827),
  reliability tier 3, preprints without peer review; caveat: the findings
  come from models on LIBERO and may not carry over to pi0.5 in this setup.
- Checked on 2026-10-16.

## Records

In date order; the Chinese titles are translated here.

**v0 (light box, `archive/v0/src/env/lightbox`)**

| Record                                                                          | Contents                                                                                                                   |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| [v0 light box, in English](v0_lightbox.md)                                      | the tasks, scripted results on two simulators, dataset recording, ACT training and evaluation, as summarized on 2026-10-05 |
| [Scenes, tasks and pipeline](v0_setup_zh_hant.md)                               | the 8 tasks, whether faces stay readable in a policy's input, a diagram from data collection to the real arm               |
| [Data collection, training and evaluation](v0_pipeline_zh_hant.md)              | the scripted policy on three simulators, domain randomization, recording, ACT training, the evaluation server              |
| [Eval: ACT and SmolVLA (10-02 to 10-04)](v0_eval_act_smolvla_zh_hant.md)        | ACT on TrayRound, ReachSingle and ReachFixed; why SmolVLA ignores the instruction                                          |
| [Eval: ReachRandom, 1,000 episodes (10-05)](v0_eval_reach_random_1k_zh_hant.md) | pi0.5 at 52 %, unfreezing the vision encoder, a SmolVLA comparison                                                         |
| [Runbook: ReachSingle](v0_reachsingle_runbook_zh_hant.md)                       | step-by-step commands from the physical setup, calibration and overlay alignment to real-arm evaluation                    |

**v1 Reach (`src/mahjong_lab`)**

| Record                                                                                    | Contents                                                                     |
| ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [Can pi0.5 do it? (10-08)](v1_pi05_reach07_zh_hant.md)                                    | 42 faces, 0/42, the reading rules and next steps                             |
| [robomimic BC-RNN (10-08)](v1_robomimic_reach07_v0_zh_hant.md)                            | small open-loop error, divergence in closed loop                             |
| [Seven faces, and unfreezing SigLIP (10-08 to 10-09)](v1_pi05_reach07_v0faces_zh_hant.md) | a rule change, characters as the bottleneck, 68 % unfrozen                   |
| [Inference speed on a Mac (10-09)](v1_pi05_mac_inference_zh_hant.md)                      | about 189 ms a chunk in bf16 on MPS, matching CUDA's output                  |
| [First real-robot test (10-10)](v1_pi05_real_first_test_zh_hant.md)                       | failures from state tokens, `--sim-start`, knocked tiles and drift           |
| [Recording the twos dataset (10-11)](v1_reach07_twos_dart_record_zh_hant.md)              | start offsets and hover pushes; frozen images when RTX runs out of memory    |
| [pi0.5 on the twos data (10-11)](v1_pi05_reach07_twos_dart_zh_hant.md)                    | bf16 training 1.93 times faster, learning curve, robustness to start offsets |

**v1 Tray**

| Record                                                                                                  | Contents                                                                                   |
| ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [ACT, a lone red dragon (10-12)](v1_act_tray01_red_zh_hant.md)                                          | 50K to 200K, the tile turning in the gripper                                               |
| [pi0.5, seven tiles (10-12)](v1_pi05_tray07_twos_zh_hant.md)                                            | accurate offline, not in closed loop; no recovery once off course                          |
| [Recording the hover push data (10-12)](v1_tray07_twos_dart_record_zh_hant.md)                          | 1,000 episodes merged from two machines                                                    |
| [LeRobot 0.6.1's quantile statistics (10-13)](v1_lerobot_quantile_stats_zh_hant.md)                     | 20 to 30 % of states clipped at the edges; the upstream bug and the fix                    |
| [pi0.5 on the hover push data (10-13)](v1_pi05_tray07_twos_dart_zh_hant.md)                             | stopping above the tile; closed-loop traces and a review of the data                       |
| [Corrective demonstrations, first round (10-13)](v1_pi05_tray07_twos_detour_zh_hant.md)                 | how the model and data were lost in a handoff                                              |
| [Corrective demonstrations from base (10-14)](v1_pi05_tray07_twos_detour_base_zh_hant.md)               | the first successes, 10/84                                                                 |
| [Corrective demonstrations to 30K (10-14)](v1_pi05_tray07_twos_detour_30k_zh_hant.md)                   | 22/84; knocked tiles are almost all wrong-tile grasps; offline recognition checks          |
| [front_cam split, trained on a Mac (10-15)](v1_pi05_tray07_twos_split_mac_zh_hant.md)                   | recognition largely fixed, the right half placed poorly                                    |
| [front_cam split, trained from base on vast (10-16)](v1_pi05_tray07_twos_split_vast_zh_hant.md)         | 25/84; grasps turned 90 degrees are the new main failure                                   |
| [The DAgger model on the real arm (10-17)](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md)           | 62/84 in sim; on the real arm it hovers and lets go, from the pauses in the demonstrations |
| [Recording varying demonstrations (10-18)](v1_tray07_twos_vary_record_zh_hant.md)                       | no pauses, varied grasps and hovers, the base moved; 1,000 episodes                        |
| [vary 30K and its diagnosis (10-18)](v1_pi05_tray07_twos_vary_zh_hant.md)                               | nearly all pushing while fitting its data offline; causes ruled out, claims taken back     |
| [vary without moving the base, sim and real (10-18 to 10-19)](v1_pi05_tray07_twos_vary_nodr_zh_hant.md) | 57/84, 10/13 on the real arm; the pushing came from moving the base; how to reproduce      |

**v1 Stand and rack**

| Record                                                                                                                  | Contents                                                                                                                                         |
| ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| [The rack, a lone red dragon, 15K (10-20)](v1_pi05_rack01_red_zh_hant.md)                                               | 48/84; every failure at setting the tile in the groove; running out of HF storage                                                                |
| [The rack, ACT on a Mac, 200K (10-22)](v1_act_rack01_red_zh_hant.md)                                                    | 84/84; training ACT in bf16 on MPS; the KL that bf16 logs wrong                                                                                  |
| [Stand and rack, ACT to 400K (10-22 to 10-23)](v1_act_standrack01_red_zh_hant.md)                                       | 46 % at 200K, flat after it; the failures move later in the task                                                                                 |
| [Stand and rack, pi0.5 to 20K (10-23 to 10-24)](v1_pi05_standrack07_twos_zh_hant.md)                                    | 0 of 19, failing at the first approach; 0.36 passes over the data                                                                                |
| [Straight-standing episodes, the action expert alone (10-25 to 10-26)](v1_pi05_standrack07_direct500_expert_zh_hant.md) | 0 of 14; the frozen features place the tile but not which way its glyph points; tiles then stand on either end                                   |
| [StandRack on ovphysx and its failures (11-02 to 11-22)](v1_pi05_standrack07_ovphysx_zh_hant.md)                        | 0 in all four runs of 28; recorded again over 84 episodes on 11-22, 0 of 84 at both 10 and 25 steps; failing on the approach, 13 % of the frames |
| [Tray 30K on ovphysx (11-03 to 11-22)](v1_pi05_tray07_ovphysx_zh_hant.md)                                               | recorded rerun on 11-22: 55 of 84 at 10 steps, 53 of 84 at 25; the first run's 53 of 84 on 11-03 has no per-episode data                         |
| [SmolVLA 6K on ovphysx (11-11)](v1_smolvla_tray07_ovphysx_6k_zh_hant.md)                                                | 0 of 84, 44 pushed and 40 timed out; the arm never neared the target; the model is off the Hub                                                   |
| [Tray 30K on ovphysx on the real arm (11-16, labeled 11-22)](v1_pi05_tray07_ovphysx_real_zh_hant.md)                    | 45 of 70, against 55 of 84 in sim; two unsure episodes counted as failures                                                                       |
| [Reach 30K on ovphysx (11-16 to 11-22)](v1_pi05_reach07_ovphysx_zh_hant.md)                                             | 20K resumed to 30K; 28 of 84 at 25 steps, mostly the wrong tile; the resume's `fused` fix                                                        |
| [Recorded evaluations of 8 models on ovphysx (11-22 to 11-23)](v1_ovphysx_rollouts_1122_zh_hant.md)                     | pi0.5 on Stand7, Rack7 and Tray7 without the split, and ACT on the five one-red-tile tasks; evaluation only, no failure analysis                 |

**Other**

| Record                                                                                                | Contents                                                                                                                                                                    |
| ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Measuring ovphysx's recording settings (10-30)](v1_ovphysx_record_bench_zh_hant.md)                  | workers and envs per task, OVRTX crashes, streaming conversion twice as fast; an estimate for the 10 datasets                                                               |
| [Recording Reach 7 on vast.ai (11-01)](v1_reach07_twos_record_vast_zh_hant.md)                        | a community 4090 host's resources, speed per stretch and cost; about 920 to 970 episodes an hour after the first build, below the earlier estimate                          |
| [Recording Tray 7 on vast.ai (11-01)](v1_tray07_twos_record_vast_zh_hant.md)                          | a community 4090 host's resources, speed per stretch and cost; isaacsim_physx and one worker, about 430 episodes an hour, 2.3 hours of recording, about $1.56               |
| [Recording Tray 7 with ovphysx on vast.ai (11-02)](v1_tray07_twos_record_vast_ovphysx_zh_hant.md)     | three workers on a community 4090; about 450 to 550 episodes an hour, 2.1 hours of recording, about $1.6 with a failed host; the bench's 1,400 was 2.7 times too optimistic |
| [H200 vs PRO 6000 tray training (11-04)](v1_pi05_h200_benchmark_zh_hant.md)                           | H200 batch16: 21.62 samples/s, 60% higher throughput and 13.2% lower cost per sample; 360K samples projected to save 2h46m and $1.37, excluding setup and compile           |
| [A local VLM reads tiles and answers mahjong questions (12-05)](v1_vlm_omlx_qwen4_mahjong_zh_hant.md) | Qwen4-35B-A3B on oMLX, thinking on: 56/56 tile crops, 29/40 whole-scene listings, 40/40 winning hands; East Wind and Two Characters misread in full frames                  |
| [Real arm (SO-100)](real_robot_zh_hant.md)                                                            | joint calibration, camera comparison, real-arm evaluation, jaw friction; the AR preview moved to archive/v0                                                                 |
| [VLABench](../vlabench/README.md)                                                                     | someone else's benchmark: the official pi0.5's mahjong success rate reproduced, its dataset, and pi0.5 fine-tuned on its mahjong data alone                                 |
| [Friction in the simulation](../../docs/friction.md)                                                  | the friction each contact uses, how the simulators combine them, and the published data behind them, in `docs/`                                                             |

## Reproducing

- Environment, tasks and scripted policies:
  [`src/mahjong_lab`](../../src/mahjong_lab/README.md).
- Cloud training and evaluation: [`skypilot`](../../archive/cloud/skypilot/README.md),
  [`vast`](../../cloud/README.md), [`runpod`](../../archive/cloud/skypilot/README.md#runpod-community-cloud).
- Evaluations on ovphysx (the rows under
  [Results](#ovphysx-from-2026-11-02)): each recorded dataset's card and
  `meta/run.json` give the commit, checkpoint and full command, commit
  `87e4c19` for Tray 30K for one; `PHYSICS=ovphysx` has to be set.
- The PhysX tray model `vary_nodr` (57/84 in sim, 10/13 on the real arm):
  tag `mahjong-tray07-nodr-2026-10-19`; the commands from recording through
  training and evaluation to the real arm are in
  [vary without moving the base](v1_pi05_tray07_twos_vary_nodr_zh_hant.md#重現).
- Datasets and models: the `tc-huang/mahjong_v1_*` datasets in the records
  are public on the Hugging Face Hub (CC BY-SA 4.0; for the tile artwork's
  license see [ARTWORK_NOTICE.md](../../assets/objects/mahjong/ARTWORK_NOTICE.md)).
