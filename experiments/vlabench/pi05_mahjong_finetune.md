# 2026-10-09: fine-tuning pi0.5 on mahjong alone (LeRobot)

English | [繁體中文](pi05_mahjong_finetune_zh_hant.md)

Goal: train pi0.5 from `pi05_base` on **only the mahjong episodes of the
official dataset**, set up as close as possible to the openpi config of
VLABench's authors, `pi05_ft_vlabench_primitive`, and evaluate it on the
mahjong tasks only. One difference from the authors is kept on purpose: the
data is mahjong alone instead of ten tasks. The result should therefore not be
expected to match the model card; it answers what the same training recipe
does when given only the mahjong data.

Training uses LeRobot 0.6.1 rather than the authors' openpi fork, so that the
repository's LeRobot evaluation and analysis tools apply to the result. The
pipeline is
[`archive/cloud/skypilot/vlabench_train.yaml`](../../archive/cloud/skypilot/vlabench_train.yaml)
with `VLABENCH_TASK=mahjong`; see
[skypilot](../../archive/cloud/skypilot/README.md#train-pi05-on-vlabenchs-data) for how
to run it. This run used the same steps as `VLABENCH_TASK` of
`cloud/jobs/train_pi05.yaml`, before they became a task of their own.

## Setup, and why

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

## Differences that remain from the authors' setup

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

## The official dataset's episode table is wrong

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
[mahjong_episodes.md](mahjong_episodes.md)) has not been checked.

## Checks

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

## Run log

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

## Machine and resources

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

## Loss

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

## Evaluation

`main` (`2f4e82f`) was evaluated with the authors' evaluator on the official
fixed episodes, the same setup the official checkpoint ran on that morning
([the reproduction](pi05_reproduce.md)):
`archive/cloud/skypilot/vlabench_eval.yaml` with `LEROBOT_POLICY`, where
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

### Ruling out the pipeline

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

### What the failures look like: the wrist flips

Side by side on the same episodes (track 1's episodes 0 and 12, where the
official model succeeds and this one fails), the two start out almost the same,
lowering the arm to the row of tiles and lining up on the target; after about
step 60, this run's arm suddenly flips over, the elbow bends back, and the arm
swings away and does not come back.

### Why: the roll delta has two peaks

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

### Problems during the evaluation, and their fixes

| Problem                                                                    | Cause                                                                                                                                                                                                                                    | Fix                                                                                                                                                                                 |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Setup failed: `FileNotFoundError: .../assets/obj/meshes/containers/basket` | `vlabench_eval.yaml` imported `VLABench.tasks` before downloading the assets, and the import lists the asset directories; the morning's cluster had presumably downloaded the assets before this check was added, so it did not hit this | moved the import check after the asset download                                                                                                                                     |
| The server failed to start: PaliGemma tokenizer 401                        | LeRobot's pi0.5 loads the gated `google/paligemma-3b-pt-224` tokenizer, while the evaluation task had needed no secret                                                                                                                   | pass `--secret HF_TOKEN` for a LeRobot checkpoint                                                                                                                                   |
| The first full evaluation killed by Ray for memory                         | I was running a check on the pod at the same time, loading a second copy of the model; the pod's limit is 50 GB                                                                                                                          | run checks and the evaluation separately                                                                                                                                            |
| The second (5 cells at once) killed again: 45.8 / 46.6 GB                  | the server's 6.4 GB, five `eval.py` at 3.5 to 4.7 GB each, plus the page cache of the 16.6 GB of weights, which Ray counts                                                                                                               | 3 cells at once; once they ran, `posix_fadvise(DONTNEED)` dropped the weights from the cache, taking 40 GB down to 24 GB. `vlabench_eval.yaml` now drops them once the server is up |
| Skipping tracks 4 and 6                                                    | as instructed                                                                                                                                                                                                                            | a loop on the pod ended their `eval.py` as soon as each started; the job is marked `FAILED` for it, which leaves the first three cells' results as they are                         |

### The evaluation's machine and time

| Item        | Value                                                                                                                   |
| ----------- | ----------------------------------------------------------------------------------------------------------------------- |
| Machine     | RunPod A40 (48 GB), Canada, $0.49/hour; pod memory limit 50 GB                                                          |
| Server      | about 16.3 GB of GPU memory (fp32); about 0.5 s per inference (0.8 to 1.0 s for the first, warming up, with no compile) |
| Per episode | about 73 s with 3 cells at once                                                                                         |
| Time        | up at 18:28; the first three cells from 19:08 to 20:11; `sky down` at 20:21 after the roll check                        |

## Cost

| Item                               | Time                                                                                                                           | Cost       |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| Training: RTX PRO 6000, $2.49/hour | 15:12 to 18:32, about 3.3 hours (setup 7 minutes, smoke test 4 minutes, training 2.8 hours, uploads and idle about 20 minutes) | about $8.3 |
| Evaluation: A40, $0.49/hour        | 18:28 to 20:21, about 1.9 hours (two setups and two out-of-memory kills included)                                              | about $0.9 |
| Total                              |                                                                                                                                | about $9.2 |

## Reproducing

Everything runs from `mahjong/`, the repository's root when this was
recorded. `launch.sh` needs `WANDB_API_KEY` and `HF_TOKEN` (for an account
that has accepted PaliGemma's license and, to train, can write `HUB_REPO`).

**1. Training** (RTX PRO 6000, about 3 hours, about $8)

```sh
# smoke test: 50 steps, push only the card
archive/cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down archive/cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=50 --save_freq=50" \
  --env HUB_REPO=tc-huang/pi05_vlabench_mahjong --env HUB_PRIVATE=0 --env HUB_UPLOAD_CKPTS=0
# full run on the same cluster, skipping setup
archive/cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down --no-setup archive/cloud/skypilot/vlabench_train.yaml \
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
HF_TOKEN=... archive/cloud/skypilot/launch.sh -c vlabench-lerobot -i 15 --down \
  archive/cloud/skypilot/vlabench_eval.yaml --secret HF_TOKEN \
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

## Problems and open questions

| Problem                                                                                                                                                | Status                                                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The authors' `DeltaActions` does not handle the ±π seam of the Euler angles, so the training targets of the roll (and of mahjong's yaw) have two peaks | confirmed; this model predicts the roll between the peaks in 11.6% of chunks. The fix (wrapping the delta back into (-π, π]) is not done                                                                                                                                                                                                                            |
| Whether the official checkpoint suffers the same                                                                                                       | unknown. It is at only 29% on track 1 too; whether its failed episodes flip the same way has been neither watched nor measured. To measure it: run the same open-loop check against openpi's server                                                                                                                                                                 |
| `src/vlabench/open_loop.py` has not run on a real checkpoint                                                                                           | the open-loop numbers above come from the temporary script used during the evaluation (the same logic; the tidied script adds pitch, yaw and angle errors by distance around the circle). The tidied script has had its mechanics tested only, with a random-weight stand-in. Run it once on a GPU (about $0.5) and save the result as `results/.../open_loop.json` |
| In the official dataset's `9846a2f` episode table, the frame ranges and data file positions are wrong for every episode but 0                          | rebuilt from the frame tables in `finetune_dataset.py` for training. Whether the online visualizer's state and action curves are affected is unchecked                                                                                                                                                                                                              |
| `select_mahjong`'s seen and unseen are both `MAHJONGS[::2]`, using only 14 of the 27 tiles                                                             | confirmed (see [Why only 14 kinds of tiles](dataset.md#why-only-14-kinds-of-tiles)); for mahjong `track_2_cross_category` tests no unseen tile, and how the other 13 tiles fare is unknown. Whether it is a slip, the authors have not said                                                                                                                         |
| Before training, the roll and yaw were seen to span ±π, and the authors' stats put the roll delta at ±6.28                                             | at the time taken only as a note to watch the loss for, without assessing how much it would matter to a model trained on mahjong alone with little training, and without proposing a fix for the user to choose before training                                                                                                                                     |
| LeRobot 0.6.1's built-in `--env.type=vlabench`                                                                                                         | not used to evaluate: the prompt falls back to the task name `select_mahjong`, the camera order differs from the authors', `reset()` keeps the layout, and episodes run up to 500 steps instead of 200                                                                                                                                                              |
| `vlabench_eval.yaml`'s setup fails on a new pod                                                                                                        | fixed: the import check came before the asset download                                                                                                                                                                                                                                                                                                              |
| `pre-commit run --all-files` stops at `check-added-large-files`                                                                                        | cause not looked into, possibly the submodule; every changed file passed the hooks one by one                                                                                                                                                                                                                                                                       |
