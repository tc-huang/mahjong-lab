# v0 light box: tasks, scripted policies, dataset, training and evaluation

English · [Mahjong experiments](README.md)

> [!NOTE]
> This is v0, the first light box environment in
> [`archive/v0/src/env/lightbox`](../../archive/v0/src/env/lightbox/README.md), as it stood on
> 2026-10-05. It was the repository's front page until v1 replaced it; the
> Chinese records [v0_setup](v0_setup_zh_hant.md) and
> [v0_pipeline](v0_pipeline_zh_hant.md) cover the same ground in more
> detail.

The SO-101 handles mahjong tiles in the light box: it seats a tile in a tray,
stands it up, and sets tiles in a rack. The same scenes have two simulations:
the Newton one runs the scripted policies on Newton directly, and the Isaac Lab
one registers the same tasks as gym tasks. Commands and details are in
[archive/v0/src/env/lightbox](../../archive/v0/src/env/lightbox/README.md).

## Simulation environments

| Environment | Code                                    | Physics                                               | Runs on                                                               | Used for                                                           |
| ----------- | --------------------------------------- | ----------------------------------------------------- | --------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Newton      | `archive/v0/src/env/lightbox/newton/`   | Newton's MuJoCo solver, on the CPU                    | Docker on the Mac                                                     | scripted policies, the Viser viewer, recording LeRobot datasets    |
| Isaac Lab   | `archive/v0/src/env/lightbox/isaaclab/` | PhysX, or Newton's MuJoCo-Warp (picked by `physics=`) | Docker on the Mac (Newton, CPU), or a SkyPilot cloud GPU (PhysX, RTX) | gym tasks, parallel environments, the Newton policies in Isaac Lab |

Both share the scenes in `archive/v0/assets/scenes/lightbox/` and the layout in
`lab/layout.json`, and Isaac Lab's scripted runner reuses the Newton policies.

## Tasks

From easier to harder. An episode ends when its success check passes or its
time runs out. There are no rewards yet. The reach tasks hover the closed
jaws over one tile without grasping it, to test telling the tiles apart.

| Task        | Isaac Lab task id              | Goal                                                       | Scene                           | Time | Success check     | Newton scripted policy        |
| ----------- | ------------------------------ | ---------------------------------------------------------- | ------------------------------- | ---- | ----------------- | ----------------------------- |
| ReachSingle | `Mahjong-ReachSingle-SO101-v0` | hover over the 2 of dots, alone on the pad                 | `scene_reach_single.usda`       | 15 s | `tile_reached()`  | `reach --task single`         |
| ReachFixed  | `Mahjong-ReachFixed-SO101-v0`  | of seven tiles, hover over the 2 of dots                   | `scene_reach.usda`              | 15 s | `tile_reached()`  | `reach --task fixed`          |
| ReachRandom | `Mahjong-ReachRandom-SO101-v0` | of seven tiles, hover over the one the instruction names   | `scene_reach.usda`              | 15 s | `tile_reached()`  | `reach --task random`         |
| TrayRound   | `Mahjong-TrayRound-SO101-v0`   | seat the red dragon in the round tray, at any yaw          | `scene.usda`, tray `round_5mm`  | 20 s | `tile_seated()`   | `pick_place --tray round_5mm` |
| TrayRect    | `Mahjong-TrayRect-SO101-v0`    | seat the red dragon in the tile-shaped tray, turned to fit | `scene.usda`, tray `rect_5x3mm` | 20 s | `tile_seated()`   | `pick_place`                  |
| Stand       | `Mahjong-Stand-SO101-v0`       | stand the red dragon up, glyph facing the arm              | `scene_stand.usda`              | 30 s | `tile_standing()` | `stand_tile`                  |
| RackOne     | `Mahjong-RackOne-SO101-v0`     | set the red dragon in the rack against the stop            | `scene_rack_one.usda`           | 50 s | `tiles_in_rack()` | `rack --task rack_one`        |
| RackTwo     | `Mahjong-RackTwo-SO101-v0`     | set the red dragon, then the green dragon, in the rack     | `scene_rack.usda`               | 90 s | `tiles_in_rack()` | `rack`                        |

Tasks set aside for now are in `archive/v0/src/env/lightbox/isaaclab/shelved/` and are
registered only when that package is imported; they need the tiles' faces
read:

| Task     | Isaac Lab task id           | Goal                                                    | Scene                 | Time  | Newton scripted policy |
| -------- | --------------------------- | ------------------------------------------------------- | --------------------- | ----- | ---------------------- |
| Pick     | `Mahjong-Pick-SO101-v0`     | of five tiles, set only the 2 of characters in the rack | `scene_pick.usda`     | 60 s  | `rack --task pick`     |
| Sequence | `Mahjong-Sequence-SO101-v0` | set the 1, 2 and 3 of characters in the rack in order   | `scene_sequence.usda` | 130 s | `rack --task sequence` |

Newton also has `hand`, which stands the red and green dragons up side by side
on the pad (`scene_hand.usda`); it has no Isaac Lab task.

Until 2026-10-02 the ids carried a level, and so did the dataset folders
(`l3a_tray_round`, now `tray_round`). Runs from before then, such as
`act_20261001_192334`'s training config, its wandb run and the folders in
`outputs/eval/`, use those names: `Mahjong-L3a-TrayRound` and
`Mahjong-Reach-Single`, for example, are now `Mahjong-TrayRound` and
`Mahjong-ReachSingle`. The old L3a, L3b, L4, L5 and L6 are TrayRound,
TrayRect, Stand, RackOne and RackTwo; L7 and L8 are Pick and Sequence.

## Results

The same scripted policies on two simulations, both through the Newton physics
engine but with different solvers underneath: our own simulation
(`archive/v0/src/env/lightbox/newton/`) on MuJoCo C, and Isaac Lab's `newton_mjwarp` on
MuJoCo-Warp. Both run in the local CPU image at seed 0, with the arm's STS3215
servo model. Each cell is successful episodes over episodes run.

| Task      | Own simulation (Newton + MuJoCo C) | Isaac Lab (Newton + MuJoCo-Warp) |
| --------- | ---------------------------------- | -------------------------------- |
| TrayRound | 100/100                            | 0/4 (all 4 failed)               |
| TrayRect  | 100/100                            | 0/4 (all 4 failed)               |
| Stand     | 100/100                            | 0/4 (all 4 failed)               |
| RackOne   | 100/100                            | 0/4 (all 4 failed)               |
| RackTwo   | 99/100                             | 0/4 (all 4 failed)               |

- Our own simulation runs 100 episodes per task
  (`archive/v0/scripts/newton/benchmark_newton_tasks.sh`), the tile placed at random each time.
- Isaac Lab runs 4 parallel environments, one episode each, hence 4 episodes.
  Every task failed all 4 the same way: once the jaws touch a tile resting in
  the tray or on the pad, MuJoCo-Warp lets it sink through, so more episodes
  would not change the result. The investigation so far is in
  [the notes](../../archive/v0/src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md).

One episode of each in our own simulation's viewer, recorded with
`archive/v0/scripts/media/record_newton_view.sh` from its "Isaac Lab" view, the Kit viewport's
camera, and played 1.75 times faster in simulated time for TrayRound and
TrayRect, 5 times for Stand, 6 times for RackOne and 10 times for RackTwo:

| TrayRound                                                                                       | TrayRect                                                                                         |
| ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| ![TrayRound: the red dragon into the round tray](../../assets/media/mahjong_tray_round.webp)    | ![TrayRect: the red dragon into the tile-shaped tray](../../assets/media/mahjong_tray_rect.webp) |
| **Stand**                                                                                       | **RackOne**                                                                                      |
| ![Stand: the red dragon stood up](../../assets/media/mahjong_stand.webp)                        | ![RackOne: the red dragon set in the rack](../../assets/media/mahjong_rack_one.webp)             |
| **RackTwo**                                                                                     |                                                                                                  |
| ![RackTwo: the red and green dragons set in the rack](../../assets/media/mahjong_rack_two.webp) |                                                                                                  |

> [!NOTE]
> On PhysX the Isaac Lab tasks have not been run since they became the set
> above.

## Dataset recording

Each task's 60 successful episodes, recorded in Isaac Lab (PhysX, RTX
rendering) and converted to a LeRobot v3 dataset in
`dataset/mahjong_isaac/<name>/` (`dataset/` is not in git). Run on
2026-10-02 on a RunPod A40 (48 GB of VRAM, 7.65 CPU cores) through SkyPilot:

```sh
archive/cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
  --task <id> --num_envs <envs> --episodes 60 --root dataset/mahjong_isaac/<name> \
  --example_hdf5 dataset/mahjong_isaac/examples/<name>.hdf5 --no-hdf5_compression
```

`record_dataset.py` runs `scripted.py --hdf5_file` batch after batch, a seed
each. Isaac Lab's recorders (`ActionStateRecorderManagerCfg`) write each batch
to HDF5, and `src/data/isaaclab_to_lerobot.py` appends it to the LeRobot
dataset in the repository's uv environment (30 fps, `side_cam` and
`gripper_cam` at 640×480) while the next batch records; the HDF5 is deleted
once converted. One episode per task is kept as an example HDF5 (Isaac
Lab's layout, gzipped) in `dataset/mahjong_isaac/examples/`.

| Task      | Envs   | Batches | Succeeded / recorded | Total time | Raw HDF5 per batch    | LeRobot dataset                     | Example HDF5 |
| --------- | ------ | ------- | -------------------- | ---------- | --------------------- | ----------------------------------- | ------------ |
| TrayRound | 20, 10 | 4       | 70/70                | 30.7 min   | about 22 GB (20 envs) | 120 MB (60 episodes, 14,672 frames) | 224 MB       |
| TrayRect  | 20, 10 | 4       | 70/70                | 30.4 min   | about 22 GB (20 envs) | 117 MB (60 episodes, 14,672 frames) | 223 MB       |
| Stand     | 8      | 8       | 64/64                | 68.4 min   | about 19 GB           | 212 MB (60 episodes, 28,038 frames) | 375 MB       |
| RackOne   | 5      | 13      | 62/65                | 109.9 min  | 11 to 17 GB           | 358 MB (60 episodes, 42,846 frames) | 508 MB       |

- The total time runs from `record_dataset.py`'s first batch until its last
  batch is converted, without provisioning or downloading. A batch of 20
  environments takes about 7.5 minutes: about 390 s of simulation, 25 s of
  export and 25 s of Kit start-up. Stand and RackOne batches take about 7 to 9
  minutes.
- TrayRound and TrayRect were first recorded for 50 episodes, in 3 batches of
  20 environments, the third batch's 10 extra successes left out of the
  dataset; with the target raised to 60, one more batch of 10 environments at
  seed 3 topped them up. Successes past 60 (4 in Stand, 2 in RackOne) are left
  out too.
- RackOne's 3 failed episodes are not in the dataset; why they failed has not
  been looked into.
- RackTwo was not recorded this time: its episodes are the longest and take the
  most GPU memory per environment, so it would run about 3 environments at a
  time, for an estimated 4 hours or more.
- The pod ran about 5 hours from provisioning (pilot included) to teardown,
  at $0.49 an hour for the A40: about $2.50.
- GPU memory sets the number of environments: the recorders keep every step's
  frames on the GPU until the episodes end, about 0.125 GB per environment per
  simulated second. TrayRound at 20 environments peaked at 35.3 GB with the
  GPU 97% busy, so more environments would add little.
- Wall time per environment per simulated second: 5.3 s at 2 environments,
  3.3 s at 4 and 2.1 s at 20.
- The raw HDF5 is uncompressed (`--no-hdf5_compression`): Isaac Lab's default
  gzip runs on one core at about 70 MB/s, over 4 minutes for 20 episodes,
  against about 25 s uncompressed, for files about five times larger that are
  deleted once converted. The example files are gzipped.

Preview an episode, its two cameras and the joint state and action over time,
in the Rerun viewer. On macOS torchcodec finds no FFmpeg it supports and
prints a traceback before LeRobot falls back on PyAV; the frames still load.

```sh
uv run lerobot-dataset-viz --repo-id local/tray_round \
  --root dataset/mahjong_isaac/tray_round --episode-index 0
```

## Training

ACT, trained on the TrayRound dataset with `cloud/jobs/train_act.yaml` on
2026-10-02 on a RunPod RTX PRO 4500 Blackwell (32 GB of VRAM) through
SkyPilot. It keeps the ACT preset of `scripts/train_lerobot.sh` (ResNet-18
backbone, 100-step chunks, batch 8) but stops at 50,000 steps:

```sh
sky launch -c act-mahjong --secret WANDB_API_KEY \
  --env DATASET=mahjong_isaac/tray_round --env TRAIN_ARGS="--steps=50000" \
  -i 30 --down cloud/jobs/train_act.yaml
```

| Task      | Policy | Batch | Steps  | Epochs | Speed                       | Training time | Cluster time | Cost        | Final loss            |
| --------- | ------ | ----- | ------ | ------ | --------------------------- | ------------- | ------------ | ----------- | --------------------- |
| TrayRound | ACT    | 8     | 50,000 | 32.6   | 11.4 steps/s (91 samples/s) | 73.0 min      | 81.5 min     | about $0.98 | 0.044 (L1 loss 0.042) |

- Training time runs from the first step to the last checkpoint. Cluster time
  adds about 5.5 minutes before it (provisioning, syncing the workdir and
  dataset, `uv sync`) and about 3 minutes after it (wandb upload, download,
  teardown). Cost is cluster time at RunPod's $0.72 per hour.
- The GPU is the bottleneck: a step spends 0.085 s updating and 0.001 s
  loading data (8 workers, torchcodec decoding the AV1 videos), with the GPU
  90% busy and 3.7 GB of its 32 GB in use. A larger `--batch_size` would
  likely raise samples per second, but ACT's learning rate is set for batch 8,
  so it has not been tried.
- The loss is the training loss; the success rate is under
  [Evaluation](#evaluation).
- Checkpoints are about 600 MB each (about 200 MB `pretrained_model`, 400 MB
  `training_state`), saved every 20,000 steps and at the end. `-i 30` keeps
  the cluster up for 30 idle minutes instead of 5, long enough to download
  the last one (1 min 49 s) before tearing it down:

  ```sh
  rsync -a act-mahjong:sky_workdir/outputs/lerobot/<job name>/checkpoints/050000 \
    outputs/lerobot/<job name>/checkpoints/
  sky down act-mahjong
  ```

  This run's wandb artifact holds only `pretrained_model`; the tasks now
  upload `training_state` too.

## Evaluation

The checkpoint, rolled out on 2026-10-02 in the Isaac Lab task its dataset
was recorded in (PhysX, RTX) with `archive/v0/cloud/skypilot/isaaclab/lab.sh eval`, seats the
tile in 5 of 50 TrayRound episodes (10 %) with ACT's temporal ensembling. It
reaches the tile but grasps imprecisely: the jaws land on top of it or push
it aside. The evaluation itself matches the recording: replaying the
dataset's own actions through the same server, from the layouts they were
recorded on, succeeds in all 50 episodes the policy was trained on, so the
failures are the policy's.

```sh
archive/v0/cloud/skypilot/isaaclab/lab.sh eval \
  outputs/lerobot/<job name>/checkpoints/last/pretrained_model \
  Mahjong-TrayRound-SO101-v0 --viz none --num_envs 25 --n_episodes 50 \
  --eval_arg=--policy.n_action_steps=1 --eval_arg=--policy.temporal_ensemble_coeff=0.01
```

| Action chunks                                    | GPU  | Episodes | Succeeded | Time   |
| ------------------------------------------------ | ---- | -------- | --------- | ------ |
| ACT's default: plans 100 steps (3.3 s) at a time | A40  | 10       | 0         | 10 min |
| Temporal ensembling, every step                  | L40S | 50       | 5 (10 %)  | 21 min |

The time is the rollout's, without the cluster's start. The commands, where
the time per step goes on the A40 and the L40S, the recorded viewport clips
and what is not tested yet are in
[archive/v0/src/env/lightbox](../../archive/v0/src/env/lightbox/README.md#on-a-cloud-gpu).

## Related files

| Kind             | Path                                                                                                           | Contents                                                                                                                     |
| ---------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Mahjong tiles    | [`assets/objects/mahjong/`](../../assets/objects/mahjong/README.md)                                            | USD of the 42 faces and the 144-tile set; the scenes use `red_zhong.usdc` and the tiles in `tiles/`                          |
| Trays            | `assets/objects/tray/`                                                                                         | STL and USD of the tile-shaped (`rect_5x3mm`) and round (`round_5mm`) trays                                                  |
| Rack             | `assets/objects/rack/`                                                                                         | STL and USD of the mahjong rack                                                                                              |
| Scenes           | [`archive/v0/assets/scenes/lightbox/`](../../archive/v0/assets/scenes/lightbox/README.md)                      | the light box, the foam pad, and the scene USD of each task above                                                            |
| Isaac Lab assets | `archive/v0/assets/scenes/lightbox/lab/`                                                                       | wrappers of the static scenes (`env_open`, `env_rack`), the tiles and the trays, and `layout.json` per task                  |
| Build scripts    | [`scripts/`](../../scripts/README.md)                                                                          | `mahjong/rebuild_mahjong.py` (tiles), `lightbox/build_trays.py`, `lightbox/build_rack.py`, `lightbox/build_lightbox.py`      |
| Isaac Lab tasks  | `archive/v0/src/env/lightbox/isaaclab/`                                                                        | `__init__.py` registers them, `env_cfg.py` configures them, `terminations.py` checks success, `layout.py` reads the layout   |
| Isaac Lab tools  | `archive/v0/src/env/lightbox/isaaclab/`                                                                        | `scripted.py` runs the scripted policies and records video or datasets; `smoke.py` and `check_kinematics.py` check the scene |
| Newton           | `archive/v0/src/env/lightbox/newton/`                                                                          | `scene.py` (scene and viewer), the scripted policies, and `record_*.py` for recording                                        |
| Data conversion  | `src/data/sim_to_lerobot.py`                                                                                   | turns recorded npz episodes into a LeRobot dataset                                                                           |
| Bring-up notes   | [`archive/v0/src/env/lightbox/notes/`](../../archive/v0/src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) | how the Isaac Lab tasks were brought up, the problems hit and their fixes (in Traditional Chinese)                           |
