# Recording

English | [繁體中文](recording_zh_hant.md) · [Mahjong simulation environment v1](../README.md)

The scripted policies record demonstration data: for Reach one LeRobot
dataset per N, for the tray, stand and rack tasks one per face set.
The pinned LeRobot requires `numpy<2.3.0`, while Isaac Lab's environment has
numpy 2.5.1, so they cannot share an environment (see the
[dependency conflict](../../../README.md#why-two-environments)),
and recording takes two steps: Isaac Lab's recorder writes HDF5, and the
repository's uv environment converts it to LeRobot with
`src/data/isaaclab_to_lerobot.py`.

A run records one dataset; a Reach run lays out one tile of each face of
`--faces`' set (1 for red, 7 for twos), so for several sets, run it once per set:

```bash
for faces in red twos; do
  python -m mahjong_lab.scripts.record --faces "$faces" --episodes 1000 --chunk 100 \
    --envs 20 --root dataset --physics isaacsim_physx --device cuda:0
done
```

The start offset and hover perturbations are off by default;
`--start-offset-deg` and `--perturb` turn them on, for the twos faces for
example:

```bash
python -m mahjong_lab.scripts.record --faces twos --episodes 1000 \
  --start-offset-deg 5 --perturb --envs 20 --root dataset \
  --physics isaacsim_physx --device cuda:0
```

The tray task takes `--task tray` and records Tray7TwosFaces, into
`mahjong_v1_tray07_twos_physx_off5` below, with chunks, resuming and conversion as for Reach and the tray
task's sentence as the instruction. On MuJoCo-Warp the tile does not stay in
the tray and no episode succeeds, so it is recorded on PhysX only. The first
batch used a 5° start offset, without perturbations or retries (the owner's
decision): in Reach the perturbations halved the frames spent moving toward
the target, and at 20K steps the model trained on them read the shared
faces worse from rest than the older one did (76 % against 90 %), a gap
10K more steps narrowed to an insignificant one
([pi0.5 reach07 DART](../../../experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md#五種共同牌面的比較)).

```bash
python -m mahjong_lab.scripts.record --task tray --episodes 1000 --start-offset-deg 5 \
  --envs 20 --root dataset --physics isaacsim_physx --device cuda:0
```

Checked end to end on 2026-10-11 on a RunPod A40:
`--episodes 20 --chunk 20 --envs 20 --start-offset-deg 5`, with targets over
the whole pad, all 20 episodes succeeded; building the env took 13 s,
planning 115 s and stepping 131 s, the HDF5 was 8.7 GB (about 240 frames an
episode, about 3 times Reach's), conversion took about 3.6 minutes, and the
dataset was 115 MB. LeRobot read back 20 episodes and 4,745 frames, with all
7 instruction sentences right. Planning took about 5.8 s an episode, against
0.1 to 1.2 s locally (the pod's CPU is shared), half of the total time.

The tray task chooses with `--faces`: `twos` is Tray7TwosFaces (the
default), and `red` is Tray1RedFaces with a lone red dragon, for a policy to
learn the pick and place without reading faces first. Both datasets are
public on the HF Hub (CC BY-SA 4.0), both recorded again on 2026-10-12:

| Dataset                                                                                              | Episodes, frames | Recording                                                      | Per 100 episodes |
| ---------------------------------------------------------------------------------------------------- | ---------------- | -------------------------------------------------------------- | ---------------- |
| [`tc-huang/mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos) | 1,000, 230,373   | RTX 3090, `--parallel 1 --envs 16 --chunk 50 --skip-frames 10` | about 19 minutes |
| [`tc-huang/mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)   | 500, 114,451     | A40, `--parallel 2 --envs 20 --chunk 25 --skip-frames 10`      | about 21 minutes |

- Both cover the whole pad with a 5° start offset, without perturbations or
  retries, dropping the first 10 frames of each episode; none of the 1,000
  or 500 episodes failed. After conversion every video's length matches the
  data. When RTX runs out of memory the image freezes on an old frame while
  the episode still succeeds
  ([the twos DART recording record](../../../experiments/mahjong/v1_reach07_twos_dart_record_zh_hant.md)),
  so two more things were checked: the recording logs have no
  `Out of GPU memory` (the red dragon's log dropped its connection midway,
  missing about 10 minutes); and brightness statistics of each episode's
  first, middle and last frames show no outlying episode in tray07_twos,
  while 6 red dragon episodes were more than 4 standard deviations off, each
  of them looked at and found to be a normal image with the tile near the
  arm.
- With [hover perturbations](tray.md#tray-hover-perturbations),
  [`tc-huang/mahjong_v1_tray07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dart):
  1,000 episodes and 318,191 frames, recorded on 2026-10-12 as 500 episodes
  each on two RTX PRO 4500s
  (`--perturb --parallel 1 --envs 16 --chunk 25 --skip-frames 10`) and then
  merged, with both halves public too; for the seeds, acceptance and merge
  checks see [the recording record](../../../experiments/mahjong/v1_tray07_twos_dart_record_zh_hant.md).
- The later tray datasets, with detours, DAgger and
  [varying demonstrations](tray.md#tray-varying-demonstrations-vary), are
  listed with their models under
  [Datasets and models by task](../../../experiments/mahjong/README.md#datasets-and-models-by-task).
- The first versions (2026-10-11): tray07_twos did not drop the first
  frames, and the red dragon's streaming conversion left 22 episode videos 1
  to 4 frames short, see conversion below. Both have been overwritten.
- **GPU memory**: recording a second 40-env chunk in the same Kit session
  used up the A40's 44 GB, as the previous env's memory was not given back
  when it closed. `record.py` once recorded each chunk in a process of its
  own for this; it now records every chunk in one env, changing only the
  recorders and the seed between chunks, and so records one dataset a run.
  Checked on 2026-10-25 on a vast.ai RTX 3090 (24 GB, PhysX, 16 tray envs,
  8 episodes a chunk): a new env per chunk in one process kept about 11 GB
  of each closed env and ran out in the second chunk, while one env held
  16 GB at the end of every chunk. That needs the old recorder's buffered
  episodes dropped between chunks: the recorder keeps every step's images
  on the GPU until an episode is exported, and those of the episodes still
  running at a chunk's end, 6 GB here, stayed until the recorder was
  collected, a chunk later, which took the second chunk to 23 GB.
- **Disk**: a 50-episode chunk of the tray task is about 22 GB. Converted
  files used to wait until the next chunk was recorded before being deleted,
  and are now deleted once converted, so the disk holds one file being
  recorded and one being converted. With `--parallel 2`, since removed, it
  held two being recorded, one waiting and one being converted; Isaac Lab
  and the uv cache already take 57 GB, and 50-episode chunks would fill
  150 GB, so the red dragon used 25. Running `uv cache clean` after boot
  frees about 37 GB more.
- **`--parallel 2`** (since removed): one process planned while the other
  simulated. On the A40, two processes of 20 envs each used 45 of 46 GB of
  GPU memory, and more would run out. Once conversion went back to PNG, it
  became the bottleneck (4 to 5 minutes per 25 episodes), and the whole was
  about as fast as one process on an RTX 3090. It went with the process per
  chunk.
- **Conversion**: frames go straight into the video encoder (LeRobot's
  `streaming_encoding`), not through PNG files. The first time it did, its
  queue dropped frames when full (it is meant for real cameras, which cannot
  wait); the default queue holds 30 frames, it dropped some whenever the CPU
  was busy during recording, and that only came to light when ACT's training
  read past the end of a video at 11,000 steps, so conversion went back to
  PNG for a while. On 2026-10-30 it streamed again, with a queue of 2,000
  frames (`STREAM_QUEUE` in `isaaclab_to_lerobot.py`), longer than any
  episode, so it never fills: a 16-episode tray chunk converted in 35 s
  against 71 s, the two conversions' videos decoding to the same 3,302
  frames a camera, none dropped
  ([measuring ovphysx's recording settings](../../../experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md)).
  Conversion still checks the length of every camera's video for every
  episode at the end, failing on any mismatch.
- **Ghosts at the start**: for a few frames after a reset, RTX still shows
  the previous episode's tiles, fading out over about 10 frames. Measured on
  the A40 with the arm still: 10 rerenders after a reset give exactly the
  same image as 3; DLAA is about the same as the default; FXAA keeps no
  history, but every frame is noisy, 12.5 off the converged image against at
  most 1.0 for the default. So conversion drops each episode's first 10
  frames (0.33 s) with `--skip-frames 10`. With a single red dragon the ghost
  would mark where the previous target was, so this was fixed before
  recording it.

| Item                | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Intermediate format | Isaac Lab recorder's HDF5: it keeps every step's scene state, the arm's in `states` and the tiles' in `tile_pose`, so it can be converted again, replayed, or rendered later (files recorded before 2026-10-29 have no `tile_pose`, as Isaac Lab's `get_state` leaves the tiles out); in v0 the export took only about 6 % of a batch, with rendering taking most of the time                                                                                           |
| Compression         | off: Isaac Lab's gzip uses one core and is slower than the simulation; the files are deleted once converted                                                                                                                                                                                                                                                                                                                                                             |
| Converter           | `isaaclab_to_lerobot.py` as is, not a new one: v1 writes files in the format it reads, with a stride of 1 at 30 Hz control, and each episode's instruction looked up from `instructions` by `target`                                                                                                                                                                                                                                                                    |
| Datasets            | `<root>/<name>`, the name following the arguments (`dataset_names`), e.g. `mahjong_v1_reach07_twos_physx_perturb_off5` for the Reach command above; the Hub repo takes the same name; a DAgger collection or an evaluation's recorded episodes take the model's repo name, `<model>_dagger` or `<model>_eval`; repo id `local/<name>`                                                                                                                                   |
| Chunks              | a file every `--chunk` successful episodes (100 by default, about 15 GB), all in one env; each chunk draws its episodes from a seed of `--seed` plus the chunk number, as a new env seeded with it would (the same layouts, scene moves and plans; on PhysX the motions differ slightly from a new env's, and RTX's images differ from run to run); conversion runs while the next chunk records, so the disk holds one chunk recording and one converting (Disk above) |
| Resuming            | rerun the same command: it carries on from chunk number `ceil(episodes in the dataset / chunk)`; a chunk interrupted halfway is skipped entirely rather than recorded again from the same seed, to avoid duplicate episodes; a run that fails first waits for the chunk being converted, so that chunk is in the dataset and off the disk                                                                                                                               |
| Failed episodes     | written to a separate `<name>_failed.hdf5` for debugging and not converted; the empty file is deleted when nothing failed. A chunk with more than 10 % failures stops: the policy succeeded every time in acceptance, so more than that means something broke                                                                                                                                                                                                           |
| Shared seeds        | every N uses the same seeds, so a seed's target tile and two heights do not change with N; each N is its own dataset, so this does no harm, and merging them would need other seeds                                                                                                                                                                                                                                                                                     |

What each episode holds in the HDF5 (`recorder.py`):

| Field                              | Per step or episode | Contents                                                                                                                                                 |
| ---------------------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `obs/joint_pos`                    | step                | the six joint angles when the action was sent, in `SO101_JOINTS` order                                                                                   |
| `obs/front_cam`, `obs/gripper_cam` | step                | RGB, uint8                                                                                                                                               |
| `actions`                          | step                | the servo targets sent, with the feedforward compensation, as the real arm would get them; including perturbations when perturbed                        |
| `intended_actions`                 | step                | the demonstration's original targets, which are the training labels; the same as `actions` without perturbations                                         |
| `states`, `initial_state`          | step, episode       | Isaac Lab's scene state: the arm, and the tray where it moves; not the tiles                                                                             |
| `tile_pose`, `initial_tile_pose`   | step, episode       | every tile's position from the environment's origin and quaternion, (tiles, 7), which `states` lacks                                                     |
| `laid_tiles`                       | episode             | the tiles on the pad, by index in the collection, the target first                                                                                       |
| `target`                           | episode             | the target face's index in `faces()`, which also indexes `env_args["instructions"]`                                                                      |
| `episode`                          | episode             | `(seed, env, episode)`, the layout's random stream                                                                                                       |
| `plan/...`                         | episode             | what the policy drew: Reach's two heights, the tray task's grasp tilt, detour, grasp, hover, speed and scene moves; `recorder.py`'s docstring lists them |
| attr `success`                     | episode             | from the task's `success` termination                                                                                                                    |

The file's `env_args` record `sim_args`, `fps`, `joint_names`, `joint_range`
(for converting the gripper to LeRobot's 0 to 100), `cameras`,
`tile_faces` (each tile's face, in the collection's order),
`instructions`, `num_tiles`, `seed`, `physics`, `start_offset_deg` and
`perturb`; the tray task's also record its target radius, `detour`, `vary`,
the scene moves' ranges and `start_still_steps` (`record.py`'s
`tray_file_args`).

From a file with `tile_pose`, `src/data/isaaclab_to_lerobot.py` also gives
each dataset frame the scene it shows, as `scene.*` features that LeRobot's
policies do not take as input (they read only `observation.*` and
`action`): the joints in radians, the arm's base, the laid-out tiles' poses
and faces, the tray's pose where it moves, the episode's (seed, env,
episode) and its `plan/` draws. A frame is taken before its step's action,
so its scene is the state after the step before. Quaternions are in the
order Isaac Lab gives them, x, y, z, w in `v3.0.0`.

`src/data/export_scene.py` exports an episode's scene and frames, and
`mahjong_lab.scripts.rerender` renders it again on any engine's renderer,
e.g. a PhysX episode on OVRTX; `scripts/analysis/compare_renders.py` compares
the two. On 2026-10-29, a Newton reach episode rendered again on Newton
matched its HDF5 frames to within 0.001 of a level on average, and its
dataset's to within 1.9 (PSNR 38.5 dB), the videos' compression. Episodes
whose arm, `front_cam` or tray moved are not rendered again yet.

`record.py` prints how long building the env took, once, and for each
chunk where the time went: planning, stepping (simulation, rendering,
export) and waiting for the previous conversion. On 2026-10-07 on a RunPod
A40 (PhysX, RTX), 20 episodes per chunk, each chunk then building its own
env:

| Setting                                              | Build env  | Plan         | Step       | Wait for conversion |
| ---------------------------------------------------- | ---------- | ------------ | ---------- | ------------------- |
| N = 1 and 17, 20 envs, descent solved point by point | 15 to 25 s | 471 to 496 s | 37 to 44 s | 0 s                 |
| N = 17, 40 envs, descent solved point by point       | 30 to 34 s | 642 to 656 s | 54 to 55 s | 0 s                 |
| N = 1 and 17, 20 envs, descent solved in a batch     | 17 s       | 41 to 50 s   | 42 to 48 s | 0 s                 |

- Point by point, planning took about 88 %; solved in a batch, planning
  dropped about elevenfold, to about the time of stepping, and a chunk went
  from about 530 s to about 100 s.
- Doubling the envs made stepping only about 1.3 times longer, so more envs
  pay off; planning goes episode after episode, so its time grows with the
  episodes.
- Conversion finishes before the next chunk is recorded, so it is not the
  bottleneck.
- From 1 tile to 17, planning and stepping grow by only a few percent.
- A chunk ends as soon as it has its successful episodes, discarding the
  episodes other envs had already planned; the bigger the chunk, the smaller
  the share discarded.

The local Docker image (Newton, CPU) only checks the pipeline: rendering
dominates on the CPU, so its numbers do not carry over to a GPU.
