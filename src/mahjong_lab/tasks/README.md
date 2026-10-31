# Mahjong tasks

English | [繁體中文](README_zh_hant.md)

The v1 tasks, reach, tray, stand and rack, as the code in this directory
defines them. Isaac Lab finds them through the `isaaclab.tasks` entry point,
which imports [`__init__.py`](__init__.py) and so registers every task ID
below. Where each default value comes from is in
[Parameter sources](../docs/design.md#parameter-sources); how the scripted
policies, recording and acceptance went is in [docs](../docs/).

## Task IDs

| Task      | Task ID                                | Tiles on the pad | Faces                    |
| --------- | -------------------------------------- | ---------------- | ------------------------ |
| Reach     | `Mahjong-Reach7TwosFaces-SO101-v1`     | 7                | `twos`, one tile of each |
| Reach     | `Mahjong-Reach1RedFaces-SO101-v1`      | 1                | `red`                    |
| Tray      | `Mahjong-Tray7TwosFaces-SO101-v1`      | 7                | `twos`, one tile of each |
| Tray      | `Mahjong-Tray1RedFaces-SO101-v1`       | 1                | `red`                    |
| Stand     | `Mahjong-Stand7TwosFaces-SO101-v1`     | 7                | `twos`, one tile of each |
| Stand     | `Mahjong-Stand1RedFaces-SO101-v1`      | 1                | `red`                    |
| StandRack | `Mahjong-StandRack7TwosFaces-SO101-v1` | 7                | `twos`, one tile of each |
| StandRack | `Mahjong-StandRack1RedFaces-SO101-v1`  | 1                | `red`                    |
| Rack      | `Mahjong-Rack7TwosFaces-SO101-v1`      | 7                | `twos`, one tile of each |
| Rack      | `Mahjong-Rack1RedFaces-SO101-v1`       | 1                | `red`                    |

The datasets recorded on these tasks and the models trained on them are
listed in
[experiments/mahjong](../../../experiments/mahjong/README.md#datasets-and-models-by-task).

The face sets, `FACE_SETS` in [`common/spec.py`](common/spec.py), that new
data is recorded on:

| Set    | Faces                                                                        | Why                                                                         |
| ------ | ---------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `twos` | Two Characters, Two Dots, Two Bamboo, East Wind, Red, Green and White Dragon | the Two of each numbered suit, East and the three dragons                   |
| `red`  | Red Dragon                                                                   | a single tile, to learn the tray task's motion with the face never in doubt |

The `twos` faces as the tiles print them, from `assets/objects/mahjong/textures/`;
`red` is the Red Dragon among them. The artwork is CC BY-SA 4.0
([attribution](../../../assets/objects/mahjong/ARTWORK_NOTICE.md)).

| Two Characters                                                                                        | Two Dots                                                                                  | Two Bamboo                                                                                    | East Wind                                                                                     | Red Dragon                                                                                      | Green Dragon                                                                                        | White Dragon                                                                                        |
| ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| <img src="../../../assets/objects/mahjong/textures/characters_2.png" alt="Two Characters" width="56"> | <img src="../../../assets/objects/mahjong/textures/dots_2.png" alt="Two Dots" width="56"> | <img src="../../../assets/objects/mahjong/textures/bamboo_2.png" alt="Two Bamboo" width="56"> | <img src="../../../assets/objects/mahjong/textures/wind_east.png" alt="East Wind" width="56"> | <img src="../../../assets/objects/mahjong/textures/dragon_red.png" alt="Red Dragon" width="56"> | <img src="../../../assets/objects/mahjong/textures/dragon_green.png" alt="Green Dragon" width="56"> | <img src="../../../assets/objects/mahjong/textures/dragon_white.png" alt="White Dragon" width="56"> |

## Common to every task

| Item         | Definition                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Control      | 30 Hz (`CONTROL_HZ`); the physics steps `PHYSICS_HZ // CONTROL_HZ` times a control step, 7 at `scene_cfg`'s 210 Hz                                                                                                                                                                                                                                                                                                                                                                                                |
| Action       | absolute joint position targets for the six joints, `shoulder_pan` to `gripper`, unscaled and with no default offset (`config/so101/joint_pos_env_cfg.py`)                                                                                                                                                                                                                                                                                                                                                        |
| Observations | `policy`: the six joint positions; `images`: `front_cam` and `gripper_cam` RGB, unnormalized, as LeRobot records them; `task`: the target's face, its index into `faces()`                                                                                                                                                                                                                                                                                                                                        |
| Instruction  | one sentence per environment in `env.extras["instruction"]`, varying only in the face's name; `env.extras["episode"]` holds each environment's (seed, environment, episode)                                                                                                                                                                                                                                                                                                                                       |
| Rewards      | none: the tasks are for imitation learning                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Reset        | the arm to its default pose; every tile parked, then the episode's laid on the pad (`lay_out`); with `start_offset_deg` above 0, each joint started off its rest pose by up to that much (`offset_start`)                                                                                                                                                                                                                                                                                                         |
| Randomness   | each episode draws from its own stream, `episode_rng(seed, environment, episode)`, so a seed lays an episode out alike whatever runs it; the arm's start has a stream of its own. The tray task's scene moves (`arm_pose_range`, `front_cam_jitter`, `tray_pose_range`) draw from torch's global generator instead, which Isaac Lab seeds with the env's seed: they repeat for the same seed, number of environments and order of resets, not episode by episode; each episode's draws are recorded under `plan/` |
| Laying out   | the target first, its face uniform over the task's faces, then its pose; the decoys' faces drawn without replacement from the spawned tiles of the other faces. Every tile lies face up, uniform in position over the pad and in yaw, its four corners on the pad and within reach (each task says how far); tiles may touch (`min_gap_m` 0)                                                                                                                                                                      |
| Pushed       | in every task, an episode fails once a corner of a tile's face moves more than 1 mm (`max_corner_shift_m`) from where it was laid; in the tray and stand tasks, the target excepted, as it is picked up                                                                                                                                                                                                                                                                                                           |
| Time out     | an episode that reaches its time limit ends as `time_out`                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

## Reach

Point the fixed jaw's tip at the named tile and hold it there
([`reach/`](reach/)).

<img src="../../../assets/media/mahjong_v1_reach07_twos.webp" alt="The arm points at the East Wind tile among seven tiles, through front_cam and gripper_cam" width="480">

A scripted demonstration of `Mahjong-Reach7TwosFaces-SO101-v1`, episode 0 of
`tc-huang-mahjong/mahjong_v1_reach07_twos_ovphysx_perturb_off5_mirabilis-mac`:
`front_cam` on the left, `gripper_cam` on the right, in real time.

| Setup                 | Definition                                                      |
| --------------------- | --------------------------------------------------------------- |
| Instruction           | `Point at the {name} tile.`, e.g. `Point at the Two Dots tile.` |
| Time limit            | 10 s                                                            |
| Scene                 | the shared scene, `MahjongSceneCfg`, with no tray               |
| Where the target lies | anywhere on the pad within the jaw tip's reach (`reach.json`)   |
| Room around the tiles | none: tiles may touch                                           |
| Randomization         | the arm's start (`start_offset_deg`), off by default            |

| Judging      | Condition                                                                                                                                | Parameter            |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| over a tile  | the tip within the tile's face outline and -1 to 10 mm above the face, along the tile's own +z; the lower bound lets it rest on the face | `height_band_m`      |
| `success`    | over the target for 1 s in a row (30 control steps), from `judged_from` on, with no failure; joint speeds are not judged                 | `dwell_s`            |
| `pushed`     | a corner of any tile's face, the target's included, moved more than 1 mm from where it was laid                                          | `max_corner_shift_m` |
| `wrong_tile` | over another tile for 1 s in a row                                                                                                       | `dwell_s`            |
| `time_out`   | 10 s without any of the above                                                                                                            | `episode_length_s`   |

`judged_from` is the episode's first step unless a scripted policy sets it,
so that the dwell counts only after its pushes end.

## Tray

Pick the named tile up off the pad and put it in the tray's pocket
([`tray/`](tray/)).

| `Mahjong-Tray1RedFaces-SO101-v1`                                                                                                                                           | `Mahjong-Tray7TwosFaces-SO101-v1`                                                                                                                                                             |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="../../../assets/media/mahjong_v1_tray01_red.webp" alt="The arm picks up the Red Dragon and seats it in the tray, through front_cam and gripper_cam" width="480"> | <img src="../../../assets/media/mahjong_v1_tray07_twos.webp" alt="The arm picks the White Dragon out of seven tiles and seats it in the tray, through front_cam and gripper_cam" width="480"> |

Scripted demonstrations, episode 0 of the `tray01_red` and `tray07_twos`
datasets of the [collection](https://huggingface.co/collections/tc-huang-mahjong/mahjong-v1-sim-demonstrations):
`front_cam` on the left, `gripper_cam` on the right, in real time; the tray is
at the top right of `front_cam`.

| The tray, empty                                                                                               | The Red Dragon seated in its pocket                                                                               |
| ------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| <img src="../../../assets/media/mahjong_v1_tray_empty.webp" alt="The tray with its empty pocket" width="320"> | <img src="../../../assets/media/mahjong_v1_tray_seated.webp" alt="The Red Dragon seated in the tray" width="320"> |

Rendered from `front_cam`'s side by Isaac Lab with Newton's renderer, the
tile written into the pocket and left to settle.

| Setup                 | Definition                                                                                                                                                                                                                                 |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Instruction           | `Pick up the {name} tile and place it in the tray.`                                                                                                                                                                                        |
| Time limit            | 20 s                                                                                                                                                                                                                                       |
| Scene                 | the shared scene plus the tray (`tray_cfg`): static where `layout.json` puts it, or kinematic and moved per episode with `tray_pose_range`                                                                                                 |
| Where the target lies | within the grasp reach (`grasp.json`), or the nearer `target_radius_m`                                                                                                                                                                     |
| Room around the tiles | every tile keeps a rectangle clear of the other tiles and the tray: one that holds the arm's colliders as it grasps the tile and the tile as the closing jaws slide it, by distance from the pan axis, grown by 5 mm (`keep_out_margin_m`) |

| Randomization, all off by default | What it moves                                             |
| --------------------------------- | --------------------------------------------------------- |
| `start_offset_deg`                | the arm's start                                           |
| `arm_pose_range`                  | the arm's base                                            |
| `tray_pose_range`                 | the tray, with `tray_spread_m` growing the rooms to match |
| `front_cam_jitter`                | `front_cam`, shifted along and turned about each axis     |
| `grasp_spread_m`                  | nothing; it grows the rooms for a varying policy's grasps |

| Judging       | Condition                                                                                          | Parameter                                   |
| ------------- | -------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| in the hand   | the target's center within 11 mm of the grasp point, half the tile's width                         | `in_hand_m`                                 |
| held          | within 20 mm of it, for judging a drop, as a learned policy may grasp a tile near one end          | `held_m`                                    |
| lifted        | the target's center risen 10 mm or more above where it was laid, once in the episode               | `lift_m`                                    |
| let go        | not in the hand, or the gripper joint open 0.12 rad or more                                        | `released_rad`                              |
| in the pocket | the target's four bottom corners within the pocket's 39 × 28 mm outline, give or take 0.5 mm       | `POCKET_SLACK_M`; the pocket, `layout.json` |
| seated        | in the pocket, its center 11.5 mm above the tray's underside within 1 mm, and tilted at most 5°    | the tray in `layout.json`                   |
| `success`     | seated and let go for 1 s in a row, with no failure                                                | `dwell_s`                                   |
| `pushed`      | a corner of another tile's face moved more than 1 mm; the target is not judged, as it is picked up | `max_corner_shift_m`                        |
| `dropped`     | lifted, then for 1 s in a row neither held nor in the pocket                                       | `dwell_s`                                   |
| `time_out`    | 20 s without any of the above                                                                      | `episode_length_s`                          |

A tray moved per episode is judged in its own frame.

On Newton MuJoCo-Warp a tile the jaws touch while it rests in the pocket
sinks through the tray, so the place fails there whatever the policy does.
To check the scripted policy there, [`run_tray`](../scripts/run_tray.py)
turns on `--pick-only` by itself on Newton, which judges the lifts alone
(`--no-pick-only` turns it off, to see the place fail): every tile picked up,
risen and held within `held_m` (20 mm) of the grasp point. The tile slides in
the jaws on Newton, so this is looser than the 11 mm of "in the hand".

## Stand

Pick the named tile up off the pad and stand it on its end at the stand
spot, facing the arm, on either end: the glyph up or down
(`either_end_up`, on by default; [`stand/`](stand/)).

| Setup                 | Definition                                                                                                                                                   |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Instruction           | `Stand the {name} tile up.`                                                                                                                                  |
| Time limit            | 45 s                                                                                                                                                         |
| Scene                 | the shared scene, with no tray                                                                                                                               |
| Stand spot            | the standing tile's center 0.135 m and 0.170 m from the `shoulder_pan` axis along x and y, on the box's base board off the pad's +y side (`spot_from_pan_m`) |
| Where the target lies | as in the tray task: within the grasp reach, or the nearer `target_radius_m`                                                                                 |
| Room around the tiles | as in the tray task, kept clear of the stand spot's room (`stand.json`) instead of the tray                                                                  |
| Randomization         | the arm's start (`start_offset_deg`), off by default                                                                                                         |

| Judging           | Condition                                                                                                                  | Parameter                       |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| in the hand       | the target's center within 11 mm of where either of the policy's grasps holds a tile, the stand grasp's or the tray task's | `in_hand_m`                     |
| lifted            | as in the tray task, 10 mm                                                                                                 | `lift_m`                        |
| standing: tilt    | the glyph's up, or with `either_end_up` its down, within 10° of vertical                                                   | `max_tilt_deg`, `either_end_up` |
| standing: heading | the face turned within 20° of the `shoulder_pan` axis, about the vertical                                                  | `max_face_error_deg`            |
| standing: place   | the center within 20 mm of the stand spot                                                                                  | `max_position_error_m`          |
| standing: height  | the center within 2 mm of the height a tile standing on its end has                                                        | `height_tolerance_m`            |
| `success`         | all four standing conditions and out of the hand, for 1 s in a row, with no failure                                        | `dwell_s`                       |
| `pushed`          | as in the tray task: another tile's corner moved more than 1 mm                                                            | `max_corner_shift_m`            |
| `dropped`         | lifted, then for 1 s in a row out of the hand, not standing, and outside the stand spot's room                             | `dwell_s`, `stand.json`         |
| `time_out`        | 45 s without any of the above                                                                                              | `episode_length_s`              |

A tile set down in the stand spot's room, which the scripted policy does to
grasp it again, is not dropped; one fallen over there runs to the time
limit.

## Rack

Stand the named tile up at the stand spot as the stand task does, then take
it from above and put it in the rack's slot against the stop, its face
toward `front_cam`, on either end as the stand task allows
([`rack/`](rack/)). A StandRack task starts with the tiles laid on the pad;
a Rack task starts where the stand task ends, the target already standing
at the spot.

| Setup                 | Definition                                                                                                                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Instruction           | `Put the {name} tile in the rack.`                                                                                                                                                                |
| Time limit            | 70 s for StandRack; 25 s for Rack                                                                                                                                                                 |
| Scene                 | the shared scene with the 7-slot rack (`rack.usda`) off the pad's -y side, turned so a tile leaning on its back wall faces `front_cam`, and no tray                                               |
| Where the target lies | StandRack: as in the stand task. Rack: standing at the stand spot, its center up to 5 mm off along x and y and its face up to 10° off the `shoulder_pan` axis (`start_offset_m`, `start_yaw_deg`) |
| Room around the tiles | as in the stand task                                                                                                                                                                              |
| Randomization         | the arm's start (`start_offset_deg`), off by default                                                                                                                                              |

| Judging         | Condition                                                                                                                                       | Parameter                             |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| in the hand     | the target's center within 11 mm of where any of the policy's grasps holds a tile: the stand grasp's, the tray task's, or the rack's from above | `in_hand_m`, `rack.json`              |
| let go          | out of the hand, or the jaws open past `released_rad`                                                                                           | `rack.json`                           |
| seated: across  | the center between the groove's walls, 0.5 mm slack                                                                                             | `groove_slack_m`                      |
| seated: height  | the center within 1.5 mm of resting on the groove's floor                                                                                       | `seat_height_tolerance_m`             |
| seated: lean    | leaning back with the floor's slope within 4°, the glyph's up or, with `either_end_up`, its down                                                | `max_lean_error_deg`, `either_end_up` |
| seated: heading | the face square to the rack's lip within 10°, toward `front_cam`                                                                                | `max_face_yaw_error_deg`              |
| seated: stop    | the tile's side 1 mm past to 2 mm short of the stop's face                                                                                      | `min_stop_gap_m`, `max_stop_gap_m`    |
| `success`       | seated and let go, for 1 s in a row, with no failure                                                                                            | `dwell_s`                             |
| `pushed`        | as in the stand task                                                                                                                            | `max_corner_shift_m`                  |
| `dropped`       | lifted, then for 1 s in a row out of the hand, neither standing at the spot nor inside the stand spot's or the rack's room                      | `dwell_s`, `stand.json`, `rack.json`  |
| `time_out`      | the time limit without any of the above                                                                                                         | `episode_length_s`                    |

## Other registered tasks

Registered as well and judged as [Reach](#reach) is, but not what new data
is recorded on; the face sets `v0` and `shared` are kept only to rerun
earlier results.

| Task ID                                  | Tiles on the pad | Faces                                                                                                                        |
| ---------------------------------------- | ---------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `Mahjong-Reach{N}-SO101-v1`, N = 1 to 17 | N                | all 42, two tiles spawned of each                                                                                            |
| `Mahjong-Reach7V0Faces-SO101-v1`         | 7                | `v0`: One, Two and Three Characters, Two Dots, Two Bamboo, Red Dragon, Green Dragon; the seven of v0's ReachRandom           |
| `Mahjong-Reach5SharedFaces-SO101-v1`     | 5                | `shared`: Two Characters, Two Dots, Two Bamboo, Red Dragon, Green Dragon; the five `v0` and `twos` share, to compare the two |

## Files

What the tasks share is in [`common/`](common/); `reach/`, `tray/` and
`stand/` import from it and never from each other. `rack/` is the one that
does: a StandRack episode is a stand episode first, so it builds on
`stand/`'s spec, layout and judge, as its scripted policy builds on the
stand's. The files that need
Isaac Lab are marked.

| `common/`         | Contents                                                                                                                                                                            |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `spec.py`         | `CONTROL_HZ`, `MAX_TILES` and `FACE_SETS`                                                                                                                                           |
| `sampling.py`     | how an episode lays its tiles out, which each task's `sampling.py` configures; the room a picking task keeps around each tile, `grasp_rooms`, and its target radius, `grasp_radius` |
| `success.py`      | `face_corners`, and `tiles_pushed`, the push every judge fails an episode on                                                                                                        |
| `mdp/`            | the reset every task shares, `lay_out` and the arm's start; and what the terminations read of the scene (Isaac Lab)                                                                 |
| `registration.py` | each variant's gymnasium ID and config class name, from its (tiles, face set), and registering them                                                                                 |
| `scene_cfg.py`    | the v1 scene in Isaac Lab and the physics presets it runs on (Isaac Lab)                                                                                                            |
| `env_cfg.py`      | `TaskEnvCfg`, which every task's config extends: the SO-101's actions, the observations, no rewards, the tiles and the rates (Isaac Lab)                                            |

Each task's directory is laid out alike:

| File                | Contents                                                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `spec.py`           | what the task asks and its thresholds                                                                                    |
| `instruction.py`    | the instruction sentence                                                                                                 |
| `sampling.py`       | how the task lays its tiles out, configuring `common/sampling.py`                                                        |
| `success.py`        | the judge, one control step at a time, batched over environments                                                         |
| `tray/pose.py`      | where each environment's tray stands, moved or not (Isaac Lab)                                                           |
| `tray/variation.py` | the tray task's scene moves, `TrayVariation`; the flags that set them are `scripts/variation_args.py`'s                  |
| `*_env_cfg.py`      | the task's Isaac Lab config: scene, events, terminations (Isaac Lab)                                                     |
| `mdp/`              | the task's `lay_out`, and the terminations that call the judge (Isaac Lab)                                               |
| `config/so101/`     | the task's variants, `TASKS`, registered with gymnasium by `common/registration.py`, and a config class each (Isaac Lab) |

`spec.py`, `instruction.py`, `sampling.py` and `success.py`, in `common/` and
in each task, import no simulator, so they run and are tested in the uv
environment too (`tests/test_mahjong_isolation.py`).
