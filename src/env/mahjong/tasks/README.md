# Mahjong tasks

English | [繁體中文](README_zh_hant.md)

The three v1 tasks, reach, tray and stand, as the code in this directory
defines them. Isaac Lab finds them through the `isaaclab.tasks` entry point,
which imports [`__init__.py`](__init__.py) and so registers every task ID
below. Where each default value comes from is in
[Parameter sources](../docs/design.md#parameter-sources); how the scripted
policies, recording and acceptance went is in [docs](../docs/).

## Task IDs

| Task  | Task ID                                                                                                                                       | Tiles on the pad            | Faces                               |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- | ----------------------------------- |
| Reach | `Mahjong-Reach{N}-SO101-v1`, N = 1 to 17                                                                                                      | N                           | all 42, two tiles spawned of each   |
| Reach | `Mahjong-Reach7V0Faces-SO101-v1`, `Mahjong-Reach7TwosFaces-SO101-v1`, `Mahjong-Reach5SharedFaces-SO101-v1`, `Mahjong-Reach1RedFaces-SO101-v1` | one of each face of the set | the set's, one tile spawned of each |
| Tray  | `Mahjong-Tray7TwosFaces-SO101-v1`                                                                                                             | 7                           | `twos`, one tile of each            |
| Tray  | `Mahjong-Tray1RedFaces-SO101-v1`                                                                                                              | 1                           | `red`                               |
| Stand | `Mahjong-Stand7TwosFaces-SO101-v1`                                                                                                            | 7                           | `twos`, one tile of each            |

**TODO**: not on `main` yet. These are defined on the unmerged branch
`feat/mahjong-rack`; add them here, with their success, failure and
scene, once it is merged:

- `Mahjong-Stand1RedFaces-SO101-v1`: the stand task with the Red Dragon
  alone.
- `Mahjong-StandRack7TwosFaces-SO101-v1`, `Mahjong-StandRack1RedFaces-SO101-v1`:
  `Put the {name} tile in the rack.`, from the tile on the pad, in
  `tasks/rack/`; with `Mahjong-Rack7TwosFaces-SO101-v1` and
  `Mahjong-Rack1RedFaces-SO101-v1`, which start with the tile already
  standing at the stand spot.

The face sets, `FACE_SETS` in [`reach/spec.py`](reach/spec.py):

| Set      | Faces                                                                         | Why                                                                         |
| -------- | ----------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `v0`     | One, Two and Three Characters, Two Dots, Two Bamboo, Red Dragon, Green Dragon | the seven of v0's ReachRandom, to compare v1 with its results               |
| `twos`   | Two Characters, Two Dots, Two Bamboo, East Wind, Red, Green and White Dragon  | the Two of each numbered suit, East and the three dragons                   |
| `shared` | Two Characters, Two Dots, Two Bamboo, Red Dragon, Green Dragon                | the five `v0` and `twos` share, to compare policies trained on either       |
| `red`    | Red Dragon                                                                    | a single tile, to learn the tray task's motion with the face never in doubt |

## Common to every task

| Item         | Definition                                                                                                                                                                                                                                                                                                                        |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Control      | 30 Hz (`CONTROL_HZ`); the physics steps `PHYSICS_HZ // CONTROL_HZ` times a control step, 7 at `scene_cfg`'s 210 Hz                                                                                                                                                                                                                |
| Action       | absolute joint position targets for the six joints, `shoulder_pan` to `gripper`, unscaled and with no default offset (`config/so101/joint_pos_env_cfg.py`)                                                                                                                                                                        |
| Observations | `policy`: the six joint positions; `images`: `front_cam` and `gripper_cam` RGB, unnormalized, as LeRobot records them; `task`: the target's face, its index into `faces()`                                                                                                                                                        |
| Instruction  | one sentence per environment in `env.extras["instruction"]`, varying only in the face's name; `env.extras["episode"]` holds each environment's (seed, environment, episode)                                                                                                                                                       |
| Rewards      | none: the tasks are for imitation learning                                                                                                                                                                                                                                                                                        |
| Reset        | the arm to its default pose; every tile parked, then the episode's laid on the pad (`lay_out`); with `start_offset_deg` above 0, each joint started off its rest pose by up to that much (`offset_start`)                                                                                                                         |
| Randomness   | each episode draws from its own stream, `episode_rng(seed, environment, episode)`, so a seed lays an episode out alike whatever runs it; the arm's start has a stream of its own                                                                                                                                                  |
| Laying out   | the target first, its face uniform over the task's faces, then its pose; the decoys' faces drawn without replacement from the spawned tiles of the other faces. Every tile lies face up, uniform in position over the pad and in yaw, its four corners on the pad and within the jaw tip's reach; tiles may touch (`min_gap_m` 0) |
| Pushed       | in every task, an episode fails once a corner of a tile's face moves more than 1 mm (`max_corner_shift_m`) from where it was laid; in the tray and stand tasks, the target excepted, as it is picked up                                                                                                                           |
| Time out     | an episode that reaches its time limit ends as `time_out`                                                                                                                                                                                                                                                                         |

## Reach

Point the fixed jaw's tip at the named tile and hold it there
([`reach/`](reach/)).

- **Instruction**: `Point at the {name} tile.`, e.g. `Point at the Two Dots tile.`
- **Time limit**: 10 s.
- **Over a tile**: the tip lies within the tile's face outline and -1 to
  10 mm above the face, along the tile's own +z (`height_band_m`). The lower
  bound lets the tip rest on the face.
- **Success**: over the target for 1 s in a row (30 control steps,
  `dwell_s`), with neither failure below. How fast the joints turn is not
  judged: staying over the face that long is what counts as stopping.
- **Failure**:
  - `pushed`: a corner of any tile's face, the target's included, moved more
    than 1 mm.
  - `wrong_tile`: over another tile for 1 s in a row.
- A scripted policy may set from which step success is judged
  (`judged_from`), so that the dwell counts only after its pushes end.

## Tray

Pick the named tile up off the pad and put it in the tray's pocket
([`tray/`](tray/)).

- **Instruction**: `Pick up the {name} tile and place it in the tray.`
- **Time limit**: 20 s.
- **Terms the judge uses**, every step, in the scene's frame:
  - _in the hand_: the target's center within 11 mm of the grasp point
    (`in_hand_m`, half the tile's width);
  - _held_: within 20 mm of it (`held_m`), for judging a drop, as a learned
    policy may grasp a tile near one end;
  - _lifted_: the target's center has risen 10 mm or more above where it was
    laid (`lift_m`), once in the episode;
  - _let go_: not in the hand, or the gripper joint open 0.12 rad or more
    (`released_rad`), for a seated tile still between the jaws;
  - _in the pocket_: the target's four bottom corners within the pocket's
    outline, give or take 0.5 mm (`POCKET_SLACK_M`);
  - _seated_: in the pocket, its center at the seated height within the
    tolerance, and tilted no more than the maximum.
- **Success**: seated and let go for 1 s in a row, with neither failure
  below.
- **Failure**:
  - `pushed`: a corner of another tile's face moved more than 1 mm; the
    target is not judged, as it is picked up.
  - `dropped`: lifted, then for 1 s in a row neither held nor in the pocket.

The pocket and the seated pose are those of the tray in `layout.json`, which
the code reads: a 39 × 28 mm pocket, a seated tile's center 11.5 mm above
the tray's underside, within 1 mm, and tilted at most 5°. A tray moved per
episode (`tray_pose_range`) is judged in its own frame.

## Stand

Pick the named tile up off the pad and stand it on its end at the stand
spot, glyph upright and facing the arm ([`stand/`](stand/)).

- **Instruction**: `Stand the {name} tile up.`
- **Time limit**: 45 s.
- **Stand spot**: the standing tile's center 0.135 m and 0.170 m from the
  `shoulder_pan` axis along x and y (`spot_from_pan_m`), on the box's base
  board off the pad's +y side.
- **Terms the judge uses**:
  - _in the hand_: the target's center within 11 mm of where either of the
    policy's two grasps holds a tile, the stand grasp's or the tray task's;
  - _lifted_: as in the tray task, 10 mm;
  - _standing_: all of
    - the glyph's up within 10° of vertical (`max_tilt_deg`);
    - the face turned within 20° of the `shoulder_pan` axis, about the
      vertical (`max_face_error_deg`);
    - the center within 20 mm of the spot (`max_position_error_m`);
    - the center within 2 mm of the height a tile standing on its end has
      (`height_tolerance_m`).
- **Success**: standing and out of the hand for 1 s in a row, with neither
  failure below.
- **Failure**:
  - `pushed`: as in the tray task, another tile's corner moved more than
    1 mm.
  - `dropped`: lifted, then for 1 s in a row out of the hand, not standing,
    and outside the stand spot's room (`stand.json`). A tile set down in the
    room, which the scripted policy does to grasp it again, is not dropped;
    one fallen over there runs to the time limit.

## Scene differences

Every task builds on the same scene, `MahjongSceneCfg`, and lays its tiles
out with the reach task's sampler; each adds or changes this:

| Item                          | Reach                                          | Tray                                                                                                                                                                                                                                                                     | Stand                                                                       |
| ----------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| Tray                          | none                                           | spawned (`tray_cfg`), static where `layout.json` puts it, or kinematic and moved per episode with `tray_pose_range`                                                                                                                                                      | none                                                                        |
| Where the target lies         | anywhere on the pad within the jaw tip's reach | within the grasp reach (`grasp.json`), or the nearer `target_radius_m`                                                                                                                                                                                                   | as the tray task's                                                          |
| Room around the tiles         | none                                           | every tile keeps a rectangle clear of the other tiles and the tray: one that holds the arm's colliders as it grasps the tile and the tile as the closing jaws slide it, by distance from the pan axis, grown by 5 mm (`keep_out_margin_m`)                               | as the tray task's, kept clear of the stand spot's room instead of the tray |
| Randomization, off by default | the arm's start (`start_offset_deg`)           | the arm's start; the arm's base (`arm_pose_range`); the tray (`tray_pose_range`, with `tray_spread_m` growing the rooms to match); `front_cam`, shifted along and turned about each axis (`front_cam_jitter`); and room for a varying policy's grasps (`grasp_spread_m`) | the arm's start                                                             |
| Time limit                    | 10 s                                           | 20 s                                                                                                                                                                                                                                                                     | 45 s                                                                        |

## Files

Each task's directory is laid out alike; the files that need Isaac Lab are
marked.

| File             | Contents                                                                                                    |
| ---------------- | ----------------------------------------------------------------------------------------------------------- |
| `spec.py`        | what the task asks and its thresholds; `reach/spec.py` also holds `CONTROL_HZ`, `MAX_TILES` and `FACE_SETS` |
| `instruction.py` | the instruction sentence                                                                                    |
| `sampling.py`    | how an episode lays its tiles out; `reach/sampling.py` holds the sampler the others configure               |
| `success.py`     | the judge, one control step at a time, batched over environments                                            |
| `tray/pose.py`   | where each environment's tray stands, moved or not (Isaac Lab)                                              |
| `*_env_cfg.py`   | the task's Isaac Lab config: scene, observations, events, terminations (Isaac Lab)                          |
| `mdp/`           | the reset events and the terminations that call the judge (Isaac Lab)                                       |
| `config/so101/`  | the actions for the SO-101 and the registered task IDs (Isaac Lab)                                          |

`spec.py`, `instruction.py`, `sampling.py` and `success.py` import no
simulator, so they run and are tested in the uv environment too
(`tests/test_mahjong_isolation.py`).
