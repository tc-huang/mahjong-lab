# Reach task and scene

English | [繁體中文](reach_zh_hant.md) · [Mahjong simulation environment v1](../README.md)

## Task

| Item         | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task ID      | `Mahjong-Reach{N}-SO101-v1`, N being the number of tiles on the pad, one ID registered per N                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Face sets    | each set in `spec.FACE_SETS` registers a task of its own that lays out only that set's faces, one tile each, with the target drawn uniformly among them. `v0`: v0 ReachRandom's 1, 2 and 3 of characters, 2 of dots, 2 of bamboo, red dragon and green dragon, task `Mahjong-Reach7V0Faces-SO101-v1`, for comparison with v0's results. `twos`: the 2 of characters, dots and bamboo, east wind and the red, green and white dragons, every suit as a two and no flowers or seasons, 5 tiles shared with v0, task `Mahjong-Reach7TwosFaces-SO101-v1`. `shared`: the 2 of characters, dots and bamboo and the red and green dragons that v0 and twos share, task `Mahjong-Reach5SharedFaces-SO101-v1`, to compare models trained on either data on faces both have seen. `record.py` and `serve.py` choose with `--faces v0`, `--faces twos` or `--faces shared`, and the datasets go in `reach07_v0` and `reach07_twos` |
| Range of N   | 1 to 17: the tiles in a winning hand of Taiwanese mahjong (five sets and a pair), which is also the dealer's starting hand                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Goal         | the tip of the gripper's fixed jaw stops over the face of the tile the instruction names                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Instruction  | `Point at the {name} tile.`, such as "Point at the Two Dots tile."                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Time limit   | 10 s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Control rate | 30 Hz, LeRobot 0.6.1's default fps for recording and running policies; physics at 210 Hz, decimation 7                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Action       | absolute position targets for the six joints, `shoulder_pan` to `gripper` in order                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Start pose   | every episode starts at the rest pose: `shoulder_pan` to `gripper` at 0°, -90°, 90°, 0°, 0° and 0°, with the upper arm tilted back, the forearm folded above it and the wrist and gripper facing forward. With `ReachEnvCfg.start_offset_deg` above 0, each joint starts up to that far from the rest pose, drawn uniformly within its range (`mdp.offset_start`) from the episode's own random stream, which leaves the layout's and the policy's random draws alone                                                                                                                                                                                                                                                                                                                                                                                                                                                   |

### Success and failure

Every step checks the following.

| Condition     | Contents                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Judged point  | the tip of the gripper's fixed jaw: the lowest vertex of the fixed jaw's printed part's mesh along the gripper's -z, which `build_scene.py` writes into `layout.json`                                                                                                                                                                                                                                                                   |
| Horizontal    | the tip's projection falls within the target tile's 22 × 29 mm face, in the tile's own frame, with no inset                                                                                                                                                                                                                                                                                                                             |
| Height        | the tip is -1 to 10 mm above the face, along the tile's own +Z; the -1 mm allows for the physics engine's slight penetration on contact                                                                                                                                                                                                                                                                                                 |
| Holding still | joint speeds are not checked on their own: the tip staying within the face and height range for 1 s in a row counts as holding still. Since 2026-10-08; before then all six joints (gripper included) had to stay under 0.046 rad/s (one encoder count per control step), which pi0.5, switching action chunks every 10 steps and jittering its joints at 0.2 to 0.8 rad/s while hovering, could not pass even with the tip on the face |
| Dwell         | the horizontal and height conditions hold together for 1 s in a row, counted in control steps (30), for success                                                                                                                                                                                                                                                                                                                         |
| Judged from   | from the episode's start by default. When the scripted policy pushes the arm off ([Hover perturbations](../docs/scripted_policy.md#hover-perturbations)), success waits for the push to end: the whole 1 s dwell falls after it, with `bridge.replan` writing that step into `lay_out.judged_from`. Pushing and the wrong tile are judged every step as usual                                                                           |
| Pushed        | any tile on the pad whose face's four corners move more than 1 mm fails the episode at once; tiles resting on the top panel do not count                                                                                                                                                                                                                                                                                                |
| Wrong tile    | meeting the horizontal and height conditions on another tile's face for 1 s in a row fails                                                                                                                                                                                                                                                                                                                                              |
| Time out      | neither success nor failure within 10 s                                                                                                                                                                                                                                                                                                                                                                                                 |
| Both at once  | success in the same step as a push or a wrong tile counts as failure                                                                                                                                                                                                                                                                                                                                                                    |

Displacement counts from where the tile was laid: the 0.05 to 0.11 mm a tile
moves as it settles (measured at stage 9) falls within the 1 mm, so there is
no wait for it to settle. The face's four corners are watched rather than
its center alone, so a tile knocked at one corner and turning in place counts
as pushed too.

### Layout

Each episode is drawn in the env's reset event, so every runner (the
scripted policy, evaluation, RL later) gets the same distribution of
episodes.

| Item           | Decision                                                                                                                                                                                                                                                                                                            |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Target face    | one of the 42, drawn uniformly each episode                                                                                                                                                                                                                                                                         |
| Repeated faces | the target face appears once on the pad; distractors may repeat, but within a physical set's counts (4 of a regular tile, 1 of each flower and season) and the tiles spawned                                                                                                                                        |
| No overlap     | judged by the tiles' 22 × 29 mm outlines after rotation (shapely), with a minimum gap of 0 mm; none of the 68 episodes of the stage 11 acceptance pushed a tile                                                                                                                                                     |
| On the pad     | all four corners of a tile are on the pad                                                                                                                                                                                                                                                                           |
| Reachable      | all four corners of a tile are within the radius in `reach.json` (0.3196 m) of the shoulder_pan axis. `tools/check_reach.py` measured that every 1 mm grid point of the pad within that radius can be reached (at the face's height, with the gripper no lower than the tip); remeasure when the pad or arm changes |
| Orientation    | face up, with yaw uniform over 360°                                                                                                                                                                                                                                                                                 |
| Order          | the target tile and its place are drawn first, then the distractors one by one, so a seed puts the same target face in the same place whatever N is                                                                                                                                                                 |
| Seed           | each episode's random stream is numpy's `SeedSequence` of (base seed, env index, episode number), written into `extras`; training uses 0 to 999,999 and evaluation starts at 1,000,000; without a base seed it is 0                                                                                                 |

### Tile names

The names follow the World Mahjong Organization's _Mahjong Competition
Rules_. The asset IDs already match them and stay as they are.

| Tiles      | Asset ID               | Name in the instruction                                                 |
| ---------- | ---------------------- | ----------------------------------------------------------------------- |
| Characters | `characters_1` to `_9` | One Character, Two Characters, …, Nine Characters                       |
| Dots       | `dots_1` to `_9`       | One Dot, Two Dots, …, Nine Dots                                         |
| Bamboo     | `bamboo_1` to `_9`     | One Bamboo, Two Bamboo, …, Nine Bamboo                                  |
| Winds      | `wind_*`               | East Wind, South Wind, West Wind, North Wind                            |
| Dragons    | `dragon_*`             | Red Dragon, Green Dragon, White Dragon                                  |
| Flowers    | `flower_*`             | Plum, Orchid, Chrysanthemum, Bamboo Flower (apart from the bamboo suit) |
| Seasons    | `season_*`             | Spring, Summer, Autumn, Winter                                          |

Numbers are spelled out: PaliGemma's and SmolVLM2's tokenizers take "Two" as
one token, while "2" splits into two. A whole sentence is 7 to 10 tokens,
well within SmolVLA's limit of 48 and pi0.5's of 200 (about 132 with the
state).

### Observations

| Group    | Contents                                                                                                                                                                |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `policy` | the six joint angles                                                                                                                                                    |
| `images` | `front_cam` and `gripper_cam`, RGB, 640 × 480, the cameras' uint8 as LeRobot records it, leaving normalization to the policy; `top_cam` joins once its place is settled |
| `task`   | the target face's index in the order of `faces()`, 0 to 41                                                                                                              |
| `extras` | `instruction` (each env's instruction string) and `episode` (each env's base seed, env index and episode number)                                                        |

Gym observations cannot hold strings, so the instruction goes in `extras`.
Success and each failure are termination terms (`success`, `pushed`,
`wrong_tile`, `time_out`), looked up through `termination_manager`.

## Scene

| Item                     | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Light box, pad           | the light box's dimensions are the real ones; there is no base, and the light box's bottom panel sits at z = 0 (the real one stands on a table; v0's 60 cm base had no basis); the top panel has a collider too, so tiles can rest on it                                                                                                                                                                                                   |
| Pad position             | its center 0.23 m in front of the shoulder_pan axis (v0 had 0.2324 m, a little farther); v0's tray still fits between the arm and the pad, with the reserved area recorded as `tray_zone` in `layout.json`                                                                                                                                                                                                                                 |
| Room light               | none; only the tube light in the light box                                                                                                                                                                                                                                                                                                                                                                                                 |
| `front_cam`              | a Logitech C920 on the pad's center line, beyond the far side of the pad, facing the arm; see [Framing front_cam](#framing-front_cam). It replaced `side_cam`, which kept v0's position, on 2026-10-08. It keeps v0's calibration, and is a camera only, with no camera model or stand. Where the real stand is, the simulation is empty, so the scripted policy has to keep clear of it by itself                                         |
| `top_cam`                | a Logitech C910, to be calibrated, its place to be discussed                                                                                                                                                                                                                                                                                                                                                                               |
| `gripper_cam`            | as in v0; it moves with the arm, so its pose is updated before each render                                                                                                                                                                                                                                                                                                                                                                 |
| Tiles                    | all 42 faces get USD for Isaac Lab, wrapped as one asset with `RigidObjectCollectionCfg`                                                                                                                                                                                                                                                                                                                                                   |
| Tiles spawned per face   | a variable, 2 by default; flowers and seasons have only 1, so each env has 34 × 2 + 8 = 76 tiles                                                                                                                                                                                                                                                                                                                                           |
| Unused tiles             | laid out on the light box's top panel in a 12 × 12 grid 4 cm apart, room enough for all 144 tiles; the cameras are all below the top panel, and the arm cannot reach it                                                                                                                                                                                                                                                                    |
| Friction                 | neither the tiles nor the jaws have a friction material of their own, so they take the simulator's defaults: 0.5 static and kinetic on PhysX, μ = 1.0 on Newton MuJoCo-Warp. The earlier values (0.5 / 0.4 for tiles, 0.25 / 0.2 for jaws) were unmeasured placeholders; the shared assets keep them, and v1's tile and arm wrappers unbind them                                                                                           |
| Tile contact parameters  | Newton MuJoCo-Warp only: the tiles' colliders get `mjc:solref` (0.01, 1.0) and `mjc:condim` 4, and PhysX does not read `mjc:*`. Under MuJoCo's defaults, a standing tile with a little rocking never settles and slowly turns about the vertical axis; see [Tile contact parameters](#tile-contact-parameters)                                                                                                                             |
| The arm's marker spheres | the upstream asset puts a 5 mm sphere at the base frame and the gripper frame (`baseframe`, `gripperframe`), with purpose guide, not collider. RTX does not draw guides, but Newton's renderer does, and `gripperframe` shows in both cameras, while the real arm has no such thing; the arm wrapper disables both. It is not the success check's tip either: in the gripper frame it sits 21.9 mm toward the moving jaw and 6.6 mm higher |

The two physics engines' default friction differs by a factor of two, so the
same push can end differently; acceptance records them apart.

The 76 tiles come to about 860,000 triangles, more than twice the arm's, most
of them resting on the top panel. MuJoCo-Warp's `njmax` and `nconmax` are
raised as measured; see [Parameter sources](../docs/design.md#parameter-sources). For
performance see [Acceptance results](../docs/implementation.md#acceptance-results): rendering the
cameras takes most of the time on the CPU, and the number of tiles per face
waits until the GPU has been measured.

### Framing front_cam

The target is drawn uniformly from 42 faces, so the policy has to tell the 1
to 9 of characters, the flowers and the seasons apart from a third-person
camera. pi0 and pi0.5 shrink 640 × 480 to 224 × 168 and pad it to 224 × 224,
and the pixels left on a face decide whether it can be read. v0's record
([checking the faces by eye in experiments/mahjong](../../../../experiments/mahjong/README.md#checking-the-faces-by-eye))
showed that at 224, `side_cam` could not be relied on for the strokes of the
characters, and cropping to the pad made most of them readable.

`front_cam` is framed by the owner's priorities:

1. The whole pad is in view.
2. Only the light box's bottom panel is in view, not its edges or walls: the
   lines of sight through the frame's four corners all land on the bottom
   panel.
3. The bottom of the frame shows a little of the bottom panel beyond the pad,
   so the black and white boundary is in view.
4. The real stand fits: its base (7 cm square, the post 3.1 cm behind the
   lens) does not sit on the pad, the arm cannot hit the stand, and the lens
   is no higher than 35 cm.
5. Within the above, the larger the faces, the better.

The result puts the lens at (0.374, 0, 0.31) m from the shoulder_pan axis,
looking at (0.216, 0, 0) m: 3.9 cm beyond the far edge of the pad, 31 cm
above the bottom panel, looking 63° down. The lower the lens, the larger the
faces, and 31 cm is the lowest height that still fits the whole pad. The
lens was first 9 mm beyond the far edge of the pad (68.5° down, median face
19.9 px), but with the target at the middle of the pad's far edge the wrist
camera mount went 3.3 mm into the stand's post, so the whole setup moved
back 3 cm; see [To be measured](../docs/scripted_policy.md#to-be-measured). The pixels on a face's
short side in pi0's 224 input, estimated by pinhole projection over random
tiles (uniform in position and yaw) within the pad's reachable area:

| Camera                                     | Median | 5th percentile | Pad   | Arm                                                                                                      |
| ------------------------------------------ | ------ | -------------- | ----- | -------------------------------------------------------------------------------------------------------- |
| `front_cam`                                | 18.3   | 13.6           | whole | from the wrist down only                                                                                 |
| `side_cam` (v0's position)                 | 14.5   | 9.4            | whole | one corner only                                                                                          |
| Facing the arm, with the whole arm in view | 8.9    | 6.4            | whole | all of it; the lens would sit 0.13 m outside the back wall, and the stand would not fit in the light box |

- The projection estimate was first checked with `side_cam` against v0's
  measured face bounding boxes (median 19.5, 27.3 px cropped, against about
  20 and 28 px measured).
- The pad's two corners nearest the lens are only about 5 px from the
  frame's left and right edges, and the bottom panel along the bottom edge is
  about 17 px (0.7 cm). Placing the real camera slightly off could cut the
  pad's corners, so check it with the [camera comparison](../docs/implementation.md#open-questions)
  once placed.
- The cost: when the arm reaches toward the lens, the forearm, wrist and
  wrist camera hide about a third of the middle of the pad; at rest only the
  gripper's tip shows.
- Checked in a local Newton render (`outputs/front_cam_check/opposite_clean/`,
  not under version control).

### Tile contact parameters

Found on 2026-10-12 while porting the stand task: under MuJoCo's default
contact parameters, a standing tile (on one 22 × 17 mm end) with the
slightest rocking never settles, its height jumping between 0 and -2 mm, and
it slowly turns about the vertical axis. The arm always leaves a tile rocking
a little when it lets go; tiles lying flat are unaffected. So the tiles'
colliders get two MuJoCo contact parameters, written into
`tiles/<face>.usda` by `scripts/mahjong/scene/tiles.py`. PhysX does not read
`mjc:*` (nor the tray asset's `mjc:priority`, and the tray task passes its
acceptance on PhysX as usual), so only Newton changes.

| Parameter    | Value                                                                                  | Why                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------ | -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mjc:solref` | (0.01, 1.0): the time constant halved from the default 0.02 s, damping ratio left at 1 | the stiffer the contact, the closer to a real tile, PP board and jaw; MuJoCo wants the time constant at least twice the step, 9.5 ms at 210 Hz. Two colliders in contact take the mean of theirs, so a tile against the bottom panel, pad or jaw is actually 0.015 s, and tile against tile 0.01 s. A resting tile sinks 0.06 mm instead of 0.11 mm                                       |
| `mjc:condim` | 4: sliding friction plus torsional friction, with Newton's default 5 mm coefficient    | a tile rests on a whole face, and the real lever arm of torsional friction is the mean distance from the contact patch to its center: at μ = 1.0 about 7.5 mm standing and 9.8 mm lying flat. The default 5 mm is less than that, so the tile is not made harder to turn than the real one. With sliding friction alone (condim 3), a rocking tile keeps drifting about the vertical axis |

The damping ratio is left alone: the rocking does not go on for lack of
damping, and raising the damping ratio made it worse (table below). Why the
rocking does not decay under the defaults was not traced into MuJoCo's
internals; the above is what the experiments showed. Source: Contact
parameters in MuJoCo's official Modeling docs (what `solref` means, the
lower bound on its time constant, and how two colliders' values mix).

With the arm still, a tile is set standing with an initial velocity; its
height range over the last 3 s and its turn about the vertical axis (local
Docker, Newton, 2026-10-12):

| Setting                                       | 0.5 rad/s about x              | 0.5 rad/s about y                |
| --------------------------------------------- | ------------------------------ | -------------------------------- |
| Default                                       | -1.76 to -0.09 mm, turns 0.2°  | -1.59 to -0.74 mm, turns -14.9°  |
| `condim` 4                                    | -1.05 to -0.09 mm              | settles at -2.00 mm, turns -0.5° |
| `condim` 6 (adds rolling friction)            | -1.49 to -0.09 mm              | -0.10 mm                         |
| `solimp` (0.95, 0.99, 0.0005, 0.5, 2)         | -0.57 to -0.06 mm              | settles at -1.97 mm, turns +3.3° |
| `solref` (0.02, 2.0)                          | -0.75 to -0.21 mm              | -1.95 to -0.21 mm                |
| `solref` (0.01, 1.5)                          | -0.99 to -0.07 mm              | -0.36 to -0.08 mm                |
| `solref` (0.01, 1.0)                          | -0.52 to -0.04 mm              | -0.26 to -0.04 mm                |
| **`solref` (0.01, 1.0) + `condim` 4, chosen** | **-0.41 to -0.04 mm, no turn** | **-0.05 to -0.04 mm, no turn**   |

An initial spin about the vertical axis (0.5 and 2 rad/s) stops quickly
under every setting; sliding sideways at 0.02 m/s, the chosen setting spends
its last 3 s at -0.29 to -0.04 mm, the default at -0.61 to -0.09 mm. A
prototype of the stand task's scripted policy (not yet in the repository) on
Newton, from 16 starting poses with the tile stood at the same point:

| Setting       | Stood | Face heading error               | Height over 3 s with the arm still                |
| ------------- | ----- | -------------------------------- | ------------------------------------------------- |
| Default       | 16/16 | -6.6° to +2.8°                   | jumps between -1.84 and -0.09 mm                  |
| `solref` only | 16/16 | 15 at -2.7° to -1.5°, 1 at +9.9° | 1 settles at -0.94 mm, the rest -0.66 to -0.04 mm |
| Both, chosen  | 16/16 | -1.7° to -1.6°                   | -0.80 to -0.04 mm, finally -0.25 to -0.04 mm      |

Changing `solref` alone leaves `njmax` alone, but a tile still turns about
10° now and then; the rack task later grasps standing tiles from above, with
headings checked only to ±10°, so both are changed.

**Effect on the other tasks.** `condim` 4 adds a constraint row per tile
contact (an elliptic cone takes 1 normal row plus condim - 1 friction rows
per contact, so 3 rows become 4). With 17 tiles the peak constraint rows rose
from 1,122 to 1,495, past the old `njmax` of 1200: contacts were dropped, and
all 4 episodes of Reach17's scripted policy were judged pushed. With `njmax`
at 1800 they recovered; see [Parameter sources](../docs/design.md#parameter-sources). The
number of contacts is unchanged, so `nconmax` stays. Acceptance after the
change (2026-10-12, local Docker, Newton, CPU):

| Check                                                                           | Result                                                                                                                                                                                        |
| ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pytest tests/test_mahjong_scene.py`                                            | 6 passed                                                                                                                                                                                      |
| `run_scripted.py --num-tiles 7 17 --envs 4 --episodes 2`                        | 8/8 for both N; time to success, hover, tip error and clearance as before the change; peak constraint rows 1,335 (N = 7) and 1,495 (N = 17). With all 42 faces even N = 7 passes the old 1200 |
| `run_scripted.py --num-tiles 7 --faces twos --envs 4 --episodes 2`              | 8/8, with the same numbers as before; peak constraint rows from 595 to 791                                                                                                                    |
| `run_tray.py --pick-only --envs 8 --episodes 4 --seed 1 --target-radius 0.3413` | 32/32 picked up, lifted 36.5 to 42.3 mm, the tile in hand off the plan by x -6.3 to -5.2, y -1.2 to 0.5 and z -1.7 to 2.1 mm; 32/32 before the change too, with only z's upper end at 1.9 mm  |

PhysX was not rechecked: it does not read `mjc:*`. Run `smoke.py` and the
tray acceptance the next time PhysX runs in the cloud to confirm.
