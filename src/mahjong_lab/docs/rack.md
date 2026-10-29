# Rack task

English | [繁體中文](rack_zh_hant.md) · [Mahjong simulation environment v1](../README.md)

Following an instruction, pick the named tile up off the pad, first stand it
up at the stand point beyond the pad's +y side as the
[stand task](stand.md) does, then take the standing tile from above, turn
it, and put it in the rack beyond the pad's -y side, glyph toward
`front_cam`, against the stop. The rack is on the arm's right and the left
of `front_cam`'s frame; the stand point is on the other side. The first
half is the stand task, whose layout, observations and start pose it
keeps; the rack comes from v0, lengthened to 7 slots and square to
`front_cam`.

A sub-task that starts with the tile already standing at the stand point
is registered as well, to develop and accept putting it in the rack on its
own, and to record it on its own.

This document began as the definition. The environment side (the rack
asset, the layout and start state, the success checks) is implemented in
`tasks/rack/`, and the details settled while implementing it are in
[Environment implementation](#environment-implementation); the scripted
policy designed in [Scripted policy](#scripted-policy-design) is
`scripted/rack_policy.py`, accepted with its datasets in
[PhysX acceptance and datasets](#physx-acceptance-and-datasets). The
layout was computed with v1's arm model and confirmed in renders on
2026-10-11.

## Tasks

| Task ID                                | Where an episode starts                                              | Tiles on the pad                             |
| -------------------------------------- | -------------------------------------------------------------------- | -------------------------------------------- |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | the tiles lying flat on the pad, as for the stand task               | 7, one of each twos face                     |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | as above                                                             | the Red Dragon alone, as for `Tray1RedFaces` |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | the target already standing at the stand point, glyph toward the arm | the other 6 laid out as for the stand task   |
| `Mahjong-Rack1RedFaces-SO101-v1`       | the Red Dragon already standing at the stand point                   | none                                         |

- The stand task also gains a one-tile Red Dragon version,
  `Mahjong-Stand1RedFaces-SO101-v1` (there is only `Stand7TwosFaces` so
  far), so that stand, rack and stand-plus-rack each have 7 twos tiles and
  1 Red Dragon, 6 tasks in all:

  |                              | 7 twos tiles                           | 1 Red Dragon                          | Status                                                                 |
  | ---------------------------- | -------------------------------------- | ------------------------------------- | ---------------------------------------------------------------------- |
  | Stand (pad → stand point)    | `Mahjong-Stand7TwosFaces-SO101-v1`     | `Mahjong-Stand1RedFaces-SO101-v1`     | 7 tiles: accepted on Newton; PhysX and recording not done. 1 tile: new |
  | Rack (stand point → rack)    | `Mahjong-Rack7TwosFaces-SO101-v1`      | `Mahjong-Rack1RedFaces-SO101-v1`      | new                                                                    |
  | Stand plus rack (pad → rack) | `Mahjong-StandRack7TwosFaces-SO101-v1` | `Mahjong-StandRack1RedFaces-SO101-v1` | new                                                                    |

- The twos faces: Two of Characters, Two of Dots, Two of Bamboo, East, Red
  Dragon, Green Dragon and White Dragon (`FACE_SETS["twos"]`), as for
  `Stand7TwosFaces` and `Tray7TwosFaces`.
- The one-tile versions tell "took the wrong tile" apart from "could not
  put it in the rack"; in the tray task's 7-tile version, pi0.5's most
  common failure was taking the wrong tile.
- The sub-task lays out its target and the tiles on the pad as the full
  task looks halfway through, so data recorded on either can be mixed.

## Definition

| Item         | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Instruction  | `Put the {name} tile in the rack.`, the same for all four tasks; phrased like the tray task's, with another verb. Standing it up is not mentioned: it is how the arm gets the tile into the rack, not the goal; the sub-task starts with the tile already standing, where it would be wrong; and it keeps the instruction apart from the stand task's `Stand the {name} tile up.`, so the policy knows whether to go on once the tile stands |
| Time limit   | 70 s for the full task, 25 s for the sub-task, provisional: episodes that regrasp take up to 34 s on Newton to stand the tile; the rack's part waits on the scripted policy's times                                                                                                                                                                                                                                                          |
| Scene        | Reach's scene with the rack, without the tray                                                                                                                                                                                                                                                                                                                                                                                                |
| Observations | as for Reach: six joints, `front_cam`, `gripper_cam` and the target face's index                                                                                                                                                                                                                                                                                                                                                             |
| Rack         | empty at the start of an episode; it takes one tile, in the slot against the stop                                                                                                                                                                                                                                                                                                                                                            |
| Grasp        | standing the tile up follows the stand task. Taking it from the stand point is from straight above, the fixed jaw on the glyph and the moving jaw closing from the back, as v0's rack policy does: a jaw must not sit between two neighbouring tiles                                                                                                                                                                                         |

## Success and failure

Seated follows v0's `tiles_in_rack`, only with the glyph toward `front_cam`
instead of toward the arm:

| Condition | Contents                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Seated    | the tile in the groove (its center within the groove's width, 0.5 mm of slack); its bottom's height within 1.5 mm; leaning back toward the back wall 10° ± 4°; the glyph within 10° of facing +x (`front_cam`); its gap to the stop -1 to 2 mm                                                                                                                                                                                                    |
| Success   | seated and let go, for 1 s in a row. Let go is out of the hand, or the jaws open at least as far as lets this tile go (`rack.json`'s `released_rad`: this grasp holds the tile's 17 mm thickness, not the tray task's 22 mm width, and `scripts/check_rack.py` measures it). The tray task first counted only "out of the hand", and pi0.5 had episodes where the tile was seated and the jaws open, but it never moved away and the time ran out |
| In hand   | as for the stand task: the target's center within 11 mm of any grasp's holding point; taking it from the stand point has a holding point of its own (`rack.json`)                                                                                                                                                                                                                                                                                 |
| Pushed    | a distractor's four corners on the pad move more than 1 mm, as for the stand task                                                                                                                                                                                                                                                                                                                                                                 |
| Dropped   | after the target has been lifted, it is out of the hand, not standing at the stand point, and neither in the stand point's keep-out area nor in the rack's (`rack.json`), for 1 s in a row                                                                                                                                                                                                                                                        |
| Time out  | neither success nor failure within the time limit; a tile fallen over at the stand point is in its keep-out area, and the episode times out, as for the stand task                                                                                                                                                                                                                                                                                |

## Rack

Decided on 2026-10-11: v0's `scripts/lightbox/build_rack.py` with 7 slots.
The positions below take the `shoulder_pan` axis as the origin, +x toward
`front_cam` and +y the arm's left.

| Item                      | Decision                                                                                                                                                                                                                                                                                         |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Size                      | 7 slots, 28.9 × 163 × 22 mm; groove, back wall, floor slope and lead-in chamfers as v0's (`SLOTS` from 6 to 7)                                                                                                                                                                                   |
| Orientation               | square to `front_cam`, not turned at an angle: the groove along y, the front edge (the 5 mm lip) toward the pad, the back wall toward the arm; tiles lean on the back wall, glyph toward +x                                                                                                      |
| Position                  | center x = 8.0 cm; the inner end at y = -4.0 cm, reaching out to about y = -20.3 cm                                                                                                                                                                                                              |
| Stop                      | at the outer end, the left of `front_cam`'s frame; with one tile in the rack, it is in the slot the frame cuts by about 5 px, which the owner accepted, keeping the 2026-10-11 renders. A stop at the inner end would be fully in frame, but that slot is the nearest to `wrist_roll`'s limit    |
| Why -y                    | the owner's choice: the rack on the left of the frame, the stand point on the right. Tipping a tile up, the gripper sweeps low over the inner bottom panel on that side, so the rack and the stand point go on opposite sides, clear of the tiles in the rack                                    |
| Why not nearer the middle | with \|y\| below about 4 cm, turning the glyph toward the camera needs `wrist_roll` past ±150°                                                                                                                                                                                                   |
| In the image              | 7 slots do not fit across `front_cam`'s frame: the outermost slot's glyph runs about 5 px past the frame's left edge, and the row's tops are about 5 px below its top edge. The owner accepted this                                                                                              |
| On the real setup         | the rack's front edge 30.5 mm from the pad's edge nearest the arm; its outer end 54.5 mm past the line of the pad's side on the frame's left; its inner end 40.0 mm left of the pad's center line in the frame. Place it within ±2 mm; each 1 mm off sideways moves it about 1.6 px in the frame |

Verified on 2026-10-11 (not yet in the repo):

- **Taking the standing tile**: 45 cases of the stand point off by ±5 mm
  and the heading by ±10°, 45/45 solved kinematically for the grasp and 4
  cm up and down; on Newton, 8/8 grasped and lifted about 4 cm.
- **The tile in the groove**: 7 tiles set straight into the 7-slot rack,
  run for 1 s of physics, 7/7 pass v0's `tiles_in_rack`; all 7 slots can be
  reached kinematically, including the 2.5 cm descent from above and the
  slide to the stop.
- **Not done yet**: the arm actually turning a tile and putting it in the
  rack.

## Scripted policy (design)

### Mechanisms carried over from the tray task

Only the mechanisms the tray task's most successful demonstrations
actually used: `record.py --task tray --detour --vary --start-still
--start-offset-deg 5`, without moving the base. The pi0.5 it trained
succeeded 57/84 in simulation and 10 of 13 episodes on the real arm
([vary without DR](../../../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)).

| Mechanism                         | What the tray task does                                                                                                                                                                                                      | Why it helps                                                                                                                                                              |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| No stops between moves (`--vary`) | `Moves.blend`: the next move starts before the last one ends (`BLEND_FRACTION` 0.3), and it lifts as soon as the jaws close                                                                                                  | with demonstrations that stopped between moves, the policy on the real arm hovered over the tile and did not go down; this one does not hover, nor grasp and let go again |
| Varied demonstrations (`--vary`)  | each grasp draws the tile's distance from the fixed jaw, 5 to 10 mm (`TILE_OFF_FIXED_JAW_RANGE`), the hover height, 25 to 55 mm (`PICK_HOVER_RANGE`), and the mean descent speed, 0.035 to 0.07 m/s (`APPROACH_SPEED_RANGE`) | "grasped turned 90°" fell from 24 episodes to 1, and the motion got faster                                                                                                |
| Detours (`--detour`)              | in 70 % of episodes before the grasp (`PICK_DETOUR_P`) and 50 % before the place (`PLACE_DETOUR_P`), first move off to a random point near the hover point, then in one move through it and on down                          | the descent starts from different poses near the hover point, so the policy has to aim by the image                                                                       |
| Starting still (`--start-still`)  | the demonstration holds still for 10 steps, the 10 frames conversion drops; the joints start off by ±5°                                                                                                                      | the data's frame 0 is the start pose, still and with no ghosting                                                                                                          |
| No domain randomization           | the arm's base, the cameras and the tray stay put                                                                                                                                                                            | trained on the same demonstrations with the base moving, the model pushed tiles in almost every episode                                                                   |

What the tray policy already does carries over too: after lifting, it
plans the place again from where the tile actually is in the hand (the
moving jaw pushes it toward the fixed jaw as they close), and each move
continues from the target the last one sent.

### The rack's part

| Phase          | Contents                                                                                                                                                                                                                                                                                                                                                         | Mechanisms applied                                                                                                                                                                                                                                                                                                                                                                      |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Approach       | from the current pose, in joint space, to above the stand point, fingers down, the fixed jaw on the glyph's side                                                                                                                                                                                                                                                 | hover height 25 to 55 mm; a detour before the grasp in 70 %                                                                                                                                                                                                                                                                                                                             |
| Grasp          | down along the fingers, close on the tile's top (v0 holds 7 mm), close the jaws in 0.8 s, twice the tray's 0.4 s, so the moving jaw does not jolt the tile into a roll in the hand, and lift as soon as they close                                                                                                                                               | descent 0.035 to 0.07 m/s; the fixed jaw 1 to 4 mm in front of the face (`FIXED_JAW_GAP_RANGE`)                                                                                                                                                                                                                                                                                         |
| Carry and turn | plan again from where the tile is in the hand; lift to the carrying height and move over the pad to above the slot, turning about 180° about the vertical on the way, so the glyph turns from the arm to `front_cam`. The carrying height keeps the held tile's bottom above the pad's tiles' tops; the plan picks the turning direction by `wrist_roll`'s ±150° | overlapped with the next phase                                                                                                                                                                                                                                                                                                                                                          |
| Set down       | to 2.5 cm above the slot, straight down, into the groove, stopping 4 mm short of the final position (v0's `SLIDE_IN`)                                                                                                                                                                                                                                            | a detour before the place in 50 %; set down 5 to 10 mm short instead (`SLIDE_IN_RANGE`)                                                                                                                                                                                                                                                                                                 |
| Slide          | holding the tile, slide it along the groove toward the stop at 1 cm/s, to 1 mm past touching it (v0's `SLIDE_SPEED`, `SLIDE_PRESS`); the slide's length is planned with the set-down, not cut short on contact as v0's `SLIDE_CONTACT` did                                                                                                                       | varied only, overlapped with the descent's end by 30 % of the slide's steps: set down 5 to 10 mm short, the slide starts with the tile 5 to 17 mm above its set-down, over the lip (at v0's 4 mm, 3 mm, its bottom below the lip's top), and less after a detour's longer descent. It runs along the groove, crossing no wall, and has gone under 2 mm of its way when the tile is down |
| Let go         | open the jaws, and the tile tips back onto the back wall. The grasp holds the tile's top, which moves about 5 mm toward the arm as it tips back, on the moving jaw's side, so the jaws first open far enough                                                                                                                                                     | the only hold is the steps the jaws open                                                                                                                                                                                                                                                                                                                                                |
| Leave          | back up along the fingers, then to the rest pose                                                                                                                                                                                                                                                                                                                 | overlapped with letting go                                                                                                                                                                                                                                                                                                                                                              |

Why set it down and slide it rather than place it in position: along the
groove nothing guides the tile, seated asks for -1 to 2 mm from the stop,
and where the tile sits in the hand is off by a few millimeters to begin
with (3 to 6 mm after the tray task's grasp), so aiming straight for it
would easily land on the stop or leave too wide a gap. Across the groove
there are 2 mm of clearance and 1.5 mm lead-in chamfers, which forgive far
more on the way down. So it is enough to set the tile in the groove about
4 mm from the stop, and the slide takes up the error along the groove. The
tile stays in the hand while it slides; the jaws do not push it: v0 tried
pushing with the closed jaws' outer face, but MuJoCo collides each jaw as
its convex hull, which flares out about 20° going up, so the push lands on
the tile's top edge and rolls it over the stop.

### What the stand part needs

`scripted/stand_policy.py` was written on 2026-10-12, before the tray task
moved to vary: it has none of the mechanisms above, and `record.py` cannot
record the stand task yet. The stand task itself and StandRack both need
recordings, so the stand policy gets the same mechanisms first:

| Mechanism              | How the stand policy changes                                                                                                                                                                                                                                                                                                                                                                                                |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| No stops between moves | overlap the phases with `Moves.blend`. The 0.5 s after letting go, waiting for the tile to rock upright, has the jaws still; instead, start leaving as soon as it lets go, on a path checked not to touch the still-rocking tile (as measured for the stand task: moving sideways after letting go scrapes the tile). In StandRack, after letting go it does not return to rest but goes straight on to the rack's approach |
| Varied demonstrations  | the first grasp draws the tray task's three ranges; laying flat, tipping up and regrasping do not                                                                                                                                                                                                                                                                                                                           |
| Detours                | 70 % before the first grasp                                                                                                                                                                                                                                                                                                                                                                                                 |
| Starting still         | `record.py` gains the stand, rack and stand-plus-rack tasks, with `--detour`, `--vary` and `--start-still`                                                                                                                                                                                                                                                                                                                  |

### Acceptance, in order

1. **Kinematics**: after `check_grasp.py` and `check_stand_tile.py`, a tool
   measuring the rack's part: with the stand point off by ±5 mm and ±10°,
   the grasp, the carry and turn, the place in the slot against the stop,
   the slide and leaving all solve and pass `grasp.Clear`; it writes the
   holding point and the rack's keep-out area into a json, for the
   environment to judge "in hand" and "dropped".
2. **Newton** (local Docker, CPU): the sub-tasks first (`Rack1RedFaces`,
   `Rack7TwosFaces`), then StandRack. On Newton, a set-down tile the jaws
   touch sinks, so placing in the groove and sliding are only indicative
   there.
3. **PhysX** (vast.ai, with `cloud/vast/vast_train.py`, not through SkyPilot):
   as the tray task's `cloud/vast/accept_tray.py` and `cloud/vast/eval_tray.sh`, 16
   environments × 8 episodes per task, 128/128 to pass, with
   `--detour --vary --start-still --start-offset-deg 5`; and
   `src/data/hover_dwell.py --check` confirming no episode holds still for
   more than 10 frames. Only then record. `vast_train.py` uploads the
   commit `git archive` names, so commit first.

## The sub-task's start state

The target stands at the stand point, glyph toward the arm; its position
is drawn uniformly within ±5 mm along each of x and y and its heading
within ±10°, the range taking a standing tile was verified for above. The
distractors are laid out on the pad as for the stand task, as in the
StandRack episode of the same seed. On Newton, the stand task actually
stands tiles 0.6 to 2.3 mm from the stand point with headings -1.7° to
+1.8°, within that range.

## Environment implementation

Implemented on 2026-10-20; what the definition left open or what differs
from it:

| Item             | How                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Code             | one package, `tasks/rack/`, holds both StandRack and Rack: they lay out, observe and judge alike, and differ only in where an episode starts (`RackEnvCfg.start_standing`). `RackSpec` extends `StandSpec`, so the stand task's layout (`stand.sampling`) and its standing check (`stand.success.standing`) apply unchanged                                                                                                                                |
| Rack asset       | `scripts/lightbox/build_rack.py --slots 7 --name rack7` writes `assets/objects/rack/rack7.{stl,usda}`; its defaults still write v0's 6-slot rack. `scripts/mahjong/scene/rack.py` wraps it as `rack.usda`, a static collider                                                                                                                                                                                                                               |
| Physics material | as for the tray, v0's PLA physics material is dropped for the simulator's default friction: the tiles, the jaws and the tray all have the default, and kept on the rack alone, a tile would slide down the groove's floor and along it to the stop otherwise than anywhere else. The floor's colliders already reach 8 mm below the floor, so there is no hidden backing as under the tray                                                                 |
| Position         | `layout.json`'s `rack`: its underside's center at (pan + 0.080, -0.1215) m, turned half a turn about +z; the inner end at y = -0.040 m, the stop's outer end at y = -0.203 m. The lip's outer face ends 30.55 mm short of the pad's edge nearest the arm, matching the real setup's 30.5 mm above; the outer end reaches 54.5 mm past the pad's side                                                                                                       |
| Seated           | v0's formulas, in the rack's own frame. The rack is turned half a turn, so v0's "glyph toward the lip" (the rack's -x) is the scene's +x, toward `front_cam`, and the formulas apply as they are; `tests/test_mahjong_rack_success.py` confirms it with one pose facing +x and one facing the arm                                                                                                                                                          |
| Let go           | `rack.json`'s `released_rad`, 0.048 rad as `scripts/check_rack.py` works it out: the higher of the two engines' readings on a held tile (PhysX 0.025 to 0.026, Newton -0.018 to -0.016) plus the tray task's 0.022 rad spare. From Newton's reading alone it was 0.006, and on PhysX a tile still held counted as let go                                                                                                                                   |
| In hand          | within 11 mm of any of three holding points: the stand grasp's (`stand.json`), the tray grasp's (`grasp.json`) and the top grasp's of a standing tile (`rack.json`)                                                                                                                                                                                                                                                                                        |
| Lifted           | the center 10 mm or more above where it started, as for the stand task: for StandRack where it was laid, for Rack where it stood                                                                                                                                                                                                                                                                                                                           |
| Dropped's areas  | the stand point's keep-out area (`stand.json`) and the rack's (`rack.json`: the rack's footprint grown by a tile's height and 5 mm, less the pad). The rack's area does not enter the layout, as it is off the pad                                                                                                                                                                                                                                         |
| Start state      | a Rack episode is first laid out as the stand task's, then the target is moved to the stand point. The draws come from the episode's own stream (spawn key 3 of its `SeedSequence`; the scripted policy's is 1, the arm's start's 2), leaving the layout's draws as they were. The tile is written at rest on its end, with no physics run to settle it: on Newton it sinks 0.06 mm and then neither moves nor turns for 3 s, and the distractors stay put |

## PhysX acceptance and datasets

Each acceptance before recording ran on a vast.ai community RTX 6000 Ada
(New York), 16 × 8 episodes, with `--detour --vary --start-still
--start-offset-deg 5`:

| Task                | PhysX                                                                                                                                                        | Dataset                                                                                                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rack1RedFaces       | 125/128 or more (2026-10-20; the log was not kept)                                                                                                           | [`tc-huang/mahjong_v1_rack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack01_red) (private), 500 episodes, 107,921 frames                              |
| Rack7TwosFaces      | 128/128, 7.2 to 8.0 s, 0.0 to 0.4 mm off the stop (2026-10-21)                                                                                               | [`tc-huang/mahjong_v1_rack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack07_twos) (public), 500 episodes, 107,960 frames, seeds from 600             |
| StandRack1RedFaces  | 128/128, 16.9 to 33.6 s, 0.0 to 0.6 mm off the stop (2026-10-22, `18f392f`)                                                                                  | [`tc-huang/mahjong_v1_standrack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack01_red) (public), 500 episodes, 323,684 frames, seeds from 700     |
| StandRack7TwosFaces | 128/128, 16.7 to 33.4 s, 0.0 to 0.8 mm off the stop (2026-10-22, `18f392f`); 128/128 again on an RTX 4090 (2026-10-23); either end up on Isaac Lab v3: below | [`tc-huang/mahjong_v1_standrack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack07_twos) (public), 1,000 episodes, 660,390 frames, seeds from 800 |

- **The let-go threshold (`released_rad`) had to be worked out again for
  PhysX.** On a held tile the gripper reads 0.025 to 0.028 rad on PhysX
  and -0.016 on Newton; from Newton's alone the threshold was 0.006, a
  tile still held counted as let go, and Rack7TwosFaces' first acceptance
  failed its check with all 128 seated. From the higher reading it is
  0.048 (`1315e44`). The 15K pi0.5 model's 48 successes all ended with the
  jaws open at 0.34 rad, and every recorded Rack1RedFaces episode lets go,
  so neither is affected.
- **Recording StandRack takes GPU memory.** Its episodes are long (17 to
  34 s) and the camera frames pile up on the GPU: on an RTX 6000 Ada
  (48 GB), two recording processes of 16 environments, and of 8, ran out
  in the first chunk, and one process of 16 recorded 3 chunks (28 to
  31 GB each) and ran out in the fourth (2026-10-22, about $3 in all,
  nothing kept). Isaac Lab keeps an episode's records until it ends,
  and the frames, 1.8 MB a step for each environment, stayed on the GPU;
  moved to the CPU each step (`49e063c`), two processes of 16
  environments take 8.6 GB in all. With `--parallel 2 --envs 16` (record.py's `--parallel`, since removed) and
  `record_tray.sh`'s `PUSH_EVERY` pushing every 100 episodes (a failed
  recording pushes what it finished first), 500 episodes took about
  5 hours, an hour a hundred (a chunk of 25 about 23 minutes, most of it
  planning on the CPU), about $4.1. GPU memory no longer limits it: a
  48 GB card takes more processes, as far as the CPUs (planning) and
  disk (about 30 GB of HDF5 a chunk) go.
- **Recording StandRack takes CPU and memory, not GPU.** A chunk of 25
  spends about 77 % of its time planning on the CPU, with the simulation
  paused, so the GPU sits near 2 % between bursts. With `--parallel 2` (since removed)
  each process holds 34 to 40 GB of RAM: a host capped at 62.8 GB lost
  one process and then the run (2026-10-24), and the 1,000 episodes were
  recorded on a host with 183 GB. On a host showing more cores than its
  CPU quota, OpenMP's idle threads ran the recording at a quarter of its
  pace until `OMP_NUM_THREADS=4` (cloud/vast/README.md). Recorded in two
  stretches: 200 episodes on an RTX 4090 in the Netherlands
  (2026-10-23), then 800 on an RTX 4090 in Japan at about 120 an hour,
  planning 680 to 850 s and stepping 210 to 255 s a chunk (2026-10-24,
  about $4.9). pi0.5 20K on it: [v1_pi05_standrack07_twos](../../../experiments/mahjong/v1_pi05_standrack07_twos_zh_hant.md).
- **Either end up, on Isaac Lab v3: the acceptance and a test
  recording.** On 2026-10-26, `005e9f2` (main merged in, Isaac Lab
  v3.0.0), on a vast.ai community RTX 4090 (the Netherlands, machine
  51750), `cloud/vast/record_tray.sh` with `--task stand_rack --faces
twos --detour --vary --start-still --start-offset-deg 5 --skip-frames
10 --episodes 16 --chunk 16 --envs 16`, nothing pushed to the Hub. The
  acceptance passed 128/128, 16.7 to 34.0 s, 0.0 to 1.4 mm off the stop,
  in 4,619 s; seated tiles leaned 0° or -180° only, some standing on
  their other end (`StandSpec.either_end_up`). The 16 episodes then
  recorded all succeeded, 0 failed, 19.8 GB of HDF5, planning 170 s and
  stepping 801 s; converted, 10,564 frames, they passed
  `hover_dwell.py --check` (holding 9 frames at most) and
  `check_dataset.py`, so `StandExpert` and `stand_plan_fields` record on
  PhysX. Before a new host's first conversion `uv` installs the
  conversion's environment, about 8 minutes (the host sets
  `UV_NO_CACHE=1`). About 2 hours from boot to destroy, $1.25 off the credit, $4.04 to
  $2.79, a host destroyed within minutes for downloading at 0.2 MB/s
  included; the logs are in `outputs/v3_accept/`.
- **A recording process's memory follows the episodes being recorded,
  not those recorded.** In that recording, one process of 16
  environments: 18 minutes after the env was built its RSS was 34.8 GB,
  growing about 1.5 GB a minute, close to the HDF5's pace, to 42.8 GB
  when the chunk ended, where it stayed until the process exited. Those
  16 episodes were one for each environment, so the peak is 16 episodes
  at their longest at once: since `49e063c` each step's camera frames
  move to CPU memory and stay there until the episode ends, 16
  environments × about 1,020 steps at most × 1.8 MB a step, about 29 GB,
  the rest being Isaac Sim's own. With `--parallel 2` (since removed) and chunks of 25,
  more than one episode an environment, each process held 34 to 40 GB
  and did not grow with the episodes, so `--chunk` should not raise the
  peak; main's default `--chunk 100` was not measured, though. The next
  chunk records while `record.py` converts the last in the background,
  and the conversion's memory was not measured. Re-recording 1,000
  episodes, one process of 16 environments, take a host of 96 GB or more
  and look at the RSS midway through the first chunk.
- **The planning's IK on the GPU is slower, not faster.** The scripted
  policy's IK runs on the CPU (`scripted/kinematics.py`'s `DEVICE`).
  Run with it on the GPU instead, StandRack7TwosFaces' scripted policy
  on PhysX, 16 environments × 2 episodes without cameras, on one RTX 4090
  host (2026-10-24): on the CPU 32/32 in 2,212 s, as the acceptance; on
  the GPU still running at 2,921 s, the GPU at 1 to 2 % and the main
  thread at a whole core, and stopped there. The IK's batches of 16 are
  too small to pay the GPU's launches, or the planning's time is mostly
  elsewhere; py-spy could not tell, as vast.ai's containers lack
  `SYS_PTRACE`. Faster recording would have to come from the rest of the
  planning.
- **StandRack waited on the stand task working on PhysX**: see the side
  step in [the stand acceptance results](stand.md#stand-acceptance-results).

## Open questions

- **Time limits.** To be set once the scripted policy has timed both parts.
- **Physics engine.** On MuJoCo-Warp, a set-down tile the jaws touch sinks
  (what keeps the tray's tiles out of its pocket), which will likely affect
  placing in the groove; acceptance is to be on PhysX.
- **Reaching the far tiles straight off the pad.** With a tile taken by
  either end, the stand grasp takes every target within 0.24 m of the pan
  axis straight off the pad, but past about 0.25 m few: it grasps straight
  down, where the tray grasp leans up to 30°. A leaning stand grasp was
  tried on 2026-10-26, on Newton's kinematics, for far tiles whose x lies
  within 15° of square to the arm's plane (the arm leans its fingers only
  in its own plane, so only there do the jaws close level): it took 17 of
  20 off the pad, leaning 3° to 21°, the tile within 1° of square to the
  jaws, but no episode was planned to its end. The tile then leans in the
  hand by the grasp's lean, d. Taken with its glyph's top away from the
  arm, it lays down flat, but the tip-up needs the fingers at 70° + d by
  its end, past wrist_flex's reach; taken the other way round, the tip-up
  needs 70° − d, but the lay-down cannot lean the fingers in to lay it
  flat. Left there: far tiles take the tray grasp, set the tile down and
  grasp it again. To leave them out, lay the targets out within 0.25 m
  (`--target-radius 0.25`, on `record.py`, `run_stand.py`, `run_rack.py`
  and `serve.py` alike): on Newton, 128 stand episodes so laid out all
  stood the tile straight off the pad, in 9.8 to 12.2 s (2026-10-28).
  The attempt is kept outside version control
  (`outputs/v1_standrack07/analysis/b2_wip.patch`); undoing the lean in
  the air, or letting go of the tile at another lean, are what is left to
  try.

Decided: a tile sits in the rack, and stands at the spot, on either end
(`StandSpec.either_end_up`, the default since 2026-10-26). The white dragon
is the same turned 180°, two dots and two bamboo differ only in which end is
black and which dark green, and the red dragon only in where its box sits;
front_cam cannot tell their ends apart, and pi0.5 learned which way no glyph
points
([pi0.5 on the straight-standing episodes](../../../experiments/mahjong/v1_pi05_standrack07_direct500_expert_zh_hant.md)).
The scripted policy takes a tile by the end that needs the wrist turned
least, which made 372 of 640 Mahjong-StandRack7TwosFaces layouts stand
straight off the pad, against 294; trying the other end where that one is
out of reach, 379.

## Later extensions

- **0 to 6 tiles already in the rack.** The target goes in the next slot,
  against the tile before, so all 7 slots get practiced. Not in this
  version: the policy has to see from `front_cam` how far the row reaches,
  the place has 7 positions, and the demonstrations have to cover each;
  the tile before is an obstacle, and knocking it over or pushing it has
  to count as failure; the slots nearer the middle are near `wrist_roll`'s
  limit. To add once the empty rack's version is learned.

## References

- The 2026-10-11 renders: the 7-slot rack in `front_cam`'s frame
  (`rack7_front.png`, `rack7_zoom.png`), with 6- and 5-slot versions to
  compare. Only one copy was recovered, from that conversation's record,
  and it is not in the repo yet.
- v0's rack:
  [`archive/v0/assets/scenes/lightbox/docs/trays_and_rack.md`](../../../archive/v0/assets/scenes/lightbox/docs/trays_and_rack.md),
  `archive/v0/src/env/lightbox/newton/rack.py`, and `tiles_in_rack` in
  `archive/v0/src/env/lightbox/isaaclab/terminations.py`.
