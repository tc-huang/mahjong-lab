# Stand task

English | [繁體中文](stand_zh_hant.md) · [Mahjong simulation environment v1](../README.md)

Following an instruction, pick the named tile up off the pad and stand it on
its short side at the stand point beyond the pad's +y side (the arm's left,
the right of `front_cam`'s frame), facing the arm, on either end: the glyph
up or down (`StandSpec.either_end_up`, the default since 2026-10-26; the
datasets recorded before it stood every glyph upright). The scripted policy
takes a tile whose +x turns more than a quarter turn from the pan axis's
bearing to it by its other end, which needs the wrist turned least
(`StandPolicy.turned_back`): front_cam barely tells four of the twos faces'
ends apart, and pi0.5 learned which way no glyph points
([pi0.5 on the straight-standing episodes](../../../../experiments/mahjong/v1_pi05_standrack07_direct500_expert_zh_hant.md)).
The motion follows v0's `stand_tile`: lay it flat first, then tip it up about
its bottom edge nearest the arm until it leans 20° from upright, let go, and
let it rock upright by itself. There are two versions, 7 tiles of the
twos faces and the red dragon alone, as for the tray task; the scene is Reach's, with no tray
or rack. It lives in `tasks/stand/`, and keeps the layout, observations and
start pose of Reach and the tray task. Targets can be anywhere on the pad at
any heading: a tile the stand grasp cannot reach is first set down beside
the stand point and grasped again.

## Stand task definition

| Item         | Decision                                                                                                                                                                                                                                                                                                                                        |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task ID      | `Mahjong-Stand7TwosFaces-SO101-v1`; with the red dragon alone, `Mahjong-Stand1RedFaces-SO101-v1`, as `Tray1RedFaces`                                                                                                                                                                                                                            |
| Instruction  | `Stand the {name} tile up.`, phrased like the tray task's, with only the tile name changing                                                                                                                                                                                                                                                     |
| Time limit   | 45 s: v0's Stand had 30 s, but episodes that regrasp take up to 34 s on Newton; those that do not take 10 to 12 s                                                                                                                                                                                                                               |
| Grasp        | the stand grasp follows v0: across the tile's 22 mm width, closing only along the tile's +x, with the gripper's camera mount side along the top of the glyph; from straight above, 7 mm from the tile's center toward the top of the glyph, the fingertips 2.4 mm above the tile's bottom. Where it cannot reach, the tray task's grasp is used |
| Scene        | Reach's scene, without the tray or rack                                                                                                                                                                                                                                                                                                         |
| Observations | as for Reach: six joints, `front_cam`, `gripper_cam` and the target face's index                                                                                                                                                                                                                                                                |

## Stand success and failure

| Condition | Contents                                                                                                                                                                                                                                                                                                                                                                      |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| In hand   | the target's center within 11 mm (half a tile's width, as for the tray task) of either grasp's holding point: the stand grasp's from `stand.json`, written by `check_stand_tile.py`, the tray grasp's from `grasp.json`. Checking the stand grasp alone, a tile held by the tray grasp sat 10 to 11 mm off on Newton and was judged dropped mid-carry                         |
| Standing  | as v0's `tile_standing`: the glyph's up direction within 10° of vertical, the face's heading within 20° of the `shoulder_pan` axis, the center within 2 cm of the stand point and its height within 2 mm                                                                                                                                                                      |
| Success   | standing and not in hand, for 1 s in a row                                                                                                                                                                                                                                                                                                                                    |
| Pushed    | a distractor's four corners move more than 1 mm; the target is meant to be taken, so it does not count                                                                                                                                                                                                                                                                        |
| Dropped   | after the target has been lifted, it is neither in hand nor within the stand point's keep-out area (`stand.json`), for 1 s in a row, as "not in the pocket" for the tray task. The scripted policy sets tiles down in that area to regrasp them, so it does not count; a tile that falls over at the stand point after release is in that area too, and the episode times out |
| Time out  | neither success nor failure within 45 s                                                                                                                                                                                                                                                                                                                                       |

## Stand points

| Item                         | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Position                     | the standing tile's center at (0.135, 0.170) m from the `shoulder_pan` axis, r = 0.2171 m, on the light box's bottom panel beyond the pad's +y side. The owner chose this side                                                                                                                                                                                                                                                                                        |
| Why this ring                | solving v0's path point by point with v1's arm model (4 cm above flat, flat, tipping in 1° steps to 20°, rising) only works along a narrow ring 0.214 to 0.222 m from the pan axis. Nearer, it cannot tip the tile up to a 20° lean (in the tray's reserved area it gets only to a lean of 34° to 68°, and the tile falls flat on release); farther, the flat tile reaches about 3 cm farther out and cannot be grasped from straight above                           |
| Why beyond the pad           | the bottom panel beyond the pad does not compete with the tiles on the pad for room: the keep-out area `stand.json` measures reaches only 1.2 mm onto the pad's edge                                                                                                                                                                                                                                                                                                  |
| Distance from the pad's edge | the tile's corner at least 5.4 mm from the pad's side (the worst case once standing, 0 to 3 mm toward the arm and ±5° in heading). The original (0.145, 0.165) m left only about 1 mm, and on Newton a standing tile touching the pad's side rocked on and slowly turned, by up to 43°                                                                                                                                                                                |
| In the image                 | the standing tile is 4.6 px inside the right edge of `front_cam`'s frame; the glyph faces the arm, so `front_cam` sees the tile's back, and only `gripper_cam` sees the glyph                                                                                                                                                                                                                                                                                         |
| Keep-out area                | `tools/check_stand_tile.py` plans 64 episodes of the policy kinematically (targets anywhere on the pad at any heading; once the jaws close the tile follows the gripper, and on release it lies flat where it is), takes the union of the arm's parts below the top of the tiles on the pad after the first grasp and the tile's outline lying flat and standing, adds 5 mm a side, and writes it into `stand.json`: 44.5 cm², of which 0.15 cm² is on the pad's edge |

Why the glyph faces the arm: when tipping, the gripper is on the tile's side
nearest the arm, and it cannot tip the other way. The rack task later grasps
the standing tile from above (the fixed jaw against the face) and turns it
into the rack; on 2026-10-12 a grasp from above at this stand point was
measured first: within ±5 mm in position and ±10° in heading, 45/45
kinematically and 8/8 in Newton's physics grasped and lifted it 4 cm. That
measurement script is not in the repository, and the rack task will check it
properly.

## Stand layout

It keeps the tray task's layout, with `stand.json`'s keep-out area in place
of the tray's outline:

| Item           | Decision                                                                                                                                                                                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Target range   | the whole pad: all four corners within `grasp.json`'s grasp radius, as for the tray task (`StandSpec.target_radius_m` defaults to None); yaw uniform over 360°                                                                                             |
| Keep-out areas | every tile has one, as for the tray task (`sampling.rooms`). The stand grasp is 5 mm deeper than the tray's and 7 mm off along the tile's y, and the gripper's footprint still falls within the rectangle's half-height (half the tile's length plus 5 mm) |
| Stand point    | neither tiles nor any tile's keep-out area enter `stand.json`'s keep-out area                                                                                                                                                                              |
| Varied grasps  | with `--vary`, every tile's keep-out area grows by 6 mm along the tile's x (`StandSpec.grasp_spread_m`), as for the tray task: the first grasp may leave the tile up to 10 mm off the fixed jaw, 6 mm more than `grasp.json`'s 4 mm                        |

## Stand scripted policy

`scripted/stand_policy.py` keeps the tray policy's IK, feedforward, min-jerk
and straight-line moves, with v0's `stand_tile` flow and numbers;
`scripted/stand_bridge.py` reads the env's state and plans each phase from
the state at its start.

| Phase    | Contents                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Grasp    | the stand grasp first, and the tray policy's grasp where it cannot reach (the least tilt from 0° to 30°, the gripper either way round). With the gripper open, move in joint space above the tile → in along the fingers → close → back out 4 cm; if the tile's center is more than 10 mm from the holding point (v0's `GRASP_TOLERANCE`), open, rise and grasp again, at most 2 grasps                                                                                                                                                                                                                                                                                                                          |
| Lay flat | a tile in the stand grasp: from where it actually is in hand, carry it above the stand point (the highest of 9, 7 and 5 cm above the pad that can be reached) → lower it straight down, lying flat, its lowest edge 1 mm above the bottom panel, its bottom edge nearest the arm where the standing face will be, and the top of the glyph facing out                                                                                                                                                                                                                                                                                                                                                            |
| Regrasp  | a tile in the tray grasp: carry it to the same flat position, set it down, open to 0.13 rad (the tray policy's value in the pocket) and back out along the fingers. With the gripper near vertical (within 5°), set it at the heading needed to lie flat, or 90° or 180° off if that heading cannot be reached; a tile grasped tilted is set down at the tilt it was picked up at, so it lies flat, its heading set by the arm's plane (`ArmKinematics.solve_turned`). Then while the tile is more than 5 mm or 5° from the flat pose, pick it up from straight above, turn it and set it down again, at most 3 times; once right, pick it up with the stand grasp, lift it, and lay it flat as in the row above |
| Tip up   | about the flat tile's actual near bottom edge, tip it up in 2.5 s until it leans 20° outward; the fingers tilt outward within the arm's own plane, which turns with pan (`solve_tilted`), one pose per 1°. If it ends up more than 4° past 20° (the tile turned in the gripper), tip back the difference, as v0 does                                                                                                                                                                                                                                                                                                                                                                                             |
| Release  | open the gripper to 0.10 rad in 0.6 s (in v0, faster or wider and the moving jaw drags the tile), and wait 0.5 s for the tile to rock upright                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Leave    | turn straight to the zero pose (the fingers out and up past the tile), then back to rest                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

Where it differs from v0:

- **Regrasps all happen beside the stand point.** v0 picked up a tile the
  wrist could not turn to where it lay, turned it 90°, set it back and
  grasped again; here it always goes to the flat position, which is inside
  the keep-out area with no other tiles, and far tiles grasped tilted are
  handled the same way.
- **After a regrasp, lift first and lay flat, rather than tipping up on the
  bottom panel.** On MuJoCo-Warp, a tile the gripper touches after letting
  go sinks into the bottom panel (the same problem as in
  [Tray limitations](../docs/tray.md#tray-limitations)): set-down tiles sank 1 to 3.4 mm,
  and of 6 episodes that grasped and tipped them directly, 3 fell flat after
  release; picked up, lifted and laid flat again, the tile is pulled back to
  its height, and none of 16 episodes fell.
- **No sideways move after release.** v0 moved the gripper 5 mm sideways
  away from the fixed jaw before rising; here the gripper opens only to
  0.10 rad, and a sideways move scrapes the tile with the moving jaw: on
  Newton, from 16 starting poses, 5 mm sideways toppled 1 and turned the
  others 6° to 18°, and 1.5 mm sideways turned 1 by 31°; turning straight to
  the zero pose stood them all, 1° to 4° off in heading.
- **After setting down, back out along the fingers.** A tilted gripper
  rising vertically caught the tile's edge and flipped it face down.
- **Each phase continues from the previous phase's last target**, not from
  the measured joint angles: under gravity the servos stop short of their
  targets, and starting from the measured angles would make the target jump
  at the boundary.
- **A planning failure stops the arm and records why**
  (`StandPolicy.failures`), which `run_stand.py` prints.

## Stand demonstration options

`StandPolicy(detour=, vary=, start_still_steps=)`, `run_stand.py --detour
--vary --start-still-steps N` and `record.py --task stand --detour --vary
--start-still`, all off by default; off, the policy plans step for step as
before the options (`test_mahjong_stand_plan.py` pins every segment's
length and sums for 8 episodes). They are the mechanisms of the tray
task's most successful demonstrations (`record.py --task tray --detour
--vary --start-still --start-offset-deg 5`, whose pi0.5 succeeded in 57/84
in simulation and 10 of 13 on the real arm, see
[vary without DR](../../../../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)),
taken over as they are, nothing new and no domain randomization:

| Option                   | What the stand policy does                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `vary`: no stop          | within a segment, consecutive moves are blended with `Moves.blend` (approach and descent, carry and lay-down, carry and set-down, turn to the zero pose and rest), and the parted jaws wait 9 steps, `VARY_SETTLE_S`, instead of the 15 of `SETTLE_S`, for the tile to rock upright. Holds at a segment's end stay, 9 steps at most, as the next segment is planned from the env's state. The closed jaws still grip `GRIP_S`, 6 steps, before lifting, unlike the tray task's, see below |
| `vary`: drawn parameters | on the first pick off the pad, where the stand grasp takes the tile, each pick draws the tile 5 to 10 mm off the fixed jaw, a hover of 25 to 55 mm and a mean descent of 0.035 to 0.07 m/s, as the tray task's. A first pick in the tray grasp leads into the set-down and regrasps and, like them, the lay-down and the tip-up (which is precise), is not varied                                                                                                                         |
| `detour`                 | before the first pick, 70 % of episodes first go to a pose off the hover drawn by `PICK_PUSHES`, then in one move back through the hover and on down, with the tray policy's `tray_policy.detour` and `push_path`                                                                                                                                                                                                                                                                         |
| `start_still_steps`      | hold the start pose that many steps first; `record.py --start-still` uses `--skip-frames`' count                                                                                                                                                                                                                                                                                                                                                                                          |

- **Random streams**: the draws and the detours each come from a stream
  spawned from the episode's policy stream, vary's first, as the tray
  policy's; with detour alone, an episode that does not detour plans step
  for step as without it, and one that does differs only until the end of
  its descent (`test_mahjong_stand_vary.py`).
- **Held or not**: a lifted tile more than 10 mm from where the grasp holds
  it is picked again; the check is against where the closed jaws push it,
  onto the fixed jaw (the hold 4 mm off it), not the drawn position, which
  at 10 mm would already be past the tolerance.
- **Records**: every episode's `plan/` holds the first pick's `grasp_tilt`,
  `pick_detour`, `grasp_x`, `hover` and `approach_speed`, named and meant
  as the tray task's; the HDF5's `env_args` hold `detour`, `vary` and
  `start_still_steps`.

Every hold checked against R1 (no pose held longer than the 10 steps a
policy runs between predictions unless the gripper moves; see
[Tray corrective demonstrations](tray.md#tray-corrective-demonstrations-detour)):

| Hold                                        | Length   | Where                       | With `vary`                     |
| ------------------------------------------- | -------- | --------------------------- | ------------------------------- |
| `GRIP_S`, jaws closed                       | 6 steps  | inside the pick segment     | kept                            |
| `LIFTED_S`, lifted                          | 9 steps  | end of the pick segment     | kept                            |
| `LET_GONE_S`, set down and opened           | 9 steps  | inside the set-down segment | kept                            |
| `LAID_S`, laid flat                         | 3 steps  | end of the lay-down segment | kept                            |
| `TIPPED_S`, tipped up                       | 6 steps  | end of the tip-up segment   | kept                            |
| `SETTLE_S`, waiting for the tile to rock up | 15 steps | inside the leaving segment  | cut to `VARY_SETTLE_S`, 9 steps |

`CLOSE_S`, `LET_GO_S` and `RELEASE_S` move the gripper and are not holds.
`run_stand.py` measures each episode's longest stretch of still goals by
`src/data/hover_dwell.py`'s definition for datasets (the start's hold and
the episode's end left out) and fails past 10 steps; without the options
it is the 15 steps after release, so a run without `--vary` always fails
that check.

**Two departures from the tray task.** Done exactly as the tray task's
first (lifting as soon as the jaws close, and the tray grasp drawn too),
the stand task fell on Newton from 64/64 to 54/64 for twos and 57/64 for
the red dragon, nearly every failure in the set-down and regrasps after a
tray grasp off the pad, a few first picks missing; the unvaried policy on
the same layouts stood every tile. Taken apart (twos, seed 1, 8 × 2):
lifting at once let tiles slip in the jaws, 2 of 16 failing; keeping
`GRIP_S` without the draws, 16/16; a tray grasp drawn near 10 mm off the
fixed jaw and descended onto at 0.07 m/s left the tile skewed in the hand
(about 3 mm low), missed a far tile leaning 15°, and the regrasps after it
failed. So `GRIP_S` stays (6 steps, within R1), and a first pick in the
tray grasp is not drawn; it still detours.

**A 9-step wait after release.** The jaws used to part to 0.10 rad over
0.6 s, hold 0.5 s while the tile rocked upright, then turn to the zero
pose. The stand task measured that a sideways move after release scrapes
the tile with the moving jaw; turning to the zero pose takes the fingers
out and up while the tile rocks back toward the arm, so the two part, and
the tile is within 4° to 10° of upright by the time the jaws have parted.
Turning as soon as the jaws had parted was tried first: 1 red dragon of
64 (seed 1, env 2, episode 1) fell back flat; waiting 0.5 s or 0.3 s
(9 steps) stood it. So with `vary` the jaws wait `VARY_SETTLE_S`, 0.3 s,
the longest hold R1 allows.

**A task chained after the stand.** The segments after the tip-up come
from `StandPolicy.after_stand(env_index, rng, state, goal)`, a generator
as `episode` is: each segment it yields is answered with the env's `State`
as that segment ends. `state` is the state as the tip-up (or tipping on)
ends, the tile still in the jaws leaning 20° out; `goal` is the last joint
goal that segment sent. By default it yields one segment,
`self.leave(state, goal, then)`: `leave` parts the jaws to
`self.parted_rad(state)` (the held reading plus `RELEASE_SPARE`,
`GRIPPER_RELEASE` at least), waits `SETTLE_S` (`VARY_SETTLE_S` when
varying), turns to the zero pose `self.cleared(goal, self.parted_rad(state))`,
then runs `then`, by default the move to rest. The rack task's policy
overrides `after_stand`, keeps `leave`, and passes as `then` a move from
that zero pose straight to above the standing tile, while the tile
settles; with `vary`, `then` is blended into the turn. On a planning
failure it sets `self.failures[env_index]` and returns.

## Stand acceptance results

**PhysX, demonstration options**: on 2026-10-20 on a vast.ai community
RTX 6000 Ada (New York, machine 142572), at `f947f4c`.
`vast/accept_rack.py --only=stand_red,stand_red,stand_red --parallel` ran
three identical `run_stand.py --physics isaacsim_physx --device cuda:0
--envs 16 --episodes 8 --faces red --start-offset-deg 5 --detour --vary
--start-still-steps 10` (seed 0) at once on one host, 4,786 to 4,839 s
each, about $1.2.

| Run     | Result                         | Successes took | Standing                                                | Longest still               |
| ------- | ------------------------------ | -------------- | ------------------------------------------------------- | --------------------------- |
| 1, 2, 3 | 94/128 each time, 34 time outs | 9.7 to 26.5 s  | tilt 0.0°, face -8.1° to +1.8°, 0.3 to 11.7 mm off spot | 9 steps (`LIFTED_S` lifted) |

- **The three runs are identical**: the count, which episodes failed and
  where their tiles ended. PhysX repeats itself on one host. The
  acceptance before recording Stand1RedFaces, on another GPU (`4788b57`),
  was 94/128 too.
- **All 34 failures are the same**: the policy has finished (`done`) and
  the tile lies flat beside the stand spot, tilted 90°, its face turned
  +8.6° to +17.8°, 23.5 to 27.8 mm off the spot, 6.0 mm low, until the
  45 s run out. The tile stood, was let go, and fell over on PhysX, always
  the same way. They spread over all 16 environments and episodes 0 to 7,
  not a few layouts.
- **Standing tiles sit farther off than on Newton**: up to 11.7 mm off the
  spot and -8.1° turned, against 2.8 mm and ±2.5° on Newton.
- **The cause: on PhysX the jaws hardly part as they let go.** On
  2026-10-21 on the same host, `run_stand.py --trace-out` kept every step
  (`accept_rack.py`'s `stand_red_trace`, 2 episodes in each of 16
  environments, `0d3175b`): 25/32 successes and 7 time outs, the same
  episodes as above. On a held tile the gripper reads 0.040 to 0.045 rad
  on Newton and 0.094 rad on PhysX; parted to `GRIPPER_RELEASE`, 0.10,
  the jaws open about 3 mm more on Newton and 0.006 rad more on PhysX.
  In the successes the tile rocked from 20° to 0° within the 9 steps'
  wait; in the 7 failures it stayed in the jaws at 18° to 26° and went
  over with the fingers as they turned to the zero pose.
- **The fix (`RELEASE_SPARE`)**: the jaws part to where they stopped on
  the tile plus 0.05 rad (about 2.6 mm), `GRIPPER_RELEASE` at least, and
  stay so as they turn to the zero pose. On Newton the reading plus 0.05
  is still under 0.10, so the plans and runs are unchanged step for step
  (the 2 red episodes' traces are identical); on PhysX they part to about
  0.144 rad. With this fix alone PhysX was still 94/128 (2026-10-21,
  `e192ff3`), a different quarter failing: the tiles were not held but
  leaning on the fixed jaw.
- **And the side step (`SIDE_STEP`)**: when the tile still leans more
  than 8° (`STOOD_LEAN`) after the wait, the hand moves 1.5 mm off the
  fixed jaw along the gripper's -x (short of the moving jaw's gap),
  waits 9 steps again, then turns to the zero pose. The close pushes the
  tile onto the fixed jaw, and parting the jaws does not move it. On
  Newton the tile always stands by then, so it never runs there and the
  traces are the same step for step. On PhysX on 2026-10-22 (`18f392f`):
  - Red traced, 32 episodes (Alberta RTX PRO 5000): 32/32; 8 took the
    step, leaning 17° to 21° before it and standing at 0° after.
  - Acceptance (New York RTX 6000 Ada, machine 142572, 16 × 8 each, with
    the options):

    | Task            | Result  | Successes took | Standing                                               | Longest still |
    | --------------- | ------- | -------------- | ------------------------------------------------------ | ------------- |
    | Stand1RedFaces  | 128/128 | 9.7 to 26.8 s  | tilt 0.0°, face -3.0° to +1.8°, 0.2 to 6.5 mm off spot | 9 steps       |
    | Stand7TwosFaces | 128/128 | 9.8 to 26.9 s  | tilt 0.0°, face -3.1° to +2.2°, 0.2 to 6.3 mm off spot | 9 steps       |

- **The run that read as a pass**: earlier that day `accept_rack.py` at
  `0c2f781` reported `ended with 0` for the stand task, red and twos,
  which looked like 128/128. Under PhysX, Kit ends the process with 0 as
  the session closes, so `run_stand.py`'s `sys.exit(1)` on failure was
  never reached and that 0 meant nothing. `f964526` ends a failed run
  with 1 inside the session, in `run_rack.py`, `run_tray.py` and
  `run_scripted.py` as well.

**Newton, demonstration options**: on 2026-10-20 in local Docker (CPU,
`--cpus 3`), `run_stand.py --envs 8 --episodes 8 --seed 1
--start-offset-deg 5`, with the options `--detour --vary
--start-still-steps 10`:

| Setting                              | Result                                                                                | Successes took | Standing                                                                               | Longest still                       | Peak constraint rows, contacts |
| ------------------------------------ | ------------------------------------------------------------------------------------- | -------------- | -------------------------------------------------------------------------------------- | ----------------------------------- | ------------------------------ |
| twos, before the options (`d419e6c`) | 64/64                                                                                 | 10.2 to 34.1 s | tilt 0.0° to 1.1°, heading -1.7° to +2.2°, 0.7 to 2.3 mm off, height -0.47 to -0.04 mm | 15 steps (`SETTLE_S` after release) | 886, 233.9                     |
| twos, after, without the options     | 64/64, every number as the row above; its longest still is 15 steps, so the run fails | as above       | as above                                                                               | 15 steps                            | 886, 233.9                     |
| twos, with the options               | 62/64                                                                                 | 9.8 to 30.8 s  | tilt 0.0° to 1.1°, heading -1.7° to +1.7°, 0.5 to 2.8 mm off, height -0.72 to -0.04 mm | 9 steps (`LIFTED_S`)                | 886, 234.2                     |
| red dragon, with the options         | 64/64                                                                                 | 10.0 to 30.8 s | tilt 0.0° to 0.6°, heading -1.7° to +2.5°, 0.4 to 2.7 mm off, height -0.50 to -0.04 mm | 9 steps                             | 790, 210.2                     |

- **The 2 twos failures with the options** both picked the tile in the
  tray grasp, regrasped it 3 times, and still found its heading more than
  5° off the lay-down's, then stopped until the time-out (env 7 episode 4,
  env 0 episode 6). `--vary` grows every tile's keep-out area for the
  wider grasp, so the layouts differ from those without it; the unvaried
  policy on the same layouts stood 64/64 (10.2 to 35.1 s), so it is the
  options that changed what follows the tray grasp. Without `Moves.blend`
  in the regrasp segments, 8 × 6 episodes still failed 2 times the same
  way (1 of them the same episode), so it is not the blending; rather, a
  different detour or approach changes the regrasps, which are unsteady
  on Newton anyway (1/64 on 2026-10-12).
- **How it got here** (same seeds): first done exactly as the tray task's
  (lifting as soon as the jaws close, the tray grasp drawn too, no wait
  after release), 54/64 for twos and 57/64 for the red dragon; with
  `GRIP_S` kept and the tray grasp not drawn, 62/64 and 63/64, the red
  failure a tile that fell back flat as the arm turned away at once;
  waiting 9 steps (`VARY_SETTLE_S`), the red dragon 64/64, twos unchanged.
- **Time**: episodes with the options include the 10-step start hold, and
  the fastest are still faster (9.8 s for twos and 10.0 s for the red
  dragon, against 10.2 s); each 8 × 8 run took 28 to 35 minutes on 3 CPUs.
- `pytest` (Isaac Lab, Newton CPU): the 130 stand, tray planning, tray
  vary, start-still, takeover, registration and recording tests pass; in
  the uv environment 322 pass and 48 skip. The tray policy's plain,
  detour, vary and all-option plans for the same seeds fingerprint the
  same before and after.

**Newton**: on 2026-10-12 in local Docker (CPU), with distractors on the pad
as usual.

Targets anywhere on the pad, at any heading:

| Command                                       | Result                                                                                                                                                                                                                                                                                                              |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run_stand.py --envs 8 --episodes 2`          | 15/16 succeeded; 1 tile grasped tilted flipped face down as it was set down, then could not be picked up, and timed out                                                                                                                                                                                             |
| `run_stand.py --envs 8 --episodes 8 --seed 1` | 63/64 succeeded, in 10.2 to 34.0 s; tilt 0.0° to 0.2°, heading -1.7° to +1.8°, 0.6 to 2.3 mm from the stand point, height -0.60 to -0.04 mm; peak constraint rows 886; nothing pushed. 1 tile sank into the bottom panel after being set down, 23 mm off, and still did not line up after 3 regrasps, and timed out |
| `check_stand_tile.py`                         | all 64 representative episodes plan: 23 without a regrasp (4 phases), 19 with one regrasp (6 phases), and 22 grasped tilted with two regrasps (8 phases); matches `stand.json`                                                                                                                                      |
| `pytest`                                      | 86 stand, registration, grasp kinematics and tray planning tests pass in the Isaac Lab environment, 175 in the uv environment                                                                                                                                                                                       |

Both failures came after a set-down tile was touched by the gripper:
MuJoCo-Warp's sinking, or the tile turning in the gripper. PhysX has to be
measured separately.

The first version (targets within 0.235 m only, +x not facing back toward
the arm, no regrasps): `--envs 8 --episodes 2` 16/16, and
`--envs 8 --episodes 8 --seed 1` 64/64, in 10.2 to 12.1 s.

The face's heading is about -1.6° off, probably because the arm's plane does
not pass through the pan axis and the tile turns with the plane as it tips;
this was not checked separately. Once standing, the center is about 2 mm
from the stand point toward the arm, in the same direction as v0's note that
the tile "moves about 5 mm toward the arm as it rocks upright".

## Stand limitations

- **On PhysX about a quarter of the stood tiles would fall over once let go**
  (red with the options, 94/128) without the side step: they lean on the
  fixed jaw once let go and stand only when the hand moves 1.5 mm off it
  (see the acceptance results above). With it PhysX gives 128/128; the
  step is in the recorded demonstrations, for a model to learn. On Newton a standing tile needs the
  [tile contact parameters](../docs/reach.md#tile-contact-parameters) to
  settle, which PhysX does not read.
- **About 2 % of episodes that regrasp fail on Newton**; see the acceptance
  results above.
- **No stand dataset yet.** `record.py --task stand` has recorded a short
  episode locally and read the file back
  (`test_mahjong_stand_recording.py`); recording Stand1RedFaces on PhysX
  on 2026-10-20 stopped at its acceptance, 94/128 against 125.
- **The stand point is right at the frame's right edge** (4.6 px), so a real
  camera placed slightly off would cut it.
