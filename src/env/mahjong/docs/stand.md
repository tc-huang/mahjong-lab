# Stand task

English | [繁體中文](stand_zh_hant.md) · [Mahjong simulation environment v1](../README.md)

Following an instruction, pick the named tile up off the pad and stand it on
its short side at the stand point beyond the pad's +y side (the arm's left,
the right of `front_cam`'s frame), the glyph upright and facing the arm. The
motion follows v0's `stand_tile`: lay it flat first, then tip it up about
its bottom edge nearest the arm until it leans 20° from upright, let go, and
let it rock upright by itself. Only 7 tiles of the
twos faces for now, as for the tray task; the scene is Reach's, with no tray
or rack. It lives in `tasks/stand/`, and keeps the layout, observations and
start pose of Reach and the tray task. Targets can be anywhere on the pad at
any heading: a tile the stand grasp cannot reach is first set down beside
the stand point and grasped again.

## Stand task definition

| Item         | Decision                                                                                                                                                                                                                                                                                                                                        |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task ID      | `Mahjong-Stand7TwosFaces-SO101-v1`                                                                                                                                                                                                                                                                                                              |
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

## Stand acceptance results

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

- **Not run on PhysX yet.** On Newton a standing tile needs the
  [tile contact parameters](../docs/reach.md#tile-contact-parameters) to settle, and a
  set-down tile sinks when the gripper touches it; PhysX's contacts behave
  differently (v0 saw the tile turn about 6° rocking upright on PhysX), so it
  has to pass acceptance on cloud PhysX before recording.
- **About 2 % of episodes that regrasp fail on Newton**; see the acceptance
  results above.
- **Not wired into recording yet.** `tools/record.py` records only Reach and
  the tray task for now.
- **The stand point is right at the frame's right edge** (4.6 px), so a real
  camera placed slightly off would cut it.
