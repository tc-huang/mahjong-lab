# Tray task

English | [繁體中文](tray_zh_hant.md) · [Mahjong simulation environment v1](../README.md)

Following an instruction, pick the named tile up off the pad and seat it in
the pocket of the rectangular tray between the arm and the pad. Only 7 tiles
of the twos faces for now, to line up with Reach's `reach07_twos`
experiments. It lives in `tasks/tray/`, and keeps Reach's layout,
observations and start pose. On the real arm a tile could be anywhere on the
pad, so far tiles are grasped with the fingers tilted outward, which reaches
the whole pad. On cloud PhysX on 2026-10-11, with targets over the whole pad,
all 128 of the scripted policy's episodes succeeded; see
[Tray acceptance results](#tray-acceptance-results).

## Tray task definition

| Item         | Decision                                                                                                                                                                                                                                                                                                                                                    |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task ID      | `Mahjong-Tray7TwosFaces-SO101-v1`                                                                                                                                                                                                                                                                                                                           |
| Instruction  | `Pick up the {name} tile and place it in the tray.`, as the owner chose                                                                                                                                                                                                                                                                                     |
| Time limit   | 20 s, as v0's TrayRect; the scripted demonstrations take 6.9 to 9.7 s, so it could be shortened later as Reach's was                                                                                                                                                                                                                                        |
| Grasp        | across the tile's 22 mm width (the tile's x), either way round; from straight above near the arm, and farther out with the fingers tilted outward by the least angle needed, see [Grasp reach](#grasp-reach); the fingertips 7.4 mm above the tile's bottom (v0's 2.4 mm plus `POCKET_GRASP_RAISE`'s 5 mm, to clear the ledge of the pocket's finger slots) |
| Observations | as for Reach: six joints, `front_cam`, `gripper_cam` and the target face's index                                                                                                                                                                                                                                                                            |

## Tray success and failure

| Condition | Contents                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| In hand   | the target tile's center within 11 mm (half a tile's width) of the grasp point; the grasp point's place in the gripper frame is written into `grasp.json` by `check_grasp.py`, so the env need not import Newton                                                                                                                                                                                                                                                                                                                                                               |
| Seated    | as v0's `tile_seated`: all four bottom corners of the tile within the pocket's outline (0.5 mm allowed), the center's height within 1 mm, and a tilt of 5° at most                                                                                                                                                                                                                                                                                                                                                                                                             |
| Success   | seated and released, for 1 s in a row. Released means not in hand, or the gripper open to 0.12 rad or more (`released_rad`: in v0, 0.12 let go while 0.10 caught the tile on the fingertips; holding a tile, the gripper stops at 0.098). This adds "released" to v0: placing in the tray means letting go, and holding the tile in the pocket does not count. At first only "not in hand" counted, and in 2/84 of pi0.5 25K's episodes the tile lay flat in the pocket with the gripper open but not moved away, until time ran out; the open gripper was added on 2026-10-14 |
| Pushed    | a distractor's four corners move more than 1 mm; the target is meant to be taken, so it does not count                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Dropped   | after the target has been lifted (its center 10 mm or more above where it was laid, less than a tile's thickness, so landing on another tile counts too), it is more than 20 mm from the grasp point (`held_m`: half a tile's length plus the 4 mm it slides as the jaws close) and not within the pocket's outline, for 1 s in a row. It first used the 11 mm of "in hand", and a learned policy holding a tile by one end had it judged dropped while still in the air (8 of ACT 50K's 50 episodes, 11 to 17 mm off); changed on 2026-10-12                                  |
| Time out  | neither success nor failure within 20 s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |

## The tray

v0's `tray_rect_5x3mm` (a 39 × 28 mm pocket, its long axis toward the light
box's back wall), fixed in place, wrapped as `tray.usda` by
`scripts/mahjong/scene/tray.py`. Only the tray task spawns it, so Reach's
scene and images are unchanged.

| Item                       | Decision                                                                                                                                                                                                      |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Position                   | between the arm and the pad, aligned with the pad's edge on the +y side (the arm's left), 1 cm from the pad's near edge, as the owner chose; `front_cam` sees the whole tray, 22 px from the top of the frame |
| Why not on the center line | there, the gripper at rest hangs in front of the lens right above the pocket and hides it                                                                                                                     |
| Color                      | black PLA on the white PP bottom panel, a clear outline; the pocket is black on black inside the tray, darker under Newton's flat rendering, but its edges show                                               |
| Friction                   | v0 tray's PLA material is removed, so it takes the engine's defaults, like the tiles and jaws                                                                                                                 |
| Under the pocket           | a hidden 5 cm collider, as under the pad; it does not stop MuJoCo-Warp's sinking, see [Tray limitations](#tray-limitations)                                                                                   |

## Tray layout

It keeps Reach's `Sampler` and adds keep-out areas (`sampling.Clearance`);
without them Reach's sampling is unchanged (5 settings, 1,500 episodes
identical one by one).

| Item                 | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Target range         | all four corners within `grasp.json`'s grasp radius, which is the whole pad (`TraySpec.target_radius_m` defaults to None): on the real arm a tile could be anywhere on the pad. Before the whole pad passed 128/128 on PhysX, the default was the first version's checked 0.2298 m. The env's `target_radius_m` and the `--target-radius` of `run_tray.py` and `record.py` can keep targets nearer                                                                |
| Keep-out areas       | every tile has one, as the owner decided: if only the target had one, it would be the only tile with space around it, and the policy could find it that way without reading faces. Neither distractors nor the tray may enter any tile's keep-out area                                                                                                                                                                                                            |
| Keep-out size        | the union of two rectangles, plus 5 mm a side (the owner's choice): the area, in the tile's frame, that the arm's colliders below the top of the tile take up during the grasp, plus what tilted fingers sweep inward on the way down (the depth below the top of the tile times the tangent of the tilt); and what the target sweeps sliding 4 mm along x either way as the jaws close                                                                           |
| By distance          | the first rectangle comes in 2 cm bands of the tile's distance from the shoulder_pan axis (`keep_out_by_distance_m` in `grasp.json`), with half-sizes from 34.9 × 6.2 mm within 0.24 m to 42.5 × 15.5 mm at the far corners. Taking the largest everywhere would crowd the pad; banded, 7 twos tiles fit in all 1,000 seeds                                                                                                                                       |
| Why the slide counts | only the moving jaw moves as the gripper closes, pushing the tile toward the fixed jaw (v0's 4 mm gap, 3.3 mm measured on PhysX). The first version counted only the gripper's footprint, which along the tile's y is only 6.2 mm, less than the tile's 14.5 mm half-length, so a distractor could touch the target's short side; on PhysX 3 of 128 episodes moved such a distractor more than 1 mm as the jaws closed. With the slide counted, all 128 succeeded |
| The tray             | during a grasp the fingertips are 14.4 mm above the bottom panel and the top of the tray is at 16 mm, so an open gripper would hit the tray, and the tray stays outside the keep-out areas too                                                                                                                                                                                                                                                                    |

## Grasp reach

Measured by `tools/check_grasp.py` and written into `grasp.json`.

- The grid covers only where a tile's center can be (at least half a tile's
  width inside each edge of the pad), with a yaw every 15°; the jaws can
  grasp either way round, so half a turn is enough.
- For every point and yaw it looks for the least tilt: 0° to 30° in 3°
  steps (`grasp.TILTS`), with the wrist camera facing up, then the other way
  round. A grasp counts if the grasp pose solves and passes `grasp.Clear`,
  and every 1 mm of backing off along the fingers, up to 4 cm, does too.
- `grasp.Clear`: the arm no lower than the top of the pad, the wrist camera
  at least 5 mm above the top of the tile, and the arm at least 1 cm from
  `front_cam`'s stand.
- A point often has several configurations, and in some `wrist_flex` sits at
  its 95° limit and goes past it on the way out. So for each tilt it first
  tries random starting points one at a time, then searches with 128
  starting points at once as the policy does, and counts the point if any
  configuration backs out.
- It takes the nearest failure and steps back one cell, erring by at most a
  cell.
- It checks the tray too: the tile's long side along the pocket's long axis,
  either way round, lowered straight down from 2.5 cm above the pocket, must
  solve; the policy plans the place from where the tile actually is in hand.

**Why tilt the grasp.** With the fingers pointing down, the arm can grasp up
to about 0.27 m from the shoulder_pan axis and lift only up to 0.2439 m,
while the pad reaches 0.34 m. Two fixes were weighed: lowering the lift was
not enough, and tilting the fingers outward worked. A five-joint arm can only
tilt its fingers within its own vertical plane, so the jaws close
horizontally only when the tile's width is perpendicular to that plane, and
when the tile is turned away the jaws tilt with it. On Newton, tilting only
as much as needed held, lifted and carried tiles from 0.27 to 0.34 m at any
yaw; with a fixed 20° or 30° tilt, tiles turned 30° or more mostly fell. The
arm's plane is not the target's azimuth either: the grasp point is 7 mm off
the `wrist_roll` axis, and 1.7° off the plane it no longer reaches, so
`ArmKinematics.solve_tilted` iterates the plane for each case.

**Which way the camera faces.** The wrist camera facing up comes first, as
it keeps farthest from the tile. When the tile's width is nearly radial, the
camera is equally high either way, but facing up needs `wrist_roll` past its
limit; the first version tried only facing up and failed all 50 grid points
at yaw 15°, so both ways are tried.

Results on 2026-10-11 (10 mm grid): every grid point of the whole pad, at
every yaw, can be grasped, out to a radius of 0.3413 m. Within 0.24 m every
grasp is from straight above; farther out the tilt grows, up to 3° at 0.24
to 0.26 m, 12° at 0.28 to 0.30 m, and 24° beyond 0.32 m. Of 5,832 cases,
3,265 can be grasped at 0°, 5,215 within 12°, and all within 24°. The first
version, fingers down only, reached 0.2439 m, which put targets on only about
the half of the pad nearest the arm.

**The IK getting stuck.** The measurement at first missed a few scattered
points within 0.24 m, whose neighbors all succeeded and which succeeded on
their own. In the end it was Newton 1.6.0's IK: the orientation residual
computes `v_norm = sqrt(...)` and then `atan2(v_norm, …)`, and with the
orientation exactly on target the derivative of `sqrt` at zero is infinite,
so the autodiff Jacobian becomes NaN and every later step of that solve is
rejected, leaving the joints where they were. Solving the path up 1 mm at a
time starts from an exactly matching orientation, so it got stuck, about
once in ten thousand grid points regardless of distance. With the solves that
have an orientation goal (`solve_pose`, `solve_tilted`) on the analytic
Jacobian (which Newton's orientation goal provides), the scattered failures
all went away, and the fingers-down measurement went from 70 minutes to 5.
The IK that constrains only the tip's position (Reach's) stays on autodiff.

## Tray scripted policy

`scripted/tray_policy.py` keeps Reach's IK, feedforward and min-jerk time
law, with v0's `pick_place` flow and numbers; `scripted/tray_bridge.py` reads
the env's state and plans in two passes.

| Item            | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Grasp           | with the gripper open (0.35 rad), move in joint space to a point 4 cm back along the fingers from the tile → in along the fingers at 5 cm/s on average → close to -0.17 rad in 0.4 s (squeezing at the torque limit) → hold 0.2 s → back out 4 cm along the fingers → hold 0.3 s; with the fingers down, that is straight down and up                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Place           | once lifted, replan from where the tile actually is in hand (v0's way, as closing pushes the tile toward the fixed jaw) → move 2.5 cm above the pocket → straight down to 1.5 mm below the seated height → hold 0.2 s → open to 0.13 rad in 0.3 s → hold 0.3 s → straight back up                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Choosing a pose | the grasp tries tilts from 0° up in 3° steps, the place uses 0° only; each tilt tries the wrist camera facing up first (outward with the fingers down; in v0, facing inward hit the shoulder's shell above the tray), then the other way. Only solutions that pass `grasp.Clear` and whose whole straight path also solves and passes are taken, the nearest in joint space first. The poses from 128 starting points are mostly repeats of a few configurations, so each configuration (joints within 0.01 rad) gets one path: trying them all meant over 5,000 point-by-point solves whenever a tilt failed, and 24 to 41 s of planning for a tilted grasp, now 0.5 to 1.2 s, with the same tilts chosen. While probing, taking only the first solution once picked `wrist_roll` at -145°, which left its limit one step into the path |
| Orientation IK  | `ArmKinematics.solve_pose` and `solve_tilted`: Newton IK with an orientation goal and the analytic Jacobian; the orientation tolerance is the angle that moves a tip 0.1 m from the gripper's origin by 0.1 mm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Random draws    | the grasp and the place draw in turn from one policy random stream (the same spawn key as Reach), so a seed reproduces                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Acceptance tool | `tools/run_tray.py`: how episodes end, the lift, where the tile is in hand, grasps per tilt, and for failures which phase they were in and which tiles were pushed; on Newton `--pick-only` judges only the pick, and `--target-radius` puts targets farther out                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

## Tray hover perturbations

`TrayPolicy(perturb=True)`, with `record.py --task tray --perturb` and
`run_tray.py --perturb`, off by default. pi0.5 trained on this data stopped
over the tile in closed loop without going down to grasp
([pi0.5 DART, continued training](../../../../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)),
so new data uses the [corrective demonstrations](#tray-corrective-demonstrations-detour)
of the next section instead; this stays to reproduce
`tc-huang/mahjong_v1_tray07_twos_dart`. Following Reach's
[hover perturbations](../docs/scripted_policy.md#hover-perturbations) (DART), only the two hover points
are pushed: they are fixed poses, and wherever the arm is pushed the labels
point back home; the moves between them switch on time and are not pushed.

It rests on how learned policies failed in closed loop
([the ACT record](../../../../experiments/mahjong/v1_act_tray01_red_zh_hant.md),
[the pi0.5 record](../../../../experiments/mahjong/v1_pi05_tray07_twos_zh_hant.md)):
pi0.5's grasp point stopped a median 15 to 20 mm from the tile, and ACT 200K's
missed grasps were 10 to 14 mm off; once started, pi0.5 mostly continued a
memorized trajectory from the state (offline check: with the images swapped
mid-approach, its predictions followed only 36 % of the way, ACT's 60 %).
Pushing the arm off keeps the state from matching a memorized trajectory, so
only the images tell where the tile is.

| Item       | Hover before the grasp (`PICK_PUSHES`)                                               | Hover before the place (`PLACE_PUSHES`)                                                |
| ---------- | ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------- |
| Where      | 4 cm from the tile along the fingers (`PICK_HOVER`), gripper open                    | 2.5 cm above the pocket (`PLACE_HOVER`), holding the tile                              |
| How many   | 1 or 2                                                                               | 0 or 1                                                                                 |
| Horizontal | half-normal with σ 8 mm, capped at 25 mm, in a uniform direction                     | σ 4 mm, capped at 10 mm: the pocket is only 3 to 5 mm wider than the tile on each side |
| Upward     | 0 to 10 mm, never down                                                               | 0 to 5 mm                                                                              |
| wrist_roll | normal with σ 3°, capped at 10°                                                      | σ 3°, capped at 8°                                                                     |
| Timing     | as Reach: hold 0 to 0.5 s, push out 0.4 to 1.0 s, hold 0 to 0.3 s, back 0.3 to 0.6 s | the same                                                                               |

- **Path**: IK is solved every 1 mm, keeping the hover's finger tilt and the
  direction the jaws span the tile, but not the whole orientation: a
  five-joint arm only tilts within its own vertical plane, which turns as the
  grasp point moves sideways, so with a tilted grasp a fixed-orientation path
  mostly fails to solve (of 8 episodes, the 3 at 6° and 15° tilt solved 0 to
  6 of 30 draws; afterwards 9 to 25). Every point has to pass
  `grasp.Clear`, stay within the joint limits, change no joint by more than
  2° from its neighbor, and keep the lowest collider no lower than at the
  hover. If it cannot be solved it is drawn again, and after 16 failures that
  push is skipped.
- **Labels**: during a push, `intended_actions` is the hover pose and
  `actions` the push's targets; the converter uses the former.
- **Random draws**: pushes draw from a child stream spawned from the
  episode's policy stream, so the rest of a seed's plan is exactly the same
  as without pushes (`test_mahjong_tray_plan.py` compares step by step).
- **Checks**: on 2026-10-12 in local Docker (Newton, CPU),
  `run_tray.py --envs 4 --episodes 2 --start-offset-deg 5 --pick-only`
  passes with and without `--perturb`, with the tile in the same place in
  hand (x −6.3 to −5.2 mm); seating in the pocket has to be checked on PhysX
  (on Newton the tile goes through the pocket). PhysX: on 2026-10-12 on a
  RunPod RTX PRO 4500,
  `run_tray.py --envs 16 --episodes 8 --start-offset-deg 5 --perturb`, with
  targets over the whole pad, succeeded 128/128 without pushing another
  tile; success took 8.1 to 14.3 s (6.9 to 9.6 s without pushes; even the
  fastest episode took 1.2 s longer, as every episode was pushed), the lift
  was 35.5 to 39.6 mm, and the tile in hand was x −3.9 to −2.9 mm from the
  planned grasp point, as without pushes.

## Tray corrective demonstrations (detour)

`TrayPolicy(detour=True)`, with `record.py --task tray --detour` and
`run_tray.py --detour`, off by default and not combinable with `--perturb`.
It replaces the hover perturbations of the previous section: pi0.5 trained
on that data found the tile but stopped over it without going down to grasp;
see the review in
[pi0.5 DART, continued training](../../../../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md#推動資料的檢討).
That failure set four requirements:

| Requirement                                                                                               | Where the hover perturbations broke it                              | What the corrective demonstrations do                                                                                                     |
| --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| R1: no pose is held longer than the policy's replanning interval (10 steps), unless the gripper is moving | held at the hover point for 1 to 4 s, for no visible reason         | no holding: after the detour, one move goes back to the hover point and on down; nowhere in the plan is there a stop longer than 10 steps |
| R2: every step's label is the target sent to the servos                                                   | during a push the label stays at the hover pose while the arm moves | no outside push, so `intended` equals `taken`                                                                                             |
| R3: the descent to grasp can start from poses near the hover point, not one exact pose                    | every descent starts from the same hover pose                       | it starts from a pose off the hover point and is still moving as it passes the hover point                                                |
| R4: the precise part relies on the images, not the joint state alone                                      | along a fixed trajectory, the joint state decides the next step     | the direction and size of the detour are random each episode, so only where the tile is tells where to go back to                         |

How:

| Item                   | Before the grasp (`PICK_DETOUR_P`)                                                                                                                                         | Before the place (`PLACE_DETOUR_P`)                                          |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Episodes with a detour | 70 %                                                                                                                                                                       | 50 %                                                                         |
| Offset                 | as `PICK_PUSHES`: horizontal half-normal σ 8 mm up to 25 mm, upward 0 to 10 mm, wrist_roll σ 3° up to 10°                                                                  | as `PLACE_PUSHES`: σ 4 mm up to 10 mm, upward 0 to 5 mm, wrist_roll up to 8° |
| Motion                 | move freely to the offset pose, then in one straight move back along the push's path to the hover point and on down along the fingers to the grasp point, without stopping | the same, then on into the pocket                                            |

- **Path**: the offset pose and path are the push's (`push_path`): IK every
  1 mm, keeping the finger tilt and the direction the jaws span the tile, all
  passing `grasp.Clear`, within the joint limits, no more than 2° between
  neighboring points, and the lowest collider no lower than at the hover, so
  no tile can be touched. On PhysX these pushes succeeded 128/128 without
  pushing another tile.
- **Episodes without a detour** are exactly as without any perturbation,
  and going straight to the hover point is still the most common.
- **Random draws**: detours draw from a child stream spawned from the
  episode's policy stream, so the rest of a seed's plan is exactly the same
  as without detours (compared by `test_mahjong_tray_plan.py`).
- **Records**: each episode's `plan/pick_detour` records the offset before
  the grasp (x, y, z [m] and wrist_roll [rad], 0 without a detour), and the
  HDF5's `env_args` records `detour`.
- **Checks**: in local Docker (Newton, CPU) all 15 tests of
  `test_mahjong_tray_plan.py` pass, including checks of R1 to R3.
  `run_tray.py --envs 8 --episodes 2 --start-offset-deg 5 --pick-only` passes
  with and without `--detour`: 16/16 picked up, lifted 35.2 to 42.3 mm, the
  tile in hand x −6.3 to −5.2 mm from the planned grasp point, the same for
  both; the same episode (env 2, episode 2) went wrong during the transfer
  in both, a problem of that layout on Newton
  (`outputs/v1_tray07/detour_check/`). Seating in the pocket still has to be
  checked on PhysX.
- **Data check**: `src/data/hover_dwell.py --check` checks each recorded
  episode's longest hold (not counting the end), failing anything over 10
  frames.

## Tray DAgger (simulated)

`python -m env.mahjong.tools.dagger`: like `serve.py`, it hands the tray task
to lerobot-eval to run a learned policy, and in the three situations below
the scripted policy takes over and finishes; if the episode succeeds, only
the part after the takeover is recorded (as HG-DAgger does: collect only
the expert's interventions, rather than labeling every step the learner took
with an expert action, which would mean replanning at every step). It rests
on the failure analysis of [pi0.5 continued to 30K](../../../../experiments/mahjong/v1_pi05_tray07_twos_detour_30k_zh_hant.md):
knocked tiles were almost all grasps of the wrong tile, and time-outs after
the pick were mostly tiles stuck tilted on the pocket's rim; the scripted
demonstrations never showed how to recover from a wrong move.

| Rule (`dagger.py`) | Condition                                                                                                                                                                                                                                                        | Basis                                                                                                                                                              |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `wrong_tile`       | not yet picked up; the tile nearest the grasp point is not the target, and the grasp point is within 15 mm (half a tile's length) of its center sideways and within 30 mm above its center                                                                       | the fingertips touch the face about 9 mm above the center, and the grasp comes down from a hover 40 mm along the fingers, so at 30 mm they have not touched it yet |
| `stall`            | not picked up by step 270 (9 s)                                                                                                                                                                                                                                  | the scripted grasp and place take 6.9 to 9.6 s on PhysX, plus the 1 s dwell, within the episode's 20 s                                                             |
| `misplace`         | picked up and in hand, the tile's center within 30 mm of the pocket's center sideways, its lowest corner already less than 5 mm above the top of the tray, and the tile's projection outside the pocket's outline (set down like that, it would rest on the rim) | 11 of the 12 episodes that timed out after the pick at 30K were stuck tilted on the rim                                                                            |

- **The takeover's plan** (`scripted/takeover.py`, a subclass of
  `TrayPolicy`): first lift until the grasp point (the center of the tile in
  hand, when placing) reaches the hover point's height; straight up, keeping
  the fingers' current tilt and the gripper's direction (`push_path`), and
  where that fails (for example with the fingers tilted inward, as
  `push_path` only tilts outward), the nearest IK pose straight above,
  reached by a short move in joint space. After the lift it is just
  `TrayPolicy.reset` (grasp) or `TrayPolicy.place` (place) planning from that
  pose, step for step the same as the original plan (compared by
  `test_mahjong_tray_takeover.py`). The lift's IK has its own fixed random
  stream, and the episode's random stream goes to `reset` as it was.
- **Old behavior unchanged**: `TrayPolicy`, `serve.py` and `record.py` are
  untouched; DAgger is a new subclass and a new tool. Plain and detour plans
  of the same seeds have the same fingerprints before and after
  (`outputs/plan_fingerprint.py`, not under version control).
- **What is recorded**: for each episode, from the takeover step to the end,
  every step's observations (joint angles, both cameras) and the servo
  targets sent, in `recording.py`'s format, with `env_args` also recording
  `dagger` (the policy, evaluation arguments and seed); each demo records
  `takeover_rule`, `takeover_step` and `episode`. Every 25 episodes make an
  HDF5 file, and with `--root` they are converted to a LeRobot dataset as
  they are recorded by `data.isaaclab_to_lerobot`, with `--skip-frames 0`
  (they start mid-episode, with no ghost of the reset). Each episode taken
  over records its rule, takeover step and result in `dagger.jsonl`, and at
  the end `dagger_summary.json` counts takeovers, planning failures and
  successes per rule, with planning times.
- **Seed**: `--seed` has to stay apart from recording (from 200) and
  evaluation (1,000,000), for example 2,000,000.
- **Checks**: in local Docker (Newton, CPU), `test_mahjong_dagger.py` (uv
  environment: rules, writing and converting), `test_mahjong_tray_takeover.py`
  and `test_mahjong_tray_dagger.py` all pass. In the integration test a
  scripted grasp of the wrong tile stands in for the learner: the takeover
  comes at step 67, with the grasp point about 30 mm above the wrong tile,
  lifts to 40 mm and grasps the target instead, the grasp point 0.1 mm from
  the tile's center, lifted 47 mm, with 2 s of planning. Seating in the
  pocket and the success check still have to be checked on PhysX.

## Tray acceptance results

**PhysX**: on 2026-10-11 on a RunPod A40
(`CLUSTER=isaaclab-tray cloud/skypilot/isaaclab/lab.sh`),
`run_tray.py --envs 16 --episodes 4`. The first four rows are the first
version: fingers down only, targets within 0.2298 m, keep-out areas for the
target only, autodiff IK; the last two are the current version, with targets
over the whole pad (`--target-radius 0.3413`):

| Setting                                   | Result          | Time to success | Lift            | Tile in hand vs. planned grasp point (x / y / z) |
| ----------------------------------------- | --------------- | --------------- | --------------- | ------------------------------------------------ |
| Keep-out from the gripper only, no offset | 62/64, 2 pushed | 6.9 to 8.5 s    | 38.8 to 39.6 mm | -3.4 / ±0.8 / -0.7 to -0.1 mm                    |
| Keep-out from the gripper only, 5° offset | 63/64, 1 pushed | 6.9 to 8.6 s    | 38.8 to 39.8 mm | -3.4 / ±0.6 / -0.7 to +0.2 mm                    |
| Slide added, no offset                    | 64/64           | 6.9 to 8.5 s    | 38.8 to 39.7 mm | -3.4 / ±0.6 / -0.6 to +0.2 mm                    |
| Slide added, 5° offset                    | 64/64           | 6.9 to 8.6 s    | 38.9 to 39.8 mm | -3.4 / ±0.6 / -0.7 to +0.2 mm                    |
| Whole pad, no offset                      | 64/64           | 6.9 to 9.7 s    | 36.2 to 39.5 mm | -3.7 to -2.4 / ±0.9 / -0.8 to +0.4 mm            |
| Whole pad, 5° offset                      | 64/64           | 6.9 to 9.6 s    | 34.7 to 39.5 mm | -3.7 to -3.2 / -1.6 to +0.8 / -2.9 to +0.4 mm    |

- All 3 pushes happened as the jaws closed, the pushed distractor touching
  the target's short side or corner; with the slide counted they went away,
  see [Tray layout](#tray-layout).
- `pytest tests/test_mahjong_*.py --physics isaacsim_physx --device cuda:0`:
  232 passed; of the 3 failures, the entry point test failed because the
  `env` package was not installed in the cloud (it passed once installed),
  and the other 2 were tray env tests whose tensors were not on the GPU
  (they passed once fixed).
- The two whole-pad runs had 27 tilted grasps each: 3 at 3°, 9 at 6°, 2 at
  9°, 5 at 12°, 7 at 15° and 1 at 18°, and every place after a tilted grasp
  was seated too.
- The first version's machine was up about 1.5 hours, about $0.8 at the
  usual rates.
- The whole-pad runs took 320 s each; the first try, before planning was
  sped up, was cancelled after more than 30 minutes per run; see choosing a
  pose under [Tray scripted policy](#tray-scripted-policy).

**Newton**: local Docker (CPU), `--pick-only`; the place fails as expected,
see the limitations below:

- Fingers down, `run_tray.py --envs 4 --episodes 2`: all 8 picked up,
  lifted 40.8 to 42.3 mm, the tile in hand x -5.2 mm off (MuJoCo-Warp's
  contacts penetrate about 2 mm more than PhysX's).
- Tilted grasps, `--envs 8 --episodes 4 --target-radius 0.3413`, targets
  over the whole pad: all 32 picked up and lifted 35.4 to 42.1 mm, 14 of
  them tilted 3° to 18°; the tile in hand x -6.3 to -5.1 mm off and z within
  ±1.8 mm.

## Tray limitations

**On Newton MuJoCo-Warp, the tile does not stay in the tray.** When the
gripper touches a tile in the pocket, the tile sinks through the pocket's
floor, the hidden collider and the light box's bottom panel. A tile set
straight into the pocket and let go rests at 11.45 mm (11.5 mm is right), but
sinks once the gripper lets go and rises away; it is the same with a press of
-1.5 mm or 0 and an opening of 0.13 or 0.35 rad, and the solver's buffers do
not overflow. So local Newton only checks the pick and lift, and the place's
acceptance, tests and recording use PhysX.

The problem is MuJoCo-Warp's, unsolved, and v0 hit it first, on 2026-10-01:

- In Newton's own example, switching `SolverMuJoCo`'s `use_mujoco_cpu` from
  True to False, and nothing else, turned a tile seated in the pocket
  (-0.1 mm on MuJoCo C) into one 3 mm low at the release that then sank
  through the 3 mm floor to -20.9 mm. The assets and Isaac Lab's settings
  are not the cause.
- It happens only while a jaw touches the tile as well. A tile left alone on
  the pad or in the pocket, even given -0.1 or -0.3 m/s downward, stays.
- While the tile sinks, the support's constraint force is 0.02 to 0.03 N,
  under the tile's weight of 0.137 N, with the contact normal up and 1.3 to
  4.6 mm of penetration.
- Ruled out, each with no change: Isaac Lab's shape gap of 0.01 set to 0;
  constraint rows overflowing (at most 132 of 300); the solver not
  converging (500 iterations, and 1000 at a tolerance of 1e-10); a
  kinematic tray's armature (a 50 kg dynamic tray sank the tile too); the
  jaws' condim 6; box-box single-point contacts (`enable_multiccd`). A
  pyramidal cone at `impratio` 1 helped standing and rack tasks partly, but
  left the trays at 0.
- Versions then: Newton 1.6.0, warp-lang 1.17.0, mujoco and mujoco-warp
  3.12.0.
