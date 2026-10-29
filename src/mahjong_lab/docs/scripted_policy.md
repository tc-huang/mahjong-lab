# Scripted policy (Reach)

English | [繁體中文](scripted_policy_zh_hant.md) · [Mahjong simulation environment v1](../README.md)

The scripted policy generates the demonstration data. It reads the env's
state directly (the target tile's pose) rather than images, and plans on the
arm's own Newton and MuJoCo model, so it does not depend on which physics
engine the scene uses. It lives in `scripted/`: `reach_policy.py` plans each
episode, `feedforward.py` compensates for the servos' sag, and
`reach_bridge.py` reads the env's state and replans at the start of each
episode. All 136 episodes over 17 values of N succeed on Newton and PhysX; see
[Acceptance results](implementation.md#acceptance-results). How to run it is under
[Tools](../README.md#tools); how the scripted layer fits together, for
every task, is in [Scripted policies and experts](scripted.md).

## How research and frameworks do it

| Source                                                                                                                                | Approach                                                                                                                                                  | Pre-grasp point        | Switches when                                                   |
| ------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | --------------------------------------------------------------- |
| [ALOHA / ACT `scripted_policy.py`](https://github.com/tonyzhaozh/act/blob/main/scripted_policy.py)                                    | timestamped waypoints, the end effector interpolated linearly in Cartesian space, open loop                                                               | 8 cm above the target  | time                                                            |
| [Isaac Lab `lift_cube_sm.py`](https://github.com/isaac-sim/IsaacLab/blob/main/scripts/environments/state_machine/lift_cube_sm.py)     | a state machine of REST, above the object, at the object; actions are absolute end-effector poses, turned into joint angles by `DifferentialIKController` | 10 cm above the target | position error under 1 cm, held for a minimum time (0.2 to 1 s) |
| [ManiSkill PickCube](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/examples/motionplanning/panda/solutions/pick_cube.py) | mplib screw motion, to the pre-grasp point and then the grasp pose                                                                                        | 5 cm above the target  | planning done                                                   |
| [RLBench](https://arxiv.org/abs/1909.12271)                                                                                           | waypoints given when the task is built, joined by a motion planner                                                                                        | per task               |                                                                 |

What they share: go to a pre-grasp point above the target, descend
vertically, and move on only once there. These frameworks use stiff
industrial arms with centimeter tolerances, and none of them deals with
gravity sag; our servos are P control only and the tolerances are in
millimeters, so the sag has to be compensated separately; see
[Gravity sag](#gravity-sag).

Read on 2026-10-07. The source is each project's main branch, so Isaac
Lab's is not the `c9f9e22` this project uses; for RLBench only the paper's
abstract was read.

## Design

| Item                | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Phases              | rest pose → pre-grasp point above the target → straight down to the hover height → hold, with the env judging the 1 s dwell. Phases switch on time, as ACT's scripted policy does: stage 16 measured it that way and it met every margin; on Newton the joints stop inside the friction dead band, so "error within threshold" is not always reachable                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| IK                  | Newton's `IKSolver`, the same one that measured `reach.json`; stage 9 checked it against Isaac Lab's FK to within 6.4 × 10⁻⁸ m. The hover point is solved first, requiring no collider below the tip, and the passing solutions are tried nearest to the current pose in joint space first. Then the vertical line from the hover point up to the pre-grasp point is solved every 1 mm, the whole path keeping every collider above the hover point, as MoveIt plans an approach back from the grasp: all points are solved in one batch from the hover solution and taken if no joint turns 2° or more between neighboring points, like MoveIt's `jump_threshold` (point by point the most is 0.38°, while a change of configuration is tens of degrees); otherwise the points are solved one by one, each starting from the solution below it. If the path does not work out, the next hover solution is tried |
| Sag compensation    | feedforward: the target sent = the angle wanted + (τ + friction × the last direction of turning) / kp, τ being the inverse dynamics (inertia, armature, gravity, damping) of the planned q, q̇ and q̈, computed with `mj_inverse` on a separately built MuJoCo arm model, usable for PhysX, Newton and the real arm alike. The friction term is added on Newton only; see [Gravity sag](#gravity-sag)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Pre-grasp height    | drawn uniformly from 5 to 10 cm each episode: the low end is ManiSkill's 5 cm and the high end Isaac Lab's 10 cm; the whole descent keeps every collider above the hover point                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Hover height        | drawn uniformly from 3 to 8 mm each episode: after the stage 19 fix the tip holds within −2.6 to +1.64 mm of the planned height, so the low end keeps the tip off the face and the high end keeps it under 10 mm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Randomness          | the two heights have their own random stream, which leaves the layout alone; the same seed lays out the same tiles                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Timing              | two segments: from the current pose to the pre-grasp point in a straight line in joint space, then from the pre-grasp point to the hover point along the path solved above; both follow a min-jerk time law, timed so the fastest joint's peak speed on the path is at most half the servos' speed limit (`max_velocity` in `layout.json`, 4.94 rad/s); from rest to hover takes 1.0 to 2.2 s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Gripper             | closed at its lower limit of -10° throughout, as when `reach.json` was measured                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Start offset        | set by the env's `start_offset_deg` (see the start pose under [Task](reach.md#task)); the policy plans from wherever the arm is, so the demonstration's labels come out right on their own                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Hover perturbations | `ReachPolicy(perturb=True)`, off by default; see [Hover perturbations](#hover-perturbations)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |

Randomizing the two heights was the owner's decision.
[Belkhale et al., NeurIPS 2023](https://arxiv.org/abs/2306.02437) point out
that inconsistent demonstrated actions in the same state (action divergence)
lower data quality, and that state diversity does not always help: the
height drawn each episode cannot be seen in the images or joint angles, so
with the arm in the same place the demonstration sometimes goes down and
sometimes keeps going up, which is exactly that. If training suffers from
it later, the heights can go back to fixed.

## Hover perturbations

DART-style demonstrations ([Laskey et al., CoRL 2017](https://arxiv.org/abs/1703.09327)):
while the arm holds at the hover point, the target sent to the servos pushes
the tip off a little and brings it back, while every step's label stays the
hover point's original target. The model thus sees images and states that
have already drifted, and learns to pull back from there. On the real arm,
pi0.5 drifted slowly after stopping over a tile and moved on to another,
the tip sliding 3 to 29 mm before it switched
([problem 5 of the first real-robot test](../../../experiments/mahjong/v1_pi05_real_first_test_zh_hant.md#問題-5停在牌上之後換到別張牌));
the original demonstrations held perfectly still for about 1 s and never
showed pulling back.

| Item                | Decision                                                                                                                                                                                                                                                                                                                                     |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Only while hovering | the hover target is a fixed pose that points back home wherever the arm has been pushed; the moves before it switch on time, so after a push the next step's target is just a point on the schedule, not necessarily the way back                                                                                                            |
| How many            | 1 or 2 per episode                                                                                                                                                                                                                                                                                                                           |
| One perturbation    | hold at the hover point 0 to 0.5 s → move the tip in a straight line to the offset point, 0.4 to 1.0 s → hold 0 to 0.3 s → come back the same way, 0.3 to 0.6 s; all min-jerk, with the joints' peak speed within the planned limit                                                                                                          |
| Offset              | horizontal: half-normal with σ 6 mm, capped at 20 mm, in a uniform direction, mostly under half a face's width (11 mm); upward: uniform from 0 to 10 mm, with the tip at least 4 mm above the face (1 mm above the hover height's low end, for tracking error); `wrist_roll`: normal with σ 3°, capped at 10°, turned linearly along the way |
| Touching no tile    | IK is solved every 1 mm along the path, and neither the path nor the `wrist_roll` turn takes any collider below the hover point; all faces are at the same height, so none can be touched. If it cannot be solved, it is drawn again, and after 16 failures that perturbation is skipped                                                     |
| Labels              | `actions` records the targets sent (with the perturbation), `intended_actions` the original targets; the converter uses the latter as LeRobot's `action`. Without perturbations the two are the same                                                                                                                                         |
| Success             | success needs a full 1 s within range after the perturbation ends (where judging starts, under [Success and failure](../tasks/README.md#reach))                                                                                                                                                                                              |
| Random draws        | drawn after the policy's own random stream, so a seed plans the same as without perturbations                                                                                                                                                                                                                                                |

The ranges are a starting point inferred from the real arm's drift. As DART
does, the model trained on them was then left hovering in the simulation
(`serve.py --full-length`): of its 52 successful episodes, none drifted off
to another tile once settled, all ending with the tip over the target
([pi0.5 reach07 DART](../../../experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md#停住之後不會漂走)). Whether the real arm stops drifting too is
still to be measured on it.

A trial run in the local Docker image (Newton, CPU) on 2026-10-10,
`run_reach.py --num-tiles 7 --faces twos --envs 8 --episodes 4 --start-offset-deg 5`:

| Setting               | Ended        | Time to success | Least clearance of the lowest collider above a face |
| --------------------- | ------------ | --------------- | --------------------------------------------------- |
| With perturbations    | 32 succeeded | 3.1 to 6.2 s    | 2.2 mm                                              |
| Without perturbations | 32 succeeded | 2.0 to 3.1 s    | 1.8 mm                                              |

Neither pushed a tile, and the peak constraint rows were the same. The least
clearance comes from the hover's own sag (once still, the tip is up to
2.6 mm below plan), and the perturbations did not make it smaller.

## Gravity sag

**How the servo exerts force.** In position mode the STS3215 is a P
controller (LeRobot 0.6.1 writes P 16, I 0, D 32). In BAM's fit its torque is

```
τ = kp · (q_goal − q) − b · q̇
```

`q_goal` is the target angle sent and `q` the actual angle; kp, 18.2 N·m/rad,
is the stiffness P 16 gives, and b, 1.26 N·m·s/rad, is viscous friction plus
back EMF. The force is proportional to how far the joint is from its target:
at the target, there is no force.

**Why it stops below the target.** At rest (q̇ = 0), the servo's torque has
to hold exactly the gravity torque g(q):

```
kp · (q_goal − q) = g(q)   →   q_goal − q = g(q) / kp
```

The arm has to sit a little below its target for the servo to have the force
to hold it. This is the steady-state error of a controller without an
integral term under load, not a bug; in chapter 11 of
[Modern Robotics](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-4-motion-control-with-torque-or-force-inputs-part-1-of-3/),
gravity makes the error equation inhomogeneous, so the error does not
converge to 0.

**How big.** Measured under [Effect in the arm's README](../../../assets/robots/so_follower/docs/physical_model.md#effect):
with the zero pose as the target, `shoulder_lift` sags 1.77°, `elbow_flex`
1.45° and `wrist_flex` 0.32°, with links moving up to 14.5 mm. That puts the
gravity torque on the shoulder at about 0.0309 rad × 18.2 ≈ 0.56 N·m. Angle
errors grow along the arm: the tip is about 0.3 m from the shoulder, so
0.03 rad is about 1 cm, and stage 9 measured 1.3 cm. The height tolerance is
only -1 to 10 mm, so without compensation the episode fails, or even presses
on the tile.

**Why not raise kp.** kp is fitted to the real arm, whose P LeRobot fixes at 16. A larger kp in the simulation would make it differ from the real arm,
and actions learned there would be off on the real one. For comparison,
Menagerie's kp of 998 holds the zero pose within 0.33 mm, which an STS3215 at
P 16 cannot do.

**The fix: feedforward.** The error g(q) / kp can be computed, so add it to
the target up front:

```
q_goal = q_want + g(q_want) / kp + b · q̇_want / kp
```

The second term cancels gravity, so at rest the actual angle lands on
`q_want`; the third cancels the damping's drag while moving. g(q) comes from
the arm's dynamics model (each link's mass and center of mass) by the
recursive Newton-Euler method. v0's `ServoFeedforward` did this, holding the
zero pose within 0.08 mm, with each joint about 1° off while moving.

While moving, the torque that accelerates and decelerates the arm has to be
added too, which is the full inverse dynamics (the feedforward of section
11.4 of [Modern Robotics](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-4-motion-control-with-torque-or-force-inputs-part-1-of-3/)):

```
τ      = M(q) · q̈_want + c(q, q̇_want) + g(q) + b · q̇_want
q_goal = q_want + τ / kp
```

M is the inertia matrix, including the motor rotors' armature; c is the
Coriolis and centrifugal terms. At rest q̇ and q̈ are both 0, and τ is just
g(q). v1 computes τ with MuJoCo's `mj_inverse` with constraints off
(`mjDSBL_CONSTRAINT`), so joint limits and Coulomb friction stay out of it;
friction is added separately.

v1's implementation is `scripted/feedforward.py`:
`newton.solvers.SolverMuJoCo` builds the MuJoCo model from the arm's USD and
reads kp, damping and armature from there too, the same source as the
`layout.json` that Isaac Lab's drives use. Measured on 2026-10-07 in Docker
(Newton, CPU), 4.5 mm above 6 target tiles drawn by `Sampler`, held for
1.5 s: without compensation the tip was up to 11.5 mm off and 2.7 to 9.6 mm
low, with `shoulder_lift` 1.95° and `elbow_flex` 0.88° short; with the
feedforward it was at most 0.002 mm off. `tests/test_mahjong_feedforward.py`
checks it every run: uncompensated it has to miss the height's lower bound
by 1 mm, and compensated it has to stay within `IK_TOLERANCE` (0.1 mm).

**What it cannot cancel.** Feedforward only cancels forces it can compute:

- Coulomb friction: about 0.2 N·m on the real arm, 0.2 / 18.2 ≈ 0.6°, in a
  direction that depends on which side the arm turned from; at the shoulder
  alone that can put the tip about 3 mm off. Newton reads the same 0.2 N·m
  from `newton:friction` in the arm's USD (Isaac Lab's
  `joint_friction_coeff`), while PhysX does not read it from USD, so Newton
  and the real arm have it and PhysX does not; the `friction` of Isaac Lab's
  actuator could give PhysX the same torque threshold, which stage 19
  decided not to add for now. For a planned motion, the direction each joint
  last turns is known, so the feedforward can cancel it, as measured below;
  what is left is where in the dead band the joint stops.
- Errors in the mass model: link masses are estimated from the meshes, PLA
  density and infill, not weighed.
- Contact forces.

So the hover height's range has to allow for these residuals and cannot use
the whole -1 to 10 mm.

**Error while moving (stage 19).** All 136 episodes succeeded on Newton at
stage 18, but at stage 19 the same policy pushed a tile once in every 8
episodes on PhysX: right after the descent the tip was 3 to 7 mm below plan,
before coming back to the hover point. There were two causes, each hiding
the other:

- **Newton counted the damping twice.** The arm's USD follows BAM's
  `to_mujoco` and writes b as the joint's own damping, with no kv on the
  actuator, while `assets/so101.py` also set `damping=b` on Isaac Lab's
  drive. Newton reads both, for 2b in total; PhysX does not read the joint
  damping in USD, for b. The doubled damping slowed the arm on Newton, still
  about 15 mm behind plan when the descent ended, so no overshoot showed. The
  fix is `ServoDampingCfg`: the drive damping is 0 on Newton and b on PhysX
  as before, so both have it once. OvPhysX (`physics=ovphysx`), PhysX
  without Kit, added later, reads both of the USD's values as Newton does:
  its ovruntime seeds the joints' viscous friction from `newton:damping` and
  their friction efforts from `newton:friction` (`ParseJoint.cpp`). So it
  takes Newton's side: no drive damping, and the feedforward adds the
  Coulomb friction back (`scripted/bridge.py`'s `coulomb`).
- **Inertia was not compensated.** The old feedforward had only g(q) and
  b · q̇, without M(q) · q̈. With the damping right, the arm did not slow down
  enough and overshot downward as the descent ended.

On Newton, with the damping counted once and friction removed, PhysX's
overshoot came back: 4 of 8 episodes pushed a tile, the deepest 9 mm below
plan. With M(q) · q̈ added, all 8 succeeded, at most 1.7 mm low.

**Measured (stage 16, damping still counted twice, no inertia term yet).**
On 2026-10-07 in Docker (Newton, CPU), 4.5 mm above the target tiles of
`Sampler`'s first 64 episodes, descending from rest by way of a 5 cm
pre-grasp point, with the joints' peak speed at half the servos' limit, then
holding for 1 s:

| Compensation                                          | Tip error (8 targets) | Height error                                                                                                                   |
| ----------------------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Gravity feedforward only                              | up to 3.40 mm         | +0.4 to +2.95 mm, holding above                                                                                                |
| Plus feedback trimming (as `hold_pose.py` does, 0.3°) | up to 1.65 mm         | −1.54 to −0.04 mm; with the threshold at one encoder count, 0.088°, it does not converge within 2 s and hunts in the dead band |
| Plus friction feedforward (chosen)                    | up to 1.69 mm         | −1.06 to +0.26 mm                                                                                                              |

The chosen approach over 64 targets: height error −1.82 to +1.69 mm (median
−1.30), at most 2.79 mm horizontally, and joints at most 0.59° off, close to
the dead band's 0.63°; on the way down the tip comes no closer than 2.68 mm
to the face. With the joints' peak speed at 0.1, 0.25, 0.5 and 1 times the
servos' limit, the tip strays from the planned path by up to 6.6, 9.3, 12.3
and 20.7 mm while moving, while the error once still does not depend on
speed.

**What was not chosen.**

| Approach                                                         | Why not                                                                                                                                                   |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Feedback correction step by step (integral, like `hold_pose.py`) | needs no model, but takes time to converge and still sags during the descent; Modern Robotics also warns that an integral term can destabilize the system |
| Isaac Lab's `gravity_compensation_forces`                        | at `c9f9e22` only the Newton backend implements it, and PhysX raises `NotImplementedError`; nor is it any use on the real arm                             |

## To be measured

The pre-grasp height, the hover height's range and the speed ratio were
measured at stages 16 and 19; see [Parameter sources](design.md#parameter-sources).

| Item                      | How to measure                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The real stand            | `front_cam`'s stand is beyond the far side of the pad, facing the arm, and empty in the simulation; `cameras.front_cam.stand` in `layout.json` records it: following v0's stand model, a 1.5 cm square post under the C920 model's screw hole (about 3.05 cm behind the lens), a 7 cm square base, and the C920 body as the model's outline. `scripts/check_camera_stand.py` puts targets as far out as the layout allows (along the center line and every 2 cm to either side, yaw every 30°) and plans from rest at both ends of both heights, each time with 16 IK starting seeds: the IK's starting point picks the arm's configuration, and for the same target on the center line the 16 seeds give clearances to the post from 16.5 to 37.8 mm. On 2026-10-08, of 4,992 plans the closest was the wrist camera mount at 16.5 mm from the post (target on the center line, x = 0.094 m, seed 4), with the body at 54.5 mm and the base at 60.6 mm. With the lens 9 mm beyond the far edge of the pad, it went 3.3 mm into the post; see [Framing front_cam](reach.md#framing-front_cam). This measures planned poses, without servo sag or tracking error, which the 1 cm threshold allows for; check it on the real arm too |
| The real arm's static sag | all the sag above was measured in the simulation, never directly on the real arm, and `hold_pose.py` corrects it by feedback, which hides it. To measure: for a few hover poses, send fixed targets without feedback correction, approaching once from the larger and once from the smaller angle side, holding 2 s each, and compare with `feedforward.py`'s g(q) / kp; the mean of the two sides shows whether the gravity model is right, and their difference shows friction. For why it matters, see [5.6 of the first real-robot test](../../../experiments/mahjong/v1_pi05_real_first_test_zh_hant.md#56-下垂怎麼產生)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
