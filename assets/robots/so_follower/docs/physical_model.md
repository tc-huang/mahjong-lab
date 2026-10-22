# Masses, servos, joint ranges and jaw friction

English | [繁體中文](physical_model_zh_hant.md) · [SO follower](../README.md)

## Masses

`assets/robots/so_follower/build_so_follower.py` computes every link's mass,
center of mass and inertia from the meshes drawn on it, in place of
`so101.usda`'s. `so101.usda` also gives each link its full inertia tensor as
`newton:inertia`, which Newton's importer reads before
`physics:diagonalInertia`; the build blocks it, so Newton and PhysX both get
the inertia below:

- each printed part at 50 % of 1240 kg/m³: the owner prints the arm at
  50 % infill in Bambu Lab PLA Basic, whose density is cited in the light
  box's [placement trays](../../../../archive/v0/assets/scenes/lightbox/docs/trays_and_rack.md#placement-trays);
- each STS3215 as 55 g, the owner's figure, spread evenly through its mesh;
- the webcam as its weighed 18 g, a uniform box (see [Webcam](../docs/wrist_camera.md#webcam)).

Collider meshes, the deactivated SO-101 fixed jaw and Menagerie's camera
mount are left out. `customData["masses"]` on `/so101` records the three
inputs and each link's mass.

| Link                  | `so101.usda` | Here    | Drawn on it                                      |
| --------------------- | ------------ | ------- | ------------------------------------------------ |
| `base`, fixed         | 147.0 g      | 151.4 g | base, motor holder, Waveshare plate, one STS3215 |
| `shoulder`            | 100.0 g      | 105.9 g | motor holder, rotation pitch, one STS3215        |
| `upper_arm`           | 103.0 g      | 127.8 g | upper arm, one STS3215                           |
| `lower_arm`           | 104.0 g      | 121.2 g | under arm, wrist motor holder, one STS3215       |
| `wrist`               | 79.0 g       | 75.0 g  | wrist roll pitch, one STS3215                    |
| `gripper`             | 87.0 g       | 90.2 g  | the SO-100 fixed jaw, one STS3215                |
| `camera_mount`        | 12.0 g       | 31.4 g  | the Vinmooog mount, 13.4 g, and the webcam, 18 g |
| `moving_jaw_so101_v1` | 12.0 g       | 12.8 g  | moving jaw                                       |
| Arm                   | 644.0 g      | 715.8 g |                                                  |
| All but `base`        | 497.0 g      | 564.4 g |                                                  |

Before this, the arm was `so101.usda`'s masses with the mount at 100 %
infill and the webcam, 44.7 g on `camera_mount`: 676.7 g.

**Why.** `so101.usda`'s masses come from The Robot Studio's URDF through
Menagerie, and none of those files says how they were made: at which
density and infill, or with the servos in them or not. The assembled arm,
with the webcam, the control board and the screws, weighs about 1 kg. What
is known are the meshes, PLA Basic's density, the owner's infill and a
servo's mass, so the masses are built from those, and each link's center
of mass and inertia follow from the same parts instead of staying
`so101.usda`'s for a different mass. Each input can be replaced on its own
once it is measured. The centers of mass land within 9 mm of `so101.usda`'s,
the wrist's and the moving jaw's on them, so those were likely computed from
the same meshes.

In the zero pose the arm sags a little less than before (see
[Effect](#effect)): the upper and lower arms are heavier, but their centers
of mass sit 7 to 9 mm nearer their joints, and `camera_mount`, at the end of
the arm, is 13.3 g lighter.

**Limits.**

- 50 % infill taken as half the density is a lower bound: the walls and the
  top and bottom layers print solid. At 100 % the arm would be 1083.6 g; the
  weighed 1 kg lies between. Bambu Studio's filament weight for each part
  would replace this estimate.
- The screws, the servo cables, the control board, the USB cables and the
  table clamp are not modelled. With them and the infill's lower bound, the
  model is about 284 g under the weighed arm.
- The 55 g is the owner's figure for one STS3215, not weighed here. Spread
  evenly through its mesh, it puts each servo's center of mass at the mesh's
  centroid, not where its motor and gears sit.

**Effect on the tasks.** At first every Newton task that grasps a tile
failed with these inertias, though not because of them: they set off a bug in
Newton 1.6.0. `SolverMuJoCo` rewrites each body's inertial frame after MuJoCo
compiles it, while MuJoCo keeps its collision BVH in the compiled frame. On
`gripper` the two frames came out 180° apart, the BVH no longer bounded the
fixed jaw, and MuJoCo's midphase dropped the jaw's contacts with the tile.
`Sim` in `archive/v0/src/env/lightbox/newton/scene.py` now runs MuJoCo with its midphase
disabled; how this was found is in the
[note](../../../../archive/v0/src/env/lightbox/notes/2026-10-03-gripper-inertia-and-midphase.md).
With it, in `archive/v0/scripts/newton/benchmark_newton_tasks.sh`'s tasks, 20 episodes
each at seed 0, these inertias and `so101.usda`'s score alike: ReachSingle,
ReachFixed, ReachRandom, TrayRound and TrayRect 20/20 with either, Stand
12/20 against 10/20, RackOne 5/20 against 6/20, and RackTwo 0/20.

## Servos

The six servos are Feetech STS3215, 12 V version, run by LeRobot 0.6.1's
`so_follower` at its defaults: position mode, P 16, I 0, D 32, and the
gripper's `Max_Torque_Limit` at 500 of 1000. `SERVO` and
`GRIPPER_TORQUE_FRACTION` in `assets/robots/so_follower/build_so_follower.py` override the
actuators and joints of `so101.usda` with:

| Parameter          | Value            | Set on                       | From m1                                                                       |
| ------------------ | ---------------- | ---------------------------- | ----------------------------------------------------------------------------- |
| kp                 | 18.2335 N m/rad  | actuator `gainPrm`/`biasPrm` | error_gain × error_gain_ratio × P × 12 V × kt / R                             |
| kv                 | 0                | actuator `biasPrm`           | the back-EMF is in the joint damping instead                                  |
| damping            | 1.2586 N m s/rad | joint                        | friction_viscous + kt² / R                                                    |
| armature           | 0.028 kg m²      | joint                        | armature                                                                      |
| frictionloss       | 0.2 N m          | joint                        | friction_base                                                                 |
| forcerange         | ±6.3796 N m      | actuator, five arm joints    | max_pwm × 12 V × kt / R                                                       |
| forcerange gripper | ±3.1898 N m      | actuator `gripper`           | half of the above, as LeRobot's `Max_Torque_Limit` 500 of 1000 on the gripper |
| max_velocity       | 4.9398 rad/s     | `customData["servo"]` only   | max_velocity                                                                  |
| command_delay      | 0.0041 s         | `customData["servo"]` only   | command_delay                                                                 |

kt, R, error_gain_ratio and the rest are m1's fitted values, in `BAM_M1` in
the build script; error_gain 0.166 and max_pwm 0.97 are `STS3215Actuator`'s
constants in `bam/feetech/actuator.py` at the same commit. `newton:damping`
gets the damping per degree, as the converter wrote it; the other `newton:`
joint attributes get the same numbers as the `mjc:` ones.
`archive/v0/src/env/lightbox/isaaclab/env_cfg.py` uses the same numbers for Isaac Lab's PD
drives.

### Mapping m1 onto MuJoCo

`STS3215Actuator.compute_control` runs the firmware's proportional law on the
duty cycle, and `VoltageControlledActuator.compute_torque` the motor:

```
duty   = clip(error_gain × error_gain_ratio × P × (goal − q), ±max_pwm)
torque = kt × (12 V × duty − kt × q̇) / R
```

Below saturation that is a torque of kp × (goal − q) − (kt² / R) × q̇, with kp
as in the table, and saturated, ±max_pwm × 12 V × kt / R, the forcerange. A
MuJoCo position actuator with that kp and forcerange, and the kt² / R in the
joint damping, is the same law.

BAM's own `python -m bam.to_mujoco --kp 16 --vin 12` at `ca3b3a3` gives kp
16.94 and forcerange 6.58, which this arm used before. Its
`voltage_controlled_to_mujoco` differs from the law above in two places: it
multiplies kp by max_pwm, which is a clip and not a gain, and leaves out
error_gain_ratio, which `compute_control` multiplies in; and it leaves max_pwm
out of the forcerange. Its damping, armature and frictionloss agree.

Two parts of m1 have no MuJoCo counterpart. The firmware moves an internal
goal toward the commanded one at most at max_velocity, and the command takes
command_delay to arrive. `Sim` in `archive/v0/src/env/lightbox/newton/scene.py` applies
both from `customData["servo"]`: the rate limit at every substep, and the
delay rounded to whole substeps, one at 240 Hz. m1's q_offset is the encoder
offset of the fitted servo and is left out.

### Why these

- **Measured on the 12 V servo.** BAM (Rhoban, ICRA 2025) fits a servo model
  to pendulum recordings. PR #20 adds a fit of the STS3215 12 V from 97
  recordings (tip masses 0.21 to 0.61 kg, firmware P 4 to 32) and publishes
  the recordings. It is the only source found that measured the 12 V version.
- **m1.** Its friction is a constant Coulomb and viscous term, which MuJoCo
  joints have; `bam.to_mujoco` warns that the other models cannot be mapped
  exactly, since their friction depends on the load.
- **P 16.** LeRobot's default. kp scales with P: at the servo's factory 32 it
  would be 36.5.
- **The same source as TheRobotStudio's original kp 17.8**, which came from
  `bam.to_mujoco` of BAM's 7.4 V fit (below), here with the 12 V fit, P 16 and
  the two corrections above.

### What was not used

| Values                                                                          | Where                                                                                             | Why not                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| kp 998.22, kv 2.731, forcerange 2.94                                            | `so101.usda` (from Menagerie), and TheRobotStudio's `so101_new_calib.xml` since its PR #141       | Computed, not measured. Gregory119's `calc_actuator_model.py` takes the ST-3215-C047 12 V datasheet's stall and no-load figures, sets the winding resistance to 1 Ω and takes the voltage as P volts per degree of error. BAM measured R = 4.06 Ω and a duty cycle of 0.166 × P per radian, about 0.035 × P volts per degree at 12 V. The script has P 12; 998.22 matches 16. Its author reports an RL sim-to-real transfer with it. |
| kp 17.8, kv 0, forcerange 3.35, damping 0.6, frictionloss 0.052, armature 0.028 | TheRobotStudio's `joints_properties.xml`, which says "Taken from" apirrone's Open_Duck_Playground | The 7.4 V servo. Open Duck Mini's `docs/sim2real.md` says its values are `bam.to_mujoco` of BAM's `feetech_sts3215_7_4V`. They are close to that export of BAM's current 7.4 V m1 at P 32: kp 18.1, damping 0.62, frictionloss 0.052, armature 0.026, forcerange 3.52.                                                                                                                                                               |
| kp 16.82, damping 1.268, frictionloss 0.149, armature 0.0234, forcerange 6.53   | BAM's 12 V m6, PR #20                                                                             | m6's friction depends on load, which the export drops, so it is not exact in MuJoCo.                                                                                                                                                                                                                                                                                                                                                 |
| an earlier 12 V m1 (kt 1.44, R 2.03)                                            | Rhoban/bam PR #5                                                                                  | One fit with no recordings to check it, and it disagrees with PR #20 (kt 2.23, R 4.06; maximum velocity 14.6 against 4.9 rad/s).                                                                                                                                                                                                                                                                                                     |

### Limits

- The mapping is exact for m1 only up to what lives outside the USD: the rate
  limit and the delay are applied by `Sim`, so another simulator loading this
  arm gets neither. BAM marks `bam.to_mujoco` deprecated in favor of running
  its model at every step.
- PR #20's m1 friction (0.19999) and position offset (−0.09999) sit at the
  fit's bounds of 0.2 and ±0.1. The friction is a lower limit; a refit with
  wider bounds may raise it.
- BAM records with D 0 (`bam/feetech/record.py` writes `D_Coefficient` 0);
  LeRobot runs D 32, which nothing here models.
- The fit is of someone else's servos; this arm's may differ.
- forcerange 6.38 N m is the model's max_pwm × 12 V × kt / R. It is above the
  C047 datasheet's stall torque of 30 kg cm (2.94 N m), as quoted by
  `calc_actuator_model.py`.
- On the gripper only `Max_Torque_Limit` is modeled; LeRobot's
  `Protection_Current` 250 and `Overload_Torque` 25 % are not.
- Isaac Lab has no frictionloss: its joint friction is a unitless PhysX
  coefficient.

### Effect

Measured on 2026-10-03 in the `isaaclab3-newton-cpu:c9f9e22` image, with
`archive/v0/src/env/lightbox/newton/scene.py`'s scene and the masses in
[Masses](#masses). Newton's MuJoCo model gets every value above. With the
zero pose as its goal for 2 s, `shoulder_lift` sags 1.77°, `elbow_flex`
1.45° and `wrist_flex` 0.32°, and the arm's bodies move up to 14.5 mm: the
servo has no integral term, so it holds short of its goal
by the load over kp. On the real arm too, then, a goal is not where the arm
ends up.

The scripted policies plan the joint positions they want and send goals that
make up for the difference, as a policy on the real arm can:
`ServoFeedforward` in `scene.py` adds to each goal the model's gravity torque
and the back-EMF damping times the planned velocity, over kp. With it the arm
holds the zero pose to 0.08 mm, under the 2 mm limit of `env.lightbox.newton.scene
--headless`, and tracks moving goals to about 1° a joint. What it cannot know
is the sign of the friction, up to 0.2 N m over kp, about 0.6° a joint, or the
contact loads; the policies leave margin for those (see
`archive/v0/assets/scenes/lightbox/README.md`).

For comparison, Menagerie's kp 998.22 holds the zero pose to 0.33 mm with the
pose itself as the goal, which no STS3215 at P 16 does (measured on
2026-10-01, with `so101.usda`'s masses).

## Joint ranges

The arm joints move within these ranges about the zero pose, in the
simulator and on the real arm. `build_so_follower.py` writes them as the
joints' limits and their actuators' `ctrlRange`, and as
`customData["joint_limits_deg"]` on `/so101`;
`scripts/real/so_follower_home.py` reads them from the USD and writes them
as the servos' position limits. LeRobot 0.6.1's degree mode puts 0 at the
middle of each calibrated range, so every arm joint's range is symmetric
about the zero pose, and the nearer of its two stops sets it.

| Joint           | Range                            | `so101.usda` | Hard stops, arm as built here | Hard stops, SO-100 | Set by                                                                   |
| --------------- | -------------------------------- | ------------ | ----------------------------- | ------------------ | ------------------------------------------------------------------------ |
| `shoulder_pan`  | ±100°                            | ±110°        | ±112°                         | +110°, −124.5°     | the SO-100's stop at +110°, with a round margin                          |
| `shoulder_lift` | ±100°                            | ±100°        | +103.5°, −107°                | +103.5°, −106°     | `so101.usda`, 3.5° inside the stops                                      |
| `elbow_flex`    | ±90°                             | ±96.8°       | +91°, −103°                   | +90°, −104°        | the owner's rest pose, short of this arm's forearm meeting its upper arm |
| `wrist_flex`    | ±95°                             | ±95°         | +102.5°, −104.5°              | +104.5°, −116.5°   | `so101.usda`                                                             |
| `wrist_roll`    | ±150°                            | ±157.2°      | none                          | none               | the cable to the gripper servo; a round number, to check                 |
| `gripper`       | −10° to 100°, LeRobot's 0 to 100 | the same     | −12°, +121.5°                 | closed, +130.5°    | `so101.usda`, unchanged                                                  |

`assets/robots/so_follower/check_joint_stops.py` finds the hard stops on the
meshes: one joint turns at a time from the zero pose, the others held there,
until the link it moves and the link it hangs from overlap 5 mm³ more than
at the zero pose. It fails if a range comes within 3.5° of either arm's
stops, except `elbow_flex`'s, which only has to stop short of this arm's. Angles are positive as `so_follower_zero_pose.py` prints them; the
gripper's are from each model's own closed pose.

What the meshes cannot settle:

- _`wrist_roll`'s cable._ No part stops the joint; the cable from the wrist
  to the gripper servo does, and no model draws it. Before calibrating, turn
  the wrist to ±150° by hand; if the cable pulls, narrow the range to where
  it does not.
- _Cables at the shoulder and elbow._ The loop at the shoulder may pull or
  pinch before `shoulder_lift` or `elbow_flex` reaches its stop. Watch the
  cables while pushing each joint to its stops in `so_follower_home.py`.
- _`shoulder_lift`'s 3.5°._ Screw heads and print error may bring the real
  stops in. `so_follower_home.py` prints a `note:` when a stop comes inside
  the table's range; then set `JOINT_LIMITS_DEG` in `build_so_follower.py`
  to match and rebuild, so the simulator does not go where the arm cannot.
- _`elbow_flex` without a margin._ This arm's meshes leave the forearm
  clear of the upper arm up to +90.5°, but the SO-100's meet at +90°, and
  print error may stop the real arm short of 90°. `so_follower_home.py`
  then prints a `note:` as above.
- _The gripper's closed angle_ with the insert. `so_follower_home.py` takes
  the closed pose held at homing as 0, so the calibration holds; the
  simulator's closed angle may differ by a few degrees.
- _Poses._ The ranges do not keep the arm off the table, the light box's
  walls or the C920's stand: with the forearm level, `shoulder_lift` meets
  the table at +38.5°, and with the upper arm upright, `elbow_flex` meets it
  at +50°. Those depend on the other joints; the tasks' plans,
  `max_relative_target` and a hand near the power keep the arm off them.

Against the tasks, in the Newton benchmark, 20 episodes each at seed 0, with
the inertias and the midphase fix in [Masses](#masses) and the [PLA
friction](#jaw-friction) on the jaws, the trays and the rack: ReachSingle,
ReachFixed, ReachRandom, TrayRound and TrayRect stay at 20/20, but Stand
falls to 15/20, RackOne to 3/20 and RackTwo to 0/20. Before those three
changes the same ranges gave 15/20, 3/20 and 0/20, against 20/20 each with
`so101.usda`'s ranges. Their scripted policies stand a tile up with the
wrist rolled far and the elbow bent past 85°: with either `elbow_flex` back
at ±96.8° or `wrist_roll` back at ±157.2°, all three are 20/20 again, so it
is the two together (measured before the three changes). They fail with "no
quarter turn brings the grasp within reach" or "the tile keeps toppling once
stood up". Episodes recorded before this go past the new ranges where they
did that: the Newton recordings in `dataset/sim_raw/pick_place` reach
`wrist_roll` −153°, and those in `dataset/sim_raw/sequence` `elbow_flex`
96.8° and `wrist_roll` 157°; ReachSingle's pilot stays inside them.

The stand-up in `archive/v0/src/env/lightbox/newton/stand_tile.py`, which the rack
tasks share, now keeps to these ranges: once the tile is let go, the gripper
no longer backs out toward the arm, which took `elbow_flex` past 85° and
knocked the tile over, and it turns the arm to its zero pose before the ready
pose, which kept the fingers from sweeping the standing tile down. With that,
on 2026-10-03, every task, Pick and Sequence included, succeeded in 20 of 20
episodes at seed 0, and in 30 of 30 at seed 1 but for RackTwo's 29, whose
failure was two missed grasps of a tile beside the rack.

## Jaw friction

The jaws' colliders, and the wrist mount's four box colliders, bind
`so101.usda`'s `/so101/Physics/PhysicsMaterial_1`. `JAW_FRICTION` in
`build_so_follower.py` sets it to the values below, taken from `PLA_FRICTION`
in `scripts/lightbox/build_trays.py`, which the printed trays and the rack
use too (see the light box's
[Simulator notes](../../../../archive/v0/assets/scenes/lightbox/README.md#simulator-notes)):

| Attribute                           | Value | Read by                                            |
| ----------------------------------- | ----- | -------------------------------------------------- |
| `physics:staticFriction`            | 0.25  | PhysX                                              |
| `physics:dynamicFriction`           | 0.2   | PhysX, and Newton as MuJoCo's one sliding friction |
| `physxMaterial:frictionCombineMode` | `min` | PhysX, through `PhysxMaterialAPI`                  |

They replace `so101.usda`'s 1.0 for both, which comes from MuJoCo Menagerie's
`so101.xml`, whose `collision_gripper` class gives it with no source. The
torsional friction 0.005, rolling friction 0.0005, `condim` 6, `priority` 1
and `solref` 0.01 stay `so101.usda`'s. The tile's own static 0.5 and dynamic
0.4 (provisional, `assets/objects/mahjong`) do not enter a jaw contact; they
set how the tile slides on the pad, the tray and the rack.

**Why these values.** They are not measured. Stoimenov et al. measured dry
3D-printed PLA against ground steel at 30 to 70 N: static friction 0.20 to
0.30, kinetic 0.14 to 0.23. The values above are the middle of those
ranges. Steel is not a mahjong tile, so they give the order of magnitude,
not the coefficient. They err low on purpose: a simulator that holds a tile
better than the arm teaches grasps that the arm drops, and that only shows
on the arm, after the episodes are recorded and the policy is trained; one
that holds it worse only makes grasps in simulation harder.

**Why `min`.** In a jaw contact MuJoCo takes the jaw's friction alone, as the
jaws' colliders have the higher `priority`. PhysX by default averages the
two materials, which with the tile's 0.4 would give 0.3. With `min` it takes
the lesser, the jaw's 0.2, as MuJoCo does. When two materials' combine modes
differ PhysX uses the larger mode, and `min` ranks above the tile's default
`average`.

**Effect on the tasks.** The scripted policies grasp as well at the lower
friction. Newton, seed 0, the jaw material overridden on the session layer:

| Jaw friction | TrayRect, 10 episodes | Stand, 20 episodes | RackOne, 20 episodes |
| ------------ | --------------------- | ------------------ | -------------------- |
| 1.0          | 10/10                 | 12/20              | 5/20                 |
| 0.5, 0.3     | 10/10                 | not run            | not run              |
| 0.2          | 10/10                 | 15/20              | 3/20                 |
| 0.15         | 10/10                 | not run            | not run              |

Stand and RackOne move within their usual spread, which the
[joint ranges](#joint-ranges) set.
In `archive/v0/scripts/newton/benchmark_newton_tasks.sh`'s tasks, 20 episodes each at
seed 0, with these values on the jaws, the trays and the rack: ReachSingle,
ReachFixed, ReachRandom, TrayRound and TrayRect 20/20, Stand 15/20, RackOne
3/20 and RackTwo 0/20.

**Limits.**

- The coefficients are PLA on steel, not on a tile, and at 30 to 70 N; the
  normal force in a grasp is not known.
- The wrist mount's colliders share the material. The mount is PLA too; the
  webcam's case is another plastic, and rarely touches anything.
- PhysX has not run with these values; Newton has.

**When to measure.** If on the real arm a tile slips or turns between the
jaws where the simulated arm holds it, the real friction is below 0.2.
Measure it then with the tilt test in
[`experiments/friction`](../../../../experiments/friction/README_zh_hant.md) and
set `JAW_FRICTION` from the result.
