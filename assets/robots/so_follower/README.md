# SO follower, 12 V, Vinmooog wrist webcam

English | [繁體中文](README_zh_hant.md)

The real arm is an SO-100 follower with 12 V STS3215 servos and a Vinmooog
1080p webcam on The Robot Studio's wrist mount for it.
`so_follower_12v_vinmooog.usda` simulates it on newton-assets' SO-101 USD,
and every light box scene from `scripts/lightbox/build_lightbox.py` uses it.

The directory is named after LeRobot's `so_follower`, the one robot class
behind both the `so100_follower` and `so101_follower` types. The file name
gives the variant: the servo version and the wrist camera. The two
generations share the follower's kinematics, while the servo parameters
follow the servo version; see [SO-100 and SO-101](#so-100-and-so-101).

```
uv run assets/robots/so_follower/fetch_so_arm.py        # the upstream inputs, ~10 MB
uv run assets/robots/so_follower/build_so_follower.py   # the generated files below
uv run assets/robots/so_follower/check_so_follower.py   # re-measure the inputs, check the fit
```

Run the first two before loading any scene: the arm references the fetched
`so101.usda`, and the mount's mesh is built, not committed.

The scripts that build and check the arm sit next to it, and run with uv from
the repository root, as `uv run assets/robots/so_follower/<name>.py`:

| Script                 | Does                                                                         |
| ---------------------- | ---------------------------------------------------------------------------- |
| `fetch_so_arm.py`      | fetches the pinned upstream inputs into `assets/robots/so_follower/upstream` |
| `build_so_follower.py` | builds the arm with its 12 V servos and the Vinmooog wrist webcam            |
| `check_so_follower.py` | re-measures the upstream meshes and checks how the mount and webcam fit      |
| `fit_wrist_camera.py`  | fits the mount's turn and the optics' tilt to a frame of the real webcam     |
| `build_zero_jig.py`    | builds the zero-pose jig's two stands, for calibrating the real arm          |
| `check_zero_jig.py`    | checks the zero-pose jig on the SO-100 and the SO-101                        |
| `check_joint_stops.py` | finds the joints' hard stops on the meshes and checks the joint ranges       |

| File                                      | Contents                                                                                     | Tracked |
| ----------------------------------------- | -------------------------------------------------------------------------------------------- | ------- |
| `so_follower_12v_vinmooog.usda`           | the arm, generated; references `upstream/newton_robotstudio_so101/usd_structured/so101.usda` | yes     |
| `vinmooog_webcam.usda`                    | the webcam, generated                                                                        | yes     |
| `webcam_mount_wrist.usdc`                 | the upstream `Webcam_Mount_Wrist.stl` in meters, in its STL frame, generated                 | no      |
| `zero_jig_rear.stl`, `zero_jig_front.stl` | the [zero-pose jig](#zero-pose-jig)'s stands, generated                                      | no      |
| `upstream/sources.toml`                   | the upstream inputs, pinned to exact commits                                                 | yes     |
| `upstream/<name>/`                        | the fetched inputs                                                                           | no      |

The fetched files are not committed: most meshes are over the 1 MiB
`check-added-large-files` limit. `assets/robots/so_follower/fetch_so_arm.py` checks every file
against the git blob SHA-1 in the pinned commit and each Git LFS object
against the SHA-256 in its pointer, so every fetched file is byte-identical to
upstream. A directory is only re-downloaded when its entry in `sources.toml`
changes, or with `--force`. Each fetched directory also holds `.source.json`,
the entry it was fetched from.

## The model used here

`so_follower_12v_vinmooog.usda` references `newton_robotstudio_so101`'s
`usd_structured/so101.usda` and overrides it. It keeps that file's prim
paths, joint names, ranges and zero, links, collision shapes and MuJoCo
attributes, but not its masses.

### Why an SO-101 model

- **Only the SO-101 has a USD for Newton.** The light box runs on Isaac Lab
  with Newton and loads USD. newton-assets has `robotstudio_so101` and no
  SO-100, at the pinned commit and on `main` as of 2026-10-01. The SO-100
  models are `so100.urdf`, which has no actuators, and Menagerie's
  `trs_so_arm100` MJCF; none of the sources in
  [Models available](#models-available) converts either to USD.
- **The scene follows NVIDIA's SO-101 workshop.** The light box is modeled
  on [Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop)'s
  scene; see [`assets/scenes/lightbox`](../../scenes/lightbox/README.md).
- **It matches LeRobot's interface.** LeRobot 0.6.1 drives the SO-100 and
  the SO-101 with one `SOFollower` class, whose motors are `shoulder_pan` …
  `gripper`, and with `use_degrees` puts 0 degrees at the middle of each
  calibrated range. The SO-101 model has the same joint names and puts each
  joint's zero at the middle of its range, so `src/data/sim_to_lerobot.py`
  converts recorded joints by unit alone. `so100.urdf` has the names but its
  zero is the old calibration's; `trs_so_arm100` has neither.

What the substitution leaves out, from [SO-100 and SO-101](#so-100-and-so-101):
`so100.urdf`'s heavier links (0.608 kg against 0.485 kg) and its different
joint ranges.

### What changed, and why

- **The wrist camera.** Under `gripper`, the `camera_mount` body's Menagerie
  mesh and its two box colliders are deactivated; it gets The Robot Studio's
  Vinmooog mount, the webcam, four box colliders set up like `so101.usda`'s
  gripper colliders, and their mass. It stays fixed to `gripper`. Why: the
  real arm carries this webcam on this mount, not Menagerie's camera mount,
  so a policy trained in simulation sees what it will see on hardware. See
  [Wrist camera](#wrist-camera).
- **The fixed jaw.** `wrist_roll_follower_so101_v1`'s mesh is deactivated and
  the SO-100's `Updated_Wrist_Camera_Insert.stl` is drawn in its place, as
  `wrist_camera_insert`, with the same material. Why: the owner's arm has the
  insert, which carries the mount's nut. Its STL shares the SO-101 jaw's
  frame and the two differ only below the fingers, at z < 40 mm, so the
  SO-101 jaw's colliders stay.
- **The servo parameters** of the six actuators and their joints. Why: the
  real servos are the 12 V STS3215 run at LeRobot's P 16, and `so101.usda`'s
  kp 998.22 was computed from a datasheet, not measured; these come from
  BAM's fit to recordings of the 12 V servo. See [Servos](#servos).
- **The masses** of every link, with their centers of mass and inertia.
  Why: `so101.usda`'s are estimates of unknown origin, and the assembled arm
  weighs about 1 kg; these are built from the meshes, the filament's density,
  the owner's 50 % infill and 55 g a servo. See [Masses](#masses).
- **The arm joints' ranges**, and their actuators' `ctrlRange`, to ±100°,
  ±100°, ±90°, ±95° and ±150° from `shoulder_pan` to `wrist_roll`. Why: the
  real arm's calibration is centred on the zero pose and its servos stop at
  the same ranges, which stay inside the SO-100's and the SO-101's hard
  stops; `so101.usda`'s `elbow_flex` went past the forearm meeting the upper
  arm, and `elbow_flex` reaches the owner's rest pose at 90°. See
  [Joint ranges](#joint-ranges).
- **The color** of the eleven printed parts' materials, to Bambu Lab PLA
  Basic Gold (10401), `#E4BD68`; the STS3215 servos stay black. Why: the
  real arm is printed in it, and every scene then shows the same arm.
- **A `simulator` variant set** on `/so101`. `newton`, the default, keeps
  `so101.usda`'s MuJoCo actuators and its fixed joint to the world, for
  Newton loading the arm as it is. `isaaclab` deactivates the six
  `MjcActuator`s under `/so101/Physics` and
  `/so101/Geometry/base/PhysicsFixedJoint`: Isaac Lab drives the joints with
  its own PD actuators, under PhysX and Newton alike, and places the arm per
  environment and fixes the root itself (`fix_root_link`). The colliders'
  physics materials, also under `/so101/Physics`, stay, so both simulators
  get the same friction.
  `src/env/lightbox/isaaclab/env_cfg.py` spawns it with
  `variants={"simulator": "isaaclab"}`. Why: one arm file for both
  simulators, with what differs between them in plain sight.
- **The jaws' friction**, static 0.25 and dynamic 0.2 in place of 1.0, with
  PhysX told to take the lesser of two materials'. Why: `so101.usda`'s 1.0
  has no stated source and is several times the published friction of
  printed PLA, and a simulator that holds a tile better than the arm teaches
  grasps the arm drops. See [Jaw friction](#jaw-friction).

Not changed: the SO-101's links and collision shapes, and the gripper's
range.
`customData["sources"]`, `customData["servo"]` and `customData["masses"]` on
`/so101` and
`customData["webcam"]["source"]` on `/Webcam` name the inputs listed in
[Sources](#sources).

## Wrist camera

### How the mount was placed

1. **Which parts.** Upstream's
   [README](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md)
   lists two prints: `Updated_Wrist_Camera_Insert.stl`, an SO-100 fixed jaw
   with a nut slot, "not needed for SO-101", and `Webcam_Mount_Wrist.stl`,
   bolted to that nut with one M3 x 12 and holding the webcam with two
   M3 x 35. The owner's arm has both: the insert is its fixed jaw.
2. **Where the tab bolts on.** The tab's flat face and hole were measured on
   the STL, and the insert's one nut pocket, in its outer face at
   y = -24.00 mm, x = -5.0, z = 23.40. The insert's STL shares the frame of
   the SO-101 fixed jaw (`wrist_roll_follower_so101_v1`, whose face is at
   y = -24.22 with pockets at x = -5.0 and 3.1, z = 24.35). The tab is placed
   with its face flat on the insert's face and its hole on that pocket's
   axis.
3. **Which way round.** That leaves the turn about the bolt. Upstream's
   photos (`media/cam_mount1.jpg`, `cam_mount2.jpg`, on an SO-100) show the
   tab's round end toward the jaw tips and the arm running back toward the
   wrist, with the webcam hanging below the gripper servo; any other turn
   points the lens at the wrist or off to the side. That fixes the turn only
   roughly, so it was fitted on 2026-10-03 to the owner's `gripper_cam`:
   overlaid with `scripts/real/compare_camera.py`, the fixed jaw sat 35 to
   40 px right of the model's, and turning the mount -3.5 degrees about the
   bolt (`MOUNT_TURN_DEG`) lines the outlines up; each degree moves the jaw
   about 11 px. A refit after the bolt was tightened kept it; see
   [Fitting the mount to the real webcam](#fitting-the-mount-to-the-real-webcam).
   The matrix is in `frames()`.
4. **How the webcam sits.** The cradle's shape fixes it (see
   [Mount](#mount)): the webcam lies face down with its lens bezel in the
   floor's hole, its 26 mm height clamped between the tapered walls, and its
   back under the M3 x 35 pair. The listing's 23 mm depth (lens included)
   splits as a 3 mm bezel and a 20 mm body, which fits. The same refit put
   the jaws 25 to 30 px low in the image: the optics look 2.25 degrees off
   the body, about the image's x through the lens (`OPTICS_TILT_DEG`).
   Tilting the body that much would cut it into the cradle, so only the
   camera frame, `camera_mount/webcam/optics`, carries it. The lens then
   looks 36.1 degrees off the gripper's axis toward the jaws.
5. **Upside down.** One cradle wall has a gap for the clip's neck, which sets
   the webcam's roll in upstream's build. Here the clip stand is off, and the
   model has the webcam turned 180 degrees about its lens, so the jaws show at
   the bottom of its image. The owner's webcam gives its image the other way
   up, jaws at the top, so its frames are turned 180 degrees in software to
   match: `rotation: 180` in LeRobot's camera config, `--rotate-180` in
   `scripts/real/compare_camera.py`. Its intrinsics stay those of the
   unrotated frames.
6. **Into the simulation.** The mount and the webcam hang under
   `camera_mount`, which already has a fixed joint to `gripper`. Its mass
   is the printed mount at the arm's 50 % infill (see [Masses](#masses))
   plus the webcam as a uniform box;
   its colliders are one box each for the webcam, the cradle, the tab and
   the arm between them.

`assets/robots/so_follower/check_so_follower.py` redoes steps 2 and 4 from the fetched meshes
and fails if any constant in the build script is more than 0.01 mm off. It
also checks the built arm: the mount and the webcam do not cut into the fixed
jaw, the gripper servo or the moving jaw; the webcam presses 46 mm³ into the
tapered walls (the clamp), and nothing else overlaps; both jaw tips land in
the bottom half of the webcam's image.

### Fitting the mount to the real webcam

The photos and the measured parts leave the webcam's pose a few degrees off,
which shows up as the jaws sitting tens of pixels away from where the
simulated `gripper_cam` draws them. `assets/robots/so_follower/fit_wrist_camera.py`
fits it from one frame of the real webcam. On 2026-10-03 it took the outline
of the fixed jaw from 7.2 px to 4.8 px from the frame's edges, on average:

![The fixed jaw's outline over a real gripper_cam frame, before and after the fit](media/wrist_camera_fit.jpg)

**What it fits.**

- _Only the fixed jaw._ It is bolted to the mount, so it stands still in the
  webcam's image whatever the joints do; the moving jaw moves with the
  gripper's opening and is left out. `check_so_follower.py` prints where
  each jaw tip lands on the sensor: the fixed jaw's is the one left of the
  moving jaw's.
- _The score._ The insert's mesh is projected through the model's camera, and
  each point of its outline is scored by its distance to the nearest edge in
  the frame (OpenCV Canny), capped at 10 px so the desk and cables cannot
  pull the fit; the score is the mean.
- _Two angles._ `MOUNT_TURN_DEG`, about the bolt, the one freedom the photos
  left open, moves the jaw across the image, about 11 px a degree.
  `OPTICS_TILT_DEG`, about the image's x through the lens, moves it up and
  down. A tilted webcam body would also move it up and down, but cuts into
  the cradle in `check_so_follower.py`; a lens or sensor set askew in the
  webcam does not, so the tilt sits on the camera frame alone. A grid of
  0.25 degree steps over ±3 degrees around the model's angles is searched.

**Steps.**

1. Render a reference with the model as built: `gripper_cam` at frame 0 sees
   only the jaws, which is all the fit needs. A Newton episode on the CPU
   image is enough:

   ```sh
   OUT_DIR=$PWD/dataset/sim_raw/camera_check bash scripts/newton/record_pick_place.sh --episodes 1
   PYTHONPATH=src uv run python -m data.sim_to_lerobot dataset/sim_raw/camera_check \
     --repo-id local/camera_check --root dataset/camera_check --include-failed
   ```

2. Tighten the mount's bolt, open the jaws to about 16 mm between the tips
   (frame 0's gripper, 9.1), hold the arm still, and save a frame with `s`
   in `compare_camera.py`, turned the right way up and remapped through the
   scene's lens:

   ```sh
   uv run scripts/real/compare_camera.py --camera <index> --key gripper_cam \
     --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
     --dataset dataset/camera_check --episode 0 --frame 0
   ```

3. Fit it. The script prints the change to each angle, the values to set,
   and writes `<frame>_fit.png` with the outline now (yellow) and at the best
   fit (green):

   ```sh
   uv run assets/robots/so_follower/fit_wrist_camera.py \
     outputs/compare_camera/<time>_gripper_cam_real_remapped.png
   ```

4. Set `MOUNT_TURN_DEG` and `OPTICS_TILT_DEG` in `build_so_follower.py`, run
   `build_so_follower.py`, `check_so_follower.py` and
   `scripts/lightbox/build_lightbox.py`, render the reference again (step 1)
   and refit: the best change is then 0 for both.

**Pitfalls.**

- _A loose bolt._ The mount turns on its one bolt. A fit on frames taken
  before it was tightened put the optics tilt about 6 degrees away from a fit
  after; tighten it, and check that pushing the mount does not move the
  fixed jaw in the overlay.
- _Blur._ Edges in a blurred frame barely tell the angles apart: the script
  warns below a sharpness (variance of the Laplacian) of 150, when the best
  fits spread over more than a degree, and when the best fit sits at the
  edge of the search. One blurred frame here put the best fit 3 degrees off.
- _A stale reference._ After changing the model, render the reference again;
  datasets rendered before carry the old camera.
- _The image's way up._ The owner's webcam gives its frames upside down
  relative to the model, hence `--rotate-180` (step 5 above).

### Mount

These dimensions were measured on the STL:

| Feature      | Measured                                                                            |
| ------------ | ----------------------------------------------------------------------------------- |
| Tab          | 22 × 17 × 8 mm, face normal (0, 3, -2) / √13                                        |
| Bolt hole    | Ø3.4, 11 mm from the tab's round end, counterbored 3 mm deep for the head           |
| Cradle floor | 4 mm thick, a Ø20 hole for the lens, rounded underneath, in line with the bolt hole |
| Cradle walls | 27 mm apart at the floor, 25.4 mm at 20 mm up: they clamp the webcam's 26 mm        |
| M3 x 35 pair | along y through both walls, 21.5 mm above the floor, over the webcam's back         |

The mount is printed in Bambu Lab PLA Basic Black (10101), like the trays
and the rack, and rendered with their estimate, sRGB `#262626` with some
gloss; its material is `/so101/Looks/PLABlack`, outside `/so101/Materials`,
so the arm's gold leaves it black. Its mass is at the arm's
50 % infill of 1240 kg/m³ (see [Masses](#masses)): 13.4 g. The STL has one small unclosed
hole; it is filled for the volume only.

### Webcam

No 3D model of the webcam was found; the only Vinmooog models on
Printables and in upstream are mounts for it. It is drawn here as a
70 × 26 mm stadium, 20 mm deep, with rounded front and back edges, a
Ø19 × 3 mm lens bezel and Ø11 glass. There is no clip stand, no neck and
no USB cable.

`vinmooog_webcam.usda`'s frame is the camera's as USD has it: origin at the
front of the lens, looking down -z, +y up in the image. `gripper_cam` in the
light box scenes sits at its origin.

| Spec            | Value                  | Source                                                            |
| --------------- | ---------------------- | ----------------------------------------------------------------- |
| Body            | 70 × 26 × 23 mm        | listing drawing, 23 mm including the lens                         |
| Bezel           | Ø19 × 3 mm             | estimate from the drawing, checked against the cradle             |
| Resolution      | 1920 × 1080, 30 fps    | listing                                                           |
| Focal length    | 3.6 mm                 | listing                                                           |
| Sensor          | not published          |                                                                   |
| USD aperture    | 2.71 × 2.03 mm         | calibrated at 640 × 480 on 2026-10-03: 850 px, 41.25 degrees HFOV |
| Mass            | 18 g                   | weighed, without the clip stand                                   |
| Lens in gripper | (-5.2, 68.3, -26.0) mm | computed                                                          |

`WEBCAM_CAMERA` in the script holds the [calibrated](../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正) field of
view; the lens's distortion and its principal point, (373, 214), are not
modelled.

## Masses

`assets/robots/so_follower/build_so_follower.py` computes every link's mass,
center of mass and inertia from the meshes drawn on it, in place of
`so101.usda`'s. `so101.usda` also gives each link its full inertia tensor as
`newton:inertia`, which Newton's importer reads before
`physics:diagonalInertia`; the build blocks it, so Newton and PhysX both get
the inertia below:

- each printed part at 50 % of 1240 kg/m³: the owner prints the arm at
  50 % infill in Bambu Lab PLA Basic, whose density is cited in the light
  box's [placement trays](../../scenes/lightbox/README.md#placement-trays);
- each STS3215 as 55 g, the owner's figure, spread evenly through its mesh;
- the webcam as its weighed 18 g, a uniform box (see [Webcam](#webcam)).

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
`Sim` in `src/env/lightbox/newton/scene.py` now runs MuJoCo with its midphase
disabled; how this was found is in the
[note](../../../src/env/lightbox/notes/2026-10-03-gripper-inertia-and-midphase.md).
With it, in `scripts/newton/benchmark_newton_tasks.sh`'s tasks, 20 episodes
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
`src/env/lightbox/isaaclab/env_cfg.py` uses the same numbers for Isaac Lab's PD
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
command_delay to arrive. `Sim` in `src/env/lightbox/newton/scene.py` applies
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
`src/env/lightbox/newton/scene.py`'s scene and the masses in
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
`assets/scenes/lightbox/README.md`).

For comparison, Menagerie's kp 998.22 holds the zero pose to 0.33 mm with the
pose itself as the goal, which no STS3215 at P 16 does (measured on
2026-10-01, with `so101.usda`'s masses).

## Zero-pose jig

Two printed stands hold the arm, torque off, at the simulator's zero pose,
every joint at 0, for `scripts/real/so_follower_home.py` to set each
servo's homing offset at and centre each range on. They replace posing the arm by eye with a ruler and a level, which
moves with whoever holds the arm. The same stands fit the SO-100 and the
SO-101, with either fixed jaw or the camera insert.

```
uv run assets/robots/so_follower/fetch_so_arm.py        # includes the SO-100, for the check
uv run assets/robots/so_follower/build_so_follower.py
uv run assets/robots/so_follower/build_zero_jig.py      # zero_jig_rear.stl, zero_jig_front.stl
uv run assets/robots/so_follower/check_zero_jig.py --render assets/robots/so_follower/media/zero_jig.jpg
```

![The SO-100 at its zero pose on the two stands, from the right and from the front right](media/zero_jig.jpg)

![The stands alone, and sections through the pads on the arm as built here and on the SO-101's own fixed jaw](media/zero_jig_detail.jpg)

### What it touches

| Pad | Sets                       | Touches                                                                         | Held by                              |
| --- | -------------------------- | ------------------------------------------------------------------------------- | ------------------------------------ |
| A   | `shoulder_pan`             | the upper 14 mm of the `shoulder_lift` servo's front face                       | turning the shoulder by hand onto it |
| B   | `shoulder_lift`            | the elbow servo's bottom face, 21 to 38 mm in front of the `shoulder_lift` axis | the arm leaning forward              |
| C   | `elbow_flex`               | the `wrist_flex` servo's bottom face                                            | the forearm's weight                 |
| D   | `wrist_flex`, `wrist_roll` | the gripper servo's bottom end, through the hole in the fixed jaw's floor       | the gripper's weight                 |

| Stand | Carries | Placed by                                                              | Size, mm       | Volume  |
| ----- | ------- | ---------------------------------------------------------------------- | -------------- | ------- |
| rear  | A, B    | the back edge of its base plate against the fronts of the base's lobes | 74 × 80 × 219  | 102 cm³ |
| front | C, D    | its stem in the fixed jaw's hole                                       | 166 × 80 × 224 | 166 cm³ |

`gripper` needs no pad: the moving jaw is on top, so gravity closes it, the
pose `so_follower_home.py` expects.

- _Only the servo cases and the base._ The links differ between the two
  generations, and so do the fixed jaws; the STS3215s do not. At the zero
  pose `check_zero_jig.py` finds each face the jig touches within 0.2 mm on
  the SO-100 and the SO-101, and the bases' bottom 8 mm the same, the lobes'
  fronts at 25.80 mm on both. The `wrist_roll` servo is the exception, 24 mm
  and 10° apart, so pad D sets `wrist_flex` and `wrist_roll` together from
  the gripper servo, the next one out. The rear base plate only rests
  against the lobes' fronts; it does not wrap the base.
- _Not the connector faces._ An STS3215's two connectors are on the face
  opposite the horn (SpotPear's photos), which faces left on the shoulder,
  elbow and wrist servos and right on the gripper's; the cables run along
  the arm's left side and the links' tops (The Robot Studio's photo of the
  SO-100). No model draws them. Pads A and C stop 4 mm short of the left
  face, and the stands stay in the arm's centre plane, below it.
- _Gravity, then a light hand._ With the torque off, each of
  `shoulder_lift`, `elbow_flex` and `wrist_flex` falls forward at the zero
  pose, so pads B, C and D face up and carry the arm. A flat face turning
  about an axis that lies parallel to its pad meets the pad all over at
  once, at the angle the pad is drawn for, so the arm stops exactly there.
  Pad D stands on both sides of the `wrist_roll` axis, so it stops
  `wrist_roll` either way. The weight is small, though: from the arm's
  masses `check_zero_jig.py` finds 0.64 N on pad B, 1.16 N on C and 1.69 N
  on D, gravity torques of 0.019, 0.155 and 0.143 N m, and a gearbox turned
  from outside may hold more than that. So press each link lightly down
  onto its pad rather than wait for it to settle.
- _Loads that press the stands down._ Every pad but A takes weight
  vertically, so no post needs bracing. A first design had pad B in front of
  the elbow servo, where the arm pushed the rear stand away from the base.
  Pad A pushes the rear stand forward, and nothing holds it back but a hand:
  with the arm on it, about 0.4 N slides it or tips it.
- _Pad A on the nearer face._ A gap at pad A is closed by `shoulder_pan`
  turning, 0.5° for 0.1 mm, while a face standing out only pushes the rear
  stand forward. Pad A is therefore on the SO-101's face; the SO-100's, 0.2
  mm farther out, moves the rear stand forward by that, which no other pad
  feels.
- _Two stands, each on a plate._ Pads C and D face up, so only their
  height matters, and the stem in the hole places the front stand, pad C
  with it. Each stand stands on a 6 mm base plate, wide enough that it tilts
  over 10° before tipping, loaded by the arm or not: 13° and 25° for the
  rear, 12° and 33° for the front, by `check_zero_jig.py`, PLA at half
  density.
- _A stem with room._ The SO-101's hole is the smallest of the three,
  taking a 8.98 mm circle; the SO-100's and the insert's take about 13.6
  mm. The stem is 6.98 mm across, 1.0 mm off the SO-101's hole all round,
  for the stem and the jaw both being printed.
- _Printed upright, without supports._ Each stand prints as it stands: the
  pads' faces come out as tops or walls, and what overhangs slopes at 45° or
  more, which `check_zero_jig.py` checks. Pad A covers only the upper 14 mm
  of its face: the shoulder bracket comes to 3 mm below the face's free
  part, and the slope under pad A has to clear it.

### Using it

1. Print both in PLA, upright as they stand, without supports. Nothing is
   assembled.
2. Stand the base and the stands on one flat surface. Take the foam pad
   away; a 0.5 mm step under the front stand tilts the forearm 0.2°.
3. Start `scripts/real/so_follower_home.py` (ReachSingle step 4 in
   [`experiments/mahjong`](../../../experiments/mahjong/README_zh_hant.md)).
   At "Hold the arm on the zero jig":
   1. slide the rear stand back until its base plate touches both lobes, and
      keep a hand on it;
   2. holding the arm up with the other hand, turn the shoulder until the
      `shoulder_lift` servo's front face just touches pad A, flat;
   3. lower the arm onto pad B;
   4. hold the gripper up, set the front stand under the arm, and lower the
      gripper so the stem goes up into the fixed jaw's hole and the forearm
      comes down on pad C;
   5. press the gripper, the forearm and the upper arm lightly onto pads D, C
      and B, and check that no pad shows light under its face, no cable is
      under a pad, the rear stand still touches the lobes, and the gripper
      is closed; then press Enter.
4. Lift the arm off, take the stands away, and go on with the script's
   direction and stop checks.

### Limits

- Not yet printed or tried on the real arm. The figures here are geometry.
- Print tolerance is left out by choice everywhere but the stem: the pads
  are drawn on the faces. What a height error costs, per 0.1 mm: 0.2° of
  `shoulder_lift` (pad B is 29 mm from its axis), 0.04° of `elbow_flex`,
  0.07° of `wrist_flex`, 0.25° of `shoulder_pan` across pad A's 23 mm, and
  0.8° of `wrist_roll` across the stem's 7 mm, the weakest. The `gripper_cam`
  overlay of ReachSingle step 15 shows a `wrist_roll` error as a tilted
  view.
- The models draw no cables; one routed under a pad lifts it.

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

The stand-up in `src/env/lightbox/newton/stand_tile.py`, which the rack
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
[Simulator notes](../../scenes/lightbox/README.md#simulator-notes)):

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
In `scripts/newton/benchmark_newton_tasks.sh`'s tasks, 20 episodes each at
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
[`experiments/friction`](../../../experiments/friction/README_zh_hant.md) and
set `JAW_FRICTION` from the result.

## Models available

The SO-100 and SO-101 models published by The Robot Studio, who design the
arm, and by three simulator maintainers. Only `newton_robotstudio_so101` and
the wrist mount are fetched here; the others are listed at the commits they
were read at.

```
Onshape CAD (The Robot Studio)
 └─ therobotstudio_so101           URDF + MJCF, generated by onshape-to-robot
     ├─ menagerie_robotstudio_so101  MJCF, cleaned up for simulation
     │   └─ newton_robotstudio_so101   USD, converted by mujoco-usd-converter   ← used here
     └─ nvidia_workshop_so101        USD, conversion steps not documented

SO-ARM100 SolidWorks URDF (The Robot Studio, older layout)
 └─ menagerie_trs_so_arm100        MJCF, simplified
therobotstudio_so100               URDF, current upstream SO-100 file
```

| Name                                | Upstream, at the compared commit                                                                                                                                                                          | Maintainer       | Formats    | Fetched |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | ---------- | ------- |
| `therobotstudio_so101`              | [TheRobotStudio/SO-ARM100 `Simulation/SO101`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO101)                                                 | The Robot Studio | URDF, MJCF | no      |
| `therobotstudio_so100`              | [TheRobotStudio/SO-ARM100 `Simulation/SO100`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO100)                                                 | The Robot Studio | URDF       | no      |
| `menagerie_robotstudio_so101`       | [mujoco_menagerie `robotstudio_so101`](https://github.com/google-deepmind/mujoco_menagerie/tree/4d038b3feae26ec82b46a4d586379114012a8ac7/robotstudio_so101)                                               | Google DeepMind  | MJCF       | no      |
| `menagerie_trs_so_arm100`           | [mujoco_menagerie `trs_so_arm100`](https://github.com/google-deepmind/mujoco_menagerie/tree/4d038b3feae26ec82b46a4d586379114012a8ac7/trs_so_arm100)                                                       | Google DeepMind  | MJCF       | no      |
| `newton_robotstudio_so101`          | [newton-assets `robotstudio_so101`](https://github.com/newton-physics/newton-assets/tree/a0547548eaa966c2f5478bee496c3cfba1fa98fc/robotstudio_so101)                                                      | Newton           | USD        | yes     |
| `nvidia_workshop_so101`             | [Sim-to-Real-SO-101-Workshop `assets/usd`](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/tree/ce807d99724cb65671abec01f908a2fcb4a6eab7/source/sim_to_real_so101/assets/usd)                    | NVIDIA           | USD        | no      |
| `therobotstudio_wrist_cam_vinmooog` | [TheRobotStudio/SO-ARM100 `Optional/Wrist_Cam_Mount_Vinmooog_Webcam`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam) | The Robot Studio | STL        | yes     |

The last one is not a robot description but the wrist mount that
`assets/robots/so_follower/build_so_follower.py` puts on `newton_robotstudio_so101`. The
SO-101 superseded the SO-100; The Robot Studio marks the SO-100 docs
deprecated.

### SO-100 and SO-101

Upstream's README says the SO-101 "has improved wiring, is easier to assemble
(no gear removal) and uses updated motors for the leader arm". The follower's
geometry was measured on The Robot Studio's two URDFs at commit `5f6d2b8`, at
each file's zero pose, from the joint frames and the STL vertices: distances
are between joint axes, and the jaw tip is the gripper link's farthest vertex
from the `wrist_flex` axis.

|                                         | SO-100 `so100.urdf`                              | SO-101 `so101_new_calib.urdf`                     |
| --------------------------------------- | ------------------------------------------------ | ------------------------------------------------- |
| `shoulder_pan` to `shoulder_lift` axis  | 30.6 mm                                          | 30.4 mm                                           |
| `shoulder_lift` axis above base bottom  | 119.0 mm                                         | 119.0 mm                                          |
| `shoulder_lift` to `elbow_flex` axis    | 116.0 mm                                         | 116.0 mm                                          |
| `elbow_flex` to `wrist_flex` axis       | 135.0 mm                                         | 135.0 mm                                          |
| `wrist_flex` axis to fixed jaw tip      | 166.8 mm                                         | 165.9 mm                                          |
| Base footprint                          | 111 × 96 mm                                      | 111 × 96 mm                                       |
| Mass, base                              | 1.000 kg                                         | 0.147 kg                                          |
| Mass, shoulder to moving jaw            | 0.608 kg                                         | 0.485 kg                                          |
| Zero                                    | old calibration, e.g. `shoulder_lift` 0 to 200.5 | the middle of each range                          |
| Range spans, `shoulder_pan` … `gripper` | 229.2, 200.5, 180.0, 212.0, 360.0, 126.1         | 220.0, 200.0, 193.7, 190.0, 320.0, 110.0          |
| Limit effort, velocity                  | 35, 1 on every joint                             | 10, 10 on every joint                             |
| Joint names                             | `shoulder_pan` … `gripper`                       | same                                              |
| Follower servos in the BOM              | 6 STS3215, linked to the 7.4 V version           | 6 STS3215 7.4 V, 1/345 gear (C001); 12 V optional |

The kinematic chain agrees to within 1 mm. The masses are each file's
estimates, not weighed; `so100.urdf`'s base is a round 1.000 kg. The ranges
are each file's limits; the real arm's calibrated ranges are its own.

Upstream offers the follower's STS3215 in a 7.4 V version, 16.5 kg cm stall
torque at 6 V, and a 12 V version, 30 kg cm; the SO-101 leader is always
7.4 V, with 1/147, 1/191 and 1/345 gears. Servo parameters follow the
version, not the generation: a 12 V SO-100 and a 12 V SO-101 take the same
ones, a 7.4 V SO-101 does not.

### Notes

- **⚠ Newton USD lags Menagerie.** It was converted from Menagerie commit
  `da76818` (2026-08-09). Menagerie later added the camera mount PCB
  (2026-09-18) and fixed the `wrist_roll` upper limit (2026-09-27), so the
  USD still has ±157.2 where Menagerie has −157.2 to 162.8. Re-convert with
  [mujoco-usd-converter](https://github.com/newton-physics/mujoco-usd-converter)
  if that joint matters. The arm built here narrows `wrist_roll` to ±150
  either way; see [Joint ranges](#joint-ranges).
- **Gripper units.** LeRobot reports the gripper as 0 (closed) to 100 (open).
  Every model here uses a revolute joint in radians instead, so map between
  them yourself; `src/data/sim_to_lerobot.py` does for recorded episodes.

## Sources

Read on 2026-09-30; the servo sources, the SO-100 and SO-101 comparison and
the newton-assets listing on 2026-10-01. Tiers: 1 is primary (the files
themselves), 2 is vendor- or maintainer-published, 4 is a community
contribution not reviewed upstream. Every source is Apache-2.0 except the
Amazon listing, from which nothing is copied, and the STS3215 12 V
recordings and Gregory119's repository, which state no license.

### Arm

| Source                                                                                                                                                                           | Version                                    | Used for                                                                                                | Tier |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------- | ---- |
| [newton-assets `robotstudio_so101`](https://github.com/newton-physics/newton-assets/tree/a0547548eaa966c2f5478bee496c3cfba1fa98fc/robotstudio_so101) `usd_structured/so101.usda` | commit `a054754`                           | the arm, referenced; the fixed jaw mesh whose nut pockets were measured                                 | 1    |
| The models in [Models available](#models-available)                                                                                                                              | the commits listed there                   | the model list, the SO-100 and SO-101 comparison, the notes                                             | 1    |
| [SO-ARM100 `README.md`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/README.md)                                                     | commit `5f6d2b8`                           | what the SO-101 changed; that the SO-100 docs are deprecated; the follower's servo versions             | 1    |
| [SO-ARM100 `SO100.md`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/SO100.md)                                                       | commit `5f6d2b8`                           | the SO-100's servos; caveat: its servo footnote is missing, the version is read from the linked listing | 1    |
| [newton-assets](https://github.com/newton-physics/newton-assets) top-level directories, listed with the GitHub API                                                               | commit `a054754`, and `main` on 2026-10-01 | that it has no SO-100                                                                                   | 1    |
| LeRobot `lerobot/robots/so_follower/so_follower.py`, `lerobot/motors/motors_bus.py`                                                                                              | 0.6.1, as installed                        | the motor names, and that `use_degrees` puts 0 at the middle of the calibrated range                    | 1    |
| The owner of this repository                                                                                                                                                     |                                            | the arm is an SO-100 follower with 12 V STS3215 servos                                                  |      |

### Wrist camera

| Source                                                                                                                                                                                                                                                                                 | Version                 | Used for                                                                                            | Tier |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | --------------------------------------------------------------------------------------------------- | ---- |
| [SO-ARM100 `Webcam_Mount_Wrist.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Webcam_Mount_Wrist.stl)                                                                                    | commit `5f6d2b8`        | the mount's mesh, and every mount dimension above                                                   | 1    |
| [SO-ARM100 `Updated_Wrist_Camera_Insert.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Updated_Wrist_Camera_Insert.stl)                                                                  | commit `5f6d2b8`        | which SO-101 nut pocket the mount bolts to; not used in the model                                   | 1    |
| [SO-ARM100 mount `README.md`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md)                                                                                                            | commit `5f6d2b8`        | the fasteners, and that the insert is not needed on an SO-101                                       | 1    |
| SO-ARM100 [`media/cam_mount1.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/cam_mount1.jpg), [`cam_mount2.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/cam_mount2.jpg) | commit `5f6d2b8`        | the mount's turn about its bolt; caveat: they show an SO-100                                        | 1    |
| [Amazon listing B0BG1YJWFN](https://www.amazon.ca/dp/B0BG1YJWFN), product drawing and specifications                                                                                                                                                                                   | as served on 2026-09-30 | body size, f = 3.6 mm, 1920 × 1080; caveat: a marketplace listing, not a datasheet, sensor unstated | 2    |
| The owner of this repository                                                                                                                                                                                                                                                           |                         | the webcam's clip stand is off and it is mounted upside down; the mount is black PLA                |      |

The mount is the one upstream's README links for this webcam; the webcam
is the one it names. The listing's own "Size: 3.74 x 2.12 x 3.26 inches"
includes the clip stand and was not used.

### Zero-pose jig

| Source                                                                                                                                                                           | Version                 | Used for                                                                                                                                                            | Tier |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| [SO-ARM100 `Simulation/SO100`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO100) `so100.urdf` and its STLs             | commit `5f6d2b8`        | the SO-100's servos, base and fixed jaw, posed at the SO-101's zero                                                                                                 | 1    |
| [SO-ARM100 `media/Leader_And_Follower_SO100.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/Leader_And_Follower_SO100.jpg) | commit `5f6d2b8`        | where the cables run on an SO-100 follower; caveat: one builder's routing                                                                                           | 2    |
| [SpotPear ST3215 Servo](https://spotpear.com/shop/Serial-UART-Bus-Magnetic-Encoder-ST3215-Servo-30kg/ST3215-Servo.html), product photos and 2D drawing                           | as served on 2026-10-03 | that the connectors are on the face opposite the horn, next to the idler disc; caveat: a reseller's listing of the Waveshare-branded servo, not Feetech's datasheet | 2    |
| [Waveshare ST3215 Servo wiki](https://www.waveshare.com/wiki/ST3215_Servo)                                                                                                       | as served on 2026-10-03 | two connectors per servo, for daisy-chaining; it does not say where                                                                                                 | 2    |

### Servos

| Source                                                                                                                                                                                                                                  | Version                | Used for                                                       | Tier |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | -------------------------------------------------------------- | ---- |
| [Rhoban/bam PR #20](https://github.com/Rhoban/bam/pull/20) `bam/params/feetech_sts3215_12V/m1.json`                                                                                                                                     | commit `ca3b3a3`, open | the servo parameters; caveat: not merged, fit by a contributor | 4    |
| [Rhoban/bam](https://github.com/Rhoban/bam) `bam/to_mujoco.py`, `bam/feetech/actuator.py`, `bam/feetech/record.py`                                                                                                                      | commit `ca3b3a3`       | the export, run as above; that BAM records with D 0            | 1    |
| [STS3215 12 V recordings](https://github.com/T-K-233/bam/releases/tag/sts3215-12v-bam-data-v1)                                                                                                                                          | release `v1`           | what PR #20 was fit on; not used here                          | 4    |
| LeRobot `lerobot/robots/so_follower/so_follower.py`, `config_so_follower.py`                                                                                                                                                            | 0.6.1, as installed    | P 16, I 0, D 32; the gripper's torque limit                    | 1    |
| [SO-ARM100 `joints_properties.xml`, `so101_new_calib.xml`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO101), [PR #141](https://github.com/TheRobotStudio/SO-ARM100/pull/141) | commit `5f6d2b8`       | the parameters not used, and where they came from              | 1    |
| [Gregory119/RBE501-RL-arm-project](https://github.com/Gregory119/RBE501-RL-arm-project) `gymnasium_env/calc_actuator_model.py`                                                                                                          | commit `58ae9dd`       | how kp 998.22 was computed                                     | 4    |
| [Open Duck Mini `docs/sim2real.md`](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a/docs/sim2real.md)                                                                                                                           | commit `b23317a`       | that kp 17.8 is a BAM export of the 7.4 V servo                | 2    |

### Jaw friction

| Source                                                                                                                                                                                                                        | Version                 | Used for                                                                                              | Tier |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ----------------------------------------------------------------------------------------------------- | ---- |
| [Stoimenov et al., Static and Kinetic Friction of 3D Printed Polymers and Composites, Tribology in Industry 46(1) 97-106](https://tribology.rs/journals/2024/2024-1/9-1546.pdf), doi:10.24874/ti.1546.08.23.10                | 2024                    | the jaws' static and dynamic friction; caveat: PLA on ground steel at 30 to 70 N, not on a tile       | 1    |
| [MuJoCo Menagerie `robotstudio_so101/so101.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml)                                                                                   | `main`, read 2026-10-03 | that `so101.usda`'s 1.0 is the `collision_gripper` class's, with no source                            | 2    |
| [MuJoCo Modeling, Contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html)                                                                                                                                  | stable                  | that the higher-`priority` geom's friction is used                                                    | 1    |
| [PhysX 5.6.1 `PxMaterial`](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxMaterial.html), [`PxCombineMode`](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/structPxCombineMode.html) | 5.6.1                   | the default average, and that the larger mode wins; caveat: Isaac Sim 6.1's PhysX release not checked | 1    |

## License

Every upstream here is Apache-2.0. Each fetched directory contains the
upstream `LICENSE`: copied from the model folder for newton-assets, and from
the repository root for TheRobotStudio/SO-ARM100. This repository does not
redistribute the fetched files. If you commit or ship any of them, keep that
`LICENSE`, keep existing notices, and state your changes (Apache-2.0 section
4). Cite the hardware with the
[`CITATION.cff`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/CITATION.cff)
in TheRobotStudio/SO-ARM100.

The mount STL is fetched, not committed; `webcam_mount_wrist.usdc` is derived
from it (scaled to meters) and gitignored for the same reason. The webcam
model is drawn here; nothing from the listing is copied beyond the dimensions
and specifications above. `so_follower_12v_vinmooog.usda` only references and
overrides newton-assets' `so101.usda`.

The zero-pose jig is drawn here: it copies no geometry, only places its pads
on faces measured on the fetched models. The SO-100's files are fetched for
`check_zero_jig.py` and not committed; nothing from SpotPear's photos is
copied.

## Updating a pin

1. Pick the new upstream commit and read its changelog or commit history.
2. Replace `commit` in `upstream/sources.toml` with the full 40-character SHA.
3. Run `uv run assets/robots/so_follower/fetch_so_arm.py <name>`; it re-downloads only that
   directory.
4. Rebuild and re-check the arm with `assets/robots/so_follower/build_so_follower.py` and
   `assets/robots/so_follower/check_so_follower.py`, and re-check the [Notes](#notes), since
   the ⚠ there describes the pinned commit.
